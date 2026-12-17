#!/usr/bin/env python3
"""Swiss-Prot -> token shards + the alphabet, one protein per sequence.

Reads the Swiss-Prot FASTA, drops proteins longer than --max-residues,
shuffles with --seed, and fills shards to an equal residue count. Each
protein appears in exactly one shard, so the train/tune/test split never
puts windows from the same protein in different splits.

Writes alphabet.json mapping symbol ids to residue letters. Ids 0-19 are the
20 standard residues, then selenocysteine and pyrrolysine, then the two
ambiguity codes, then unknown. non_target is empty. The alphabet is fixed;
main() fails if a sequence contains a letter outside it.

Output: <output-dir>/shard_NNNN.npz (tokens, boundaries, doc_ids, accessions)
        + manifest.json + alphabet.json

Usage:
  python scripts/protein/make_shards.py --fasta <fasta> --output-dir <toks>
  python scripts/protein/make_shards.py --fasta <fasta> --output-dir <toks> \\
      --n-shards 80 --seed 42
"""
import argparse
import gzip
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from feature_dissection.provenance import log_provenance
from feature_dissection.store import write_alphabet, write_token_manifest

# 20 standard residues, then selenocysteine and pyrrolysine, then the
# ambiguity codes (Asx, Glx), then unknown.
# Swiss-Prot 2026_01 contains exactly these 25 letters.
RESIDUES = "ACDEFGHIKLMNPQRSTVWY" "UO" "BZ" "X"

MAX_ESM_RESIDUES = 1022  # ESM-2 takes 1024 tokens including <cls> and <eos>


def parse_args():
    p = argparse.ArgumentParser(description="Swiss-Prot -> token shards")
    p.add_argument("--fasta", required=True)
    p.add_argument("--max-residues", type=int, default=MAX_ESM_RESIDUES,
                   help="drop proteins longer than this")
    p.add_argument("--n-shards", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def residue_lut():
    """Byte value -> symbol id, with -1 for letters outside the alphabet."""
    lut = np.full(256, -1, dtype=np.int16)
    for i, letter in enumerate(RESIDUES):
        lut[ord(letter)] = i
    return lut


def read_fasta(path):
    """Parse a (gzipped) FASTA into (accession, sequence) pairs.

    The accession is the second field of a `>sp|ACC|NAME` header, or the
    first whitespace-delimited token when the header has no pipes.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    proteins, acc, parts = [], None, []
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if acc is not None:
                    proteins.append((acc, "".join(parts)))
                head = line[1:].split("|")
                acc = head[1] if len(head) >= 2 else line[1:].split()[0]
                parts = []
            else:
                parts.append(line)
    if acc is not None:
        proteins.append((acc, "".join(parts)))
    return proteins


def shard_by_residues(proteins, n_shards):
    """Split the list into n_shards runs of roughly equal residue count.

    Fills each shard to the per-shard target. Each accession appears in
    exactly one shard.
    """
    target = sum(len(s) for _, s in proteins) / n_shards
    shards, current, current_res = [], [], 0
    for entry in proteins:
        current.append(entry)
        current_res += len(entry[1])
        if current_res >= target and len(shards) < n_shards - 1:
            shards.append(current)
            current, current_res = [], 0
    if current:
        shards.append(current)
    return shards


def encode_shard(shard, lut, doc_id_offset):
    """One shard's arrays: symbol stream, per-protein bounds, ids, accessions.

    Args:
        shard: (accession, sequence) pairs in shard order.
        lut: Byte value -> symbol id table from residue_lut().
        doc_id_offset: Index of this shard's first protein in the corpus.

    Returns:
        A dict of the four arrays written to the shard npz.

    Raises:
        ValueError: Sequence has a letter outside RESIDUES.
    """
    n_res = sum(len(s) for _, s in shard)
    tokens = np.empty(n_res, dtype=np.int32)
    boundaries = np.empty((len(shard), 2), dtype=np.int64)
    pos = 0
    for j, (acc, seq) in enumerate(shard):
        ids = lut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
        bad = np.flatnonzero(ids < 0)
        if bad.size:
            raise ValueError(
                f"{acc}: residue {seq[bad[0]]!r} at offset {bad[0]} is outside "
                f"the alphabet {RESIDUES}")
        boundaries[j] = (pos, pos + ids.size)
        tokens[pos:pos + ids.size] = ids
        pos += ids.size
    return dict(
        tokens=tokens, boundaries=boundaries,
        doc_ids=np.arange(doc_id_offset, doc_id_offset + len(shard),
                          dtype=np.int64),
        accessions=np.array([a for a, _ in shard]))


def main():
    start = datetime.now(timezone.utc)
    t0 = time.time()
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.force and len(sorted(out_dir.glob("shard_*.npz"))) == args.n_shards:
        print(f"[SKIP] {args.n_shards} shards already in {out_dir} (use --force)")
        return

    symbols = {str(i): letter for i, letter in enumerate(RESIDUES)}
    alpha_hash = write_alphabet(out_dir, symbols, non_target=[])
    print(f"  alphabet: {len(symbols)} symbols, non_target=[], hash {alpha_hash}")

    print(f"Reading {args.fasta}...")
    proteins = read_fasta(args.fasta)
    n_read = len(proteins)
    proteins = [p for p in proteins if len(p[1]) <= args.max_residues]
    print(f"  {n_read:,} proteins, {n_read - len(proteins):,} dropped over "
          f"{args.max_residues} residues, {len(proteins):,} kept")
    if not proteins:
        raise SystemExit("no proteins kept")

    random.seed(args.seed)
    random.shuffle(proteins)
    shards = shard_by_residues(proteins, args.n_shards)

    print(f"Writing {len(shards)} shards to {out_dir}...")
    lut = residue_lut()
    details, offset, total = [], 0, 0
    for s, shard in enumerate(shards):
        arrays = encode_shard(shard, lut, offset)
        np.savez(out_dir / f"shard_{s:04d}.npz", **arrays)
        n_res = int(arrays["tokens"].size)
        details.append({"shard": s, "n_docs": len(shard), "n_tokens": n_res})
        offset += len(shard)
        total += n_res

    write_token_manifest(
        out_dir, n_shards=len(shards), alphabet_name="residues",
        source=str(args.fasta),
        max_residues=args.max_residues, seed=args.seed,
        n_docs=len(proteins), n_tokens=total, n_read=n_read,
        n_dropped_long=n_read - len(proteins), one_doc_per_sequence=True,
        shard_details=details)

    counts = [d["n_tokens"] for d in details]
    print(f"\n  proteins: {len(proteins):,}  residues: {total:,}  "
          f"shards: {len(shards)} [{min(counts):,}, {max(counts):,}]  "
          f"wall: {time.time()-t0:.0f}s")

    log_provenance(
        script_name="make_shards_protein", args=args,
        inputs={"fasta": str(args.fasta)},
        outputs={"output_dir": str(out_dir),
                 "manifest": str(out_dir / "manifest.json"),
                 "alphabet": str(out_dir / "alphabet.json")},
        summary=(f"{len(proteins):,} proteins, {total:,} residues, "
                 f"{len(shards)} shards, alphabet {len(symbols)} symbols"),
        extra={"n_docs": len(proteins), "n_tokens": total,
               "n_dropped_long": n_read - len(proteins)},
        start_time=start)


if __name__ == "__main__":
    main()
