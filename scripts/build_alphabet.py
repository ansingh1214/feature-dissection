#!/usr/bin/env python3
"""Corpus + optional regions -> a symbol layer.

Without --regions, writes the corpus stream as a one-hot layer. With
--regions, assigns ids 0..n_base-1 to the base symbols (corpus order) and
higher ids to region symbols, expands each region to its positions, and
writes the layer as position -> ids (CSR) and symbol -> positions (CSC). A
position can carry both a base symbol and a region symbol.

Regions are document-local (doc_idx, start, end) against each shard. A base
alphabet with non_target symbols cannot take regions.

Usage:
  python scripts/build_alphabet.py --tok-dir <toks> --out-dir <layer>
  python scripts/build_alphabet.py --tok-dir <toks> --regions <regions> \\
      --out-dir <layer> --name swissprot
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from feature_dissection.provenance import log_provenance
from feature_dissection.store import (alphabet_hash, read_alphabet,
                                      shard_paths, symbol_occurrence)


def parse_args():
    p = argparse.ArgumentParser(description="corpus + regions -> symbol layer")
    p.add_argument("--tok-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--regions", default="",
                   help="regions_NNNN.npz directory; omitted -> one-hot layer")
    p.add_argument("--name", default="",
                   help="layer name for the basis; default: out-dir basename")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def load_corpus(tok_dir, n_shards):
    """Concatenated tokens plus each shard's global doc-start offsets."""
    tok_parts, doc_starts = [], []
    off = 0
    for p in shard_paths(tok_dir, n_shards):
        d = np.load(p)
        tok_parts.append(d["tokens"])
        doc_starts.append(d["boundaries"][:, 0] + off)
        off += d["tokens"].size
    return np.concatenate(tok_parts), doc_starts


def region_pairs(regions_dir, n_shards, doc_starts, n_base):
    """(position, symbol id) pairs from every region file, ids above the base."""
    pos_parts, sym_parts = [], []
    for s in range(n_shards):
        d = np.load(Path(regions_dir) / f"regions_{s:04d}.npz")
        doc0 = doc_starts[s][d["doc_idx"]]
        lengths = (d["end"] - d["start"]).astype(np.int64)
        first = doc0 + d["start"]
        owner = np.repeat(np.arange(first.size), lengths)
        cum = np.concatenate(([0], np.cumsum(lengths)))[:-1]
        pos_parts.append(first[owner] + (np.arange(int(lengths.sum()))
                                         - cum[owner]))
        sym_parts.append(np.repeat(d["sym"].astype(np.int64) + n_base,
                                   lengths))
    return np.concatenate(pos_parts), np.concatenate(sym_parts)


def main():
    start = datetime.now(timezone.utc)
    t0 = time.time()
    args = parse_args()
    out = Path(args.out_dir)
    if (out / "meta.json").exists() and not args.force:
        print(f"[SKIP] {out} complete (use --force)")
        return
    base = read_alphabet(args.tok_dir)
    manifest = json.loads(
        (Path(args.tok_dir) / "manifest.json").read_text())
    tokens, doc_starts = load_corpus(args.tok_dir, manifest["n_shards"])
    n_base = len(base["symbols"])
    n_pos = tokens.size

    if args.regions:
        if base["non_target"]:
            raise SystemExit("a base alphabet with non_target symbols cannot "
                             "take regions")
        region_meta = json.loads(
            (Path(args.regions) / "symbols.json").read_text())
        names = dict(base["symbols"])
        names.update({str(n_base + i): s
                      for i, s in enumerate(region_meta["symbols"])})
        pos, sym = region_pairs(args.regions, manifest["n_shards"], doc_starts,
                              n_base)
        pos = np.concatenate([np.arange(n_pos, dtype=np.int64), pos])
        sym = np.concatenate([tokens.astype(np.int64), sym])
        order = np.lexsort((sym, pos))
        pos, sym = pos[order], sym[order]
        keep = np.concatenate(([True], (pos[1:] != pos[:-1]) | (sym[1:] != sym[:-1])))
        pos, sym = pos[keep], sym[keep]
        one_hot = False
    else:
        names = dict(base["symbols"])
        pos = np.arange(n_pos, dtype=np.int64)
        sym = tokens.astype(np.int64)
        one_hot = True

    n_sym = len(names)
    dtype = np.int16 if n_sym <= 32767 else np.int32
    starts = np.searchsorted(pos, np.arange(n_pos + 1)).astype(np.int64)
    occ_order = np.argsort(sym, kind="stable")
    occ_starts = np.searchsorted(sym[occ_order],
                                 np.arange(n_sym + 1)).astype(np.int64)

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "sym_ids.npy", sym.astype(dtype))
    np.save(out / "sym_starts.npy", starts)
    np.save(out / "occ_token_pos.npy", pos[occ_order].astype(np.int32))
    np.save(out / "occ_starts.npy", occ_starts)
    alphabet = {"symbols": names, "non_target": base["non_target"]}
    (out / "alphabet.json").write_text(json.dumps(alphabet))
    name = args.name or out.name
    meta = dict(n_positions=n_pos, n_sym=n_sym, n_base=n_base,
                nnz=int(sym.size), one_hot=one_hot, name=name,
                hash=alphabet_hash(alphabet),
                regions=str(args.regions), tok_dir=str(args.tok_dir))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"layer '{name}': {n_sym} symbols ({n_base} base), "
          f"{sym.size:,} pairs over {n_pos:,} positions, "
          f"{sym.size / n_pos:.4f}/position, one_hot={one_hot}, "
          f"wall {time.time()-t0:.0f}s")
    log_provenance(
        script_name="build_alphabet", args=args,
        inputs={"tok_dir": args.tok_dir, "regions": args.regions or "(none)"},
        outputs={"out_dir": str(out)},
        summary=(f"layer {name}: {n_sym} symbols, {sym.size:,} pairs, "
                 f"one_hot={one_hot}"),
        extra={"n_sym": n_sym, "n_base": n_base, "nnz": int(sym.size)},
        start_time=start)


if __name__ == "__main__":
    main()
