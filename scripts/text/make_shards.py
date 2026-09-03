#!/usr/bin/env python3
"""Text corpus -> token shards + the alphabet, one document per sequence.

Streams a HuggingFace text dataset, tokenizes each document, prepends one
BOS, truncates to --max-len, drops documents shorter than --min-tokens, and
writes balanced document-level shards. One document == one sequence: split
by shard is split by document, and a window never crosses a document.

Also writes alphabet.json: symbol id -> token piece, taken from the model's
tokenizer.json via id_to_token (piece-level, whitespace markers preserved;
decode() would normalize them away). The token directory is self-describing:
stream, boundaries, manifest, alphabet.

Defaults reproduce the headline Pile-500M corpus. The default tokenizer
source is the ungated unsloth mirror; its tokenizer is byte-identical to
google/gemma-2-2b.

Output: <output-dir>/shard_NNNN.npz (tokens, boundaries, doc_ids)
        + manifest.json + alphabet.json

Usage:
  python scripts/text/make_shards.py               # Pile 500M, 500 shards
  python scripts/text/make_shards.py --dataset Skylion007/openwebtext \\
      --target-tokens 5000000 --n-shards 20 --seed 42 --output-dir data/text/shards
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from feature_dissection.provenance import log_provenance

# tokenizer regressions here poisoned rendered predicates once; ids are Gemma-2
GEMMA_SPOT_CHECKS = [(612, "▁{"), (235282, "{"), (818, "get"),
                     (947, "▁get"), (108, "\n")]


def parse_args():
    p = argparse.ArgumentParser(description="text corpus -> token shards")
    p.add_argument("--dataset", default="monology/pile-uncopyrighted")
    p.add_argument("--dataset-config", default=None)
    p.add_argument("--split", default="train")
    p.add_argument("--text-key", default="text")
    p.add_argument("--model", default="unsloth/gemma-2-2b",
                   help="tokenizer source; byte-identical to google/gemma-2-2b")
    p.add_argument("--target-tokens", type=int, default=500_000_000)
    p.add_argument("--max-len", type=int, default=1024,
                   help="tokens per sequence incl. BOS")
    p.add_argument("--min-tokens", type=int, default=32,
                   help="drop docs with fewer real tokens")
    p.add_argument("--n-shards", type=int, default=500)
    p.add_argument("--seed", type=int, default=45)
    p.add_argument("--shuffle-buffer", type=int, default=10_000)
    p.add_argument("--output-dir", default="data/text/shards_pile500m")
    p.add_argument("--exclude-doc-hashes", default="",
                   help="npy of uint64 blake2b-64 hashes (first 64 tokens) of "
                        "docs in existing corpora; colliding docs are skipped")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def write_alphabet(out_dir, model):
    """alphabet.json from the model's tokenizer.json; returns symbol count."""
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(hf_hub_download(model, "tokenizer.json"))
    n = t.get_vocab_size()
    alphabet = {str(i): t.id_to_token(i) for i in range(n)}
    if "gemma-2" in model:
        assert n == 256000, f"gemma-2 vocab is 256000, got {n}"
        for tid, want in GEMMA_SPOT_CHECKS:
            got = alphabet[str(tid)]
            assert got == want, \
                f"tokenizer regression: id {tid} -> {got!r}, want {want!r}"
    (out_dir / "alphabet.json").write_text(json.dumps(alphabet))
    return n


def _doc_hash(ids):
    """blake2b-64 of the first 64 token ids, as uint64."""
    return int(np.frombuffer(hashlib.blake2b(
        np.asarray(ids[:64], dtype=np.int32).tobytes(),
        digest_size=8).digest(), dtype=np.uint64)[0])


def collect_docs(args, tok, bos_id):
    """Stream and tokenize until the token target is reached."""
    from datasets import load_dataset
    ds = load_dataset(args.dataset, args.dataset_config, split=args.split,
                      streaming=True, trust_remote_code=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

    exclude = None
    if args.exclude_doc_hashes:
        exclude = set(np.load(args.exclude_doc_hashes).tolist())
        print(f"  dedup: {len(exclude):,} known doc hashes loaded")

    text_cap = args.max_len * 8      # char bound: skip tokenizing huge docs
    keep_len = args.max_len - 1      # room for the prepended BOS
    docs, total, n_seen, n_short, n_dup = [], 0, 0, 0, 0
    t0 = time.time()
    for ex in ds:
        n_seen += 1
        text = ex[args.text_key]
        if not text:
            continue
        ids = tok(text[:text_cap], add_special_tokens=False,
                  truncation=True, max_length=keep_len)["input_ids"]
        if len(ids) < args.min_tokens:
            n_short += 1
            continue
        if exclude is not None and _doc_hash(ids) in exclude:
            n_dup += 1
            continue
        seq = np.empty(len(ids) + 1, dtype=np.int32)
        seq[0] = bos_id
        seq[1:] = ids
        docs.append((n_seen - 1, seq))
        total += len(seq)
        if total >= args.target_tokens:
            break
        if len(docs) % 1000 == 0:
            print(f"  {len(docs):,} docs, {total:,} tokens "
                  f"({time.time()-t0:.0f}s, {n_short:,} short, {n_dup:,} dup)")
    print(f"  collected {len(docs):,} docs / {total:,} tokens from "
          f"{n_seen:,} streamed ({n_short:,} short, {n_dup:,} dup-excluded)")
    return docs, total, n_seen, n_short


def balanced_fill(docs, n_shards):
    """Longest docs first into the emptiest shard; stream order within."""
    order = sorted(range(len(docs)), key=lambda i: -len(docs[i][1]))
    shard_docs = [[] for _ in range(n_shards)]
    shard_tok = [0] * n_shards
    for i in order:
        s = min(range(n_shards), key=lambda k: shard_tok[k])
        shard_docs[s].append(i)
        shard_tok[s] += len(docs[i][1])
    for s in range(n_shards):
        shard_docs[s].sort(key=lambda i: docs[i][0])
    return shard_docs


def write_shard(path, doc_indices, docs):
    """One shard: concatenated tokens + per-doc boundaries + source doc ids."""
    lengths = [len(docs[i][1]) for i in doc_indices]
    tokens = np.empty(sum(lengths), dtype=np.int32)
    boundaries = np.empty((len(doc_indices), 2), dtype=np.int64)
    doc_ids = np.empty(len(doc_indices), dtype=np.int64)
    pos = 0
    for j, i in enumerate(doc_indices):
        did, seq = docs[i]
        boundaries[j] = (pos, pos + len(seq))
        tokens[pos:pos + len(seq)] = seq
        doc_ids[j] = did
        pos += len(seq)
    np.savez(path, tokens=tokens, boundaries=boundaries, doc_ids=doc_ids)
    return len(doc_indices), tokens.size


def main():
    start = datetime.now(timezone.utc)
    t0 = time.time()
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.force and len(sorted(out_dir.glob("shard_*.npz"))) == args.n_shards:
        print(f"[SKIP] {args.n_shards} shards already in {out_dir} (use --force)")
        return

    print(f"Loading tokenizer {args.model}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    bos_id = tok.bos_token_id
    n_sym = write_alphabet(out_dir, args.model)
    print(f"  vocab={n_sym}  bos_id={bos_id}  alphabet.json written")

    print(f"Streaming {args.dataset} -> {args.target_tokens:,} tokens...")
    docs, total, n_seen, n_short = collect_docs(args, tok, bos_id)
    if not docs:
        raise SystemExit("no documents collected")

    shard_docs = balanced_fill(docs, args.n_shards)
    print(f"Writing {args.n_shards} shards to {out_dir}...")
    details = []
    for s in range(args.n_shards):
        n_doc, n_tok = write_shard(out_dir / f"shard_{s:04d}.npz",
                                   shard_docs[s], docs)
        details.append({"shard": s, "n_docs": n_doc, "n_tokens": n_tok})

    manifest = {
        "dataset": args.dataset, "split": args.split, "model": args.model,
        "bos_id": int(bos_id), "special_ids": sorted(tok.all_special_ids),
        "vocab_size": int(n_sym), "max_len": args.max_len,
        "min_tokens": args.min_tokens, "n_shards": args.n_shards,
        "seed": args.seed, "n_docs": len(docs), "n_tokens": total,
        "n_streamed": n_seen, "n_short_skipped": n_short,
        "one_doc_per_sequence": True, "bos_prepended": True,
        "shard_details": details,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    counts = [d["n_tokens"] for d in details]
    print(f"\n  docs: {len(docs):,}  tokens: {total:,}  shards: {args.n_shards} "
          f"[{min(counts):,}, {max(counts):,}]  wall: {time.time()-t0:.0f}s")

    log_provenance(
        script_name="make_shards_text", args=args,
        inputs={"dataset": args.dataset, "model": args.model},
        outputs={"output_dir": str(out_dir),
                 "manifest": str(out_dir / "manifest.json"),
                 "alphabet": str(out_dir / "alphabet.json")},
        summary=(f"{len(docs):,} docs, {total:,} tokens, "
                 f"{args.n_shards} shards, alphabet {n_sym} symbols"),
        extra={"n_docs": len(docs), "n_tokens": total},
        start_time=start)


if __name__ == "__main__":
    main()
