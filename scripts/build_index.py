#!/usr/bin/env python3
"""Raw activations + token shards -> the feature index, the durable artifact.

General over modalities: touches only the raw-store and token-shard formats.
The global max comes from scripts/compute_stats.py (default
<raw-dir>/../global_max.npy); target eligibility comes from the token
directory's alphabet (positions carrying a non_target symbol never enter the
index or the fire counts). Two passes, RAM-bounded:

Pass 1 (parallel, per shard, [SKIP]-resumable): normalize values by the
global max, keep the top --nnz-slots entries per token by normalized value,
emit feature-sorted runs.
Pass 2 ([SKIP] per chunk): counting-merge of the runs into memmaps.

Also writes the symbol-occurrence index (all positions: non-target symbols
remain context), rf (theta/global_max when --theta-npz is given, else
zeros), per-split fire counts, and meta.json carrying the SAE identity from
temp_raw's manifest and the alphabet hash.

Usage:
  python scripts/build_index.py --raw-dir <base>/temp_raw --tok-dir <toks> \\
      --out-dir <base>/index
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

from feature_dissection.provenance import log_provenance
from feature_dissection.store import (alphabet_hash, make_split_map,
                                     read_alphabet, shard_paths,
                                     symbol_occurrence, target_mask)


def parse_args():
    p = argparse.ArgumentParser(description="raw activations -> feature index")
    p.add_argument("--raw-dir", required=True,
                   help="temp_raw shard_NNNN.npz activations")
    p.add_argument("--tok-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--nnz-slots", type=int, default=64,
                   help="entries kept per token, ranked by normalized value")
    p.add_argument("--global-max-from", default="",
                   help="default: <raw-dir>/../global_max.npy")
    p.add_argument("--theta-npz", default="",
                   help="SAE params with a threshold vector -> rf = theta/gmax; "
                        "omitted -> rf = 0")
    p.add_argument("--n-features", type=int, default=None,
                   help="override when no temp_raw manifest or theta is present")
    p.add_argument("--train-frac", type=float, default=0.25)
    p.add_argument("--tune-frac", type=float, default=0.25)
    p.add_argument("--chunk-features", type=int, default=4096)
    p.add_argument("--n-workers", type=int, default=24)
    p.add_argument("--keep-runs", action="store_true")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def resolve_n_features(args, raw_manifest):
    """The artifact is the authority: raw manifest, then theta, then override."""
    if raw_manifest and "n_features" in raw_manifest:
        return int(raw_manifest["n_features"])
    if args.theta_npz:
        return int(np.load(args.theta_npz)["threshold"].shape[0])
    if args.n_features:
        return int(args.n_features)
    raise SystemExit("n_features unknown: no temp_raw manifest, no --theta-npz, "
                     "no --n-features")


def shard_run(job):
    """Pass 1 worker: one shard -> feature-sorted run (rows, vals, counts)."""
    (path, tok_path, run_dir, s, row_off, cap, n_features, safe_max,
     non_target, alphabet_size) = job
    cpath = os.path.join(run_dir, f"counts_{s:04d}.npy")
    if os.path.exists(cpath):
        return s, int(np.load(cpath).sum())
    d = np.load(path)
    idx, val = d["topk_idx"], d["topk_val"]
    ok = target_mask(np.load(tok_path)["tokens"], non_target, alphabet_size)
    norm = np.where(val > 0, val.astype(np.float64) / safe_max[idx], 0.0)
    order = np.argsort(-norm, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)[:, :cap]
    val = np.take_along_axis(norm, order, axis=1)[:, :cap].astype(np.float16)
    keep = (val > 0) & ok[:, None]
    rloc, _ = np.nonzero(keep)
    ff = idx[keep]
    order = np.argsort(ff, kind="stable")      # row order kept within feature
    np.save(os.path.join(run_dir, f"rows_{s:04d}.npy"),
            (rloc[order] + row_off).astype(np.int32))
    np.save(os.path.join(run_dir, f"vals_{s:04d}.npy"), val[keep][order])
    counts = np.bincount(ff, minlength=n_features).astype(np.int64)
    tmp = cpath + ".tmp.npy"
    np.save(tmp, counts)
    os.replace(tmp, cpath)
    return s, int(counts.sum())


def merge_chunk(run_dir, out_rows, out_vals, counts, starts, f0, f1):
    """Pass 2: counting-merge one feature chunk from all runs (no sort)."""
    write_ptr = starts[f0:f1].copy()
    for s in range(counts.shape[0]):
        cs = np.concatenate(([0], np.cumsum(counts[s])))
        lo, hi = cs[f0], cs[f1]
        if lo == hi:
            continue
        rows_s = np.load(os.path.join(run_dir, f"rows_{s:04d}.npy"),
                         mmap_mode="r")
        vals_s = np.load(os.path.join(run_dir, f"vals_{s:04d}.npy"),
                         mmap_mode="r")
        c = counts[s, f0:f1]
        grp = np.repeat(write_ptr, c)
        within = np.arange(hi - lo, dtype=np.int64) - np.repeat(cs[f0:f1] - lo, c)
        out_rows[grp + within] = rows_s[lo:hi]
        out_vals[grp + within] = vals_s[lo:hi]
        write_ptr += c


def build_occ(tok_shards, alphabet_size, out_dir):
    """Symbol-occurrence index over the whole corpus (single pass)."""
    toks = np.concatenate([np.load(p)["tokens"] for p in tok_shards]) \
        .astype(np.int32)
    occ_pos, occ_starts = symbol_occurrence(toks, alphabet_size)
    np.save(out_dir / "occ_pos.npy", occ_pos)
    np.save(out_dir / "occ_starts.npy", occ_starts)
    return len(toks)


def main():
    start = datetime.now(timezone.utc)
    t0 = time.time()
    args = parse_args()
    tok_dir, raw_dir = Path(args.tok_dir), Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    run_dir = out_dir / "runs"
    if (out_dir / "meta.json").exists() and not args.force:
        print(f"[SKIP] {out_dir} complete (use --force)")
        return

    manifest = json.loads((tok_dir / "manifest.json").read_text())
    n_shards = manifest["n_shards"]
    row_offs = np.concatenate(
        ([0], np.cumsum([d["n_tokens"] for d in manifest["shard_details"]])))
    raw_manifest_p = raw_dir / "manifest.json"
    raw_manifest = (json.loads(raw_manifest_p.read_text())
                    if raw_manifest_p.exists() else {})
    n_features = resolve_n_features(args, raw_manifest)
    alphabet = read_alphabet(tok_dir)
    non_target = alphabet["non_target"]
    n_sym = len(alphabet["symbols"])
    print(f"n_features = {n_features}, alphabet = {n_sym} symbols, "
          f"{len(non_target)} non-target")

    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=True)
    raw_shards = shard_paths(raw_dir, n_shards)
    tok_shards = shard_paths(tok_dir, n_shards)

    gmax_p = Path(args.global_max_from or raw_dir.parent / "global_max.npy")
    if not gmax_p.exists():
        raise SystemExit(f"no global max at {gmax_p}; run "
                         f"scripts/compute_stats.py first")
    gmax = np.load(gmax_p).astype(np.float64)
    safe_max = np.where(gmax == 0, 1.0, gmax)

    print(f"pass 1: {n_shards} shards -> sorted runs ({args.n_workers} workers)")
    jobs = [(str(raw_shards[s]), str(tok_shards[s]), str(run_dir), s,
             int(row_offs[s]), args.nnz_slots, n_features, safe_max,
             non_target, n_sym)
            for s in range(n_shards)]
    with mp.Pool(args.n_workers) as pool:
        for s, nnz in pool.imap_unordered(shard_run, jobs):
            print(f"  run {s:04d}: {nnz:,} entries", flush=True)

    counts = np.stack([np.load(run_dir / f"counts_{s:04d}.npy")
                       for s in range(n_shards)])
    starts = np.concatenate(([0], np.cumsum(counts.sum(axis=0)))).astype(np.int64)
    nnz_total = int(starts[-1])
    print(f"pass 2: merge {nnz_total:,} entries into memmaps")
    out_rows = open_memmap(out_dir / "postings_pos.npy", mode="w+",
                           dtype=np.int32, shape=(nnz_total,))
    out_vals = open_memmap(out_dir / "postings_val.npy", mode="w+",
                           dtype=np.float16, shape=(nnz_total,))
    for f0 in range(0, n_features, args.chunk_features):
        f1 = min(f0 + args.chunk_features, n_features)
        merge_chunk(str(run_dir), out_rows, out_vals, counts, starts, f0, f1)
        print(f"  merged features {f0}-{f1}", flush=True)
    out_rows.flush()
    out_vals.flush()
    np.save(out_dir / "postings_starts.npy", starts)

    split_map = make_split_map(n_shards, args.train_frac, args.tune_frac)
    fire = np.zeros((n_features, 3), dtype=np.int64)
    for s in range(n_shards):
        fire[:, split_map[s]] += counts[s]
    np.save(out_dir / "fire_counts.npy", fire)

    # rf: per-feature firing floor in normalized units, the JumpReLU
    # threshold over the global max, or zero for a ReLU SAE
    if args.theta_npz:
        theta = np.load(args.theta_npz)["threshold"].astype(np.float64)
        rf = np.where(gmax > 0, theta / safe_max, np.inf).astype(np.float32)
        rf_mode = "jumprelu_threshold"
    else:
        rf = np.zeros(n_features, dtype=np.float32)
        rf_mode = "zero"
    np.save(out_dir / "rf.npy", rf)

    n_rows = build_occ(tok_shards, n_sym, out_dir)
    assert n_rows == int(row_offs[-1]), "token rows != manifest total"

    sae = dict(model=raw_manifest.get("model", ""),
               repo=raw_manifest.get("sae_repo", ""),
               path=raw_manifest.get("sae_path", ""))
    if "model_source" in raw_manifest:
        sae["model_source"] = raw_manifest["model_source"]
    meta = dict(n_rows=n_rows, nnz_total=nnz_total, n_shards=n_shards,
                nnz_slots=args.nnz_slots, n_features=n_features,
                rf=rf_mode, theta_npz=str(args.theta_npz),
                gmax_source=str(gmax_p),
                split=dict(train_frac=args.train_frac,
                           tune_frac=args.tune_frac),
                dead_features=int((gmax == 0).sum()),
                sae=sae,
                alphabet=dict(name=manifest.get("alphabet_name", ""),
                              n_symbols=n_sym,
                              sha256_16=alphabet_hash(alphabet)),
                dtypes=dict(postings_pos="int32", postings_val="float16"))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    if not args.keep_runs:
        shutil.rmtree(run_dir)

    print(f"\nindex: {nnz_total:,} entries, {n_rows:,} positions, "
          f"rf={rf_mode}, wall {time.time()-t0:.0f}s")
    log_provenance(
        script_name="build_index", args=args,
        inputs={"raw_dir": str(raw_dir), "tok_dir": str(tok_dir)},
        outputs={"out_dir": str(out_dir)},
        summary=(f"index {nnz_total:,} nnz, {n_shards} shards, "
                 f"slots={args.nnz_slots}, rf={rf_mode}"),
        extra=meta, start_time=start)


if __name__ == "__main__":
    main()
