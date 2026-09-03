#!/usr/bin/env python3
"""Raw activations + token shards -> the feature index, the durable artifact.

General over modalities: touches only the raw-store and token-shard formats.
The global max comes from scripts/compute_stats.py (default
<raw-dir>/../global_max.npy). Two passes, RAM-bounded:

Pass 1 (parallel, per shard, [SKIP]-resumable): normalize values by the
global max, keep the top --nnz-slots entries per token by normalized value,
emit feature-sorted runs.
Pass 2 ([SKIP] per chunk): counting-merge of the runs into memmaps.

Also writes the symbol-occurrence index, rf (theta/global_max when
--theta-npz is given, else zeros), per-split fire counts, the alphabet with
its hash, and meta.json carrying the SAE identity from temp_raw's manifest.

--pre-normalized: input shards already hold stored-space values sorted
descending (a legacy finalized store); the slot prefix replaces the ranked
keep and no normalization is applied.

Usage:
  python scripts/build_index.py --raw-dir <base>/temp_raw --out-dir <base>/index_v3
  python scripts/build_index.py --raw-dir <base>/shards --out-dir <base>/index_check \\
      --pre-normalized --global-max-from <base>/global_max.npy
"""
import argparse
import hashlib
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
from feature_dissection.store import make_split_map


def parse_args():
    p = argparse.ArgumentParser(description="raw activations -> feature index")
    p.add_argument("--raw-dir", required=True,
                   help="shard_NNNN.npz activations (temp_raw, or a legacy "
                        "store with --pre-normalized)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tok-dir", default="data/text/shards_pile500m")
    p.add_argument("--nnz-slots", type=int, default=64,
                   help="entries kept per token, ranked by normalized value")
    p.add_argument("--pre-normalized", action="store_true",
                   help="values are already in stored space, sorted desc")
    p.add_argument("--global-max-from", default="",
                   help="default: <raw-dir>/../global_max.npy")
    p.add_argument("--theta-npz", default="",
                   help="SAE params with a threshold vector -> rf = theta/gmax; "
                        "omitted -> rf = 0 (relu_zero)")
    p.add_argument("--alphabet-json", default="",
                   help="symbol id -> string; default <tok-dir>/alphabet.json")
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
    (path, run_dir, s, row_off, cap, n_features, safe_max, pre_norm) = job
    cpath = os.path.join(run_dir, f"counts_{s:04d}.npy")
    if os.path.exists(cpath):
        return s, int(np.load(cpath).sum())
    d = np.load(path)
    idx, val = d["topk_idx"], d["topk_val"]
    bos = np.zeros(idx.shape[0], dtype=bool)
    bos[d["boundaries"][:, 0]] = True
    if pre_norm:
        idx = idx[:, :cap]
        val = val[:, :cap]
        keep = (val > 0) & ~bos[:, None]
    else:
        norm = np.where(val > 0, val.astype(np.float64) / safe_max[idx], 0.0)
        order = np.argsort(-norm, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)[:, :cap]
        val = np.take_along_axis(norm, order, axis=1)[:, :cap].astype(np.float16)
        keep = (val > 0) & ~bos[:, None]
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


def merge_chunk(run_dir, out_rows, out_vals, counts, idx_starts, f0, f1):
    """Pass 2: counting-merge one feature chunk from all runs (no sort)."""
    write_ptr = idx_starts[f0:f1].copy()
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


def build_occ(tok_dir, n_shards, vocab_size, out_dir):
    """Symbol-occurrence index over the whole corpus (single pass)."""
    toks = np.concatenate([np.load(tok_dir / f"shard_{s:04d}.npz")["tokens"]
                           for s in range(n_shards)]).astype(np.int32)
    order = np.argsort(toks, kind="stable")
    np.save(out_dir / "occ_token_pos.npy", order.astype(np.int32))
    starts = np.searchsorted(toks[order],
                             np.arange(vocab_size + 1)).astype(np.int64)
    np.save(out_dir / "occ_starts.npy", starts)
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
    print(f"n_features = {n_features}")

    alphabet_p = Path(args.alphabet_json or tok_dir / "alphabet.json")
    if not alphabet_p.exists():
        raise SystemExit(f"no alphabet at {alphabet_p}; pass --alphabet-json")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=True)
    shard_paths = [raw_dir / f"shard_{s:04d}.npz" for s in range(n_shards)]

    if args.pre_normalized:
        gmax = (np.load(args.global_max_from).astype(np.float64)
                if args.global_max_from else np.array([]))
        gmax_source = args.global_max_from or "pre-normalized input"
        safe_max = None
    else:
        gmax_p = Path(args.global_max_from or raw_dir.parent / "global_max.npy")
        if not gmax_p.exists():
            raise SystemExit(f"no global max at {gmax_p}; run "
                             f"scripts/compute_stats.py first")
        gmax = np.load(gmax_p).astype(np.float64)
        gmax_source = str(gmax_p)
        safe_max = np.where(gmax == 0, 1.0, gmax)

    print(f"pass 1: {n_shards} shards -> sorted runs ({args.n_workers} workers)")
    jobs = [(str(shard_paths[s]), str(run_dir), s, int(row_offs[s]),
             args.nnz_slots, n_features, safe_max, args.pre_normalized)
            for s in range(n_shards)]
    with mp.Pool(args.n_workers) as pool:
        for s, nnz in pool.imap_unordered(shard_run, jobs):
            print(f"  run {s:04d}: {nnz:,} entries", flush=True)

    counts = np.stack([np.load(run_dir / f"counts_{s:04d}.npy")
                       for s in range(n_shards)])
    idx_starts = np.concatenate(([0], np.cumsum(counts.sum(axis=0)))).astype(np.int64)
    nnz_total = int(idx_starts[-1])
    print(f"pass 2: merge {nnz_total:,} entries into memmaps")
    out_rows = open_memmap(out_dir / "idx_token_pos.npy", mode="w+",
                           dtype=np.int32, shape=(nnz_total,))
    out_vals = open_memmap(out_dir / "idx_vals.npy", mode="w+",
                           dtype=np.float16, shape=(nnz_total,))
    for f0 in range(0, n_features, args.chunk_features):
        f1 = min(f0 + args.chunk_features, n_features)
        merge_chunk(str(run_dir), out_rows, out_vals, counts, idx_starts, f0, f1)
        print(f"  merged features {f0}-{f1}", flush=True)
    out_rows.flush()
    out_vals.flush()
    np.save(out_dir / "idx_starts.npy", idx_starts)

    split_map = make_split_map(n_shards, args.train_frac, args.tune_frac)
    fire = np.zeros((n_features, 3), dtype=np.int64)
    for s in range(n_shards):
        fire[:, split_map[s]] += counts[s]
    np.save(out_dir / "fire_counts.npy", fire)

    if args.theta_npz:
        theta = np.load(args.theta_npz)["threshold"].astype(np.float64)
        safe = np.where(gmax == 0, 1.0, gmax) if gmax.size else 1.0
        rf = np.where(gmax > 0, theta / safe, np.inf).astype(np.float32) \
            if gmax.size else np.full(n_features, np.inf, dtype=np.float32)
        rf_mode = "theta_pinned"
    else:
        rf = np.zeros(n_features, dtype=np.float32)
        rf_mode = "relu_zero"
    np.save(out_dir / "rf.npy", rf)

    n_rows = build_occ(tok_dir, n_shards, int(manifest["vocab_size"]), out_dir)
    assert n_rows == int(row_offs[-1]), "token rows != manifest total"
    shutil.copy(alphabet_p, out_dir / "vocab.json")
    alpha_hash = hashlib.sha256(json.dumps(
        json.loads(alphabet_p.read_text()),
        sort_keys=True).encode()).hexdigest()[:16]

    meta = dict(n_rows=n_rows, nnz_total=nnz_total, n_shards=n_shards,
                nnz_slots=args.nnz_slots, n_features=n_features,
                rf=rf_mode, theta_npz=str(args.theta_npz),
                gmax_source=str(gmax_source),
                pre_normalized=bool(args.pre_normalized),
                split=dict(train_frac=args.train_frac,
                           tune_frac=args.tune_frac),
                dead_features=int((gmax == 0).sum()) if gmax.size else None,
                sae=dict(model=raw_manifest.get("model", ""),
                         repo=raw_manifest.get("sae_repo", ""),
                         path=raw_manifest.get("sae_path", "")),
                alphabet=dict(name=manifest.get("model", ""),
                              vocab_size=int(manifest["vocab_size"]),
                              sha256_16=alpha_hash),
                dtypes=dict(idx_token_pos="int32", idx_vals="float16"))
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
