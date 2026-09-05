#!/usr/bin/env python3
"""Raw activations -> per-feature global max + a truncation-loss report.

General over modalities: touches only the raw-store and token-shard formats.
Computes each feature's max activation over target-eligible positions (the
alphabet's non_target symbols mark BOS-style outliers whose rows would
dominate every max), and reports, for a ladder of candidate nnz values, the
fraction of positions that would lose entries if the index truncates there.
The only artifact is global_max.npy; the report goes to stdout and the
provenance log. build_index then runs with whatever --nnz-slots the report
justifies.

Usage:
  python scripts/compute_stats.py --raw-dir <base>/temp_raw --tok-dir <toks>
"""
import argparse
import json
import multiprocessing as mp
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from feature_dissection.provenance import log_provenance
from feature_dissection.store import read_alphabet, shard_paths, target_mask

L0_CAP = 4096  # histogram tail bucket; true L0 never approaches this here


def parse_args():
    p = argparse.ArgumentParser(description="raw activations -> global max")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--tok-dir", required=True)
    p.add_argument("--out", default="",
                   help="default: <raw-dir>/../global_max.npy")
    p.add_argument("--nnz-ladder", default="32,64,96,128,192,256",
                   help="candidate truncation depths for the loss report")
    p.add_argument("--n-features", type=int, default=None,
                   help="override when temp_raw has no manifest")
    p.add_argument("--n-workers", type=int, default=24)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def shard_stats(job):
    """One shard: per-feature max, L0 histogram, kept-position count."""
    path, tok_path, n_features, non_target, alphabet_size = job
    d = np.load(path)
    tokens = np.load(tok_path)["tokens"]
    keep = target_mask(tokens, non_target, alphabet_size)
    gmax = np.zeros(n_features, dtype=np.float32)
    np.maximum.at(gmax, d["topk_idx"][keep].ravel(),
                  d["topk_val"][keep].astype(np.float32).ravel())
    l0 = np.minimum(d["n_nonzero"][keep].astype(np.int64), L0_CAP)
    return gmax, np.bincount(l0, minlength=L0_CAP + 1), int(keep.sum())


def main():
    start = datetime.now(timezone.utc)
    t0 = time.time()
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out = Path(args.out) if args.out else raw_dir.parent / "global_max.npy"
    if out.exists() and not args.force:
        print(f"[SKIP] {out} exists (use --force)")
        return

    manifest_p = raw_dir / "manifest.json"
    if manifest_p.exists():
        n_features = int(json.loads(manifest_p.read_text())["n_features"])
    elif args.n_features:
        n_features = args.n_features
    else:
        raise SystemExit("n_features unknown: no temp_raw manifest and no "
                         "--n-features")

    shards = sorted(raw_dir.glob("shard_*.npz"))
    if not shards:
        raise SystemExit(f"no raw shards in {raw_dir}")
    alphabet = read_alphabet(args.tok_dir)
    toks = shard_paths(args.tok_dir, len(shards))
    print(f"stats: {len(shards)} shards, {n_features} features, "
          f"{args.n_workers} workers")
    jobs = [(str(p), str(tp), n_features, alphabet["non_target"],
             len(alphabet["symbols"])) for p, tp in zip(shards, toks)]
    with mp.Pool(args.n_workers) as pool:
        parts = pool.map(shard_stats, jobs)
    gmax = np.max(np.stack([p[0] for p in parts]), axis=0)
    l0_hist = np.sum([p[1] for p in parts], axis=0)
    n_kept = sum(p[2] for p in parts)
    np.save(out, gmax)

    tail = np.cumsum(l0_hist[::-1])[::-1]  # tail[n] = positions with L0 >= n
    ladder = [int(x) for x in args.nnz_ladder.split(",")]
    loss = {n: float(tail[n + 1] / max(n_kept, 1)) if n + 1 <= L0_CAP else 0.0
            for n in ladder}
    l0_mean = float((np.arange(l0_hist.size) * l0_hist).sum() / max(n_kept, 1))
    l0_max = int(np.nonzero(l0_hist)[0].max()) if l0_hist.any() else 0
    n_dead = int((gmax == 0).sum())

    print(f"\n  kept positions: {n_kept:,}  dead features: {n_dead:,}"
          f"/{n_features:,}  L0 mean={l0_mean:.1f} max={l0_max}")
    print("  positions losing entries if the index truncates at nnz:")
    for n in ladder:
        print(f"    nnz={n:<4d} {loss[n]:8.4%}")
    print(f"  global_max -> {out}  ({time.time()-t0:.0f}s)")

    log_provenance(
        script_name="compute_stats", args=args,
        inputs={"raw_dir": str(raw_dir)},
        outputs={"global_max": str(out)},
        summary=(f"{n_kept:,} kept positions, {n_dead} dead features, "
                 f"L0 mean={l0_mean:.1f} max={l0_max}"),
        extra={"loss_at_nnz": {str(n): loss[n] for n in ladder},
               "l0_mean": l0_mean, "l0_max": l0_max, "n_dead": n_dead},
        start_time=start)


if __name__ == "__main__":
    main()
