#!/usr/bin/env python3
"""Build and save fit problems for the given features.

Writes <out-dir>/feat_XXXXXX.npz per feature. With --fit, also fits the
problem and writes the record to <out-dir>/feat_XXXXXX.json.

Usage:
  python scripts/dump_problem.py --index-dir <idx> --tok-dir <toks> \\
      -t 0.0 --features 487 2902 --out-dir data/problems
"""
import argparse
import json
import os
import platform
import sys
import time

# OpenBLAS fixes its thread count when numpy loads, so the caps must be in
# the environment before the import below.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from feature_dissection import __version__
from feature_dissection.factory import (Degenerate, FactoryConfig, basis,
                                        make_problem)
from feature_dissection.fit import fit
from feature_dissection.gather import Gather
from feature_dissection.provenance import git_hash, log_provenance
from feature_dissection.store import Store


def parse_args():
    p = argparse.ArgumentParser(description="save per-feature problems")
    p.add_argument("--index-dir", required=True)
    p.add_argument("--tok-dir", required=True)
    p.add_argument("--symbol-dir", default="",
                   help="symbol layer over the corpus; default: none")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--features", type=int, nargs="+", required=True)
    p.add_argument("-t", type=float, default=None,
                   help="firing level (no default forces the decision)")
    p.add_argument("--W", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--band-exclude", action="store_true")
    p.add_argument("--engine", default="cpu", choices=["cpu", "gpu"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--fit", action="store_true",
                   help="also fit each problem and write a record sidecar")
    p.add_argument("--solver", default="activeset",
                   choices=["activeset", "lbfgsb"])
    p.add_argument("--n-lam", type=int, default=75)
    p.add_argument("--lam-min-ratio", type=float, default=1e-5)
    p.add_argument("--force", action="store_true")
    for name, default in [("n-train-pos", 4000), ("n-tune-pos", 2000),
                          ("n-test-pos", 4000), ("neg-ratio", 40),
                          ("neg-cap", 200_000), ("neg-per-tune-pos", 40),
                          ("tune-neg-floor", 500_000),
                          ("neg-per-test-pos", 40),
                          ("test-neg-floor", 1_000_000)]:
        p.add_argument(f"--{name}", type=int, default=default)
    a = p.parse_args()
    if a.t is None:
        p.error("-t is required (the firing level defines the task)")
    return a


def factory_config(args):
    return FactoryConfig(
        t=args.t, W=args.W, seed=args.seed, band_exclude=args.band_exclude,
        n_train_pos=args.n_train_pos, n_tune_pos=args.n_tune_pos,
        n_test_pos=args.n_test_pos, neg_ratio=args.neg_ratio,
        neg_cap=args.neg_cap, neg_per_tune_pos=args.neg_per_tune_pos,
        tune_neg_floor=args.tune_neg_floor,
        neg_per_test_pos=args.neg_per_test_pos,
        test_neg_floor=args.test_neg_floor)


def main():
    start = datetime.now(timezone.utc)
    t0 = time.time()
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = Store.open(args.index_dir, args.tok_dir, args.symbol_dir or None)
    cfg = factory_config(args)
    # the eval pools are drawn once and reused for every feature
    if args.engine == "gpu":
        import cupy as cp

        cp.cuda.Device(args.gpu).use()
        gather = Gather(store, xp=cp)
    else:
        gather = Gather(store)
    pools = {}
    fit_cfg = dict(solver=args.solver, n_lam=args.n_lam,
                   lam_min_ratio=args.lam_min_ratio)
    plat = dict(python=sys.version.split()[0], numpy=np.__version__,
                scipy=scipy.__version__, machine=platform.machine(),
                system=platform.system())
    counts = {"saved": 0, "fitted": 0, "degenerate": 0}
    print(f"dump: {len(args.features)} features, engine={args.engine}, "
          f"fit={args.fit}")

    for f in args.features:
        npz = out / f"feat_{f:06d}.npz"
        if npz.exists() and not args.force:
            print(f"[SKIP] {npz} exists (use --force)")
            continue
        try:
            problem = make_problem(store, f, cfg, pools=pools, gather=gather)
        except Degenerate as e:
            print(f"  feature {f}: degenerate ({e})")
            counts["degenerate"] += 1
            continue
        problem.to_npz(npz)
        counts["saved"] += 1
        line = f"  feature {f}: {problem.n_literals} literals -> {npz}"
        if args.fit:
            rec = fit(problem, **fit_cfg)
            npz.with_suffix(".json").write_text(json.dumps(
                dict(fit=fit_cfg, platform=plat, record=rec.to_dict()),
                indent=2))
            counts["fitted"] += 1
            line += f"  {rec.status}"
            if rec.status == "ok":
                line += f", test F1 {rec.test_f1:.4f}"
        print(line)
        gather.trim()

    elapsed = time.time() - t0
    print(f"\n  saved: {counts['saved']}  fitted: {counts['fitted']}  "
          f"degenerate: {counts['degenerate']}  wall: {elapsed:.0f}s")
    log_provenance(
        script_name="dump_problem", args=args,
        inputs={"index_dir": args.index_dir, "tok_dir": args.tok_dir},
        outputs={"out_dir": str(out)},
        summary=(f"{counts['saved']} problems saved, {counts['fitted']} "
                 f"fitted, {counts['degenerate']} degenerate of "
                 f"{len(args.features)}, {elapsed:.0f}s"),
        extra={"basis": basis(store, cfg),
               "code": dict(version=__version__, git=git_hash())},
        start_time=start)


if __name__ == "__main__":
    main()
