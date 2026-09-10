#!/usr/bin/env python3
"""The census: annotate SAE features against a store, resumably, at scale.

One process = one producer (a Gather on cupy or numpy) + a pool of fit
workers. Problems stream to the workers with a bounded backlog; records
land in shards/feat_XXXXXX-XXXXXX.sI.jsonl as they finish, one file family
per process I so processes never share a file. Each shard opens with a
header line carrying the basis and fit settings; a resume compares every
header against the current run and refuses to mix bases. Node-level
parallelism is external: run one process per GPU with --shard i
--shard-mod N (see jobs/annotate_node.sh). --retry-empty, single process,
rebuilds the features an earlier run skipped for an empty screen and
replaces their records in place.

--merge reads the shards back, validates one shared basis, and writes
annotations.jsonl (one record per feature, basis omitted), annotations.csv
(predicates rendered from the alphabet), summary.json, and manifest.json
(the basis, the fit settings, the code version, the summary).

Usage:
  python scripts/annotate.py --index-dir <index> --tok-dir <toks> -t 0.15 \\
      --band-exclude --engine gpu --out-dir <results>/census_t015
  python scripts/annotate.py --merge --index-dir <index> --tok-dir <toks> \\
      --out-dir <results>/census_t015
"""
import argparse
import csv
import ctypes
import json
import multiprocessing as mp
import os
import time

# OpenBLAS fixes its thread count when numpy loads, so the caps must be in
# the environment before the import below; the fit workers inherit them.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from feature_dissection import __version__
from feature_dissection.factory import (Degenerate, FactoryConfig, basis,
                                        make_problem)
from feature_dissection.fit import Record, fit
from feature_dissection.gather import Gather
from feature_dissection.provenance import git_hash, log_provenance
from feature_dissection.store import Store, read_alphabet

SHARD_SIZE = 256


def parse_args():
    p = argparse.ArgumentParser(description="census over SAE features")
    p.add_argument("--index-dir", required=True)
    p.add_argument("--tok-dir", required=True)
    p.add_argument("--symbol-dir", default="",
                   help="symbol layer over the corpus; default: none")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--retry-empty", action="store_true",
                   help="rebuild features skipped for an empty screen and "
                        "replace their records; single process only")
    p.add_argument("-t", type=float, default=None,
                   help="firing level (no default forces the decision)")
    p.add_argument("--W", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--band-exclude", action="store_true")
    p.add_argument("--solver", default="activeset",
                   choices=["activeset", "lbfgsb"])
    p.add_argument("--n-lam", type=int, default=75)
    p.add_argument("--lam-min-ratio", type=float, default=1e-5)
    p.add_argument("--features", type=int, nargs=2, default=None,
                   help="feature range [start, end); default all")
    p.add_argument("--features-file", default="",
                   help="JSON list of feature ids; overrides --features")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shard-mod", type=int, default=1,
                   help="process features with f %% shard-mod == shard")
    p.add_argument("--engine", default="cpu", choices=["cpu", "gpu"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--fit-workers", type=int, default=24)
    p.add_argument("--backlog", type=int, default=64)
    for name, default in [("n-train-pos", 4000), ("n-tune-pos", 2000),
                          ("n-test-pos", 4000), ("neg-ratio", 40),
                          ("neg-cap", 200_000), ("neg-per-tune-pos", 40),
                          ("tune-neg-floor", 500_000),
                          ("neg-per-test-pos", 40),
                          ("test-neg-floor", 1_000_000)]:
        p.add_argument(f"--{name}", type=int, default=default)
    a = p.parse_args()
    if not a.merge and a.t is None:
        p.error("-t is required (the firing level defines the task)")
    if a.retry_empty and a.shard_mod != 1:
        p.error("--retry-empty runs as a single process (--shard-mod 1)")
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


class ShardWriter:
    """Append-only jsonl shards with a basis header and resume support.
    Files are named by feature range and by the writing process's shard id,
    so concurrent processes never append to the same file. With retry_empty,
    features whose record is a skipped empty screen are not done, and their
    new record replaces the old one in its file."""

    def __init__(self, shard_dir, header, shard, retry_empty=False):
        self.dir = Path(shard_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.header = header
        self.shard = int(shard)
        self.done = set()
        self.replace = {}
        self._handles = {}
        for p in sorted(self.dir.glob("feat_*.jsonl")):
            with open(p) as f:
                first = json.loads(f.readline())
                if first.get("shard_header") != 1:
                    raise SystemExit(f"{p}: missing shard header")
                if first["basis"] != header["basis"] or \
                        first["fit"] != header["fit"]:
                    raise SystemExit(
                        f"{p}: basis/fit mismatch with this run -- refusing "
                        f"to resume into a different basis")
                for line in f:
                    r = json.loads(line)
                    if retry_empty and r["status"] == "skipped" \
                            and "empty screen" in r["note"]:
                        self.replace[r["feature"]] = p
                    else:
                        self.done.add(r["feature"])

    def _handle(self, feature):
        lo = (feature // SHARD_SIZE) * SHARD_SIZE
        path = self.dir / (f"feat_{lo:06d}-{lo + SHARD_SIZE - 1:06d}"
                           f".s{self.shard}.jsonl")
        h = self._handles.get(path)
        if h is None:
            fresh = not path.exists()
            h = open(path, "a")
            if fresh:
                h.write(json.dumps(dict(shard_header=1, **self.header)) + "\n")
            self._handles[path] = h
        return h

    def write(self, rec: dict):
        path = self.replace.pop(rec["feature"], None)
        if path is not None:
            self._replace(path, rec)
        else:
            h = self._handle(rec["feature"])
            h.write(json.dumps(rec) + "\n")
            h.flush()
        self.done.add(rec["feature"])

    def _replace(self, path, rec):
        """Rewrite one shard file with rec in place of its old record."""
        h = self._handles.pop(path, None)
        if h is not None:
            h.close()
        lines = path.read_text().splitlines()
        out = [json.dumps(rec) if i and json.loads(l)["feature"] == rec["feature"]
               else l for i, l in enumerate(lines)]
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(out) + "\n")
        os.replace(tmp, path)

    def close(self):
        for h in self._handles.values():
            h.close()


def _fit_job(problem, solver, n_lam, lam_min_ratio):
    rec = fit(problem, solver=solver, n_lam=n_lam,
              lam_min_ratio=lam_min_ratio)
    # hand the heap's free pages back between fits; glibc otherwise keeps
    # what thousands of freed temporaries left behind
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    return rec.to_dict()


def run_census(args, start):
    t0 = time.time()
    # the pool forks first: before the CUDA context, and before Store.open
    # leaves the parent with a 5 GB corpus mapping and a heap of freed shard
    # buffers that every forked worker would otherwise inherit and slowly
    # copy on write
    pool = mp.Pool(args.fit_workers)
    store = Store.open(args.index_dir, args.tok_dir,
                       args.symbol_dir or None)
    cfg = factory_config(args)
    header = dict(basis=basis(store, cfg),
                  fit=dict(solver=args.solver, n_lam=args.n_lam,
                           lam_min_ratio=args.lam_min_ratio),
                  code=dict(version=__version__, git=git_hash()))
    writer = ShardWriter(Path(args.out_dir) / "shards", header, args.shard,
                         retry_empty=args.retry_empty)

    if args.features_file:
        wanted = [int(f) for f in
                  json.loads(Path(args.features_file).read_text())]
    else:
        lo, hi = args.features or (0, store.n_features)
        wanted = range(lo, hi)
    features = [f for f in wanted
                if f % args.shard_mod == args.shard and f not in writer.done]
    n_resumed = sum(1 for f in wanted
                    if f % args.shard_mod == args.shard) - len(features)
    if n_resumed:
        print(f"[SKIP] {n_resumed} features already in shards")
    if args.retry_empty:
        print(f"[RETRY] {len(writer.replace)} features skipped for an empty "
              f"screen")
    print(f"census: {len(features)} features, engine={args.engine}, "
          f"solver={args.solver}, {args.fit_workers} fit workers")

    if args.engine == "gpu":
        import cupy as cp
        cp.cuda.Device(args.gpu).use()
        gather = Gather(store, xp=cp)
    else:
        gather = Gather(store)

    pools, outstanding, counts = {}, {}, {"ok": 0, "other": 0}

    def drain(block):
        while outstanding:
            ready = [f for f, r in outstanding.items() if r.ready()]
            if not ready and not block and len(outstanding) < args.backlog:
                return
            if not ready:
                time.sleep(0.05)
                continue
            for f in ready:
                try:
                    rec = outstanding.pop(f).get()
                except Exception as e:
                    rec = Record(feature=f, status="error", note=str(e),
                                 basis=dict(header["basis"])).to_dict()
                counts["ok" if rec["status"] == "ok" else "other"] += 1
                writer.write(rec)
            if not block:
                return

    for f in features:
        try:
            problem = make_problem(store, f, cfg, pools=pools, gather=gather)
        except Degenerate as e:
            writer.write(Record(feature=f, status="skipped", note=str(e),
                                basis=dict(header["basis"])).to_dict())
            counts["other"] += 1
            continue
        except Exception as e:
            writer.write(Record(feature=f, status="error", note=str(e),
                                basis=dict(header["basis"])).to_dict())
            counts["other"] += 1
            continue
        outstanding[f] = pool.apply_async(
            _fit_job, (problem, args.solver, args.n_lam, args.lam_min_ratio))
        gather.trim()
        drain(block=False)
    drain(block=True)
    pool.close()
    pool.join()
    writer.close()

    elapsed = time.time() - t0
    print(f"\n  annotated ok: {counts['ok']}  degenerate: {counts['other']}  "
          f"wall: {elapsed:.0f}s")
    log_provenance(
        script_name="annotate", args=args,
        inputs={"index_dir": args.index_dir, "tok_dir": args.tok_dir},
        outputs={"shard_dir": str(Path(args.out_dir) / "shards")},
        summary=(f"{counts['ok']} ok / {counts['other']} degenerate of "
                 f"{len(features)}, engine={args.engine}, "
                 f"solver={args.solver}, {elapsed:.0f}s"),
        extra={"basis": header["basis"], "code": header["code"]},
        start_time=start)


def render_predicate(rec, vocab, n_sym, W, top=10):
    """Human-readable rule from global literal ids and the alphabet."""
    parts = []
    for cell in rec["indicators"][:top]:
        sym, off = cell % n_sym, cell // n_sym - W
        name = vocab.get(str(sym), f"?{sym}")
        parts.append(f"{name}@{off:+d}")
    return " | ".join(parts)


def do_merge(args, start):
    shard_dir = Path(args.out_dir) / "shards"
    header, records = None, {}
    for p in sorted(shard_dir.glob("feat_*.jsonl")):
        with open(p) as f:
            first = json.loads(f.readline())
            if header is None:
                header = first
            elif (first["basis"], first["fit"]) != \
                    (header["basis"], header["fit"]):
                raise SystemExit(f"{p}: mixed basis across shards -- refusing "
                                 f"to merge")
            for line in f:
                r = json.loads(line)
                records[r["feature"]] = r
    if header is None:
        raise SystemExit(f"no shards in {shard_dir}")
    records = [records[f] for f in sorted(records)]
    vocab = read_alphabet(args.symbol_dir or args.tok_dir)["symbols"]
    n_sym, W = header["basis"]["n_sym"], header["basis"]["W"]

    out = Path(args.out_dir)
    with open(out / "annotations.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps({k: v for k, v in r.items() if k != "basis"},
                               allow_nan=False) + "\n")
    with open(out / "annotations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature", "status", "test_f1", "precision", "recall",
                    "lift", "tune_f1", "n_nonzero", "best_lam", "off",
                    "predicate"])
        for r in records:
            w.writerow([r["feature"], r["status"], f"{r['test_f1']:.6f}",
                        f"{r['precision']:.6f}", f"{r['recall']:.6f}",
                        f"{r['lift']:.4f}", f"{r['tune_f1']:.6f}",
                        r["n_nonzero"], f"{r['best_lam']:.6g}",
                        f"{r['off']:.6g}",
                        render_predicate(r, vocab, n_sym, W)])

    ok = [r for r in records if r["status"] == "ok"]
    f1s = np.array([r["test_f1"] for r in ok])
    by_status = {}
    for r in records:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    summary = dict(
        n_records=len(records), by_status=by_status,
        f1_mean=float(f1s.mean()) if f1s.size else 0.0,
        f1_median=float(np.median(f1s)) if f1s.size else 0.0,
        tiers={t: int((f1s >= t).sum()) for t in (0.5, 0.8, 0.9)})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "manifest.json").write_text(json.dumps(
        dict(header, merged_utc=start.isoformat(), **summary), indent=2))

    print(f"  merged {len(records)} records -> {out}")
    print(f"  ok: {len(ok)}  f1 median: {summary['f1_median']:.4f}  "
          f"tiers: {summary['tiers']}")
    log_provenance(
        script_name="annotate_merge", args=args,
        inputs={"shard_dir": str(shard_dir)},
        outputs={k: str(out / k) for k in
                 ("annotations.jsonl", "annotations.csv", "summary.json")},
        summary=(f"{len(records)} records, {len(ok)} ok, "
                 f"median F1 {summary['f1_median']:.4f}"),
        extra=summary, start_time=start)


def main():
    start = datetime.now(timezone.utc)
    args = parse_args()
    if args.merge:
        do_merge(args, start)
    else:
        run_census(args, start)


if __name__ == "__main__":
    main()
