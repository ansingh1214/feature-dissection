#!/usr/bin/env python3
"""Census shards -> one run folder.

Reads the shards under <out-dir>/shards, validates one shared basis, and
writes annotations.parquet (one row per feature, fit diagnostics under fit),
manifest.json (the basis, the fit settings, the code version, the summary)
and alphabet.json (the alphabet the literal ids index, copied from
--symbol-dir or --tok-dir and checked against the basis hash).

Usage:
  python scripts/merge.py --out-dir <results>/census_t015 --tok-dir <toks>
  python scripts/merge.py --out-dir <results>/census_t015 --tok-dir <toks> \\
      --symbol-dir <layer>
"""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from feature_dissection.provenance import log_provenance
from feature_dissection.store import alphabet_hash, read_alphabet

ROW_GROUP = 1024  # features per parquet row group

FIT = pa.struct([
    ("lam_max", pa.float64()), ("best_lam", pa.float64()),
    ("n_lam_eval", pa.int64()), ("n_path_extensions", pa.int64()),
    ("lam_edge", pa.bool_()), ("opt_ok", pa.bool_()),
    ("solver", pa.string()), ("n_kkt_resolves", pa.int64()),
    ("n_cand_median", pa.int64()), ("time_s", pa.float64())])
CONFUSION = pa.struct([
    ("tp", pa.float64()), ("fp", pa.float64()), ("fn", pa.float64()),
    ("tn", pa.float64()), ("estimated", pa.bool_())])
SCHEMA = pa.schema([
    ("feature", pa.int64()), ("status", pa.string()), ("note", pa.string()),
    ("screen", pa.string()),
    ("test_f1", pa.float64()), ("tune_f1", pa.float64()),
    ("precision", pa.float64()), ("recall", pa.float64()),
    ("lift", pa.float64()), ("confusion", CONFUSION),
    ("indicators", pa.list_(pa.int64())), ("weights", pa.list_(pa.float64())),
    ("bias", pa.float64()), ("off", pa.float64()), ("n_nonzero", pa.int64()),
    ("n_train_pos", pa.int64()), ("n_tune_pos", pa.int64()),
    ("n_test_pos", pa.int64()), ("n_screened", pa.int64()),
    ("fit", FIT)])


def parse_args():
    p = argparse.ArgumentParser(description="census shards -> run folder")
    p.add_argument("--out-dir", required=True,
                   help="the census --out-dir; holds shards/")
    p.add_argument("--tok-dir", required=True)
    p.add_argument("--symbol-dir", default="",
                   help="symbol layer over the corpus; default: none")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def read_shards(shard_dir):
    """(header, records by feature id) over every shard; one shared basis."""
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
    return header, [records[f] for f in sorted(records)]


def to_row(rec):
    """One record as a table row: basis dropped, fit diagnostics grouped."""
    row = {name: rec[name] for name in SCHEMA.names
           if name not in ("screen", "fit")}
    row["screen"] = rec.get("screen", "poisson")
    row["fit"] = {f.name: rec[f.name] for f in FIT}
    return row


def main():
    start = datetime.now(timezone.utc)
    args = parse_args()
    out = Path(args.out_dir)
    if (out / "annotations.parquet").exists() and not args.force:
        print(f"[SKIP] {out}/annotations.parquet exists (use --force)")
        return

    header, records = read_shards(out / "shards")
    src = Path(args.symbol_dir or args.tok_dir)
    if alphabet_hash(read_alphabet(src)) != header["basis"]["symbol_layer_hash"]:
        raise SystemExit(f"{src}/alphabet.json does not match the basis "
                         f"symbol_layer_hash")

    table = pa.Table.from_pylist([to_row(r) for r in records], schema=SCHEMA)
    pq.write_table(table, out / "annotations.parquet", compression="zstd",
                   row_group_size=ROW_GROUP)
    shutil.copyfile(src / "alphabet.json", out / "alphabet.json")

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
    (out / "manifest.json").write_text(json.dumps(
        dict(basis=header["basis"], fit=header["fit"], code=header["code"],
             merged_utc=start.isoformat(), **summary), indent=2))

    print(f"  merged {len(records)} records -> {out}")
    print(f"  ok: {len(ok)}  f1 median: {summary['f1_median']:.4f}  "
          f"tiers: {summary['tiers']}")
    log_provenance(
        script_name="merge", args=args,
        inputs={"shard_dir": str(out / "shards")},
        outputs={k: str(out / k) for k in
                 ("annotations.parquet", "manifest.json", "alphabet.json")},
        summary=(f"{len(records)} records, {len(ok)} ok, "
                 f"median F1 {summary['f1_median']:.4f}"),
        extra=summary, start_time=start)


if __name__ == "__main__":
    main()
