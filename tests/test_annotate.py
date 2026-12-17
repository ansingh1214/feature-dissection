"""The census driver end-to-end on the toy store: run, resume, merge."""
import json
import os
import subprocess
import sys

import pyarrow.parquet as pq

from test_factory import _write_toy

ARGS = ["-t", "0.0", "--W", "2", "--seed", "1", "--neg-ratio", "5",
        "--neg-cap", "1000", "--n-train-pos", "60", "--n-tune-pos", "40",
        "--n-test-pos", "40", "--neg-per-tune-pos", "5",
        "--tune-neg-floor", "150", "--neg-per-test-pos", "5",
        "--test-neg-floor", "150", "--engine", "cpu", "--fit-workers", "2"]


def _run(tmp_path, extra):
    cmd = [sys.executable, "scripts/annotate.py",
           "--index-dir", str(tmp_path / "idx"),
           "--tok-dir", str(tmp_path / "tok"),
           "--out-dir", str(tmp_path / "census")] + extra
    return subprocess.run(cmd, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin",
                               "HOME": str(tmp_path),
                               "FD_RESULTS": str(tmp_path / "results"),
                               "PYTHONPATH": os.environ.get("PYTHONPATH", "")})


def _merge(tmp_path, extra=()):
    cmd = [sys.executable, "scripts/merge.py",
           "--tok-dir", str(tmp_path / "tok"),
           "--out-dir", str(tmp_path / "census"), *extra]
    return subprocess.run(cmd, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin",
                               "HOME": str(tmp_path),
                               "FD_RESULTS": str(tmp_path / "results"),
                               "PYTHONPATH": os.environ.get("PYTHONPATH", "")})


def test_census_run_resume_merge(tmp_path):
    _write_toy(tmp_path)
    r = _run(tmp_path, ARGS)
    assert r.returncode == 0, r.stderr

    shard = tmp_path / "census" / "shards" / "feat_000000-000255.s0.jsonl"
    lines = [json.loads(x) for x in shard.read_text().splitlines()]
    assert lines[0]["shard_header"] == 1
    assert lines[0]["basis"]["t"] == 0.0 and "version" in lines[0]["code"]
    rec = lines[1]
    assert rec["feature"] == 0 and rec["status"] == "ok"
    assert rec["test_f1"] == 1.0 and rec["solver"] == "activeset"

    r2 = _run(tmp_path, ARGS)
    assert r2.returncode == 0 and "[SKIP] 1 features" in r2.stdout
    lines2 = shard.read_text().splitlines()
    assert len(lines2) == len(lines)

    r3 = _merge(tmp_path)
    assert r3.returncode == 0, r3.stderr
    run = tmp_path / "census"
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["basis"]["t"] == 0.0 and "code" in manifest
    assert manifest["by_status"] == {"ok": 1}
    assert manifest["tiers"]["0.5"] == 1
    assert (run / "alphabet.json").read_text() == \
        (tmp_path / "tok" / "alphabet.json").read_text()

    table = pq.read_table(run / "annotations.parquet")
    assert table.num_rows == 1 and "basis" not in table.column_names
    row = table.to_pylist()[0]
    assert row["feature"] == 0 and row["status"] == "ok"
    assert row["screen"] == "poisson" and row["fit"]["solver"] == "activeset"
    assert row["weights"] == rec["weights"] and row["off"] == rec["off"]
    n_sym, W = manifest["basis"]["n_sym"], manifest["basis"]["W"]
    lit = row["indicators"][0]            # the planted literal: t7 at offset -1
    assert (lit % n_sym, lit // n_sym - W) == (7, -1)

    r4 = _merge(tmp_path)
    assert r4.returncode == 0 and "[SKIP]" in r4.stdout
    (run / "alphabet.json").unlink()
    (tmp_path / "tok" / "alphabet.json").write_text(
        json.dumps({"symbols": {"0": "x"}, "non_target": []}))
    r5 = _merge(tmp_path, ["--force"])
    assert r5.returncode != 0 and "symbol_layer_hash" in r5.stderr


def test_construction_failure_is_error(tmp_path):
    """A layer with a doubled (position, symbol) pair makes a non-binary
    design; the driver records that as error, not skipped."""
    import numpy as np
    _write_toy(tmp_path)
    tokens = np.concatenate([np.load(tmp_path / "tok" / f"shard_{s:04d}.npz")["tokens"]
                             for s in range(8)])
    n = tokens.size
    where7 = np.flatnonzero(tokens == 7)
    pos = np.concatenate([np.arange(n), where7, where7])       # symbol 50 twice
    sym = np.concatenate([tokens.astype(np.int64), np.full(2 * where7.size, 50)])
    order = np.lexsort((sym, pos))
    pos, sym = pos[order], sym[order]
    occ = np.argsort(sym, kind="stable")
    layer = tmp_path / "layer"
    layer.mkdir()
    np.save(layer / "sym_ids.npy", sym.astype(np.int16))
    np.save(layer / "sym_starts.npy", np.searchsorted(pos, np.arange(n + 1)).astype(np.int64))
    np.save(layer / "occ_pos.npy", pos[occ].astype(np.int32))
    np.save(layer / "occ_starts.npy", np.searchsorted(sym[occ], np.arange(52)).astype(np.int64))
    names = {str(i): f"t{i}" for i in range(50)}
    names["50"] = "seven_mark"
    (layer / "alphabet.json").write_text(json.dumps({"symbols": names, "non_target": []}))
    (layer / "meta.json").write_text(json.dumps(
        {"n_positions": int(n), "n_sym": 51, "n_base": 50, "one_hot": False, "name": "dup"}))
    r = _run(tmp_path, ARGS + ["--symbol-dir", str(layer)])
    assert r.returncode == 0, r.stderr
    shard = tmp_path / "census" / "shards" / "feat_000000-000255.s0.jsonl"
    rec = json.loads(shard.read_text().splitlines()[1])
    assert rec["status"] == "error" and "binary" in rec["note"]
