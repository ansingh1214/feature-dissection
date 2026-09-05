"""The census driver end-to-end on the toy store: run, resume, merge."""
import json
import subprocess
import sys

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
                               "FD_LOG_DIR": str(tmp_path / "logs")})


def test_census_run_resume_merge(tmp_path):
    _write_toy(tmp_path)
    r = _run(tmp_path, ARGS)
    assert r.returncode == 0, r.stderr

    shard = tmp_path / "census" / "shards" / "feat_000000-000255.jsonl"
    lines = [json.loads(x) for x in shard.read_text().splitlines()]
    assert lines[0]["shard_header"] == 1
    assert lines[0]["basis"]["t"] == 0.0
    rec = lines[1]
    assert rec["feature"] == 0 and rec["status"] == "ok"
    assert rec["test_f1"] == 1.0 and rec["solver"] == "activeset"

    r2 = _run(tmp_path, ARGS)
    assert r2.returncode == 0 and "[SKIP] 1 features" in r2.stdout
    lines2 = shard.read_text().splitlines()
    assert len(lines2) == len(lines)

    r3 = _run(tmp_path, ["--merge", "-t", "0.0"])
    assert r3.returncode == 0, r3.stderr
    summary = json.loads((tmp_path / "census" / "summary.json").read_text())
    assert summary["by_status"] == {"ok": 1}
    assert summary["tiers"]["0.5"] == 1 or summary["tiers"].get(0.5) == 1
    csv = (tmp_path / "census" / "annotations.csv").read_text()
    assert "t7@-1" in csv  # the planted literal, rendered from the alphabet
