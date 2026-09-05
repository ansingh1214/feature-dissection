"""Provenance logging: every script calls log_provenance() at the end of main().

Writes one JSON per run with the arguments, git hash, input/output file info,
and a one-line summary. The log directory is $FD_RESULTS/logs when FD_RESULTS
is set, else results/logs under the working directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def git_hash():
    """Current commit, with "+dirty" appended when the tree has uncommitted
    changes; None outside a repository."""
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=5, cwd=Path.cwd())
        if r.returncode != 0:
            return None
        s = subprocess.run(["git", "status", "--porcelain"],
                           capture_output=True, text=True, timeout=5,
                           cwd=Path.cwd())
        return r.stdout.strip() + ("+dirty" if s.stdout.strip() else "")
    except Exception:
        return None


def _file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_info(path):
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    if p.is_dir():
        return {"path": str(p), "is_dir": True,
                "n_files": sum(1 for _ in p.iterdir())}
    info = {"path": str(p), "size_bytes": p.stat().st_size}
    if p.stat().st_size < 500_000_000:
        info["md5"] = _file_md5(p)
    return info


def log_provenance(script_name, args, outputs, summary, *, inputs=None,
                   extra=None, start_time=None, log_dir=None):
    """Write one provenance JSON and return its path.

    Args:
        script_name: Name the log file carries.
        args: argparse.Namespace or dict of the run's arguments.
        outputs: Output name -> path; sizes and md5s are recorded.
        summary: One line of what happened.
        inputs: Optional input name -> path.
        extra: Optional additional keys.
        start_time: Optional UTC start, for wall-clock seconds.
        log_dir: Overrides the FD_RESULTS-derived default.
    """
    now = datetime.now(timezone.utc)
    if log_dir is None:
        root = os.environ.get("FD_RESULTS")
        log_dir = (Path(root) if root else Path.cwd() / "results") / "logs"
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "script": script_name,
        "timestamp_utc": now.isoformat(),
        "sys_argv": sys.argv,
        "args": args if isinstance(args, dict) else vars(args),
        "git_hash": git_hash(),
        "python_version": sys.version,
    }
    if start_time:
        record["wall_clock_seconds"] = round((now - start_time).total_seconds(), 1)
    if inputs:
        record["inputs"] = {k: _file_info(v) for k, v in inputs.items()}
    record["outputs"] = {k: _file_info(v) for k, v in outputs.items()}
    record["summary"] = summary
    if extra:
        record.update(extra)
    # seconds and the pid keep parallel runs of one script from colliding
    path = out_dir / (f"{now.strftime('%Y-%m-%d_%H-%M-%S')}_{script_name}"
                      f"_{os.getpid()}.json")
    path.write_text(json.dumps(record, indent=2, default=str))
    print(f"\nProvenance logged: {path}")
    return path
