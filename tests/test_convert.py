"""legacy/convert_index.py: relabel opens under Store, arrays unchanged;
check reports zero contamination on a clean index."""
import json
import shutil
import subprocess
import sys

import numpy as np

from feature_dissection.store import Store

from test_factory import _write_toy

OLD_NAMES = {"idx_token_pos.npy": "idx_rows.npy",
             "occ_token_pos.npy": "tok_occ_rows.npy",
             "occ_starts.npy": "tok_occ_starts.npy"}


def _legacy_copy(idx_dir, legacy_dir):
    """A pre-canonical index: old array names, passport-free meta."""
    legacy_dir.mkdir()
    for p in idx_dir.iterdir():
        shutil.copy2(p, legacy_dir / OLD_NAMES.get(p.name, p.name))
    meta = json.loads((legacy_dir / "meta.json").read_text())
    for k in ("sae", "alphabet", "n_features"):
        meta.pop(k, None)
    (legacy_dir / "meta.json").write_text(json.dumps(meta))


def _convert(tmp_path, extra):
    cmd = [sys.executable, "legacy/convert_index.py",
           "--tok-dir", str(tmp_path / "tok")] + extra
    return subprocess.run(cmd, capture_output=True, text=True)


def test_relabel_and_check(tmp_path):
    store, _, _ = _write_toy(tmp_path)
    _legacy_copy(tmp_path / "idx", tmp_path / "legacy_idx")

    r = _convert(tmp_path, ["--relabel",
                            "--index-dir", str(tmp_path / "legacy_idx"),
                            "--out-dir", str(tmp_path / "og"),
                            "--sae-model", "toy", "--sae-repo", "toy",
                            "--sae-path", "toy.npz"])
    assert r.returncode == 0, r.stderr
    og = Store.open(tmp_path / "og", tmp_path / "tok")
    np.testing.assert_array_equal(og.firing_positions(0, 0.0),
                                  store.firing_positions(0, 0.0))
    assert og.meta["sae"]["model"] == "toy"

    r2 = _convert(tmp_path, ["--relabel",
                             "--index-dir", str(tmp_path / "legacy_idx"),
                             "--out-dir", str(tmp_path / "og2")])
    assert r2.returncode != 0 and "blank passports" in r2.stderr

    r3 = _convert(tmp_path, ["--check",
                             "--index-dir", str(tmp_path / "og")])
    assert r3.returncode == 0, r3.stderr
    assert "0 of" in r3.stdout
