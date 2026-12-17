"""End-to-end pipeline on a toy raw store: compute_stats -> build_index ->
Store -> make_problem -> fit. Non-target positions stay out of the index;
the planted rule reaches F1 1.0."""
import json
import os
import subprocess
import sys

import numpy as np

from feature_dissection.factory import make_problem
from feature_dissection.fit import fit
from feature_dissection.store import Store

from test_factory import BOS, CFG, PLANTED_CELL, _write_toy


def _write_raw(tmp_path):
    """Synthetic temp_raw: feature 0 fires (val 5.0) where the previous
    token is 7, feature 1 fires (val 1.0) everywhere including BOS rows."""
    raw = tmp_path / "raw"
    raw.mkdir()
    expected_f0 = []
    off = 0
    for s in range(8):
        toks = np.load(tmp_path / "tok" / f"shard_{s:04d}.npz")["tokens"]
        n = toks.size
        prev = np.concatenate([[0], toks[:-1]])
        fires = prev == 7
        idx = np.zeros((n, 4), dtype=np.int32)
        val = np.zeros((n, 4), dtype=np.float16)
        idx[:, 0] = 1
        val[:, 0] = 1.0
        idx[fires, 1] = 0
        val[fires, 1] = 5.0
        np.savez(raw / f"shard_{s:04d}.npz", topk_idx=idx, topk_val=val,
                 n_nonzero=(val > 0).sum(1).astype(np.int16))
        expected_f0.append(np.flatnonzero(fires & (toks != BOS)) + off)
        off += n
    (raw / "manifest.json").write_text(json.dumps(
        {"n_features": 2, "model": "toy", "model_source": "toy-mirror",
         "sae_repo": "toy", "sae_path": "toy.npz"}))
    return raw, np.concatenate(expected_f0)


def _run(tmp_path, script, extra):
    cmd = [sys.executable, f"scripts/{script}",
           "--raw-dir", str(tmp_path / "raw"),
           "--tok-dir", str(tmp_path / "tok")] + extra
    return subprocess.run(cmd, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path),
                               "FD_RESULTS": str(tmp_path / "results"),
                               "PYTHONPATH": os.environ.get("PYTHONPATH", "")})


def test_raw_pipeline_end_to_end(tmp_path):
    _write_toy(tmp_path)
    raw, expected_f0 = _write_raw(tmp_path)

    r = _run(tmp_path, "compute_stats.py", ["--n-workers", "2"])
    assert r.returncode == 0, r.stderr
    gmax = np.load(tmp_path / "global_max.npy")
    assert gmax[0] == np.float32(np.float16(5.0)) and gmax[1] == 1.0

    r = _run(tmp_path, "build_index.py",
             ["--out-dir", str(tmp_path / "idx2"), "--nnz-slots", "4",
              "--n-workers", "2"])
    assert r.returncode == 0, r.stderr

    st = Store.open(tmp_path / "idx2", tmp_path / "tok")
    assert st.meta["sae"] == {"model": "toy", "repo": "toy", "path": "toy.npz",
                              "model_source": "toy-mirror"}
    assert st.meta["rf"] == "zero"
    np.testing.assert_array_equal(st.firing_positions(0, 0.0), expected_f0)
    # feature 1 fires everywhere; the index keeps only target-eligible positions
    assert st.firing_positions(1, 0.0).size == int(st.target_ok.sum())

    rec = fit(make_problem(st, 0, CFG))
    assert rec.status == "ok" and rec.test_f1 == 1.0
    assert rec.indicators[0] == PLANTED_CELL


def _write_toy_nobos(tmp_path):
    """A protein-like toy: no BOS symbol, non_target empty, feature 0 fires
    where the previous within-document token is 7."""
    from feature_dissection.store import (symbol_occurrence, write_alphabet,
                                          write_index, write_token_manifest,
                                          write_token_shard)
    rng = np.random.default_rng(5)
    tok_dir, idx_dir = tmp_path / "tok", tmp_path / "idx"
    all_tokens = []
    for s in range(8):
        flat, bounds = [], []
        for _ in range(6):
            body = rng.integers(4, 50, size=24)
            body[rng.random(24) < 0.25] = 7
            bounds.append((len(flat), len(flat) + 24))
            flat += body.tolist()
        write_token_shard(tok_dir, s, flat, bounds)
        all_tokens += flat
    tokens = np.array(all_tokens)
    h = write_alphabet(tok_dir, [f"t{i}" for i in range(50)], non_target=[])
    write_token_manifest(
        tok_dir, n_shards=8,
        shard_details=[{"shard": s, "n_tokens": 144} for s in range(8)])

    doc_start = np.zeros(tokens.size, dtype=bool)
    doc_start[np.arange(0, tokens.size, 24)] = True
    prev = np.concatenate([[0], tokens[:-1]])
    fires = np.flatnonzero((prev == 7) & ~doc_start)
    split_of = np.repeat([0, 0, 1, 1, 2, 2, 2, 2], 144)
    fire_counts = [[int((split_of[fires] == s).sum()) for s in (0, 1, 2)]]
    occ_pos, occ_starts = symbol_occurrence(tokens, 50)
    write_index(idx_dir, postings_pos=fires, postings_val=np.ones(fires.size),
                postings_starts=[0, fires.size], occ_pos=occ_pos,
                occ_starts=occ_starts, rf=[0.0], fire_counts=fire_counts,
                meta={"n_rows": int(tokens.size), "n_features": 1,
                      "nnz_slots": 64, "rf": "zero",
                      "split": {"train_frac": 0.25, "tune_frac": 0.25},
                      "sae": {"model": "toy"},
                      "alphabet": {"sha256_16": h}})


def _write_regions(tmp_path):
    """Region symbol 0 marks each within-document position whose previous
    token is 7, matching the planted feature's firing positions."""
    regions = tmp_path / "regions"
    regions.mkdir()
    for s in range(8):
        d = np.load(tmp_path / "tok" / f"shard_{s:04d}.npz")
        doc_idx, start = [], []
        for i, (st_, en) in enumerate(d["boundaries"]):
            toks = d["tokens"][st_:en]
            for j in np.flatnonzero(toks[:-1] == 7):
                doc_idx.append(i)
                start.append(j + 1)
        np.savez(regions / f"regions_{s:04d}.npz",
                 doc_idx=np.array(doc_idx, dtype=np.int32),
                 start=np.array(start, dtype=np.int32),
                 end=np.array(start, dtype=np.int32) + 1,
                 sym=np.zeros(len(start), dtype=np.int16))
    (regions / "symbols.json").write_text(json.dumps(
        {"symbols": ["seven_mark"]}))
    return regions


def _build_layer(tmp_path, out, extra):
    cmd = [sys.executable, "scripts/build_alphabet.py",
           "--tok-dir", str(tmp_path / "tok"), "--out-dir", str(out)] + extra
    return subprocess.run(cmd, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path),
                               "FD_RESULTS": str(tmp_path / "results"),
                               "PYTHONPATH": os.environ.get("PYTHONPATH", "")})


def test_multi_hot_pipeline(tmp_path):
    _write_toy_nobos(tmp_path)
    regions = _write_regions(tmp_path)
    r = _build_layer(tmp_path, tmp_path / "layer",
                     ["--regions", str(regions), "--name", "marks"])
    assert r.returncode == 0, r.stderr

    plain = Store.open(tmp_path / "idx", tmp_path / "tok")
    st = Store.open(tmp_path / "idx", tmp_path / "tok", tmp_path / "layer")
    assert st.alphabet_size == 51 and st.layer.name == "marks"
    # the layer does not change eligibility
    np.testing.assert_array_equal(st.target_ok, plain.target_ok)
    # base rates stay the same with a layer; the sum exceeds 1 by the
    # marked fraction
    f_plain, f_layer = plain.symbol_frequency(), st.symbol_frequency()
    np.testing.assert_array_equal(f_layer[:50], f_plain)
    assert f_layer.sum() > 1.0

    p = make_problem(st, 0, CFG)
    assert p.basis["n_sym"] == 51
    assert p.basis["symbol_layer_hash"] == st.layer.hash()
    rec = fit(p)
    mark_cell = 2 * 51 + 50  # seven_mark at offset 0
    assert rec.status == "ok" and rec.test_f1 == 1.0
    assert mark_cell in rec.indicators


def test_tampered_one_hot_flag_rejected(tmp_path):
    """A multi-symbol layer with a tampered one_hot meta flag is rejected."""
    from feature_dissection.symbols import SymbolLayer
    _write_toy_nobos(tmp_path)
    regions = _write_regions(tmp_path)
    r = _build_layer(tmp_path, tmp_path / "layer",
                     ["--regions", str(regions), "--name", "marks"])
    assert r.returncode == 0, r.stderr
    meta = json.loads((tmp_path / "layer" / "meta.json").read_text())
    meta["one_hot"] = True
    (tmp_path / "layer" / "meta.json").write_text(json.dumps(meta))
    import pytest
    with pytest.raises(ValueError, match="one_hot"):
        SymbolLayer.load(tmp_path / "layer")


def test_one_hot_builder_matches_corpus(tmp_path):
    _write_toy(tmp_path)
    r = _build_layer(tmp_path, tmp_path / "onehot", [])
    assert r.returncode == 0, r.stderr
    a = Store.open(tmp_path / "idx", tmp_path / "tok")
    b = Store.open(tmp_path / "idx", tmp_path / "tok", tmp_path / "onehot")
    np.testing.assert_array_equal(a.symbol_frequency(), b.symbol_frequency())
    ra, rb = fit(make_problem(a, 0, CFG)).to_dict(), \
        fit(make_problem(b, 0, CFG)).to_dict()
    for r_ in (ra, rb):
        r_.pop("time_s")
        r_["basis"].pop("symbol_layer")
    assert ra == rb
