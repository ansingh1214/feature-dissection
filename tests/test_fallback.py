"""A feature with no enriched literal gets the marginal fallback instead of a
skip, in make_problem and in the census."""
import json
import os
import subprocess
import sys

import numpy as np

from feature_dissection.factory import MARGINAL_K, make_problem
from feature_dissection.fit import fit
from feature_dissection.store import (Store, symbol_occurrence, write_alphabet,
                                      write_index, write_token_manifest,
                                      write_token_shard)
from test_annotate import ARGS
from test_factory import BOS, CFG, VOCAB


def _write_toy_two(tmp_path):
    """Feature 0 fires where the previous token is 7 (enriched); feature 1
    fires at seeded uniform-random positions (nothing enriched)."""
    rng = np.random.default_rng(3)
    tok_dir, idx_dir = tmp_path / "tok", tmp_path / "idx"
    all_tokens = []
    for s in range(8):
        flat, bounds = [], []
        for _ in range(6):
            body = rng.integers(4, 50, size=23)
            body[rng.random(23) < 0.25] = 7
            doc = [BOS] + body.tolist()
            bounds.append((len(flat), len(flat) + len(doc)))
            flat += doc
        write_token_shard(tok_dir, s, flat, bounds)
        all_tokens += flat
    tokens = np.array(all_tokens)
    h = write_alphabet(tok_dir, [f"t{i}" for i in range(VOCAB)], non_target=[BOS])
    write_token_manifest(tok_dir, n_shards=8,
                         shard_details=[{"shard": s, "n_tokens": 144} for s in range(8)])
    prev = np.concatenate([[0], tokens[:-1]])
    f0 = np.flatnonzero((tokens != BOS) & (prev == 7))
    eligible = np.flatnonzero(tokens != BOS)
    f1 = np.sort(np.random.default_rng(11).choice(eligible, size=300, replace=False))
    split_of = np.repeat([0, 0, 1, 1, 2, 2, 2, 2], 144)
    fire = [[int((split_of[f] == s).sum()) for s in (0, 1, 2)] for f in (f0, f1)]
    occ_pos, occ_starts = symbol_occurrence(tokens, VOCAB)
    write_index(idx_dir, postings_pos=np.concatenate([f0, f1]),
                postings_val=np.ones(f0.size + f1.size),
                postings_starts=[0, f0.size, f0.size + f1.size],
                occ_pos=occ_pos, occ_starts=occ_starts, rf=[0.0, 0.0],
                fire_counts=fire,
                meta={"n_rows": int(tokens.size), "n_features": 2,
                      "nnz_slots": 64, "rf": "jumprelu_threshold",
                      "split": {"train_frac": 0.25, "tune_frac": 0.25},
                      "sae": {"model": "toy"}, "alphabet": {"sha256_16": h}})
    return Store.open(idx_dir, tok_dir)


def test_marginal_fallback(tmp_path):
    store = _write_toy_two(tmp_path)
    p0, p1 = make_problem(store, 0, CFG), make_problem(store, 1, CFG)
    assert p0.screen == "poisson" and p1.screen == "marginal"
    assert p1.n_literals == MARGINAL_K
    r0, r1 = fit(p0), fit(p1)
    assert (r0.screen, r1.screen) == ("poisson", "marginal")
    assert r0.test_f1 == 1.0 and r1.test_f1 < 0.5
    p1.to_npz(tmp_path / "p1.npz")
    from feature_dissection.problem import Problem
    assert Problem.from_npz(tmp_path / "p1.npz").screen == "marginal"


def _run(tmp_path, extra):
    cmd = [sys.executable, "scripts/annotate.py",
           "--index-dir", str(tmp_path / "idx"), "--tok-dir", str(tmp_path / "tok"),
           "--out-dir", str(tmp_path / "census")] + extra
    return subprocess.run(cmd, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path),
                               "FD_RESULTS": str(tmp_path / "results"),
                               "PYTHONPATH": os.environ.get("PYTHONPATH", "")})


def test_census_marginal_record(tmp_path):
    _write_toy_two(tmp_path)
    r = _run(tmp_path, ARGS)
    assert r.returncode == 0, r.stderr
    shard = tmp_path / "census" / "shards" / "feat_000000-000255.s0.jsonl"
    lines = shard.read_text().splitlines()
    recs = {json.loads(l)["feature"]: json.loads(l) for l in lines[1:]}
    assert recs[0]["screen"] == "poisson" and recs[0]["status"] == "ok"
    assert recs[1]["screen"] == "marginal" and recs[1]["status"] == "ok"
