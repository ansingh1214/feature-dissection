"""make_problem on a planted corpus: the screen keeps the true literal, fit
recovers it perfectly, construction is deterministic, and a problem survives
the npz round trip."""
import numpy as np

from feature_dissection.factory import FactoryConfig, make_problem
from feature_dissection.fit import fit
from feature_dissection.problem import Problem
from feature_dissection.store import (Store, write_alphabet, write_index,
                                      write_token_manifest, write_token_shard,
                                      symbol_occurrence)

BOS, VOCAB, W = 2, 50, 2
PLANTED_CELL = (-1 + W) * VOCAB + 7  # token type 7 at relative position -1

CFG = FactoryConfig(t=0.0, W=W, seed=1, neg_ratio=5, neg_cap=1000,
                    n_train_pos=60, n_tune_pos=40, n_test_pos=40,
                    neg_per_tune_pos=5, tune_neg_floor=150,
                    neg_per_test_pos=5, test_neg_floor=150)


def _write_toy(tmp_path):
    """8 shards x 6 docs x 24 tokens; feature 0 fires iff the previous
    token is 7."""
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
    h = write_alphabet(tok_dir, [f"t{i}" for i in range(VOCAB)],
                       non_target=[BOS])
    write_token_manifest(
        tok_dir, n_shards=8,
        shard_details=[{"shard": s, "n_tokens": 144} for s in range(8)])

    bos = tokens == BOS
    prev = np.concatenate([[0], tokens[:-1]])
    fires = np.flatnonzero(~bos & (prev == 7))
    split_of = np.repeat([0, 0, 1, 1, 2, 2, 2, 2], 144)
    fire_counts = [[int((split_of[fires] == s).sum()) for s in (0, 1, 2)]]
    occ_pos, occ_starts = symbol_occurrence(tokens, VOCAB)
    write_index(idx_dir, postings_pos=fires, postings_val=np.ones(fires.size),
                postings_starts=[0, fires.size], occ_pos=occ_pos,
                occ_starts=occ_starts, rf=[0.0], fire_counts=fire_counts,
                meta={"n_rows": int(tokens.size), "n_features": 1,
                      "nnz_slots": 64, "rf": "jumprelu_threshold",
                      "split": {"train_frac": 0.25, "tune_frac": 0.25},
                      "sae": {"model": "toy"},
                      "alphabet": {"sha256_16": h}})
    return Store.open(idx_dir, tok_dir), fires, split_of


def test_planted_literal_survives_and_wins(tmp_path):
    store, fires, split_of = _write_toy(tmp_path)
    p = make_problem(store, 0, CFG)
    assert PLANTED_CELL in p.indicators
    assert p.tune.n_pos == int((split_of[fires] == 1).sum())
    assert p.test.n_pos == int((split_of[fires] == 2).sum())
    assert p.basis["n_sym"] == VOCAB and p.basis["screen"] == "poisson"
    assert p.basis["neg_ratio"] == 5 and p.basis["sae"] == {"model": "toy"}

    rec = fit(p)
    assert rec.status == "ok"
    assert rec.indicators[0] == PLANTED_CELL
    assert rec.tune_f1 == 1.0 and rec.test_f1 == 1.0


def test_deterministic_and_pools_shared(tmp_path):
    from feature_dissection.gather import Gather
    store, _, _ = _write_toy(tmp_path)
    pools, g = {}, Gather(store)
    a = make_problem(store, 0, CFG, pools=pools, gather=g)
    b = make_problem(store, 0, CFG, pools={})
    np.testing.assert_array_equal(a.indicators, b.indicators)
    np.testing.assert_array_equal(a.y, b.y)
    assert (a.X != b.X).nnz == 0 and (a.test.X != b.test.X).nnz == 0
    assert (a.tune.w_pos, a.tune.w_neg) == (b.tune.w_pos, b.tune.w_neg)
    assert ("pool", 1, 1) in pools and (2, 1, W) in g._pool_cache


def test_npz_round_trip(tmp_path):
    store, _, _ = _write_toy(tmp_path)
    p = make_problem(store, 0, CFG)
    p.to_npz(tmp_path / "p.npz")
    q = Problem.from_npz(tmp_path / "p.npz")
    ra, rb = fit(p).to_dict(), fit(q).to_dict()
    ra.pop("time_s"), rb.pop("time_s")
    assert ra == rb
