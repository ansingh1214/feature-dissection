"""Confusion counts by hand, F1 against sklearn, the sweep against brute force."""
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import f1_score

from feature_dissection.eval import best_offset, confusion, suite
from feature_dissection.problem import EvalPool


def _pool(y, w_pos=1.0, w_neg=1.0, n_pos=None, n=None):
    y = np.asarray(y, dtype=np.float64)
    if n_pos is None:
        n_pos = int(y.sum())
    if n is None:
        n = y.size
    X = sp.csr_matrix((y.size, 2))
    return EvalPool(X=X, y=y, w_pos=w_pos, w_neg=w_neg, n_pos=n_pos, n=n)


def test_confusion_by_hand():
    pool = _pool([1, 1, 0, 0], w_pos=10.0, w_neg=100.0, n_pos=20, n=1020)
    c = confusion(np.array([True, False, True, False]), pool)
    assert (c.tp, c.fp, c.fn, c.tn) == (10.0, 100.0, 10.0, 900.0)
    assert c.estimated


def test_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, size=50)
        pred = rng.integers(0, 2, size=50).astype(bool)
        c = confusion(pred, _pool(y))
        assert suite(c)["f1"] == f1_score(y, pred, zero_division=0)


def test_best_offset_matches_brute_force():
    rng = np.random.default_rng(1)
    for w_pos, w_neg in [(1.0, 1.0), (7.0, 3.0)]:
        score = np.round(rng.normal(size=40), 1)
        y = rng.integers(0, 2, size=40)
        pool = _pool(y, w_pos=w_pos, w_neg=w_neg,
                     n_pos=int(w_pos * y.sum()), n=int(w_pos * y.sum() + w_neg * (40 - y.sum())))
        best = 0.0
        for cut in np.unique(score):
            c = confusion(score >= cut, pool)
            best = max(best, suite(c)["f1"])
        f1, off = best_offset(score, pool)
        assert f1 == best
        c = confusion(score + off > 0, pool)
        assert suite(c)["f1"] == f1


def test_no_positives_returns_zero():
    pool = _pool([0, 0, 0], n_pos=0)
    assert best_offset(np.array([0.3, -0.1, 2.0]), pool) == (0.0, 0.0)
