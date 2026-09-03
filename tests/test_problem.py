"""Construction rejects non-binary designs and mismatched shapes; Confusion's
derived counts add up."""
import numpy as np
import pytest
import scipy.sparse as sp

from feature_dissection.problem import Confusion, EvalPool, Problem


def _pool(n_rows=4, n_cols=3):
    X = sp.csr_matrix(np.eye(n_rows, n_cols))
    y = np.array([1.0, 0.0, 0.0, 0.0])
    return EvalPool(X=X, y=y, w_pos=10.0, w_neg=100.0, n_pos=10, n=1000)


def _problem(X=None):
    if X is None:
        X = sp.csr_matrix(np.eye(4, 3))
    return Problem(
        feature=7,
        X=X,
        y=np.array([1.0, 1.0, 0.0, 0.0]),
        indicators=np.arange(3, dtype=np.int64),
        tune=_pool(),
        test=_pool(),
        basis={"alphabet": "toy"},
    )


def test_valid_problem_constructs():
    p = _problem()
    assert p.n_literals == 3
    assert p.basis["alphabet"] == "toy"


def test_binary_invariant_rejected():
    bad = sp.csr_matrix(np.eye(4, 3) * 2.0)
    with pytest.raises(ValueError, match="binary"):
        _problem(X=bad)


def test_pool_column_mismatch_rejected():
    p = _problem()
    wide = EvalPool(
        X=sp.csr_matrix(np.eye(4, 5)),
        y=np.array([1.0, 0.0, 0.0, 0.0]),
        w_pos=1.0,
        w_neg=1.0,
        n_pos=1,
        n=10,
    )
    with pytest.raises(ValueError, match="columns"):
        Problem(
            feature=p.feature, X=p.X, y=p.y, indicators=p.indicators,
            tune=wide, test=p.test, basis={},
        )


def test_confusion_derived_counts():
    c = Confusion(tp=2.0, fp=1.0, fn=3.0, tn=4.0, estimated=True)
    assert c.n_pos == 5.0
    assert c.n == 10.0
