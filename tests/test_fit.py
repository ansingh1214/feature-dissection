"""fit recovers a planted rule, reports degenerate statuses, and is deterministic."""
import numpy as np
import scipy.sparse as sp

from feature_dissection.fit import fit, fit_npz
from feature_dissection.problem import EvalPool, Problem


def _split(rng, n, d):
    X = (rng.random((n, d)) < 0.2).astype(np.float64)
    y = X[:, 0].copy()
    return sp.csr_matrix(X), y


def _problem(seed=0, d=6):
    rng = np.random.default_rng(seed)
    X, y = _split(rng, 400, d)
    pools = {}
    for name in ("tune", "test"):
        Xp, yp = _split(rng, 300, d)
        pools[name] = EvalPool(X=Xp, y=yp, w_pos=1.0, w_neg=1.0,
                               n_pos=int(yp.sum()), n=yp.size)
    return Problem(feature=3, X=X, y=y, indicators=np.arange(d) + 1000,
                   tune=pools["tune"], test=pools["test"],
                   basis={"alphabet": "toy"})


def test_planted_rule_recovered():
    rec = fit(_problem())
    assert rec.status == "ok"
    assert rec.indicators[0] == 1000
    assert rec.test_f1 == 1.0
    assert rec.basis == {"alphabet": "toy"}
    assert rec.n_screened == 6


def test_no_enriched_literal():
    n = 100
    X = sp.csr_matrix(np.ones((n, 2)))
    y = np.zeros(n)
    y[:10] = 1.0
    pool = EvalPool(X=sp.csr_matrix(np.ones((20, 2))), y=np.zeros(20),
                    w_pos=1.0, w_neg=1.0, n_pos=0, n=20)
    p = Problem(feature=1, X=X, y=y, indicators=np.arange(2),
                tune=pool, test=pool, basis={})
    rec = fit(p)
    assert rec.status == "no_enriched_literal"
    assert rec.test_f1 == 0.0


def test_deterministic():
    a = fit(_problem(seed=4)).to_dict()
    b = fit(_problem(seed=4)).to_dict()
    a.pop("time_s"), b.pop("time_s")
    assert a == b


def test_solvers_agree():
    a = fit(_problem(seed=2))
    r = fit(_problem(seed=2), solver="lbfgsb")
    assert (a.solver, r.solver) == ("activeset", "lbfgsb")
    assert a.status == r.status == "ok"
    assert a.indicators == r.indicators
    assert a.test_f1 == r.test_f1
    np.testing.assert_allclose(a.weights, r.weights, atol=1e-4)


def test_fit_npz_matches_fit(tmp_path):
    _problem(seed=4).to_npz(tmp_path / "p.npz")
    a = fit(_problem(seed=4)).to_dict()
    b = fit_npz(tmp_path / "p.npz").to_dict()
    a.pop("time_s"), b.pop("time_s")
    assert a == b
