"""Fitting the monotone LTF on one Problem.

The loss is weighted binary cross-entropy plus lam * sum(w), minimized under
w >= 0 by L-BFGS-B; positives are weighted to balance the train design. The
lambda path runs geometrically from the closed-form lambda_max down to
lambda_max * lam_min_ratio, warm-starting each solve from the previous one,
and extends a decade at a time (up to three) while the tune winner sits at
the path floor. The decision threshold is chosen on the tune set; reported
metrics use the test set.

The per-lambda solve has two implementations sharing the path: "activeset"
(default) solves on a strong-rule candidate set and re-solves until the
full-width optimality conditions hold; "lbfgsb" solves full-width directly.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit

from .eval import best_offset, confusion, suite
from .problem import Confusion, Problem

Z_CLIP = 35.0
NZ_TOL = 1e-8
KKT_TOL = 1e-7


@dataclass
class Record:
    """Annotation of one feature: the fitted rule and its held-out metrics.

    Attributes:
        feature: SAE feature id.
        status: "ok"; "no_enriched_literal" when lambda_max <= 0;
            "null_model" when no lambda produced a nonzero rule. The census
            driver adds "skipped" (below the positive floors or an empty
            screen) and "error", with the reason in note.
        note: Reason for a degenerate status; "" otherwise.
        basis: Copied from the Problem.
        screen: Copied from the Problem: "poisson", or "marginal" when no
            literal cleared the Bonferroni screen and the top literals by
            p-value were used.
        n_screened: Literal count after screening.
        n_train_pos: Positive count in the train design.
        n_tune_pos: Positive count in the full tune population.
        n_test_pos: Positive count in the full test population.
        lam_max: Top of the lambda path.
        best_lam: Lambda of the tune winner.
        n_lam_eval: Number of solves along the path.
        n_path_extensions: Decades appended past the initial floor.
        lam_edge: True when the winner sits at the evaluated floor.
        opt_ok: True when every solve converged.
        solver: Solver that produced the record.
        n_kkt_resolves: Active-set re-solves triggered by the full-width check.
        n_cand_median: Median active-set candidate count per lambda.
        indicators: Global literal id per nonzero weight, largest weight first.
        weights: Fitted weight per entry of indicators.
        bias: Fitted intercept.
        off: Tuned threshold; the rule fires where score + off > 0.
        n_nonzero: Number of nonzero weights.
        tune_f1: F1 of the winner on the tune set.
        test_f1: F1 on the test set.
        precision: Test precision.
        recall: Test recall.
        lift: Test precision over the population base rate.
        confusion: Test confusion; None for degenerate statuses.
        time_s: Wall time of the fit in seconds.
    """

    feature: int
    status: str = "ok"
    note: str = ""
    basis: dict = field(default_factory=dict)
    screen: str = "poisson"
    n_screened: int = 0
    n_train_pos: int = 0
    n_tune_pos: int = 0
    n_test_pos: int = 0
    lam_max: float = 0.0
    best_lam: float = 0.0
    n_lam_eval: int = 0
    n_path_extensions: int = 0
    lam_edge: bool = False
    opt_ok: bool = True
    solver: str = ""
    n_kkt_resolves: int = 0
    n_cand_median: int = 0
    indicators: list[int] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    bias: float = 0.0
    off: float = 0.0
    n_nonzero: int = 0
    tune_f1: float = 0.0
    test_f1: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    lift: float = 0.0
    confusion: Confusion | None = None
    time_s: float = 0.0

    def to_dict(self) -> dict:
        """JSON-ready dict; the confusion becomes a nested dict."""
        return asdict(self)


def _fit_one(X, y, sw, lam, *, x0=None, maxiter=500):
    """One solve at a fixed lambda; returns (w, b, converged).

    z is clipped at +-Z_CLIP in both loss and gradient. A failed solve is
    retried once from its endpoint with twice the iteration budget.
    """
    dd = X.shape[1]
    one_m_y = 1 - y

    def obj_grad(theta):
        # in-place updates: the same operations in the same order as the
        # plain expression, so every float is identical, with fewer
        # temporaries streamed through memory
        w, b = theta[:dd], theta[dd]
        z = X.dot(w)
        z += b
        np.clip(z, -Z_CLIP, Z_CLIP, out=z)
        sig = expit(z)
        t = np.log(sig)
        t *= y
        u = 1 - sig
        np.log(u, out=u)
        u *= one_m_y
        t += u
        t *= sw
        loss = -np.sum(t) + lam * np.sum(w)
        sig -= y
        sig *= sw
        return loss, np.append(X.T.dot(sig) + lam, np.sum(sig))

    t0 = np.zeros(dd + 1)
    t0[dd] = -1.0
    if x0 is not None:
        t0 = np.asarray(x0, dtype=np.float64)
    bounds = [(0, None)] * dd + [(None, None)]
    res = minimize(obj_grad, t0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": maxiter})
    if not res.success:
        res = minimize(obj_grad, res.x, jac=True, method="L-BFGS-B",
                       bounds=bounds, options={"maxiter": 2 * maxiter})
    return res.x[:dd], float(res.x[dd]), bool(res.success)


def _corr(X_csr, X_csc, y, sw, w, b):
    """Full-width correlations c_j = x_j'(sw * (y - sigma(z)))."""
    z = np.clip(X_csr.dot(w) + b, -Z_CLIP, Z_CLIP)
    r = sw * (expit(z) - y)
    return -np.asarray(X_csc.T.dot(r)).ravel()


def _solve_lambda(X_csr, X_csc, y, sw, lam, lam_prev, w, b, *, maxiter):
    """One active-set step at a fixed lambda.

    Candidates are the previous support plus the strong rule
    c_j > 2*lam - lam_prev. The restricted solve reuses _fit_one on the
    candidate columns. Any full-width violator is added and the solve is
    repeated until nothing remains. Returns (w, b, converged, n_resolves,
    cand_size) with w at full width.
    """
    c = _corr(X_csr, X_csc, y, sw, w, b)
    cand = np.flatnonzero((w > NZ_TOL) | (c > 2.0 * lam - lam_prev))
    resolves = 0
    while True:
        Xc = X_csc[:, cand] if cand.size else sp.csr_matrix((y.size, 0))
        w_c, b_new, ok = _fit_one(Xc, y, sw, lam,
                                  x0=np.append(w[cand], b), maxiter=maxiter)
        w_new = np.zeros(X_csr.shape[1])
        w_new[cand] = w_c
        c = _corr(X_csr, X_csc, y, sw, w_new, b_new)
        viol = np.flatnonzero((c > lam * (1 + KKT_TOL) + 1e-12)
                              & (w_new <= NZ_TOL))
        new = np.setdiff1d(viol, cand)
        if new.size == 0:
            return w_new, b_new, ok, resolves, int(cand.size)
        cand = np.union1d(cand, new)
        resolves += 1


def lam_path(X, y, sw, *, n_lam, lam_min_ratio):
    """Geometric lambda path from the closed-form lambda_max.

    lambda_max = max_j(a_j - pbar * f_j) with a = X'(sw*y), f = X'sw and
    pbar the weighted positive rate: the smallest lambda at which the null
    model satisfies the optimality conditions. Returns None when it is
    non-positive (no literal is enriched).
    """
    wy = sw * y
    a = np.asarray(X.T.dot(wy)).ravel()
    f = np.asarray(X.T.dot(sw)).ravel()
    pbar = wy.sum() / sw.sum()
    lam_max = float((a - pbar * f).max())
    if lam_max <= 0:
        return None
    return np.geomspace(lam_max, lam_max * lam_min_ratio, n_lam)


def _tune_sweep(problem, w, b):
    """Nonzero weights of one solve and their best threshold on the tune set."""
    nz = np.flatnonzero(w > NZ_TOL)
    if nz.size == 0:
        return nz, 0.0, 0.0
    score = problem.tune.X[:, nz].dot(w[nz]) + b
    f1, off = best_offset(score, problem.tune)
    return nz, float(f1), float(off)


def fit(problem: Problem, *, solver="activeset", n_lam=75, lam_min_ratio=1e-5,
        maxiter=500) -> Record:
    """Fit the monotone LTF on one Problem and score it held-out.

    Args:
        problem: The per-feature problem.
        solver: "activeset" or "lbfgsb".
        n_lam: Points on the initial lambda path.
        lam_min_ratio: Floor of the initial path as a fraction of lambda_max.
        maxiter: L-BFGS-B iteration budget per solve.

    Returns:
        Record. status is "no_enriched_literal" when the path is empty and
        "null_model" when no lambda produced a nonzero rule.
    """
    if solver not in ("activeset", "lbfgsb"):
        raise ValueError(f"solver must be 'activeset' or 'lbfgsb', got {solver!r}")
    t_start = time.time()
    # float64 data once: scipy upcasts float32 data on every matvec
    # otherwise, allocating and converting an nnz-sized copy per call
    X, y = problem.X.astype(np.float64), problem.y
    n_pos = int(y.sum())
    rec = Record(feature=problem.feature, basis=dict(problem.basis),
                 screen=problem.screen,
                 n_screened=problem.n_literals, n_train_pos=n_pos,
                 n_tune_pos=problem.tune.n_pos, n_test_pos=problem.test.n_pos,
                 solver=solver)

    sw = np.where(y == 1, (y.size - n_pos) / max(n_pos, 1), 1.0)
    lams = None if n_pos == 0 else lam_path(
        X, y, sw, n_lam=n_lam, lam_min_ratio=lam_min_ratio)
    if lams is None:
        rec.status = "no_enriched_literal"
        rec.time_s = round(time.time() - t_start, 1)
        return rec
    rec.lam_max = float(lams[0])

    X_csc = X.tocsc() if solver == "activeset" else None
    best = dict(f1=-1.0, i=-1)
    state = dict(w=np.zeros(X.shape[1]), b=-1.0, lam_prev=float(lams[0]),
                 opt_ok=True, i=-1, resolves=0, cand_sizes=[])

    def _run_path(points):
        for lam in points:
            state["i"] += 1
            if solver == "activeset":
                w, b, ok, n_res, n_cand = _solve_lambda(
                    X, X_csc, y, sw, lam, state["lam_prev"], state["w"],
                    state["b"], maxiter=maxiter)
                state["resolves"] += n_res
                state["cand_sizes"].append(n_cand)
            else:
                w, b, ok = _fit_one(X, y, sw, lam,
                                    x0=np.append(state["w"], state["b"]),
                                    maxiter=maxiter)
            state.update(w=w, b=b, lam_prev=float(lam))
            state["opt_ok"] &= ok
            nz, tf1, off = _tune_sweep(problem, w, b)
            if tf1 > best["f1"]:
                best.update(f1=tf1, i=state["i"], lam=float(lam), w=w.copy(),
                            b=b, off=off, nz=nz)

    lams = list(map(float, lams))
    _run_path(lams)
    # Extend while the winner sits at the path floor: the true optimum can lie
    # below lam_min_ratio, and the appended decades reuse the warm start.
    ratio = lams[-1] / lams[-2] if len(lams) > 1 else 0.87
    while best["i"] == state["i"] and rec.n_path_extensions < 3:
        rec.n_path_extensions += 1
        ext = list(np.geomspace(lams[-1] * ratio, lams[-1] * 0.1,
                                max(int(np.ceil(np.log(0.1) / np.log(ratio))), 8)))
        lams += ext
        _run_path(ext)

    rec.best_lam = best.get("lam", 0.0)
    rec.tune_f1 = best["f1"]
    rec.n_lam_eval = state["i"] + 1
    rec.lam_edge = bool(best["i"] == state["i"])
    rec.opt_ok = bool(state["opt_ok"])
    rec.n_kkt_resolves = state["resolves"]
    rec.n_cand_median = (int(np.median(state["cand_sizes"]))
                         if state["cand_sizes"] else 0)
    if best["i"] < 0 or best["nz"].size == 0:
        rec.status = "null_model"
        rec.tune_f1 = max(best["f1"], 0.0)
        rec.time_s = round(time.time() - t_start, 1)
        return rec

    w, b, off, nz = best["w"], best["b"], best["off"], best["nz"]
    score = problem.test.X[:, nz].dot(w[nz]) + b
    conf = confusion(score + off > 0, problem.test)
    m = suite(conf)
    order = nz[np.argsort(w[nz])[::-1]]
    rec.indicators = [int(problem.indicators[j]) for j in order]
    rec.weights = [float(w[j]) for j in order]
    rec.bias = float(b)
    rec.off = float(off)
    rec.n_nonzero = int(nz.size)
    rec.test_f1 = m["f1"]
    rec.precision = m["precision"]
    rec.recall = m["recall"]
    rec.lift = m["lift"]
    rec.confusion = conf
    rec.time_s = round(time.time() - t_start, 1)
    return rec


def fit_npz(path, **kwargs) -> Record:
    """Fit a problem saved by Problem.to_npz."""
    return fit(Problem.from_npz(path), **kwargs)
