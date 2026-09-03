"""Scoring the fitted rule (trained monotone LTF) against a held-out set.

Counts are Horvitz-Thompson weighted. Each positive counts as w_pos, each 
negative as w_neg. The decision threshold is computed by sorting scores 
and evaluating F1 at each unique value (complexity O(n log n)).
"""
from __future__ import annotations

import numpy as np

from .problem import Confusion, EvalPool


def confusion(fires: np.ndarray, pool: EvalPool) -> Confusion:
    """Estimated confusion of a rule that fires on the given pool rows.

    Args:
        fires: Boolean entry per pool row, True where the rule fires.
        pool: The held-out split.

    Returns:
        Confusion with Horvitz-Thompson weighted counts.
    """
    y = np.asarray(pool.y) > 0
    fires = np.asarray(fires) > 0
    tp = float((fires & y).sum()) * pool.w_pos
    fp = float((fires & ~y).sum()) * pool.w_neg
    fn = float(pool.n_pos) - tp
    tn = float(pool.n - pool.n_pos) - fp
    return Confusion(tp=tp, fp=fp, fn=fn, tn=tn, estimated=True)


def suite(c: Confusion) -> dict:
    """F1, precision, recall, and lift from a confusion.

    F1 equals sklearn.metrics.f1_score with zero_division=0. Lift is
    precision over the population base rate.
    """
    prec = c.tp / (c.tp + c.fp) if (c.tp + c.fp) else 0.0
    rec = c.tp / c.n_pos if c.n_pos else 0.0
    f1 = 2 * c.tp / (2 * c.tp + c.fp + c.fn) if (2 * c.tp + c.fp + c.fn) else 0.0
    base = c.n_pos / c.n if c.n else 0.0
    lift = prec / base if base else 0.0
    return {"f1": f1, "precision": prec, "recall": rec, "lift": lift}


def best_offset(score: np.ndarray, pool: EvalPool) -> tuple[float, float]:
    """Offset maximizing estimated F1 of the rule score + off > 0.

    Sweeps unique scores from high to low, adding each group's weighted
    counts. Ties go to the largest threshold, the most negative off.

    Args:
        score: Logit per pool row, including the fitted intercept.
        pool: The held-out split the offset is tuned on.

    Returns:
        (best_f1, best_off).
    """
    score = np.asarray(score, dtype=np.float64)
    if pool.n_pos <= 0 or score.size == 0:
        return 0.0, 0.0
    order = np.argsort(score, kind="mergesort")
    ys = (np.asarray(pool.y) > 0)[order].astype(np.int64)
    uniq, start = np.unique(score[order], return_index=True)
    cnt = np.diff(np.append(start, score.size))
    pos = np.add.reduceat(ys, start)

    best_f1, best_off, tp, n_pred = 0.0, 0.0, 0.0, 0.0
    for g in range(uniq.size - 1, -1, -1):
        tp += float(pos[g]) * pool.w_pos
        n_pred += float(pos[g]) * pool.w_pos + float(cnt[g] - pos[g]) * pool.w_neg
        # off admitting exactly the groups with score >= uniq[g]; midpoint of
        # its valid interval, or one past the lowest score for predict-all.
        off = -0.5 * (uniq[g] + uniq[g - 1]) if g > 0 else 1.0 - uniq[0]
        prec = tp / n_pred
        rec = tp / pool.n_pos
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1, best_off = f1, float(off)
    return best_f1, best_off
