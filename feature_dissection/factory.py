"""Utilities for building the train/tune/test setup that fit.py consumes 
from a feature ID and the on-disk corpus.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sp
from scipy.stats import poisson

from .gather import Gather
from .problem import EvalPool, Problem
from .store import TRAIN, TUNE, TEST

_MIN_TRAIN, _MIN_TUNE = 10, 5
SCREEN = "poisson"
MARGINAL_K = 64   # literals kept when no literal clears the Bonferroni screen


class Degenerate(ValueError):
    """Nothing to annotate: too few positives, or an empty screen."""


@dataclass(frozen=True)
class FactoryConfig:
    """Configuration for problem construction.

    Attributes:
        t: Firing level defining the positive class.
        W: Window half-width; literals live at offsets -W..W.
        seed: Per-feature draw seed (0 means 42).
        neg_ratio: Train negatives per train positive.
        neg_cap: Cap on train negatives.
        n_train_pos / n_tune_pos / n_test_pos: Positive budgets per split.
        neg_per_tune_pos / tune_neg_floor: Tune pool size, ratio with a floor.
        neg_per_test_pos / test_neg_floor: Test pool size, ratio with a floor.
        alpha: Screen significance level, Bonferroni-corrected over
            (2W+1) * alphabet_size literals.
        band_exclude: Sub-threshold band positions (0 < value < level) leave
            the negatives, the pools, and the populations.
    """

    t: float
    W: int = 512
    seed: int = 0
    neg_ratio: int = 40
    neg_cap: int = 200_000
    n_train_pos: int = 4000
    n_tune_pos: int = 2000
    n_test_pos: int = 4000
    neg_per_tune_pos: int = 40
    tune_neg_floor: int = 500_000
    neg_per_test_pos: int = 40
    test_neg_floor: int = 1_000_000
    alpha: float = 0.05
    band_exclude: bool = False


def poisson_screen(cells, counts, freq, n_valid, W, alphabet_size, *, alpha):
    """Bonferroni-corrected Poisson screen -> sorted surviving cells.

    The null expects a literal n_valid[offset] * freq[symbol] times; freq is
    P(symbol present at a train position).
    """
    toks = (cells % alphabet_size).astype(np.int64)
    expected = n_valid[(cells // alphabet_size).astype(np.int64)] * freq[toks]
    d = (2 * W + 1) * alphabet_size
    pvals = poisson.sf(counts - 1, np.maximum(expected, 1e-10))
    return np.sort(cells[pvals < alpha / d])


def marginal_screen(cells, counts, freq, n_valid, alphabet_size, k):
    """The k literals with the smallest Poisson p-values, sorted by id; the
    fallback when no literal clears the Bonferroni screen. Ties break on id."""
    toks = (cells % alphabet_size).astype(np.int64)
    expected = n_valid[(cells // alphabet_size).astype(np.int64)] * freq[toks]
    pvals = poisson.sf(counts - 1, np.maximum(expected, 1e-10))
    return np.sort(cells[np.lexsort((cells, pvals))[:k]])


def sample_neg(rng, store, split, n, exclude_sorted):
    """Uniform target-eligible split positions outside exclude_sorted, n of them."""
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    ok = store.target_ok
    out = np.empty(0, dtype=np.int64)
    while out.size < n:
        b = rng.randint(0, store.n_positions, size=min(n * 2, 5_000_000))
        b = b[store.split_of_pos[b] == split]
        b = b[ok[b]]
        if exclude_sorted.size > 0:
            ins = np.clip(np.searchsorted(exclude_sorted, b), 0,
                          exclude_sorted.size - 1)
            b = b[exclude_sorted[ins] != b]
        out = np.concatenate([out, b[:n - out.size]])
    return out[:n]


def _subsample(rng, arr, n):
    """Seeded subsample without replacement, sorted; consumes the stream only
    when it actually subsamples."""
    if n <= 0 or arr.size <= n:
        return arr
    return np.sort(arr[rng.choice(arr.size, size=n, replace=False)])


def _eval_pool(store, split, cfg, pools):
    """Shared (split, seed) negative pool on its own seeded stream."""
    n = (max(cfg.neg_per_tune_pos * cfg.n_tune_pos, cfg.tune_neg_floor)
         if split == TUNE else
         max(cfg.neg_per_test_pos * cfg.n_test_pos, cfg.test_neg_floor))
    key = ("pool", split, int(cfg.seed))
    if key not in pools:
        prng = np.random.RandomState(
            1_000_003 * (cfg.seed if cfg.seed else 42) + split)
        pools[key] = sample_neg(prng, store, split, n,
                                np.empty(0, np.int64))
    return pools[key]


def _pool_design(store, split, cfg, si, pools, gather):
    """(pool positions, CSR design of the full pool vs si)."""
    pool = _eval_pool(store, split, cfg, pools)
    return pool, gather.pool_design(split, cfg.seed, pool, cfg.W, si)


def basis(store, cfg):
    """Everything a record's numbers depend on: the construction dials, the
    SAE and alphabet identities, and the index settings."""
    return dict(asdict(cfg),
                sae=store.meta["sae"],
                alphabet=store.meta["alphabet"].get("name", ""),
                alphabet_hash=store.alphabet_hash(),
                symbol_layer=store.layer.name,
                symbol_layer_hash=store.layer.hash(),
                n_sym=store.alphabet_size, n_base=store.layer.n_base,
                rf=store.meta["rf"], nnz_slots=store.meta["nnz_slots"],
                screen=SCREEN)


def make_problem(store, feature, cfg: FactoryConfig, *, pools=None,
                 gather=None) -> Problem:
    """Build the Problem for one feature.

    Args:
        store: An opened Store.
        feature: SAE feature id.
        cfg: The construction dials.
        pools: Optional dict reused across calls to share the eval-negative
            pools; None draws them fresh.
        gather: A Gather to run the window work; None builds a numpy one.

    Raises:
        Degenerate: Too few positives, or no window cells at all.
    """
    pools = {} if pools is None else pools
    if gather is None:
        gather = Gather(store)
    pos = store.firing_positions(feature, cfg.t)
    sp_of = store.split_of_pos[pos]
    trp_f, tup_f, tep_f = (pos[sp_of == s] for s in (TRAIN, TUNE, TEST))
    if trp_f.size < _MIN_TRAIN or tup_f.size < _MIN_TUNE:
        raise Degenerate(f"feature {feature}: {trp_f.size} train / "
                         f"{tup_f.size} tune positives at t={cfg.t}; below floor")
    rng = np.random.RandomState(cfg.seed if cfg.seed else 42)
    if cfg.band_exclude:
        fires = store.firing_positions(feature, 0.0)
        exc = np.unique(fires)
        band_of = store.split_of_pos[fires]
        n_band = {s: int((band_of == s).sum()) - int((sp_of == s).sum())
                  for s in (TUNE, TEST)}
    else:
        exc = np.unique(pos)
        n_band = {TUNE: 0, TEST: 0}

    trp = _subsample(rng, trp_f, cfg.n_train_pos)
    trn = sample_neg(rng, store, TRAIN,
                     min(cfg.neg_ratio * trp.size, cfg.neg_cap), exc)
    tup = _subsample(rng, tup_f, cfg.n_tune_pos)
    tep = _subsample(rng, tep_f, cfg.n_test_pos)

    cells, counts, n_valid = gather.cell_counts(trp, cfg.W)
    si = poisson_screen(cells, counts, store.symbol_frequency(), n_valid,
                        cfg.W, store.alphabet_size, alpha=cfg.alpha)
    screen = SCREEN
    if si.size == 0:
        si = marginal_screen(cells, counts, store.symbol_frequency(), n_valid,
                             store.alphabet_size, MARGINAL_K)
        screen = "marginal"
    if si.size == 0:
        raise Degenerate(f"feature {feature}: no window cells at W={cfg.W}, "
                         f"t={cfg.t}")

    X = sp.vstack([gather.design(trp, cfg.W, si),
                   gather.design(trn, cfg.W, si)]).tocsr()
    y = np.concatenate([np.ones(trp.size), np.zeros(trn.size)])
    full = {TRAIN: trp_f.size, TUNE: tup_f.size, TEST: tep_f.size}
    ev = {}
    for split, p in ((TUNE, tup), (TEST, tep)):
        pool, Xpool = _pool_design(store, split, cfg, si, pools, gather)
        ins = np.clip(np.searchsorted(exc, pool), 0, exc.size - 1)
        kept = exc[ins] != pool
        Xs = sp.vstack([gather.design(p, cfg.W, si), Xpool[kept]]).tocsr()
        popn = store.population(split) - n_band[split]
        n_keep = int(kept.sum())
        ev[split] = EvalPool(
            X=Xs, y=np.concatenate([np.ones(p.size), np.zeros(n_keep)]),
            w_pos=full[split] / p.size if p.size else 0.0,
            w_neg=(popn - full[split]) / n_keep if n_keep else 0.0,
            n_pos=int(full[split]), n=int(popn))
    return Problem(feature=int(feature), X=X, y=y, indicators=si,
                   tune=ev[TUNE], test=ev[TEST], basis=basis(store, cfg),
                   screen=screen)
