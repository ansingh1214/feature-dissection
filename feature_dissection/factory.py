"""Utilities for building the train/tune/test setup that fit.py consumes 
from a feature ID and the on-disk corpus.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.stats import poisson

from .problem import EvalPool, Problem
from .store import TRAIN, TUNE, TEST

_MIN_TRAIN, _MIN_TUNE = 10, 5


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
        corrected_null: Use the boundary-corrected expected counts.
        band_exclude: Sub-threshold band positions (0 < value < level) leave
            the negatives, the pools, and the populations.
        sae: SAE identity string for the basis.
        alphabet: Alphabet name for the basis.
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
    corrected_null: bool = True
    band_exclude: bool = False
    sae: str = ""
    alphabet: str = ""


def make_windows(store, positions, W):
    """int32 [n, 2W+1] window of symbol ids; out-of-document slots = -1."""
    positions = np.asarray(positions, dtype=np.int64)
    off = np.arange(-W, W + 1, dtype=np.int64)
    ap = positions[:, None] + off[None, :]
    d = store.doc_of_pos[positions]
    v = ((ap >= store.doc_starts[d][:, None])
         & (ap < store.doc_ends[d][:, None]))
    out = store.tokens[np.clip(ap, 0, store.tokens.size - 1)]
    out[~v] = -1
    return out


def window_cell_counts(store, positions, W, batch_size=20_000):
    """Per-literal counts over the windows -> (cells, counts, n_valid)."""
    A = store.alphabet_size
    us, cs = [], []
    n_valid = np.zeros(2 * W + 1, dtype=np.int64)
    for i in range(0, len(positions), batch_size):
        wins = make_windows(store, positions[i:i + batch_size], W)
        valid = wins >= 0
        n_valid += valid.sum(axis=0)
        ri, cp = np.nonzero(valid)
        flat = cp.astype(np.int64) * A + wins[ri, cp]
        uf, pc = np.unique(flat, return_counts=True)
        us.append(uf)
        cs.append(pc)
    allu = np.concatenate(us)
    uf, inv = np.unique(allu, return_inverse=True)
    counts = np.bincount(inv, weights=np.concatenate(cs).astype(np.float64),
                         minlength=uf.size).astype(np.int64)
    return uf, counts, n_valid


def poisson_screen(cells, counts, freq, n_pos, W, alphabet_size, *,
                   alpha=0.05, n_valid=None):
    """Bonferroni-corrected Poisson screen -> sorted surviving cells.

    The null expects a literal n_valid[offset] * freq[symbol] times
    (n_pos * freq[symbol] when n_valid is None); freq is P(symbol present
    at a train position).
    """
    toks = (cells % alphabet_size).astype(np.int64)
    if n_valid is None:
        expected = n_pos * freq[toks]
    else:
        expected = n_valid[(cells // alphabet_size).astype(np.int64)] * freq[toks]
    d = (2 * W + 1) * alphabet_size
    pvals = poisson.sf(counts - 1, np.maximum(expected, 1e-10))
    return np.sort(cells[pvals < alpha / d])


def sample_neg(rng, store, split, n, exclude_sorted):
    """Uniform non-BOS split positions outside exclude_sorted, n of them."""
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    ok = ~store.bos_mask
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


def build_screened(store, positions, W, si, batch_size=20_000):
    """Binary CSR [len(positions), len(si)] over the surviving literals."""
    A, ns = store.alphabet_size, si.size
    allr, allc = [], []
    ro = 0
    for i in range(0, len(positions), batch_size):
        wins = make_windows(store, positions[i:i + batch_size], W)
        ri, cp = np.nonzero(wins >= 0)
        flat = cp.astype(np.int64) * A + wins[ri, cp]
        ins = np.clip(np.searchsorted(si, flat), 0, max(ns - 1, 0))
        ok = si[ins] == flat if ns else np.zeros(flat.size, bool)
        allr.append(ri[ok].astype(np.int32) + ro)
        allc.append(ins[ok].astype(np.int32))
        ro += wins.shape[0]
    rows = np.concatenate(allr) if allr else np.empty(0, np.int32)
    cols = np.concatenate(allc) if allc else np.empty(0, np.int32)
    return sp.csr_matrix((np.ones(rows.size, dtype=np.float32), (rows, cols)),
                         shape=(len(positions), ns))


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


def _pool_design(store, split, cfg, si, pools, engine=None):
    """(pool, CSR design of the full pool vs si); window cells are cached."""
    pool = _eval_pool(store, split, cfg, pools)
    if engine is not None:
        return pool, engine.pool_design(split, pool, cfg.W, si, seed=cfg.seed)
    A = store.alphabet_size
    key = ("flat", split, int(cfg.seed), cfg.W)
    if key not in pools:
        rr, cc = [], []
        for i in range(0, pool.size, 20_000):
            wins = make_windows(store, pool[i:i + 20_000], cfg.W)
            ri, cp = np.nonzero(wins >= 0)
            rr.append((ri + i).astype(np.int64))
            cc.append(cp.astype(np.int64) * A + wins[ri, cp])
        pools[key] = (np.concatenate(rr), np.concatenate(cc))
    rows, flat = pools[key]
    ins = np.clip(np.searchsorted(si, flat), 0, max(si.size - 1, 0))
    ok = si[ins] == flat if si.size else np.zeros(flat.size, bool)
    return pool, sp.csr_matrix(
        (np.ones(int(ok.sum()), np.float32), (rows[ok], ins[ok])),
        shape=(pool.size, si.size))


def basis(store, cfg):
    """The passport: what a record's numbers mean."""
    return dict(sae=cfg.sae, alphabet=cfg.alphabet,
                alphabet_hash=store.alphabet_hash(),
                n_sym=store.alphabet_size, W=cfg.W, t=cfg.t,
                rf=store.meta.get("rf", ""), band_exclude=cfg.band_exclude,
                screen="poisson",
                null="corrected" if cfg.corrected_null else "uncorrected",
                nnz_slots=store.meta.get("nnz_slots"))


def make_problem(store, feature, cfg: FactoryConfig, *, pools=None,
                 engine=None) -> Problem:
    """Build the Problem for one feature.

    Args:
        store: An opened Store.
        feature: SAE feature id.
        cfg: The construction dials.
        pools: Optional dict reused across calls to share the eval-negative
            pools and their cached window cells; None draws them fresh.
        engine: Optional GPU data plane (engine.CensusEngine) with
            integer-identical outputs; None runs the CPU functions here.

    Raises:
        ValueError: Too few positives, or an empty screen.
    """
    pools = {} if pools is None else pools
    wcc = (engine.window_cell_counts if engine
           else lambda r, W: window_cell_counts(store, r, W))
    bscr = (engine.build_screened if engine
            else lambda r, W, si_: build_screened(store, r, W, si_))
    pos = store.firing_positions(feature, cfg.t)
    sp_of = store.split_of_pos[pos]
    trp_f, tup_f, tep_f = (pos[sp_of == s] for s in (TRAIN, TUNE, TEST))
    if trp_f.size < _MIN_TRAIN or tup_f.size < _MIN_TUNE:
        raise ValueError(f"feature {feature}: {trp_f.size} train / "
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

    cells, counts, n_valid = wcc(trp, cfg.W)
    si = poisson_screen(cells, counts, store.symbol_frequency(), trp.size,
                        cfg.W, store.alphabet_size, alpha=cfg.alpha,
                        n_valid=n_valid if cfg.corrected_null else None)
    if si.size == 0:
        raise ValueError(f"feature {feature}: empty screen at W={cfg.W}, "
                         f"t={cfg.t}")

    X = sp.vstack([bscr(trp, cfg.W, si), bscr(trn, cfg.W, si)]).tocsr()
    y = np.concatenate([np.ones(trp.size), np.zeros(trn.size)])
    full = {TRAIN: trp_f.size, TUNE: tup_f.size, TEST: tep_f.size}
    ev = {}
    for split, p in ((TUNE, tup), (TEST, tep)):
        pool, Xpool = _pool_design(store, split, cfg, si, pools, engine)
        ins = np.clip(np.searchsorted(exc, pool), 0, exc.size - 1)
        kept = exc[ins] != pool
        Xs = sp.vstack([bscr(p, cfg.W, si), Xpool[kept]]).tocsr()
        popn = store.population(split) - n_band[split]
        n_keep = int(kept.sum())
        ev[split] = EvalPool(
            X=Xs, y=np.concatenate([np.ones(p.size), np.zeros(n_keep)]),
            w_pos=full[split] / p.size if p.size else 0.0,
            w_neg=(popn - full[split]) / n_keep if n_keep else 0.0,
            n_pos=int(full[split]), n=int(popn))
    return Problem(feature=int(feature), X=X, y=y, indicators=si,
                   tune=ev[TUNE], test=ev[TEST], basis=basis(store, cfg))
