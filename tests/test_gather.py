"""Gather against naive reference loops; cupy parity when a device exists."""
import numpy as np
import pytest

from feature_dissection.gather import Gather

from test_factory import _write_toy

W = 2


def _reference_cells(store, positions):
    """Naive per-position window walk -> {literal id: count}, n_valid."""
    counts = {}
    n_valid = np.zeros(2 * W + 1, dtype=np.int64)
    for p in positions:
        d = store.doc_of_pos[p]
        lo, hi = store.doc_starts[d], store.doc_ends[d]
        for k, off in enumerate(range(-W, W + 1)):
            q = p + off
            if lo <= q < hi:
                n_valid[k] += 1
                cell = k * store.alphabet_size + store.tokens[q]
                counts[cell] = counts.get(cell, 0) + 1
    return counts, n_valid


def test_cell_counts_matches_reference(tmp_path):
    store, fires, _ = _write_toy(tmp_path)
    g = Gather(store)
    cells, counts, n_valid = g.cell_counts(fires, W)
    ref, ref_valid = _reference_cells(store, fires)
    np.testing.assert_array_equal(cells, sorted(ref))
    np.testing.assert_array_equal(counts, [ref[c] for c in sorted(ref)])
    np.testing.assert_array_equal(n_valid, ref_valid)


def test_design_matches_reference(tmp_path):
    store, fires, _ = _write_toy(tmp_path)
    g = Gather(store)
    cells, _, _ = g.cell_counts(fires, W)
    si = cells[::2]  # every other surviving literal
    X = g.design(fires[:50], W, si)
    assert X.shape == (50, si.size)
    ref, _ = _reference_cells(store, fires[:1])
    row0 = set(si[np.flatnonzero(X[0].toarray()[0])])
    assert row0 == set(ref) & set(si)


def test_pool_design_equals_design(tmp_path):
    store, fires, _ = _write_toy(tmp_path)
    g = Gather(store)
    cells, _, _ = g.cell_counts(fires, W)
    si = cells[1::3]
    pool = np.sort(np.random.default_rng(0).choice(
        store.n_positions, 200, replace=True)).astype(np.int64)
    a = g.pool_design(2, 1, pool, W, si)
    b = g.design(pool, W, si)
    assert (a != b).nnz == 0
    assert (2, 1, W) in g._pool_cache


def test_cupy_parity(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1)
    except Exception:
        pytest.skip("no CUDA device")
    store, fires, _ = _write_toy(tmp_path)
    g_np, g_cp = Gather(store), Gather(store, xp=cp)
    c1, n1, v1 = g_np.cell_counts(fires, W)
    c2, n2, v2 = g_cp.cell_counts(fires, W)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_array_equal(n1, n2)
    np.testing.assert_array_equal(v1, v2)
    si = c1[::2]
    assert (g_np.design(fires, W, si) != g_cp.design(fires, W, si)).nnz == 0
    pool = fires[:100]
    assert (g_np.pool_design(1, 1, pool, W, si)
            != g_cp.pool_design(1, 1, pool, W, si)).nnz == 0
