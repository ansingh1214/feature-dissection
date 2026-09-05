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


def _mark_layer(store):
    """Base symbols plus symbol 50 wherever the token is 7."""
    n = store.n_positions
    where7 = np.flatnonzero(store.tokens == 7)
    pos = np.concatenate([np.arange(n), where7])
    sym = np.concatenate([store.tokens.astype(np.int64),
                          np.full(where7.size, 50)])
    order = np.lexsort((sym, pos))
    pos, sym = pos[order], sym[order]
    occ = np.argsort(sym, kind="stable")
    names = {str(i): f"t{i}" for i in range(50)}
    names["50"] = "seven_mark"
    from feature_dissection.symbols import SymbolLayer
    return SymbolLayer(
        names=names, non_target=[], ids=sym, starts=np.searchsorted(
            pos, np.arange(n + 1)).astype(np.int64),
        occ_pos=pos[occ], occ_starts=np.searchsorted(
            sym[occ], np.arange(52)).astype(np.int64),
        n_positions=n, one_hot=False)


def test_multi_hot_cells_match_reference(tmp_path):
    store, fires, _ = _write_toy(tmp_path)
    one_hot_valid = Gather(store).cell_counts(fires[:30], W)[2]
    store.layer = _mark_layer(store)
    store.alphabet_size = 51
    g = Gather(store)
    cells, counts, n_valid = g.cell_counts(fires[:30], W)

    ref = {}
    for p in fires[:30]:
        d = store.doc_of_pos[p]
        for k, off in enumerate(range(-W, W + 1)):
            q = p + off
            if store.doc_starts[d] <= q < store.doc_ends[d]:
                for s in ([store.tokens[q], 50]
                          if store.tokens[q] == 7 else [store.tokens[q]]):
                    cell = k * 51 + s
                    ref[cell] = ref.get(cell, 0) + 1
    np.testing.assert_array_equal(cells, sorted(ref))
    np.testing.assert_array_equal(counts, [ref[c] for c in sorted(ref)])
    # n_valid counts window slots, not symbol pairs
    np.testing.assert_array_equal(n_valid, one_hot_valid)


def test_relabeling_one_hot_layer(tmp_path):
    """One symbol per position but NOT the corpus stream: 50 token types
    collapsed to 25 classes. Reading store.tokens here would encode corpus
    ids against the layer's alphabet and collide across offsets."""
    from feature_dissection.symbols import SymbolLayer
    store, fires, _ = _write_toy(tmp_path)
    n = store.n_positions
    classes = (store.tokens // 2).astype(np.int64)
    occ = np.argsort(classes, kind="stable")
    store.layer = SymbolLayer(
        names={str(i): f"c{i}" for i in range(25)}, non_target=[],
        ids=classes, starts=np.arange(n + 1, dtype=np.int64),
        occ_pos=occ.astype(np.int32),
        occ_starts=np.searchsorted(classes[occ],
                                   np.arange(26)).astype(np.int64),
        n_positions=n, one_hot=True)
    store.alphabet_size = 25
    g = Gather(store)
    cells, counts, _ = g.cell_counts(fires[:30], W)
    assert cells.max() < (2 * W + 1) * 25

    ref = {}
    for p in fires[:30]:
        d = store.doc_of_pos[p]
        for k, off in enumerate(range(-W, W + 1)):
            q = p + off
            if store.doc_starts[d] <= q < store.doc_ends[d]:
                cell = k * 25 + store.tokens[q] // 2
                ref[cell] = ref.get(cell, 0) + 1
    np.testing.assert_array_equal(cells, sorted(ref))
    np.testing.assert_array_equal(counts, [ref[c] for c in sorted(ref)])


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
    # the same on a multi-symbol layer: the expand path the corpus stream
    # never takes
    store.layer = _mark_layer(store)
    store.alphabet_size = 51
    g_np, g_cp = Gather(store), Gather(store, xp=cp)
    c1, n1, v1 = g_np.cell_counts(fires, W)
    c2, n2, v2 = g_cp.cell_counts(fires, W)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_array_equal(n1, n2)
    np.testing.assert_array_equal(v1, v2)
    si = c1[1::3]
    assert (g_np.design(fires, W, si) != g_cp.design(fires, W, si)).nnz == 0
    assert (g_np.pool_design(1, 1, pool, W, si)
            != g_cp.pool_design(1, 1, pool, W, si)).nnz == 0
