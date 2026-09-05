"""SymbolLayer: expand matches a loop, one-hot case, and non_target on
multi-symbol layers is rejected."""
import numpy as np
import pytest

from feature_dissection.symbols import SymbolLayer


def _multi():
    # 3 positions carrying {0}, {1, 3}, {2} over 4 symbols
    return SymbolLayer(
        names={str(i): f"s{i}" for i in range(4)}, non_target=[],
        ids=np.array([0, 1, 3, 2]), starts=np.array([0, 1, 3, 4]),
        occ_pos=np.array([0, 1, 2, 1]), occ_starts=np.array([0, 1, 2, 3, 4]),
        n_positions=3, one_hot=False)


def test_expand_matches_loop():
    layer = _multi()
    owner, syms = layer.expand(np.array([1, 2, 0]))
    np.testing.assert_array_equal(owner, [0, 0, 1, 2])
    np.testing.assert_array_equal(syms, [1, 3, 2, 0])


def test_counts_over_multi():
    counts = _multi().counts_over(np.array([True, True, False]))
    np.testing.assert_array_equal(counts, [1, 1, 0, 1])


def test_one_hot_case():
    tokens = np.array([2, 0, 1, 0])
    layer = SymbolLayer.from_tokens(
        tokens, {"symbols": {"0": "a", "1": "b", "2": "c"},
                 "non_target": [2]},
        occ_pos=np.array([1, 3, 2, 0]), occ_starts=np.array([0, 2, 3, 4]))
    owner, syms = layer.expand(np.array([2, 0]))
    np.testing.assert_array_equal(owner, [0, 1])
    np.testing.assert_array_equal(syms, [1, 2])
    counts = layer.counts_over(np.array([True, True, True, False]))
    np.testing.assert_array_equal(
        counts, np.bincount(tokens[:3], minlength=3))


def test_multi_symbol_non_target_rejected():
    with pytest.raises(ValueError, match="non_target"):
        SymbolLayer(names={"0": "a"}, non_target=[0],
                    ids=np.array([0]), starts=np.array([0, 1]),
                    occ_pos=np.array([0]), occ_starts=np.array([0, 1]),
                    n_positions=1, one_hot=False)
