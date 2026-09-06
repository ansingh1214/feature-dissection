"""Interface between the data domain and annotation method. The domain
builds the problem and fit() takes a Problem and returns an annotation
record.

X is the contextualized one-hot representation after screening. 
Each row is one sampled token's context window; each column is a 
literal — a binary indicator for one (relative position, token‑type) 
pair. Only literals that survive screening are retained, so the 
column count is considerably much smaller than (2W+1)T. y encodes 
whether the SAE feature fires above threshold on that token. Both
store binary values.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class Confusion:
    """Confusion counts of one predicate against one split's full population.

    Attributes:
        tp: True positive count.
        fp: False positive count.
        fn: False negative count.
        tn: True negative count.
        estimated: True when counts are Horvitz-Thompson weighted.
    """

    tp: float
    fp: float
    fn: float
    tn: float
    estimated: bool = False

    @property
    def n_pos(self) -> float:
        """Total positive count."""
        return self.tp + self.fn

    @property
    def n(self) -> float:
        """Total count."""
        return self.tp + self.fp + self.fn + self.tn


@dataclass(frozen=True)
class EvalPool:
    """One held-out split as a weighted sample standing for its full population.

    Attributes:
        X: Screened one-hot matrix; columns are (position, token‑type) indicators.
        y: 0/1 label per row in X.
        w_pos: Sampling weight of positives (for Horvitz-Thompson weighting).
        w_neg: Sampling weight of negatives (for Horvitz-Thompson weighting).
        n_pos: Positive count in the full split population.
        n: Full split population size.
    """

    X: sp.csr_matrix
    y: np.ndarray
    w_pos: float
    w_neg: float
    n_pos: int
    n: int


@dataclass
class Problem:
    """Everything required to annotate a feature.

    Attributes:
        feature: SAE feature id.
        X: Screened one-hot matrix; columns are (position, token‑type) indicators.
        y: 0/1 label per row in X.
        indicators: Integer id of each column's (relative position, token
            type) pair.
        tune: Eval pool for computing the threshold.
        test: Eval pool for held-out metrics.
        basis: What the numbers mean (alphabet, SAE, t, ...).
        screen: "poisson" when the literals passed the Bonferroni screen;
            "marginal" when none did and the top literals by p-value were
            kept instead.
    """

    feature: int
    X: sp.csr_matrix
    y: np.ndarray
    indicators: np.ndarray
    tune: EvalPool
    test: EvalPool
    basis: dict
    screen: str = "poisson"

    def __post_init__(self) -> None:
        """Validate dimensions and type."""
        _check_design(self.X, self.y, "Problem")
        if self.indicators.shape[0] != self.X.shape[1]:
            raise ValueError(
                f"indicators has {self.indicators.shape[0]} entries for "
                f"{self.X.shape[1]} columns"
            )
        for name, pool in (("tune", self.tune), ("test", self.test)):
            _check_design(pool.X, pool.y, name)
            if pool.X.shape[1] != self.X.shape[1]:
                raise ValueError(
                    f"{name} pool has {pool.X.shape[1]} columns, train has {self.X.shape[1]}"
                )

    @property
    def n_literals(self) -> int:
        """Number of (position, token-type) indicators that survived screening."""
        return self.X.shape[1]

    def to_npz(self, path) -> None:
        """Save the whole problem as one .npz; fit needs nothing else."""
        d = dict(feature=self.feature, y=self.y, indicators=self.indicators,
                 basis=json.dumps(self.basis), screen=self.screen)
        d.update(_csr_arrays("X", self.X))
        for name, p in (("tune", self.tune), ("test", self.test)):
            d.update(_csr_arrays(f"{name}_X", p.X))
            d[f"{name}_y"] = p.y
            d[f"{name}_scalars"] = np.array([p.w_pos, p.w_neg, p.n_pos, p.n])
        np.savez_compressed(path, **d)

    @classmethod
    def from_npz(cls, path) -> "Problem":
        """Load a problem saved by to_npz."""
        with np.load(path) as d:
            pools = {}
            for name in ("tune", "test"):
                w_pos, w_neg, n_pos, n = d[f"{name}_scalars"]
                pools[name] = EvalPool(
                    X=_csr_from(f"{name}_X", d), y=d[f"{name}_y"],
                    w_pos=float(w_pos), w_neg=float(w_neg),
                    n_pos=int(n_pos), n=int(n))
            return cls(feature=int(d["feature"]), X=_csr_from("X", d),
                       y=d["y"], indicators=d["indicators"],
                       tune=pools["tune"], test=pools["test"],
                       basis=json.loads(str(d["basis"])),
                       screen=str(d["screen"]) if "screen" in d else "poisson")


def _csr_arrays(prefix, X):
    """CSR pieces of X under prefixed keys, for npz storage."""
    return {f"{prefix}_data": X.data, f"{prefix}_indices": X.indices,
            f"{prefix}_indptr": X.indptr,
            f"{prefix}_shape": np.asarray(X.shape)}


def _csr_from(prefix, d):
    """Rebuild a CSR matrix saved by _csr_arrays."""
    return sp.csr_matrix((d[f"{prefix}_data"], d[f"{prefix}_indices"],
                          d[f"{prefix}_indptr"]),
                         shape=tuple(d[f"{prefix}_shape"]))


def encode_literal(position_index, symbol, alphabet_size):
    """Literal id for a symbol at window slot position_index (= offset + W).
    Works elementwise on arrays of any array module."""
    return position_index * alphabet_size + symbol


def _check_design(X: sp.csr_matrix, y: np.ndarray, name: str) -> None:
    """Structural checks shared by the train design and the eval pools."""
    if not sp.isspmatrix_csr(X):
        raise TypeError(f"{name}.X must be scipy CSR, got {type(X).__name__}")
    if X.data.size and not np.isin(X.data, (0.0, 1.0)).all():
        raise ValueError(f"{name}.X must be binary")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"{name}: X has {X.shape[0]} rows but y has {y.shape[0]}")
    yv = np.asarray(y)
    if yv.size and not np.isin(yv, (0.0, 1.0)).all():
        raise ValueError(f"{name}.y must be 0/1")
