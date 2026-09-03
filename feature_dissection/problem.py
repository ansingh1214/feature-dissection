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
    """

    feature: int
    X: sp.csr_matrix
    y: np.ndarray
    indicators: np.ndarray
    tune: EvalPool
    test: EvalPool
    basis: dict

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
