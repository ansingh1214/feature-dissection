"""Symbols carried by each position.

A position carries one or more symbols. The corpus stream has one symbol
per position; a symbol layer can add more (position -> ids as CSR, symbol
-> positions as CSC). from_tokens wraps the corpus stream as a layer so
both cases share one code path.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .store import ALPHABET_KEYS, alphabet_hash


class SymbolLayer:
    """ids per position (CSR), occurrences per symbol (CSC), names.

    Attributes:
        n_sym: Symbol count.
        n_positions: Corpus length the layer is keyed to.
        names: Symbol id -> name.
        non_target: Symbol ids whose positions are never targets. Only
            one-hot layers may declare non_target symbols.
        ids: Symbol id per (position, symbol) pair.
        starts: Position -> slice of ids; None for the corpus stream.
        occ_pos / occ_starts: Symbol -> positions.
        one_hot: True when every position carries exactly one symbol.
        name: Layer name for the basis ("" for the corpus stream).
    """

    def __init__(self, *, names, non_target, ids, starts, occ_pos,
                 occ_starts, n_positions, one_hot, name="", n_base=None):
        if not one_hot and non_target:
            raise ValueError(
                "non_target requires a one-hot layer")
        self.names, self.non_target = names, non_target
        self.n_sym = len(names)
        self.n_base = self.n_sym if n_base is None else int(n_base)
        self.ids, self.starts = ids, starts
        self.occ_pos, self.occ_starts = occ_pos, occ_starts
        self.n_positions = n_positions
        self.one_hot = one_hot
        self.name = name
        self._on = {}

    @property
    def is_corpus_stream(self):
        """True when this layer's ids are the corpus tokens themselves."""
        return self.starts is None

    @classmethod
    def from_tokens(cls, tokens, alphabet, occ_pos, occ_starts):
        """The corpus stream as a layer: starts=None, ids=tokens."""
        return cls(names=alphabet["symbols"],
                   non_target=alphabet["non_target"], ids=tokens,
                   starts=None, occ_pos=occ_pos, occ_starts=occ_starts,
                   n_positions=tokens.size, one_hot=True)

    @classmethod
    def load(cls, path):
        """Load a symbol layer from disk. Loads arrays into RAM for
        random-access performance."""
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        alphabet = json.loads((path / "alphabet.json").read_text())
        if set(alphabet) != ALPHABET_KEYS:
            raise ValueError(f"{path}/alphabet.json keys {sorted(alphabet)}")
        starts = np.load(path / "sym_starts.npy")
        one_hot = bool((np.diff(starts) == 1).all())
        if one_hot != bool(meta["one_hot"]):
            raise ValueError(f"{path}: meta says one_hot={meta['one_hot']} "
                             f"but the arrays say {one_hot}")
        return cls(names=alphabet["symbols"],
                   non_target=alphabet["non_target"],
                   ids=np.load(path / "sym_ids.npy"), starts=starts,
                   occ_pos=np.load(path / "occ_pos.npy"),
                   occ_starts=np.load(path / "occ_starts.npy"),
                   n_positions=int(meta["n_positions"]), one_hot=one_hot,
                   name=meta.get("name", path.name),
                   n_base=meta.get("n_base"))

    def _arrays(self, xp):
        """ids (and starts) on the array module, cached per module."""
        if xp not in self._on:
            self._on[xp] = (xp.asarray(self.ids),
                            None if self.starts is None
                            else xp.asarray(self.starts))
        return self._on[xp]

    def expand(self, positions, xp=np):
        """positions -> (owner, symbol) pairs; owner indexes positions.
        For one-hot layers, returns (arange, ids[positions])."""
        ids, starts = self._arrays(xp)
        if starts is None:
            return xp.arange(positions.size), ids[positions]
        s = starts[positions]
        counts = starts[positions + 1] - s
        total = int(counts.sum())
        # owner of each expanded slot by searchsorted on the running ends;
        # cupy's repeat does not take a device array of counts
        ends = xp.cumsum(counts)
        span = xp.arange(total)
        owner = xp.searchsorted(ends, span, side="right")
        idx = s[owner] + (span - (ends - counts)[owner])
        return owner, ids[idx]

    def counts_over(self, mask):
        """int64[n_sym]: occurrences of each symbol among masked positions."""
        if self.starts is None:
            picked = self.ids[mask]
        else:
            picked = self.ids[np.repeat(mask, np.diff(self.starts))]
        return np.bincount(picked, minlength=self.n_sym).astype(np.int64)

    def hash(self):
        """sha256 (16 hex) of the layer's names and non_target."""
        return alphabet_hash({"symbols": self.names,
                              "non_target": self.non_target})
