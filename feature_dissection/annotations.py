"""Reader for one run folder written by scripts/merge.py.

A run folder holds annotations.parquet (one row per feature), manifest.json
(the basis the literal ids are read against) and alphabet.json (symbol id ->
name). A literal id is offset_slot * n_sym + symbol, with offset_slot -
W the offset from the target position.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

NESTED = ("indicators", "weights", "confusion", "fit")


class Hits(list):
    """Feature ids from a search, in rank order; prints as the listing."""

    def __init__(self, features, text):
        super().__init__(features)
        self.text = text

    def __repr__(self):
        return self.text


class Annotations:
    """One run: a record per feature, its literals, and the alphabet.

    Attributes:
        path: The run folder.
        manifest: manifest.json as a dict.
        names: Symbol id -> name.
        n_sym: Symbol count.
        W: Window half-width.
    """

    def __init__(self, path, manifest, names, file, columns):
        self.path, self.manifest, self.names = path, manifest, names
        self.n_sym = manifest["basis"]["n_sym"]
        self.W = manifest["basis"]["W"]
        self._file = file
        self._columns = columns
        self._feature = columns["feature"]
        self._threshold = -(columns["bias"] + columns["off"])
        self._group_ends = np.cumsum(
            [file.metadata.row_group(g).num_rows
             for g in range(file.num_row_groups)])
        self._ids = None
        self._lit = None

    @classmethod
    def open(cls, path):
        """Open a run folder; literals load on first use."""
        path = Path(path)
        manifest = json.loads((path / "manifest.json").read_text())
        symbols = json.loads((path / "alphabet.json").read_text())["symbols"]
        names = [None] * len(symbols)
        for k, v in symbols.items():
            names[int(k)] = v
        file = pq.ParquetFile(path / "annotations.parquet")
        scalar = [n for n in file.schema_arrow.names if n not in NESTED]
        table = file.read(columns=scalar)
        columns = {n: table[n].to_numpy(zero_copy_only=False) for n in scalar}
        del table
        pa.default_memory_pool().release_unused()
        return cls(path, manifest, names, file, columns)

    def column(self, name):
        """A scalar column as an array, one entry per feature."""
        return self._columns[name]

    def __len__(self):
        return self._feature.size

    def __getitem__(self, feature):
        """The full record of one feature as a dict."""
        row = self._row(feature)
        g = int(np.searchsorted(self._group_ends, row, side="right"))
        first = int(self._group_ends[g - 1]) if g else 0
        return self._file.read_row_group(g).slice(row - first, 1).to_pylist()[0]

    def literals(self, feature):
        """(offset, symbol name, weight over threshold), largest weight first."""
        sym, off, w, starts = self._literals()
        row = self._row(feature)
        s, e = starts[row], starts[row + 1]
        order = s + np.argsort(-w[s:e], kind="stable")
        return [(int(off[j]), self.names[sym[j]], float(w[j])) for j in order]

    def show(self, feature, n=5):
        """One line: feature, F1, the n largest literals, +count of the rest."""
        return self._line(self._row(feature), n)

    def search(self, *tokens, min_f1=0.30, top=10):
        """Features holding every token as a literal, ranked by its weight.

        A token matches its symbol with and without the leading-space
        marker. With several tokens the rank is the smallest of their
        weights. Features below min_f1, and those that fire on every token,
        are left out.

        Returns:
            Hits: the top feature ids; prints as one line per feature.
        """
        sym, _, w, starts = self._literals()
        label = " + ".join(tokens)
        per = []
        for tok in tokens:
            ids = self._symbol_ids(tok)
            if not ids:
                return Hits([], f"== {label}: {tok} is not a single token ==")
            rows = np.flatnonzero(np.isin(sym, ids) & np.isfinite(w))
            feats = np.searchsorted(starts, rows, side="right") - 1
            order = np.lexsort((-w[rows], feats))
            feats, first = np.unique(feats[order], return_index=True)
            per.append(dict(zip(feats.tolist(), rows[order][first].tolist())))
        common = set(per[0]).intersection(*per[1:])
        f1 = self._columns["test_f1"]
        kept = sorted(((min(w[b[r]] for b in per), r) for r in common
                       if f1[r] >= min_f1), reverse=True)
        scope = (f"{len(kept)} of {len(common)} features, F1 >= {min_f1:.2f}"
                 if min_f1 > 0 else f"{len(kept)} features")
        lines = [f"== {label} ({scope}) =="]
        lines += ["  " + self._line(r, 5, [b[r] for b in per])
                  for _, r in kept[:top]]
        return Hits([int(self._feature[r]) for _, r in kept[:top]],
                    "\n".join(lines))

    def _row(self, feature):
        row = int(np.searchsorted(self._feature, feature))
        if row == len(self) or self._feature[row] != feature:
            raise KeyError(feature)
        return row

    def _symbol_ids(self, tok):
        if self._ids is None:
            self._ids = {v: i for i, v in enumerate(self.names)}
        return [self._ids[v] for v in (tok, "▁" + tok) if v in self._ids]

    def _literals(self):
        """(symbol, offset, weight over threshold, row starts), flat."""
        if self._lit is None:
            ind = self._file.read(columns=["indicators"])["indicators"]
            ind = ind.combine_chunks()
            ids, starts = ind.values.to_numpy(), ind.offsets.to_numpy().copy()
            sym = (ids % self.n_sym).astype(np.int32)
            off = (ids // self.n_sym - self.W).astype(np.int32)
            del ind, ids
            w = self._file.read(columns=["weights"])["weights"]
            w = w.combine_chunks().values.to_numpy().astype(np.float32)
            thr = np.where(self._threshold > 0, self._threshold, np.nan)
            w /= np.repeat(thr, np.diff(starts)).astype(np.float32)
            # arrow keeps the pages its reads freed until asked to return them
            pa.default_memory_pool().release_unused()
            self._lit = (sym, off, w, starts)
        return self._lit

    def _line(self, row, n, keep=()):
        """The show line for one row; keep lists literal rows always shown."""
        c = self._columns
        head = f"f{c['feature'][row]}"
        if c["status"][row] != "ok":
            return f"{head}  {c['status'][row]}: {c['note'][row]}"
        head += f"  F1 {c['test_f1'][row]:.3f}"
        if self._threshold[row] <= 0:
            return f"{head}  fires on every token"
        sym, off, w, starts = self._literals()
        s, e = int(starts[row]), int(starts[row + 1])
        ranked = s + np.argsort(-w[s:e], kind="stable")
        rank = {int(j): k for k, j in enumerate(ranked)}
        shown = sorted(set(range(min(n, e - s))) | {rank[int(j)] for j in keep})
        parts, prev = [], -1
        for k in shown:
            if k > prev + 1:
                parts.append("…")
            j = ranked[k]
            o = int(off[j])
            name = "".join(ch if ch.isprintable() else
                           ch.encode("unicode_escape").decode()
                           for ch in self.names[sym[j]])
            parts.append(f"{name}@{o if o == 0 else f'{o:+d}'} {w[j]:.2f}")
            prev = k
        if e - s > len(shown):
            parts.append(f"+{e - s - len(shown)}")
        return f"{head}  " + ", ".join(parts)
