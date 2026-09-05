"""Window gathers: one code path for numpy and cupy.

Gather serves the factory's three data-plane needs — per-literal counts for
the screen, binary designs over screened literals, and the cached eval-pool
designs — from corpus arrays held in the array module it was built with.
xp=numpy is the reference; xp=cupy is the same code on a device (requires
the [gpu] extra). Every output is a numpy/scipy object either way.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .problem import encode_literal


class Gather:
    """Corpus arrays on one array module, plus the pool window-cell caches."""

    def __init__(self, store, xp=np, batch_rows=None, match_chunk=100_000_000):
        self.xp = xp
        self.batch_rows = batch_rows or (20_000 if xp is np else 50_000)
        self.match_chunk = match_chunk
        self.n_positions = store.n_positions
        self.alphabet_size = store.alphabet_size
        self.tokens = xp.asarray(store.tokens)
        self.doc_lo = xp.asarray(
            store.doc_starts[store.doc_of_pos].astype(np.int32))
        self.doc_hi = xp.asarray(
            store.doc_ends[store.doc_of_pos].astype(np.int32))
        self._pool_cache = {}

    def _host(self, a):
        """Device array -> numpy array (identity when xp is numpy)."""
        return a if self.xp is np else self.xp.asnumpy(a)

    def trim(self):
        """Free cached device blocks (no-op on numpy)."""
        if self.xp is not np:
            self.xp.get_default_memory_pool().free_all_blocks()

    def _cells(self, positions, W):
        """Yield (base_row, row_idx, flat_cell, valid) batches of in-document
        window cells around the given positions."""
        xp = self.xp
        off = xp.arange(-W, W + 1, dtype=xp.int64)
        rows = xp.asarray(np.asarray(positions), dtype=xp.int64)
        for i in range(0, rows.size, self.batch_rows):
            r = rows[i:i + self.batch_rows]
            ap = r[:, None] + off[None, :]
            valid = ((ap >= self.doc_lo[r][:, None])
                     & (ap < self.doc_hi[r][:, None]))
            toks = self.tokens[xp.clip(ap, 0, self.n_positions - 1)]
            ri, cpos = xp.nonzero(valid)
            flat = encode_literal(cpos, toks[ri, cpos], self.alphabet_size)
            yield i, ri, flat, valid

    def cell_counts(self, positions, W):
        """(sorted literal ids, counts, in-document slots per offset)."""
        xp = self.xp
        us, cs = [], []
        n_valid = xp.zeros(2 * W + 1, dtype=xp.int64)
        for _, _, flat, valid in self._cells(positions, W):
            n_valid += valid.sum(axis=0)
            u, c = xp.unique(flat, return_counts=True)
            us.append(u)
            cs.append(c.astype(xp.float64))
        uf, inv = xp.unique(xp.concatenate(us), return_inverse=True)
        counts = xp.bincount(inv, weights=xp.concatenate(cs),
                             minlength=uf.size)
        return (self._host(uf), self._host(counts).astype(np.int64),
                self._host(n_valid))

    def _match(self, ri, flat, si_dev):
        """(row idx, cols) of the cells present in the screen, as host int32."""
        xp = self.xp
        n = int(si_dev.size)
        ins = xp.clip(xp.searchsorted(si_dev, flat), 0, max(n - 1, 0))
        ok = si_dev[ins] == flat if n else xp.zeros(flat.size, bool)
        return (self._host(ri[ok]).astype(np.int32),
                self._host(ins[ok]).astype(np.int32))

    @staticmethod
    def _csr(rr, cc, n_rows, n_cols):
        """Binary CSR from row/col part lists."""
        rows = np.concatenate(rr) if rr else np.empty(0, np.int32)
        cols = np.concatenate(cc) if cc else np.empty(0, np.int32)
        return sp.csr_matrix(
            (np.ones(rows.size, dtype=np.float32), (rows, cols)),
            shape=(n_rows, n_cols))

    def design(self, positions, W, si):
        """Binary CSR [len(positions), len(si)] over the screened literals."""
        si_dev = self.xp.asarray(si)
        rr, cc = [], []
        for i, ri, flat, _ in self._cells(positions, W):
            r, c = self._match(ri, flat, si_dev)
            rr.append(r + i)
            cc.append(c)
        return self._csr(rr, cc, len(np.asarray(positions)), int(si.size))

    def pool_design(self, split, seed, pool, W, si):
        """Binary CSR of the full eval pool vs si; the pool's window cells are
        gathered once per (split, seed, W) and stay resident as int32.
        Matching runs in chunks: a full-pool searchsorted would transiently
        allocate an int64 the size of the cache."""
        xp = self.xp
        assert (2 * W + 1) * self.alphabet_size < 2 ** 31, \
            "flat cell ids must fit int32 for the pool cache"
        key = (split, int(seed), W)
        cache = self._pool_cache.get(key)
        if cache is None:
            # preallocate from the analytic per-row valid-cell count and fill
            # in place: a parts-list + concatenate holds ~2x the cache
            # transiently, which collides when two producers share a device.
            pg = xp.asarray(np.asarray(pool), dtype=xp.int64)
            lo = self.doc_lo[pg].astype(xp.int64)
            hi = self.doc_hi[pg].astype(xp.int64)
            total = int((xp.minimum(pg + W, hi - 1)
                         - xp.maximum(pg - W, lo) + 1).sum())
            rows_buf = xp.empty(total, xp.int32)
            flat_buf = xp.empty(total, xp.int32)
            off = 0
            for i, ri, flat, _ in self._cells(pool, W):
                n = int(flat.size)
                rows_buf[off:off + n] = (ri + i).astype(xp.int32)
                flat_buf[off:off + n] = flat.astype(xp.int32)
                off += n
                self.trim()
            assert off == total, f"pool cache fill mismatch {off} != {total}"
            cache = (rows_buf, flat_buf)
            self._pool_cache[key] = cache
        rows_g, flat_g = cache
        si32 = xp.asarray(si.astype(np.int32))
        rr, cc = [], []
        for j in range(0, flat_g.size, self.match_chunk):
            fg = flat_g[j:j + self.match_chunk]
            r, c = self._match(rows_g[j:j + self.match_chunk], fg, si32)
            rr.append(r)
            cc.append(c)
        return self._csr(rr, cc, int(np.asarray(pool).size), int(si.size))
