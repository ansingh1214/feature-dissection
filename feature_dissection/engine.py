"""GPU data plane for the census: window gathers and eval-pool designs.

CensusEngine mirrors factory.{window_cell_counts, build_screened} with
integer-identical outputs, and keeps each eval pool's window cells resident
on the device so a feature's pool design is one searchsorted instead of a
million-row gather. One engine per process per device; importing this module
requires cupy (the [gpu] extra). make_problem(engine=...) plugs it in; the
CPU functions remain the reference it is gated against.
"""
from __future__ import annotations

import cupy as cp
import numpy as np
import scipy.sparse as sp


class CensusEngine:
    """Device-resident corpus + pool caches serving per-feature gathers."""

    def __init__(self, store, gpu=0, batch_rows=50_000):
        cp.cuda.Device(gpu).use()
        self.gpu, self.batch_rows = gpu, batch_rows
        self.n_positions = store.n_positions
        self.alphabet_size = store.alphabet_size
        assert (2 * 4096 + 1) * self.alphabet_size < 2 ** 63
        self.tokens = cp.asarray(store.tokens)
        self.doc_lo = cp.asarray(
            store.doc_starts[store.doc_of_pos].astype(np.int32))
        self.doc_hi = cp.asarray(
            store.doc_ends[store.doc_of_pos].astype(np.int32))
        self._pool_cache = {}

    def _flat_valid(self, positions, W):
        """Yield (base, row_idx, flat cell ids, valid) batches of in-doc cells."""
        off = cp.arange(-W, W + 1, dtype=cp.int64)
        rows = cp.asarray(np.asarray(positions), dtype=cp.int64)
        for i in range(0, rows.size, self.batch_rows):
            r = rows[i:i + self.batch_rows]
            ap = r[:, None] + off[None, :]
            valid = ((ap >= self.doc_lo[r][:, None])
                     & (ap < self.doc_hi[r][:, None]))
            toks = self.tokens[cp.clip(ap, 0, self.n_positions - 1)]
            ri, cpos = cp.nonzero(valid)
            flat = cpos * self.alphabet_size + toks[ri, cpos]
            yield i, ri, flat, valid

    def window_cell_counts(self, positions, W):
        """Integer-identical to factory.window_cell_counts."""
        us, cs = [], []
        n_valid = cp.zeros(2 * W + 1, dtype=cp.int64)
        for _, _, flat, valid in self._flat_valid(positions, W):
            n_valid += valid.sum(axis=0)
            u, c = cp.unique(flat, return_counts=True)
            us.append(u)
            cs.append(c.astype(cp.float64))
        uf, inv = cp.unique(cp.concatenate(us), return_inverse=True)
        counts = cp.bincount(inv, weights=cp.concatenate(cs),
                             minlength=uf.size)
        return (cp.asnumpy(uf), cp.asnumpy(counts).astype(np.int64),
                cp.asnumpy(n_valid))

    def build_screened(self, positions, W, si):
        """CSR structurally identical to factory.build_screened."""
        si_g = cp.asarray(si)
        rr, cc = [], []
        for i, ri, flat, _ in self._flat_valid(positions, W):
            ins = cp.clip(cp.searchsorted(si_g, flat), 0, max(si.size - 1, 0))
            ok = si_g[ins] == flat if si.size else cp.zeros(flat.size, bool)
            rr.append(cp.asnumpy(ri[ok]).astype(np.int32) + i)
            cc.append(cp.asnumpy(ins[ok]).astype(np.int32))
        rows_h = np.concatenate(rr) if rr else np.empty(0, np.int32)
        cols_h = np.concatenate(cc) if cc else np.empty(0, np.int32)
        return sp.csr_matrix(
            (np.ones(rows_h.size, dtype=np.float32), (rows_h, cols_h)),
            shape=(len(np.asarray(positions)), int(si.size)))

    def pool_design(self, split, pool, W, si, *, seed, match_chunk=100_000_000):
        """Full-pool CSR vs cells si; the pool's window cells are gathered once
        per (split, seed, W) and stay device-resident as int32. Matching runs
        in chunks: a full-pool searchsorted would transiently allocate an int64
        the size of the cache.
        """
        assert (2 * W + 1) * self.alphabet_size < 2 ** 31, \
            "flat cell ids must fit int32 for the device pool cache"
        key = (split, int(seed), W)
        cache = self._pool_cache.get(key)
        if cache is None:
            # preallocate from the analytic per-row valid-cell count and fill
            # in place: a parts-list + concatenate holds ~2x the cache
            # transiently, which collides when two engines share a device.
            pg = cp.asarray(np.asarray(pool), dtype=cp.int64)
            lo = self.doc_lo[pg].astype(cp.int64)
            hi = self.doc_hi[pg].astype(cp.int64)
            total = int((cp.minimum(pg + W, hi - 1)
                         - cp.maximum(pg - W, lo) + 1).sum())
            rows_buf = cp.empty(total, cp.int32)
            flat_buf = cp.empty(total, cp.int32)
            off = 0
            for i, ri, flat, _ in self._flat_valid(pool, W):
                n = int(flat.size)
                rows_buf[off:off + n] = (ri + i).astype(cp.int32)
                flat_buf[off:off + n] = flat.astype(cp.int32)
                off += n
                cp.get_default_memory_pool().free_all_blocks()
            assert off == total, f"pool cache fill mismatch {off} != {total}"
            cache = (rows_buf, flat_buf)
            self._pool_cache[key] = cache
        rows_g, flat_g = cache
        si32 = cp.asarray(si.astype(np.int32))
        rr, cc = [], []
        for j in range(0, flat_g.size, match_chunk):
            fg = flat_g[j:j + match_chunk]
            ins = cp.clip(cp.searchsorted(si32, fg), 0, max(si.size - 1, 0))
            ok = si32[ins] == fg if si.size else cp.zeros(fg.size, bool)
            rr.append(cp.asnumpy(rows_g[j:j + match_chunk][ok]))
            cc.append(cp.asnumpy(ins[ok]).astype(np.int32))
        rows_h = np.concatenate(rr) if rr else np.empty(0, np.int32)
        cols_h = np.concatenate(cc) if cc else np.empty(0, np.int32)
        return sp.csr_matrix(
            (np.ones(rows_h.size, dtype=np.float32), (rows_h, cols_h)),
            shape=(int(np.asarray(pool).size), int(si.size)))

    def trim(self):
        """Return cached-but-free device blocks to the allocator."""
        cp.get_default_memory_pool().free_all_blocks()
