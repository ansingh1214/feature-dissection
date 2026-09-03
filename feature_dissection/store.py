"""Reader and writer utilities for the on-disk corpus and feature index. 
Store opens the artifacts once and answers the per-feature and per-symbol 
queries that the factory needs to build Problems.

Store uses two directories, one containing the sharded tokens (corpus) 
and the other containing the inverted indices, and serves queries to the
factory (factory.py, make_problem).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TRAIN, TUNE, TEST = 0, 1, 2

_ARRAYS = {
    "postings_pos": ("idx_token_pos.npy", "idx_rows.npy"),
    "postings_val": ("idx_vals.npy",),
    "postings_starts": ("idx_starts.npy",),
    "occ_pos": ("occ_token_pos.npy", "tok_occ_rows.npy"),
    "occ_starts": ("occ_starts.npy", "tok_occ_starts.npy"),
    "rf": ("rf.npy",),
    "fire_counts": ("fire_counts.npy",),
}
_MMAP = {"postings_pos", "postings_val", "occ_pos"}


def make_split_map(n_shards, train_frac=0.25, tune_frac=0.25):
    """Shard id -> split id, contiguous train/tune/test blocks."""
    n_tr = int(round(n_shards * train_frac))
    n_tu = int(round(n_shards * tune_frac))
    assert 0 < n_tr and 0 < n_tu and n_tr + n_tu < n_shards, \
        f"bad split fractions for {n_shards} shards"
    return {s: (TRAIN if s < n_tr else TUNE if s < n_tr + n_tu else TEST)
            for s in range(n_shards)}


class Store:
    """Opened corpus + index; query object shared by the factory and scripts.

    Attributes:
        tokens: Symbol id per token position, the whole corpus.
        doc_starts / doc_ends: Token position range of each document.
        doc_of_pos: Document id per token position.
        split_of_pos: Split id per token position.
        bos_mask: True at each document's first position.
        n_positions: Corpus length in tokens.
        n_features: SAE feature count, from the index.
        alphabet_size: Symbol count, from the manifest.
        bos_id: BOS symbol id.
        meta: The index's meta.json as a dict.
        manifest: The token directory's manifest.json as a dict.
        vocab: Symbol id -> string map when the index ships one, else {}.
    """

    def __init__(self, *, tokens, doc_starts, doc_ends, doc_of_pos,
                 split_of_pos, bos_mask, arrays, meta, manifest, vocab):
        self.tokens = tokens
        self.doc_starts, self.doc_ends = doc_starts, doc_ends
        self.doc_of_pos, self.split_of_pos = doc_of_pos, split_of_pos
        self.bos_mask = bos_mask
        self.n_positions = tokens.size
        self._a = arrays
        self.n_features = int(arrays["postings_starts"].size) - 1
        self.alphabet_size = int(manifest["vocab_size"])
        self.bos_id = int(manifest["bos_id"])
        self.meta, self.manifest, self.vocab = meta, manifest, vocab
        self._freq_cache = {}

    @classmethod
    def open(cls, index_dir, tok_dir):
        """Load a store"""
        index_dir, tok_dir = Path(index_dir), Path(tok_dir)
        manifest = json.loads((tok_dir / "manifest.json").read_text())
        meta = json.loads((index_dir / "meta.json").read_text())
        split = meta.get("split", {})
        corpus = _load_corpus(tok_dir, manifest["n_shards"],
                              split.get("train_frac", 0.25),
                              split.get("tune_frac", 0.25))
        arrays = {k: _load_array(index_dir, k) for k in _ARRAYS}
        if "n_rows" in meta and meta["n_rows"] != corpus["tokens"].size:
            raise ValueError(
                f"index has n_rows={meta['n_rows']} but the token directory "
                f"has {corpus['tokens'].size} -- index/corpus mismatch")
        n_feat = int(arrays["postings_starts"].size) - 1
        if "n_features" in meta and int(meta["n_features"]) != n_feat:
            raise ValueError(
                f"meta records n_features={meta['n_features']} but "
                f"postings_starts implies {n_feat}")
        vocab_p = index_dir / "vocab.json"
        vocab = json.loads(vocab_p.read_text()) if vocab_p.exists() else {}
        return cls(arrays=arrays, meta=meta, manifest=manifest, vocab=vocab,
                   **corpus)

    def rf(self, feature) -> float:
        """Firing floor of a feature in stored value space."""
        return float(self._a["rf"][feature])

    def firing_positions(self, feature, t):
        """Sorted token positions where the feature fires at level t."""
        s, e = self._a["postings_starts"][feature:feature + 2]
        pos = np.asarray(self._a["postings_pos"][s:e])
        vals = np.asarray(self._a["postings_val"][s:e]).astype(np.float32,
                                                              copy=False)
        if t == 0.0:
            return pos[vals > 0]
        rf = self.rf(feature)
        return pos[vals >= rf + t * (1.0 - rf)]

    def occurrences(self, symbol):
        """Sorted token positions carrying the symbol."""
        s, e = self._a["occ_starts"][symbol:symbol + 2]
        return np.asarray(self._a["occ_pos"][s:e])

    def symbol_frequency(self, *, include_bos=True):
        """P(symbol present at a train-split position), per symbol."""
        key = bool(include_bos)
        if key not in self._freq_cache:
            m = self.split_of_pos == TRAIN
            if not include_bos:
                m &= ~self.bos_mask
            counts = np.bincount(self.tokens[m],
                                 minlength=self.alphabet_size)
            self._freq_cache[key] = counts.astype(np.float64) / int(m.sum())
        return self._freq_cache[key]

    def population(self, split, *, include_bos=False):
        """Token positions in a split, BOS excluded by default."""
        m = self.split_of_pos == split
        if not include_bos:
            m &= ~self.bos_mask
        return int(m.sum())

    def alphabet_hash(self):
        """sha256 (16 hex chars) of the shipped vocab; "" without one."""
        if not hasattr(self, "_alphabet_hash"):
            if self.vocab:
                payload = json.dumps(self.vocab, sort_keys=True).encode()
                self._alphabet_hash = hashlib.sha256(payload).hexdigest()[:16]
            else:
                self._alphabet_hash = ""
        return self._alphabet_hash


def _load_corpus(tok_dir, n_shards, train_frac, tune_frac):
    """Concatenate token shards into the corpus arrays."""
    split_map = make_split_map(n_shards, train_frac, tune_frac)
    tok_parts, starts, ends, splits = [], [], [], []
    off = 0
    for s in range(n_shards):
        d = np.load(tok_dir / f"shard_{s:04d}.npz")
        tokens, bounds = d["tokens"], d["boundaries"]
        tok_parts.append(tokens)
        for st, en in bounds:
            starts.append(off + st)
            ends.append(off + en)
            splits.append(split_map[s])
        off += len(tokens)
    tokens = np.concatenate(tok_parts).astype(np.int32)
    doc_starts = np.array(starts, dtype=np.int64)
    doc_of_pos = (np.searchsorted(doc_starts, np.arange(tokens.size),
                                  side="right") - 1).astype(np.int32)
    doc_split = np.array(splits, dtype=np.int8)
    bos_mask = np.zeros(tokens.size, dtype=bool)
    bos_mask[doc_starts] = True
    return dict(tokens=tokens, doc_starts=doc_starts,
                doc_ends=np.array(ends, dtype=np.int64),
                doc_of_pos=doc_of_pos,
                split_of_pos=doc_split[doc_of_pos], bos_mask=bos_mask)


def _load_array(index_dir, key):
    """Load one index array, current file name first, legacy second."""
    mm = "r" if key in _MMAP else None
    for name in _ARRAYS[key]:
        p = index_dir / name
        if p.exists():
            a = np.load(p, mmap_mode=mm)
            return a if mm else np.asarray(a)
    raise FileNotFoundError(
        f"{index_dir} has none of {_ARRAYS[key]} for '{key}'")


# ------------------------------------------------------------- writers ------

def write_token_shard(tok_dir, shard_id, tokens, boundaries):
    """One shard of the symbol stream; boundaries are (start, end) per doc."""
    Path(tok_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(tok_dir) / f"shard_{shard_id:04d}.npz",
             tokens=np.asarray(tokens, dtype=np.int32),
             boundaries=np.asarray(boundaries, dtype=np.int64))


def write_token_manifest(tok_dir, *, n_shards, vocab_size, bos_id, **extra):
    """The token directory's manifest.json."""
    payload = dict(n_shards=n_shards, vocab_size=vocab_size, bos_id=bos_id,
                   **extra)
    (Path(tok_dir) / "manifest.json").write_text(json.dumps(payload, indent=2))


def symbol_occurrence(tokens, alphabet_size):
    """Occurrence index (positions, starts) for a symbol stream."""
    order = np.argsort(tokens, kind="stable").astype(np.int32)
    starts = np.searchsorted(np.asarray(tokens)[order],
                             np.arange(alphabet_size + 1)).astype(np.int64)
    return order, starts


def write_index(index_dir, *, postings_pos, postings_val, postings_starts,
                occ_pos, occ_starts, rf, fire_counts, meta, vocab=None):
    """The index directory, under the current file names."""
    d = Path(index_dir)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "idx_token_pos.npy", np.asarray(postings_pos, dtype=np.int32))
    np.save(d / "idx_vals.npy", np.asarray(postings_val, dtype=np.float16))
    np.save(d / "idx_starts.npy", np.asarray(postings_starts, dtype=np.int64))
    np.save(d / "occ_token_pos.npy", np.asarray(occ_pos, dtype=np.int32))
    np.save(d / "occ_starts.npy", np.asarray(occ_starts, dtype=np.int64))
    np.save(d / "rf.npy", np.asarray(rf, dtype=np.float32))
    np.save(d / "fire_counts.npy", np.asarray(fire_counts, dtype=np.int64))
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    if vocab is not None:
        (d / "vocab.json").write_text(json.dumps(vocab))
