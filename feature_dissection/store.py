"""Reader and writer utilities for the on-disk corpus and feature index.
Store opens the artifacts once and answers the per-feature and per-symbol
queries that the factory needs to build Problems.

Store uses two directories, one containing the sharded tokens (corpus)
and the other containing the inverted indices, and serves queries to the
factory (factory.py, make_problem).

Target eligibility is a property of the symbol: alphabet.json declares
non_target symbol ids, and a position may be a target iff its symbol is
not among them. The alphabet's hash is validated against the index meta.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TRAIN, TUNE, TEST = 0, 1, 2

# index array name -> dtype; the file is <name>.npy
INDEX_ARRAYS = {
    "postings_pos": np.int32,
    "postings_val": np.float16,
    "postings_starts": np.int64,
    "occ_pos": np.int32,
    "occ_starts": np.int64,
    "rf": np.float32,
    "fire_counts": np.int64,
}
_MMAP = {"postings_pos", "postings_val", "occ_pos"}
INDEX_META_REQUIRED = ("n_rows", "n_features", "nnz_slots", "rf", "split",
                       "sae", "alphabet")
ALPHABET_KEYS = {"symbols", "non_target"}


def make_split_map(n_shards, train_frac=0.25, tune_frac=0.25):
    """Shard id -> split id, contiguous train/tune/test blocks."""
    n_tr = int(round(n_shards * train_frac))
    n_tu = int(round(n_shards * tune_frac))
    assert 0 < n_tr and 0 < n_tu and n_tr + n_tu < n_shards, \
        f"bad split fractions for {n_shards} shards"
    return {s: (TRAIN if s < n_tr else TUNE if s < n_tr + n_tu else TEST)
            for s in range(n_shards)}


def alphabet_hash(alphabet) -> str:
    """sha256 (16 hex chars) of the canonical alphabet JSON."""
    payload = json.dumps(alphabet, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def read_alphabet(tok_dir) -> dict:
    """alphabet.json: {"symbols": {id: name}, "non_target": [symbol ids]}."""
    a = json.loads((Path(tok_dir) / "alphabet.json").read_text())
    if set(a) != ALPHABET_KEYS:
        raise ValueError(f"alphabet.json keys {sorted(a)}, "
                         f"want {sorted(ALPHABET_KEYS)}")
    return a


def write_alphabet(tok_dir, symbols, non_target) -> str:
    """Write structured alphabet.json; returns its hash.

    Args:
        symbols: id -> name dict, or a name sequence indexed by id.
        non_target: symbol ids whose positions may not be targets.
    """
    if not isinstance(symbols, dict):
        symbols = {str(i): s for i, s in enumerate(symbols)}
    a = {"symbols": symbols,
         "non_target": sorted(int(x) for x in non_target)}
    (Path(tok_dir) / "alphabet.json").write_text(json.dumps(a))
    return alphabet_hash(a)


def target_mask(tokens, non_target, alphabet_size):
    """True where the position's symbol may be a target."""
    ok = np.ones(alphabet_size, dtype=bool)
    if len(non_target):
        ok[np.asarray(sorted(non_target), dtype=np.int64)] = False
    return ok[tokens]


def shard_paths(directory, n_shards):
    """shard_NNNN.npz paths; raises when any is missing."""
    ps = [Path(directory) / f"shard_{s:04d}.npz" for s in range(n_shards)]
    missing = [p.name for p in ps if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{directory}: missing {missing[:3]}"
                                f"{' ...' if len(missing) > 3 else ''}")
    return ps


class Store:
    """Opened corpus + index; query object shared by the factory and scripts.

    Attributes:
        tokens: Symbol id per token position, the whole corpus.
        doc_starts / doc_ends: Token position range of each document.
        doc_of_pos: Document id per token position.
        split_of_pos: Split id per token position.
        target_ok: True where the position may be a target.
        n_positions: Corpus length in tokens.
        n_features: SAE feature count, from the index.
        alphabet_size: Symbol count, from the alphabet.
        symbols: Symbol id -> name.
        non_target: Symbol ids whose positions are never targets.
        meta: The index's meta.json as a dict.
        manifest: The token directory's manifest.json as a dict.
    """

    def __init__(self, *, tokens, doc_starts, doc_ends, doc_of_pos,
                 split_of_pos, target_ok, arrays, meta, manifest,
                 symbols, non_target, alpha_hash, layer):
        self.tokens = tokens
        self.doc_starts, self.doc_ends = doc_starts, doc_ends
        self.doc_of_pos, self.split_of_pos = doc_of_pos, split_of_pos
        self.target_ok = target_ok
        self.n_positions = tokens.size
        self._a = arrays
        self.n_features = int(arrays["postings_starts"].size) - 1
        self.symbols, self.non_target = symbols, non_target
        self.layer = layer
        self.alphabet_size = layer.n_sym
        self.meta, self.manifest = meta, manifest
        self._alphabet_hash = alpha_hash
        self._freq = None
        self._population = {}

    @classmethod
    def open(cls, index_dir, tok_dir, symbol_dir=None):
        """Load a store; symbol_dir adds a symbol layer over the corpus."""
        index_dir, tok_dir = Path(index_dir), Path(tok_dir)
        manifest = json.loads((tok_dir / "manifest.json").read_text())
        meta = json.loads((index_dir / "meta.json").read_text())
        missing = [k for k in INDEX_META_REQUIRED if k not in meta]
        if missing:
            raise ValueError(f"{index_dir}/meta.json missing {missing}")
        alphabet = read_alphabet(tok_dir)
        h = alphabet_hash(alphabet)
        if meta["alphabet"].get("sha256_16") != h:
            raise ValueError(
                f"alphabet hash mismatch: index meta has "
                f"{meta['alphabet'].get('sha256_16')}, tok dir has {h}")
        split = meta["split"]
        corpus = _load_corpus(tok_dir, manifest["n_shards"],
                              split.get("train_frac", 0.25),
                              split.get("tune_frac", 0.25),
                              alphabet["non_target"],
                              len(alphabet["symbols"]))
        arrays = {k: _load_array(index_dir, k) for k in INDEX_ARRAYS}
        if meta["n_rows"] != corpus["tokens"].size:
            raise ValueError(
                f"index has n_rows={meta['n_rows']} but the token directory "
                f"has {corpus['tokens'].size} -- index/corpus mismatch")
        n_feat = int(arrays["postings_starts"].size) - 1
        if int(meta["n_features"]) != n_feat:
            raise ValueError(
                f"meta records n_features={meta['n_features']} but "
                f"postings_starts implies {n_feat}")
        from .symbols import SymbolLayer
        if symbol_dir is None:
            layer = SymbolLayer.from_tokens(corpus["tokens"], alphabet,
                                            arrays["occ_pos"],
                                            arrays["occ_starts"])
        else:
            layer = SymbolLayer.load(symbol_dir)
            if layer.n_positions != meta["n_rows"]:
                raise ValueError(
                    f"symbol layer covers {layer.n_positions} positions but "
                    f"the index has {meta['n_rows']}")
        return cls(arrays=arrays, meta=meta, manifest=manifest,
                   symbols=alphabet["symbols"],
                   non_target=alphabet["non_target"], alpha_hash=h,
                   layer=layer, **corpus)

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
        s, e = self.layer.occ_starts[symbol:symbol + 2]
        return np.asarray(self.layer.occ_pos[s:e])

    def symbol_frequency(self):
        """P(symbol present at a train-split position), per symbol.

        The denominator is the position count: presence rates are restricted
        to the allowed symbols, never renormalized over them.
        """
        if self._freq is None:
            m = self.split_of_pos == TRAIN
            counts = self.layer.counts_over(m)
            self._freq = counts.astype(np.float64) / int(m.sum())
        return self._freq

    def population(self, split):
        """Target-eligible token positions in a split; a constant per split,
        counted once (the count scans the whole corpus)."""
        if split not in self._population:
            self._population[split] = int(
                ((self.split_of_pos == split) & self.target_ok).sum())
        return self._population[split]

    def alphabet_hash(self):
        """Hash of the alphabet this store was opened with."""
        return self._alphabet_hash


def _load_corpus(tok_dir, n_shards, train_frac, tune_frac, non_target,
                 alphabet_size):
    """Concatenate token shards into the corpus arrays."""
    split_map = make_split_map(n_shards, train_frac, tune_frac)
    tok_parts, starts, ends, splits = [], [], [], []
    off = 0
    for p in shard_paths(tok_dir, n_shards):
        d = np.load(p)
        tokens, bounds = d["tokens"], d["boundaries"]
        tok_parts.append(tokens)
        s = int(p.stem.split("_")[1])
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
    return dict(tokens=tokens, doc_starts=doc_starts,
                doc_ends=np.array(ends, dtype=np.int64),
                doc_of_pos=doc_of_pos,
                split_of_pos=doc_split[doc_of_pos],
                target_ok=target_mask(tokens, non_target, alphabet_size))


def _load_array(index_dir, key):
    """Load one index array by its canonical name; validates the dtype."""
    name, dtype = f"{key}.npy", INDEX_ARRAYS[key]
    p = index_dir / name
    if not p.exists():
        raise FileNotFoundError(f"{index_dir} has no {name}")
    a = np.load(p, mmap_mode="r" if key in _MMAP else None)
    if a.dtype != dtype:
        raise ValueError(f"{name}: dtype {a.dtype}, want {dtype}")
    return a if key in _MMAP else np.asarray(a)


# ------------------------------------------------------------- writers ------

def write_token_shard(tok_dir, shard_id, tokens, boundaries):
    """One shard of the symbol stream; boundaries are (start, end) per doc."""
    Path(tok_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(tok_dir) / f"shard_{shard_id:04d}.npz",
             tokens=np.asarray(tokens, dtype=np.int32),
             boundaries=np.asarray(boundaries, dtype=np.int64))


def write_token_manifest(tok_dir, *, n_shards, **extra):
    """The token directory's manifest.json."""
    payload = dict(n_shards=n_shards, **extra)
    (Path(tok_dir) / "manifest.json").write_text(json.dumps(payload, indent=2))


def symbol_occurrence(tokens, alphabet_size):
    """Occurrence index (positions, starts) for a symbol stream."""
    order = np.argsort(tokens, kind="stable").astype(np.int32)
    starts = np.searchsorted(np.asarray(tokens)[order],
                             np.arange(alphabet_size + 1)).astype(np.int64)
    return order, starts


def write_index(index_dir, *, postings_pos, postings_val, postings_starts,
                occ_pos, occ_starts, rf, fire_counts, meta):
    """The index directory; meta must carry the required keys."""
    missing = [k for k in INDEX_META_REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"index meta missing {missing}")
    d = Path(index_dir)
    d.mkdir(parents=True, exist_ok=True)
    arrays = dict(postings_pos=postings_pos, postings_val=postings_val,
                  postings_starts=postings_starts, occ_pos=occ_pos,
                  occ_starts=occ_starts, rf=rf, fire_counts=fire_counts)
    for key, dtype in INDEX_ARRAYS.items():
        np.save(d / f"{key}.npy", np.asarray(arrays[key], dtype=dtype))
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
