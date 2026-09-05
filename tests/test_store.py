"""A toy store written by the format helpers reads back correctly; hash and
count mismatches fail fast; target eligibility follows the alphabet."""
import json

import numpy as np
import pytest

from feature_dissection.store import (Store, make_split_map, symbol_occurrence,
                                      write_alphabet, write_index,
                                      write_token_manifest, write_token_shard)

BOS, VOCAB = 2, 50
SHARD_DOCS = [
    [[BOS, 5, 6, 7], [BOS, 8, 9]],  # shard 0 -> train
    [[BOS, 5, 5, 9]],               # shard 1 -> tune
    [[BOS, 7, 7], [BOS, 9, 5]],     # shard 2 -> test
    [[BOS, 6, 8]],                  # shard 3 -> test
]
# feature 0 fires at three positions; feature 1 never; feature 2 once
POSTINGS = {0: [(1, 0.9), (2, 0.5), (8, 1.0)], 1: [], 2: [(9, 0.7)]}
RF = [0.25, 0.0, 0.5]


def _write(tmp_path):
    tok_dir, idx_dir = tmp_path / "tok", tmp_path / "idx"
    tokens = []
    for s, docs in enumerate(SHARD_DOCS):
        flat, bounds, off = [], [], 0
        for d in docs:
            bounds.append((off, off + len(d)))
            flat += d
            off += len(d)
        write_token_shard(tok_dir, s, flat, bounds)
        tokens += flat
    tokens = np.array(tokens)
    h = write_alphabet(tok_dir, [f"t{i}" for i in range(VOCAB)],
                       non_target=[BOS])
    write_token_manifest(tok_dir, n_shards=len(SHARD_DOCS))

    pos, val, starts = [], [], [0]
    for f in range(3):
        for p, v in POSTINGS[f]:
            pos.append(p)
            val.append(v)
        starts.append(len(pos))
    occ_pos, occ_starts = symbol_occurrence(tokens, VOCAB)
    split = make_split_map(len(SHARD_DOCS))
    doc_split = np.repeat([split[s] for s in range(len(SHARD_DOCS))],
                          [sum(len(d) for d in docs) for docs in SHARD_DOCS])
    fire = np.zeros((3, 3), dtype=np.int64)
    for f in range(3):
        for p, _ in POSTINGS[f]:
            fire[f, doc_split[p]] += 1
    write_index(idx_dir, postings_pos=pos, postings_val=val,
                postings_starts=starts, occ_pos=occ_pos, occ_starts=occ_starts,
                rf=RF, fire_counts=fire,
                meta={"n_rows": int(tokens.size), "n_features": 3,
                      "nnz_slots": 64, "rf": "jumprelu_threshold",
                      "split": {"train_frac": 0.25, "tune_frac": 0.25},
                      "sae": {"model": "toy"},
                      "alphabet": {"sha256_16": h}})
    return tok_dir, idx_dir, tokens


def test_reads_back(tmp_path):
    tok_dir, idx_dir, tokens = _write(tmp_path)
    st = Store.open(idx_dir, tok_dir)
    assert st.n_positions == tokens.size
    assert (st.n_features, st.alphabet_size) == (3, VOCAB)
    assert st.non_target == [BOS]
    assert not st.target_ok[tokens == BOS].any()
    assert st.target_ok[tokens != BOS].all()
    np.testing.assert_array_equal(st.firing_positions(0, 0.0), [1, 2, 8])
    # rf=0.25, t=0.5 -> floor 0.625: keeps 0.9 and 1.0, drops 0.5
    np.testing.assert_array_equal(st.firing_positions(0, 0.5), [1, 8])
    np.testing.assert_array_equal(st.occurrences(5),
                                  np.flatnonzero(tokens == 5))
    freq = st.symbol_frequency()
    assert freq.sum() == pytest.approx(1.0)
    assert freq[5] == pytest.approx(1 / 7)  # one 5 in the 7 train positions
    assert st.population(2) == 6  # 9 test-split positions minus 3 BOS
    assert st.symbols["7"] == "t7"


def test_alphabet_hash_mismatch_fails(tmp_path):
    tok_dir, idx_dir, _ = _write(tmp_path)
    write_alphabet(tok_dir, [f"x{i}" for i in range(VOCAB)], non_target=[BOS])
    with pytest.raises(ValueError, match="hash mismatch"):
        Store.open(idx_dir, tok_dir)


def test_row_mismatch_fails(tmp_path):
    tok_dir, idx_dir, tokens = _write(tmp_path)
    meta = json.loads((idx_dir / "meta.json").read_text())
    meta["n_rows"] = int(tokens.size) + 1
    (idx_dir / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="mismatch"):
        Store.open(idx_dir, tok_dir)


def test_missing_meta_key_fails(tmp_path):
    tok_dir, idx_dir, _ = _write(tmp_path)
    meta = json.loads((idx_dir / "meta.json").read_text())
    del meta["sae"]
    (idx_dir / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="sae"):
        Store.open(idx_dir, tok_dir)
