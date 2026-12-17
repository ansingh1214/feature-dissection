#!/usr/bin/env python3
"""Swiss-Prot annotations -> labelled regions over the token shards.

Reads the Swiss-Prot feature table, parses each annotation's residue range,
and writes one region file per token shard: (protein, start, end, symbol). A
symbol is named "<column>_<note>", plus "<column>_any" for every annotated
range in a categorical column. Columns without notes produce one
"<column>_binary" symbol. Disulfide bonds record each endpoint separately.

Only subcategories with at least --min-instances occurrences become symbols.

Output: <out-dir>/regions_NNNN.npz (doc_idx, start, end, sym)
        + symbols.json + meta.json

Usage:
  python scripts/protein/make_regions.py --tsv <tsv> --shards-dir <toks> \\
      --out-dir <regions>
  python scripts/protein/make_regions.py --tsv <tsv> --shards-dir <toks> \\
      --out-dir <regions> --min-instances 20
"""
import argparse
import csv
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from feature_dissection.provenance import log_provenance
from feature_dissection.store import shard_paths

csv.field_size_limit(1 << 30)

# (column, feature-table keyword, the qualifier holding the note)
CATEGORICAL = [
    ("Active site", "ACT_SITE", "note"),
    ("Binding site", "BINDING", "ligand"),
    ("Cofactor", "COFACTOR", "Name"),
    ("Glycosylation", "CARBOHYD", "note"),
    ("Modified residue", "MOD_RES", "note"),
    ("Transit peptide", "TRANSIT", "note"),
    ("Compositional bias", "COMPBIAS", "note"),
    ("Domain [FT]", "DOMAIN", "note"),
    ("Region", "REGION", "note"),
    ("Zinc finger", "ZN_FING", "note"),
    ("Motif", "MOTIF", "note"),
    ("Signal peptide", "SIGNAL", "note"),
    ("DNA binding", "DNA_BIND", "note"),
    ("Repeat", "REPEAT", "note"),
    ("Site", "SITE", "note"),
]
BINARY = [
    ("Turn", "TURN"),
    ("Helix", "HELIX"),
    ("Beta strand", "STRAND"),
    ("Coiled coil", "COILED"),
    ("Lipidation", "LIPID"),
    ("Non-standard residue", "NON_STD"),
    ("Transmembrane", "TRANSMEM"),
    ("Intramembrane", "INTRAMEM"),
]
ENDPOINTS = [("Disulfide bond", "DISULFID")]

_QUALIFIER = {}


def parse_args():
    p = argparse.ArgumentParser(description="Swiss-Prot annotations -> regions")
    p.add_argument("--tsv", required=True)
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--min-instances", type=int, default=20,
                   help="minimum occurrences for a note to become a symbol")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def qualifier_re(name):
    """Compiled matcher for a /name="value" qualifier."""
    if name not in _QUALIFIER:
        _QUALIFIER[name] = re.compile(r'/%s="([^"]+)"' % name)
    return _QUALIFIER[name]


def parse_range(text, length):
    """Residue range of a position string, as a half-open (start, end) pair.

    Handles "12", "12..40", and the uncertainty markers "<" and ">". Returns
    None for ranges that are unknown, cross-entry, or fall outside the
    sequence.
    """
    if ":" in text or "?" in text:
        return None
    try:
        if ".." in text:
            lo, hi = text.split("..")
            start = max(int(lo.strip("<")) - 1, 0)
            end = min(int(hi.strip(">")), length)
        else:
            start = int(text) - 1
            end = start + 1
    except ValueError:
        return None
    return (start, end) if 0 <= start < end <= length else None


def parse_note(entry, qualifier):
    """Extract the note from one feature-table entry, or None.

    Falls back to the other qualifiers that Swiss-Prot uses for a name, and
    truncates at the first semicolon.
    """
    m = qualifier_re(qualifier).search(entry)
    if not m:
        for other in ("note", "ligand", "Name"):
            m = qualifier_re(other).search(entry)
            if m:
                break
    if not m:
        return None
    note = m.group(1)
    cut = note.find(";")
    return note[:cut] if cut >= 0 else note


def entries_of(cell, keyword):
    """Feature-table entries from one column's cell."""
    if not cell:
        return []
    return cell.split("%s " % keyword)[1:]


def read_shard_index(shards_dir):
    """Accession -> (shard, protein index in that shard, residue count)."""
    manifest = json.loads((Path(shards_dir) / "manifest.json").read_text())
    index = {}
    for s, path in enumerate(shard_paths(shards_dir, manifest["n_shards"])):
        d = np.load(path)
        bounds = d["boundaries"]
        for j, acc in enumerate(d["accessions"]):
            index[str(acc)] = (s, j, int(bounds[j, 1] - bounds[j, 0]))
    return index, manifest["n_shards"]


def rows_of(tsv, wanted):
    """Yield (accession, row dict) for the accessions in the corpus."""
    with open(tsv, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            acc = row.get("Entry")
            if acc in wanted:
                yield acc, row


def count_notes(tsv, index):
    """Occurrences of each "<column>_<note>" across the corpus."""
    counts = Counter()
    for acc, row in rows_of(tsv, index):
        length = index[acc][2]
        for column, keyword, qualifier in CATEGORICAL:
            for entry in entries_of(row.get(column), keyword):
                if parse_range(entry.split(";")[0], length) is None:
                    continue
                note = parse_note(entry, qualifier)
                if note:
                    counts["%s_%s" % (column, note)] += 1
    return counts


def build_symbols(counts, min_instances):
    """Symbol name -> id, in a stable order: categorical, binary, endpoints."""
    names = sorted(n for n, c in counts.items() if c >= min_instances)
    names += ["%s_any" % column for column, _, _ in CATEGORICAL]
    names += ["%s_binary" % column for column, _ in BINARY]
    names += ["%s_binary" % column for column, _ in ENDPOINTS]
    names = sorted(set(names))
    return {name: i for i, name in enumerate(names)}


def regions_of(row, length, symbols):
    """(start, end, symbol id) triples for one protein's annotations."""
    out = []
    for column, keyword, qualifier in CATEGORICAL:
        any_id = symbols["%s_any" % column]
        for entry in entries_of(row.get(column), keyword):
            region = parse_range(entry.split(";")[0], length)
            if region is None:
                continue
            out.append((region[0], region[1], any_id))
            note = parse_note(entry, qualifier)
            sid = symbols.get("%s_%s" % (column, note)) if note else None
            if sid is not None:
                out.append((region[0], region[1], sid))
    for column, keyword in BINARY:
        sid = symbols["%s_binary" % column]
        for entry in entries_of(row.get(column), keyword):
            region = parse_range(entry.split(";")[0], length)
            if region is not None:
                out.append((region[0], region[1], sid))
    for column, keyword in ENDPOINTS:
        sid = symbols["%s_binary" % column]
        for entry in entries_of(row.get(column), keyword):
            text = entry.split(";")[0]
            if ".." not in text:
                continue
            for half in text.split(".."):
                region = parse_range(half, length)
                if region is not None:
                    out.append((region[0], region[1], sid))
    return out


def write_regions(out_dir, shard, rows):
    """One shard's region file; rows are (doc_idx, start, end, sym) tuples."""
    a = np.asarray(rows, dtype=np.int64) if rows else np.zeros((0, 4), np.int64)
    np.savez(Path(out_dir) / ("regions_%04d.npz" % shard),
             doc_idx=a[:, 0].astype(np.int32), start=a[:, 1].astype(np.int32),
             end=a[:, 2].astype(np.int32), sym=a[:, 3].astype(np.int16))
    return len(rows)


def main():
    start = datetime.now(timezone.utc)
    t0 = time.time()
    args = parse_args()
    out_dir = Path(args.out_dir)
    if (out_dir / "meta.json").exists() and not args.force:
        print("[SKIP] %s complete (use --force)" % out_dir)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Indexing %s..." % args.shards_dir)
    index, n_shards = read_shard_index(args.shards_dir)
    print("  %d proteins over %d shards" % (len(index), n_shards))

    print("Pass 1: counting notes...")
    counts = count_notes(args.tsv, index)
    symbols = build_symbols(counts, args.min_instances)
    print("  %d distinct notes, %d symbols at >= %d instances"
          % (len(counts), len(symbols), args.min_instances))
    if len(symbols) > np.iinfo(np.int16).max:
        raise SystemExit("symbol ids exceed int16; widen the region dtype")

    print("Pass 2: writing regions...")
    per_shard = [[] for _ in range(n_shards)]
    n_prot = 0
    for acc, row in rows_of(args.tsv, index):
        shard, doc_idx, length = index[acc]
        for s, e, sid in regions_of(row, length, symbols):
            per_shard[shard].append((doc_idx, s, e, sid))
        n_prot += 1

    total = sum(write_regions(out_dir, s, per_shard[s]) for s in range(n_shards))
    (out_dir / "symbols.json").write_text(json.dumps(dict(
        symbols=[name for name, _ in sorted(symbols.items(),
                                            key=lambda kv: kv[1])])))
    meta = dict(source=str(args.tsv), n_shards=n_shards, n_symbols=len(symbols),
                n_regions=total, n_proteins=n_prot,
                min_instances=args.min_instances,
                n_notes_seen=len(counts))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print("\n  %d regions over %d proteins, %d symbols, wall %.0fs"
          % (total, n_prot, len(symbols), time.time() - t0))
    log_provenance(
        script_name="make_regions_protein", args=args,
        inputs={"tsv": str(args.tsv), "shards_dir": str(args.shards_dir)},
        outputs={"out_dir": str(out_dir)},
        summary=("%d regions, %d symbols, %d proteins"
                 % (total, len(symbols), n_prot)),
        extra=meta, start_time=start)


if __name__ == "__main__":
    main()
