"""Annotations on a merged toy census: open, show, literals, search, records."""
import pytest

from feature_dissection.annotations import Annotations
from test_annotate import ARGS, _merge, _run
from test_fallback import _write_toy_two


def _open(tmp_path):
    """Feature 0 fires after t7; feature 1 fires at random positions."""
    _write_toy_two(tmp_path)
    assert _run(tmp_path, ARGS).returncode == 0
    assert _merge(tmp_path).returncode == 0
    return Annotations.open(tmp_path / "census")


def test_open_show_literals(tmp_path):
    a = _open(tmp_path)
    assert len(a) == 2 and a.column("status").tolist() == ["ok", "ok"]
    assert a.column("test_f1")[0] == 1.0

    rec = a[0]
    assert rec["feature"] == 0 and rec["fit"]["solver"] == "activeset"
    threshold = -(rec["bias"] + rec["off"])
    (offset, name, weight), = a.literals(0)
    assert (offset, name) == (-1, "t7")
    assert weight == pytest.approx(rec["weights"][0] / threshold)
    assert a.show(0) == "f0  F1 1.000  t7@-1 2.00"

    assert a[1]["screen"] == "marginal"
    assert a.show(1).endswith("fires on every token")
    with pytest.raises(KeyError):
        a.show(2)


def test_search(tmp_path):
    a = _open(tmp_path)
    hits = a.search("t7")
    assert list(hits) == [0]
    assert repr(hits).splitlines() == [
        "== t7 (1 of 1 features, F1 >= 0.30) ==",
        "  f0  F1 1.000  t7@-1 2.00"]
    assert repr(a.search("t7", min_f1=0)).startswith("== t7 (1 features) ==")
    assert list(a.search("t7", "t8")) == []
    miss = a.search("nope")
    assert list(miss) == [] and "not a single token" in repr(miss)
