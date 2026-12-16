"""CPU-only checks for source derivation, composition and ablation."""

from dataclasses import FrozenInstanceError
from hashlib import sha256
from itertools import permutations

import pytest

from inferrsi.harness.manager.variants import combine, derive

BASE = b"load()\r\nstep()\r\nreduce()\r\nreturn x"


def test_snapshot_preserves_bytes_and_detects_changed_files():
    seed = derive("seed", BASE)
    assert seed.source == BASE
    assert seed.base_sha256 == seed.sha256 == sha256(BASE).hexdigest()
    with pytest.raises(FrozenInstanceError):
        seed.source = b"other"
    changed = BASE.replace(b"step", b"fast")
    saved = derive("child", BASE, changed, expected_base_sha256=seed.base_sha256)
    assert saved.sha256 == sha256(changed).hexdigest()
    assert saved == derive("child", BASE, changed, expected_sha256=saved.sha256)
    with pytest.raises(ValueError, match="Base"):
        derive("child", BASE + b"\n", changed, expected_base_sha256=seed.sha256)
    with pytest.raises(ValueError, match="Candidate"):
        derive("child", BASE, changed + b"\n", expected_sha256=saved.sha256)


def test_merge_and_omit_one_keep_the_common_base_independent_of_input_order():
    edits = [
        derive("a", BASE, b"setup()\r\n" + BASE),
        derive("b", BASE, BASE.replace(b"step()", b"fast()")),
        derive("c", BASE, BASE.replace(b"reduce()\r\n", b"")),
    ]
    expected = {
        "all": b"setup()\r\nload()\r\nfast()\r\nreturn x",
        "minus-a": b"load()\r\nfast()\r\nreturn x",
        "minus-b": b"setup()\r\nload()\r\nstep()\r\nreturn x",
        "minus-c": b"setup()\r\nload()\r\nfast()\r\nreduce()\r\nreturn x",
    }
    for order in permutations(edits):
        panel = combine(BASE, iter(order))
        assert list(panel) == list(expected)
        for name, result in panel.items():
            assert result.source == expected[name]
            assert result.sha256 == sha256(result.source).hexdigest()
            assert result.base_sha256 == sha256(BASE).hexdigest()
            assert result.parents == tuple(
                (part.name, part.sha256) for part in edits if name != f"minus-{part.name}"
            )
    assert list(combine(BASE, edits, leave_one_out=False)) == ["all"]
    single = combine(BASE, edits[:1])
    assert single["minus-a"].source == BASE and not single["minus-a"].parents


def test_identical_import_survives_omitting_either_owner():
    prefix = b"import math\r\n"
    one = derive("one", BASE, prefix + BASE.replace(b"step", b"fuse"))
    two = derive("two", BASE, prefix + BASE.replace(b"reduce", b"sum"))
    panel = combine(BASE, [one, two])
    assert panel["all"].source == prefix + BASE.replace(b"reduce", b"sum").replace(b"step", b"fuse")
    assert panel["minus-one"].source == two.source
    assert panel["minus-two"].source == one.source


def test_adjacent_replacements_on_repeated_lines_keep_their_own_positions():
    base = b"noop()\n" * 3
    one = derive("one", base, b"x()\nnoop()\nnoop()\n")
    two = derive("two", base, b"noop()\ny()\nnoop()\n")
    assert combine(base, [one, two])["all"].source == b"x()\ny()\nnoop()\n"


@pytest.mark.parametrize(
    ("base", "a", "b"),
    [
        (b"x\ny\n", b"X\ny\n", b"z\ny\n"),
        (b"x\ny\n", b"x\na\ny\n", b"x\nb\ny\n"),
        (b"x\ny\n", b"y\n", b"z\ny\n"),
        (b"x\ny\nz\n", b"x\n", b"x\ny\nnew\nz\n"),
        (b"x\n", b"x", b"x\ny\n"),
        (b"x\nx\nx\n", b"x\nx\n", b"x\ny\nx\n"),
    ],
)
def test_conflict_never_yields_a_partial_panel(base, a, b):
    with pytest.raises(ValueError, match="Conflicting"):
        combine(base, [derive("one", base, a), derive("two", base, b)])


def test_rejects_mixed_bases_duplicate_inputs_and_empty_experiments():
    first = derive("one", BASE, b"first")
    second = derive("two", BASE, b"second")
    fork = derive("fork", first.source, b"third")
    with pytest.raises(ValueError, match="supplied base"):
        combine(BASE, [second, fork])
    with pytest.raises(ValueError, match="Duplicate variant names"):
        combine(BASE, [first, derive("ONE", BASE, b"new")])
    with pytest.raises(ValueError, match="Duplicate or unmodified"):
        combine(BASE, [first, derive("other", BASE, b"first")])
    with pytest.raises(ValueError, match="Duplicate or unmodified"):
        combine(BASE, [derive("original", BASE)])
    with pytest.raises(ValueError, match="No candidate"):
        combine(BASE, [])


@pytest.mark.parametrize("name", ["", "../file", ".", "..", "/tmp", "dir/child", r"dir\child"])
def test_names_cannot_supply_paths(name):
    with pytest.raises(ValueError, match="variant name"):
        derive(name, BASE)


@pytest.mark.parametrize("source", [bytearray(BASE), b"nul\0", b"\xff"])
def test_binary_or_mutable_edits_fail(source):
    with pytest.raises(ValueError):
        derive("one", BASE, source)
