"""Offline CLI checks for the source variant and panel entries."""

import json
import sys
from hashlib import sha256
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main


def _run(base, out, *args):
    return main(["benchmarks", "variants", "--base", str(base), "--out", str(out), *args])


def _result(capsys, root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    assert manifest == json.loads(capsys.readouterr().out)
    assert sha256((root / ".base").read_bytes()).hexdigest() == manifest["base_sha256"]
    for section in ("inputs", "variants"):
        for record in manifest[section].values():
            assert sha256((root / record["path"]).read_bytes()).hexdigest() == record["sha256"]
    return manifest


@pytest.fixture
def base(tmp_path):
    source = tmp_path / "original source.py"
    source.write_bytes(b"load()\r\nstep()\r\nreturn x")
    return source


def test_edit_combine_and_ablate_preserve_source_provenance(tmp_path, capsys, base):
    work = tmp_path / "work = one"
    assert _run(base, work, "--new", "fuse", "--new", "pack") == 0
    workspace = _result(capsys, work)
    assert workspace["editable"] and workspace["inputs"] == {}
    fuse = work / "fuse.py"
    pack = work / "pack.py"
    assert fuse.read_bytes() == pack.read_bytes() == base.read_bytes()
    fuse.write_bytes(fuse.read_bytes().replace(b"step", b"fused"))
    pack.write_bytes(pack.read_bytes().replace(b"load", b"packed"))
    panel = tmp_path / "panel"
    assert (
        _run(base, panel, "--edit", f"fuse={fuse}", "--edit", f"pack={pack}", "--leave-one-out")
        == 0
    )
    manifest = _result(capsys, panel)
    assert not manifest["editable"]
    assert all(item["origin"] == "derived" for item in manifest["inputs"].values())
    assert (panel / "all.py").read_bytes() == b"packed()\r\nfused()\r\nreturn x"
    assert (panel / "minus-fuse.py").read_bytes() == pack.read_bytes()
    assert (panel / "minus-pack.py").read_bytes() == fuse.read_bytes()
    assert manifest["variants"]["minus-fuse"]["parents"] == {
        "pack": manifest["inputs"]["pack"]["sha256"]
    }
    assert (panel / "input-fuse.py").read_bytes() == fuse.read_bytes()
    fuse.write_bytes(b"# unrelated edit")
    rerun = tmp_path / "rerun"
    assert _run(base, rerun, "--edit", f"again={panel / 'all.py'}") == 0
    replay = _result(capsys, rerun)
    assert replay["inputs"]["again"]["origin"] == "frozen"
    assert (rerun / "all.py").read_bytes() == (panel / "all.py").read_bytes()


def test_external_inputs_are_declared_and_never_executed(tmp_path, capsys, base):
    edit = tmp_path / "code.py"
    edit.write_bytes(b"raise AssertionError\n")
    (tmp_path / "manifest.json").write_text('{"kind": "external-project"}')
    out = tmp_path / "out"
    assert _run(base, out, "--edit", f"part={edit}") == 0
    record = _result(capsys, out)
    assert record["inputs"]["part"]["origin"] == "declared"
    assert list(record["variants"]) == ["all"]
    with pytest.raises(SystemExit) as error:
        _run(base, out, "--new", "new")
    assert error.value.code == 2
    assert (out / "all.py").read_bytes() == edit.read_bytes()


@pytest.mark.parametrize(
    "tamper", ["base", "saved", "pin", "candidate", "unknown", "ambiguous", "missing"]
)
def test_rejects_stale_or_misbound_variants(tmp_path, capsys, base, tamper):
    work, panel, bad = (tmp_path / name for name in ("work", "panel", "bad"))
    assert _run(base, work, "--new", "one") == 0
    source = work / "one.py"
    source.write_bytes(b"# fresh\n")
    assert _run(base, panel, "--edit", f"one={source}") == 0
    capsys.readouterr()
    if tamper == "base":
        base.write_bytes(b"# different base\n")
    elif tamper == "saved":
        (work / ".base").chmod(0o600)
        (work / ".base").write_bytes(b"# different base\n")
    elif tamper == "pin":
        path = work / "manifest.json"
        obj = json.loads(path.read_bytes())
        obj["base_sha256"] = "a" * 64
        path.chmod(0o600)
        path.write_text(json.dumps(obj))
    elif tamper in ("ambiguous", "missing"):
        path = work / "manifest.json"
        path.chmod(0o600)
        if tamper == "missing":
            path.unlink()
        else:
            path.write_bytes(b'{"editable":false,' + path.read_bytes()[1:])
    elif tamper == "candidate":
        source = panel / "all.py"
        source.chmod(0o600)
        source.write_bytes(b"# stale\n")
    else:
        source = work / "unknown.py"
        source.write_bytes(b"# stale\n")
    with pytest.raises(SystemExit) as error:
        _run(base, bad, "--edit", f"one={source}")
    assert error.value.code == 2
    assert not bad.exists()
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "flags",
    [
        ["--new", "../escape"],
        ["--new", "one", "--new", "ONE"],
        ["--new", "one", "--leave-one-out"],
        ["--edit", "bad"],
    ],
)
def test_invalid_requests_do_not_create_outputs(tmp_path, base, flags):
    out = tmp_path / "bad"
    with pytest.raises(SystemExit) as error:
        _run(base, out, *flags)
    assert error.value.code == 2 and not out.exists()


def test_conflict_stops_before_publishing_any_sources(tmp_path, base, capsys):
    out = tmp_path / "bad"
    for name in ("one", "two"):
        (tmp_path / name).write_text(name)
    with pytest.raises(SystemExit) as error:
        _run(base, out, "--edit", f"a={tmp_path / 'one'}", "--edit", f"b={tmp_path / 'two'}")
    assert error.value.code == 2 and not out.exists()
    assert "Conflicting edits" in capsys.readouterr().err


def test_ab_dispatch_preserves_task_options_and_exit_code(tmp_path, capsys, monkeypatch):
    def run_ab(args):
        assert args.task == "example"
        assert args.candidates == ["a=first file", "b=second"]
        assert args.out == tmp_path
        assert args.evaluation_args == "--mode resident"
        assert args.reverse and args.fresh and args.capacity == 3 and args.timeout == 1.25
        return {"panel": "incomplete"}, 2

    monkeypatch.setitem(
        sys.modules, "inferrsi.apps.workflows.benchmark_ab", SimpleNamespace(run_ab=run_ab)
    )
    assert (
        main(
            [
                "benchmarks",
                "ab",
                "example",
                "--candidate",
                "a=first file",
                "--candidate",
                "b=second",
                "--out",
                str(tmp_path),
                "--evaluation-args",
                "--mode resident",
                "--fresh",
                "--reverse",
                "--capacity",
                "3",
                "--timeout",
                "1.25",
            ]
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out) == {"panel": "incomplete"}
