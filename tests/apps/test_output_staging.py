"""Publication boundaries for the Apps HTML and intake writers."""

import hashlib
import os
import secrets
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from inferrsi.apps.cli.task_intake import write_record
from inferrsi.apps.views.dashboard import _write_view_document, write_dashboard

_DASHBOARD = "InferRSI dashboard"
_HTML = '<meta name="generator" content="InferRSI dashboard">\n'
_WINDOWS = pytest.mark.skipif(os.name != "nt", reason="Win32 path limits and aliases")


def _units(path):
    return len(os.path.abspath(path).encode("utf-16-le", "surrogatepass")) // 2


def _directory(root, units, *, supplementary=False):
    start = "p\U0001f600" if supplementary else "p"
    path = root / (start + "x" * (units - _units(root / start)))
    assert _units(path) == units
    if units > 247:
        Path("\\\\?\\" + str(path.absolute())).mkdir()
    else:
        path.mkdir()
    return path


@_WINDOWS
@pytest.mark.parametrize("length,relative", [(235, False), (236, False), (236, True), (247, True)])
def test_staging_at_windows_path_boundary(tmp_path, monkeypatch, length, relative):
    monkeypatch.chdir(tmp_path)
    root = _directory(Path() if relative else tmp_path, length, supplementary=relative)
    (tmp_path / "campaign.json").write_text('{"campaign_id":"sample"}')
    html = root / "d.html"
    record = root / "intake.json"
    html.write_text(_HTML + "old")
    record.write_bytes(b"old")
    replace = os.replace
    staged = []

    def publish(source, target):
        stage = Path(source)
        assert stage.parent.samefile(root)
        if length == 235:
            assert _units(stage) == 259 and stage.suffix == ".tmp"
        else:
            assert str(stage).startswith("\\\\?\\")
            assert len(stage.stem) == 8 and stage.suffix == ".tmp"
        staged.append(target)
        replace(source, target)

    monkeypatch.setattr(os, "replace", publish)
    assert write_dashboard(tmp_path, html) == html.resolve()
    assert "InferRSI dashboard" in html.read_text(encoding="utf-8")
    digest = write_record(record, {"task": "推理"})
    assert record.read_bytes() == '{\n  "task": "推理"\n}\n'.encode()
    assert digest == hashlib.sha256(record.read_bytes()).hexdigest()
    assert staged == [html, record]
    assert set(root.iterdir()) == {html, record}


@pytest.mark.parametrize("short,intake,leaf", [
    (False, False, ".dashboard-abc12345.tmp"),
    pytest.param(False, False, ".DASHBOARD-ABC12345.TMP", marks=_WINDOWS),
    pytest.param(False, False, ".DASHBOARD-ABC12345.TMP. ", marks=_WINDOWS),
    pytest.param(True, False, "ABC12345.TMP", marks=_WINDOWS),
    pytest.param(True, True, "ABC12345.TMP", marks=_WINDOWS),
])
def test_exclude_target_and_retry_occupied_sibling(tmp_path, monkeypatch, short, intake, leaf):
    root = _directory(tmp_path, 246) if short else tmp_path
    target = root / leaf
    sibling = root / ("def67890.tmp" if short else ".dashboard_def67890.tmp")
    sibling.write_bytes(b"keep")
    if short:
        tokens = iter("abc12345def67890febc5678")
        monkeypatch.setattr(secrets, "choice", lambda _: next(tokens))
    else:
        monkeypatch.setattr(tempfile, "_name_sequence", iter(["def67890", "febc5678"]))
    replace = os.replace

    def publish(source, destination):
        assert not os.path.lexists(target)
        assert Path(source).name == ("febc5678.tmp" if short else ".dashboard_febc5678.tmp")
        if os.name != "nt":
            assert stat.S_IMODE(Path(source).stat().st_mode) == 0o600
        replace(source, destination)

    monkeypatch.setattr(os, "replace", publish)
    if intake:
        write_record(target, {"task": "new"})
    else:
        _write_view_document(target, _HTML, generator=_DASHBOARD)
    assert target.is_file() and sibling.read_bytes() == b"keep"
    assert set(root.iterdir()) == {root / leaf.rstrip(" ."), sibling}


@_WINDOWS
@pytest.mark.parametrize("intake", [False, True])
def test_one_unit_staging_budget(tmp_path, monkeypatch, intake):
    root = _directory(tmp_path, 257)
    target = root / "x"
    target.write_bytes(b"writable")
    target.unlink()
    occupied = "0123456789abcdefghijklmnopqrstuvwy_"
    for name in occupied:
        (root / name).write_bytes(b"keep")
    if intake:
        digest = write_record(target, {"task": "推理"})
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
    else:
        _write_view_document(target, _HTML, generator=_DASHBOARD)
        assert target.read_text() == _HTML
    assert all((root / name).read_bytes() == b"keep" for name in occupied)
    # The enumeration wildcard needs more room than either ordinary file path.
    assert {p.name for p in Path("\\\\?\\" + str(root)).iterdir()} == set(occupied + "x")


@_WINDOWS
def test_do_not_generate_a_long_stage_with_the_target_as_its_short_alias(tmp_path, monkeypatch):
    target = tmp_path / "DASHBO~1.TMP"
    replace = os.replace

    def publish(source, destination):
        assert not os.path.lexists(target)
        assert len(Path(source).stem) == 8 and "~" not in Path(source).name
        replace(source, destination)

    monkeypatch.setattr(os, "replace", publish)
    _write_view_document(target, _HTML, generator=_DASHBOARD)
    assert target.read_text() == _HTML


@pytest.mark.parametrize("intake", [False, True])
def test_output_parent_cannot_be_a_file(tmp_path, intake):
    parent = tmp_path / "occupied"
    parent.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        if intake:
            write_record(parent / "intake.json", {})
        else:
            _write_view_document(parent / "d.html", _HTML, generator=_DASHBOARD)
    assert parent.read_bytes() == b"keep"


@pytest.mark.parametrize("intake", [False, True])
@pytest.mark.parametrize("failure", ["write", "replace", "replace_and_cleanup"])
def test_staging_failure_preserves_existing_output(tmp_path, monkeypatch, intake, failure):
    root = _directory(tmp_path, 247) if os.name == "nt" else tmp_path
    target = root / ("intake.json" if intake else "d.html")
    old = b"old record" if intake else _HTML.encode() + b"old dashboard"
    target.write_bytes(old)
    fdopen = os.fdopen

    def fail(*args):
        raise OSError("injected failure")

    def broken_stream(*args, **kwargs):
        stream = fdopen(*args, **kwargs)
        write = stream.write

        def partial(data):
            write(data[:1])
            fail()

        stream.write = partial
        return stream

    if failure == "write":
        monkeypatch.setattr(os, "fdopen", broken_stream)
    else:
        monkeypatch.setattr(os, "replace", fail)
    if failure == "replace_and_cleanup":
        unlink = Path.unlink

        def fail_after_unlink(path, **kwargs):
            unlink(path, **kwargs)
            raise PermissionError("cleanup error")

        monkeypatch.setattr(Path, "unlink", fail_after_unlink)
    with pytest.raises(OSError, match="injected failure"):
        if intake:
            write_record(target, {"task": "new"})
        else:
            _write_view_document(target, _HTML, generator=_DASHBOARD)
    assert target.read_bytes() == old
    assert list(root.iterdir()) == [target]


@pytest.mark.parametrize("generator", [
    _DASHBOARD, "InferRSI fixed attempt Dashboard", "InferRSI fixed attempt report",
])
def test_only_replace_matching_document_type(tmp_path, generator):
    output = tmp_path / "d.html"
    old = f'<meta name="generator" content="{generator}">'
    output.write_text(old)
    other = _DASHBOARD if generator != _DASHBOARD else "InferRSI fixed attempt report"
    with pytest.raises(ValueError, match="non-dashboard"):
        _write_view_document(output, "bad", generator=other)
    assert output.read_text() == old
    _write_view_document(output, old + "new", generator=generator)
    assert output.read_text() == old + "new"


def test_reject_dangling_output_link(tmp_path):
    link = tmp_path / "d.html"
    try:
        link.symlink_to("absent")
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege unavailable")
        raise
    with pytest.raises(ValueError, match="symbolic link"):
        _write_view_document(link, _HTML, generator=_DASHBOARD)
    assert link.is_symlink() and list(tmp_path.iterdir()) == [link]


_RACER = """
import sys
from pathlib import Path

from inferrsi.apps.cli.task_intake import write_record

try:
    print(write_record(Path(sys.argv[1]), {"writer": "B"}))
except PermissionError as exc:
    if exc.winerror != 5 or exc.filename2 != sys.argv[1]:
        raise
    print("busy")
"""


@_WINDOWS
@pytest.mark.parametrize("intake", [False, True])
@pytest.mark.parametrize("depth", [236, 257])
def test_active_stage_cannot_be_replaced_by_another_writer(tmp_path, monkeypatch, intake, depth):
    root = _directory(tmp_path, depth)
    target = root / ("intake.json" if depth == 236 else "x")
    replace = os.replace
    results = []
    expected = b'{\n  "writer": "B"\n}\n'

    def publish(source, destination):
        assert destination == target
        alias = root / Path(source).name.upper()
        if depth == 257:
            alias = Path("\\\\?\\" + str(alias))
        else:
            assert _units(alias) < 260
        contender = subprocess.run(
            [sys.executable, "-c", _RACER, str(alias)], check=True,
            cwd=Path(__file__).resolve().parents[2] / "src",
            text=True, capture_output=True, timeout=30,
        )
        replace(source, destination)
        assert target.read_bytes()
        monkeypatch.setattr(os, "replace", replace)
        assert not alias.exists()
        assert write_record(alias, {"writer": "B"}) == hashlib.sha256(expected).hexdigest()
        results.append((alias, contender.stdout.strip()))

    monkeypatch.setattr(os, "replace", publish)
    if intake:
        digest = write_record(target, {"writer": "A"})
        assert target.read_bytes() == b'{\n  "writer": "A"\n}\n'
        assert digest == hashlib.sha256(target.read_bytes()).hexdigest()
    else:
        _write_view_document(target, _HTML, generator=_DASHBOARD)
        assert target.read_text() == _HTML
    alias, status = results.pop()
    assert status == "busy"
    assert alias.read_bytes() == expected


@_WINDOWS
def test_long_intake_name_does_not_overflow_component_limit(tmp_path):
    target = Path("\\\\?\\" + str(tmp_path)) / ("x" * 255)
    digest = write_record(target, {"task": "new"})
    assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
    assert list(target.parent.iterdir()) == [target]


@_WINDOWS
def test_descriptor_conversion_error_discards_stage(tmp_path, monkeypatch):
    import msvcrt

    root = _directory(tmp_path, 247)

    def fail(*args):
        raise OSError("cannot convert descriptor")

    monkeypatch.setattr(msvcrt, "open_osfhandle", fail)
    with pytest.raises(OSError, match="cannot convert descriptor"):
        write_record(root / "intake.json", {})
    assert not list(root.iterdir())


@_WINDOWS
@pytest.mark.parametrize("published", [False, True])
def test_cleanup_leaves_reused_name_alone(tmp_path, monkeypatch, published):
    root = _directory(tmp_path, 257)
    target = root / "x"
    moved = []
    replace = os.replace

    def fail_after_move(source, destination):
        replace(source, destination if published else root / "y")
        source.write_bytes(b"written by B")
        moved.append(source)
        raise OSError("injected")

    monkeypatch.setattr(os, "replace", fail_after_move)
    with pytest.raises(OSError, match="injected"):
        write_record(target, {"task": "A"})
    assert moved.pop().read_bytes() == b"written by B"
    assert target.exists() == published
    assert (root / "y").exists() != published
