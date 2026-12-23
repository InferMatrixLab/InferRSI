"""Path and side-effect boundaries of the offline report entry point."""

import gzip
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps.workflows import omni_report
from inferrsi.benchmark.omni_http.offline import MAX_BYTES


def test_one_local_file_no_sidecars_and_no_untrusted_text(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = b' { "completed_requests": 2, "error": "private-content" }\n'
    path = Path("private-name.json")
    path.write_bytes(data)
    report = omni_report.read_omni_report(path.name)
    assert report.digest == hashlib.sha256(data).hexdigest()
    assert report.observations[0].value == 2
    assert "private" not in json.dumps(report.to_dict())
    assert list(Path(".").iterdir()) == [path]
    assert path.read_bytes() == data


@pytest.mark.parametrize("payload", [
    b"{}\n{}", pytest.param(gzip.compress(b"{}", mtime=0), id="gzip"), b'{"private":NaN}',
])
def test_no_implicit_decompression_or_extra_documents(tmp_path, payload):
    path = tmp_path / "private"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="^invalid_report$"):
        omni_report.read_omni_report(path)


def test_budget_covers_entire_file(tmp_path):
    path = tmp_path / "report"
    path.write_bytes(b"{}" + b" " * (MAX_BYTES - 2))
    assert omni_report.read_omni_report(path).uninterpreted["root"] == 0
    with path.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="^unreadable_report$"):
        omni_report.read_omni_report(path)


def test_reject_directory_missing_path_parent_traversal_and_hard_link(tmp_path):
    path = tmp_path / "private"
    path.write_bytes(b"{}")
    child = tmp_path / "child"
    child.mkdir()
    for unsafe in (child, tmp_path / "missing", child / ".." / path.name):
        with pytest.raises(ValueError, match="^unreadable_report$"):
            omni_report.read_omni_report(unsafe)
    alias = tmp_path / "alias"
    alias.hardlink_to(path)
    with pytest.raises(ValueError, match="^unreadable_report$"):
        omni_report.read_omni_report(alias)


def test_relative_path_rejects_linked_ancestor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = tmp_path / "real"
    (parent / "nested").mkdir(parents=True)
    (parent / "nested" / "summary.json").write_bytes(b"{}")
    alias = tmp_path / "alias"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(parent), str(alias))
    else:
        alias.symlink_to(parent, target_is_directory=True)
    try:
        omni_report.read_omni_report(Path("real/nested/summary.json"))
        with pytest.raises(ValueError, match="^unreadable_report$"):
            omni_report.read_omni_report(Path("alias/nested/summary.json"))
    finally:
        if os.name == "nt":
            alias.rmdir()
        else:
            alias.unlink()


@pytest.mark.skipif(os.name == "nt", reason="POSIX file types")
def test_no_follow_at_any_level_or_blocking_fifo_read(tmp_path):
    path = tmp_path / "report"
    path.write_bytes(b"{}")
    link = tmp_path / "link"
    link.symlink_to(path)
    directory = tmp_path / "dir"
    directory.symlink_to(tmp_path, target_is_directory=True)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    for unsafe in (link, directory / "report", fifo, os.devnull):
        with pytest.raises(ValueError, match="^unreadable_report$"):
            omni_report.read_omni_report(unsafe)


@pytest.mark.skipif(os.name != "nt", reason="Windows reparse points and path namespaces")
def test_no_junction_or_special_windows_path(tmp_path):
    import _winapi

    parent = tmp_path / "original"
    parent.mkdir()
    (parent / "report").write_bytes(b"{}")
    junction = tmp_path / "junction"
    _winapi.CreateJunction(str(parent), str(junction))
    try:
        for unsafe in (junction / "report", "NUL", r"\\.\NUL", "report:other", "C:report"):
            with pytest.raises(ValueError, match="^unreadable_report$"):
                omni_report.read_omni_report(unsafe)
    finally:
        junction.rmdir()


@pytest.mark.parametrize("change", ["identity", "metadata"])
def test_recheck_after_read_precedes_decoding(tmp_path, monkeypatch, change):
    path = tmp_path / "report"
    path.write_bytes(b"{}")
    original = os.stat
    accesses = 0

    def simulate_change(name, **kwargs):
        nonlocal accesses
        info = original(name, **kwargs)
        if Path(name).name == path.name:
            accesses += 1
            if accesses == 2:
                fields = {key: getattr(info, key) for key in dir(info) if key.startswith("st_")}
                fields["st_ino" if change == "identity" else "st_size"] += 1
                return SimpleNamespace(**fields)
        return info

    with monkeypatch.context() as patch:
        patch.setattr(omni_report.os, "stat", simulate_change)
        patch.setattr(omni_report, "interpret_omni_report", lambda *_a, **_kw: pytest.fail())
        with pytest.raises(ValueError, match="^unreadable_report$"):
            omni_report.read_omni_report(path)
    assert accesses == 2
