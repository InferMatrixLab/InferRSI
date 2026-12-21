"""Git object parity and rejected input for the single-candidate seal."""

import os
import shutil
import subprocess
import tempfile
from io import BytesIO

import pytest

from inferrsi.harness.executor import _service_snapshot_git
from inferrsi.harness.executor._service_snapshot_git import seal_candidate
from inferrsi.harness.executor._snapshot_git import SnapshotChanged, import_snapshots
from inferrsi.harness.executor.candidates import identity, private_git_environment

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="service sealing uses Git")


@pytest.mark.parametrize("single_file", [False, True], ids=["tree", "file"])
def test_streamed_candidate_has_the_same_git_objects(tmp_path, monkeypatch, single_file):
    binary = b"snapshot\0\n" * (256 * 1024)
    if single_file:
        source = tmp_path / "source.py"
        payload = source
        git_name = "candidate.py"
    else:
        source = tmp_path / "source"
        source.mkdir()
        git_name = "参数.bin"
        payload = source / git_name
        (source / "empty").touch()
    payload.write_bytes(binary)
    payload.chmod(0o755)
    snapshot_id = identity(source)
    previous = import_snapshots(tmp_path / "spooled.git", (("candidate", source, snapshot_id),))
    repo = tmp_path / "streamed.git"

    def verify_no_spool(*args, **kwargs):
        pytest.fail("The streaming Git import staged its input in a temporary file")

    monkeypatch.setattr(tempfile, "TemporaryFile", verify_no_spool)
    assert seal_candidate(repo, source, snapshot_id) == previous
    _assert_published_candidate(repo, previous, git_name, binary)


def _assert_published_candidate(repo, expected, git_name, binary):
    assert len(list((repo / "objects" / "pack").glob("*.pack"))) == 1
    git = ["git", "-C", str(repo)]
    env = private_git_environment()
    published = subprocess.check_output(
        [*git, "rev-parse", "refs/heads/candidate"], env=env, text=True,
    ).strip()
    assert published == expected
    content = subprocess.check_output(
        [*git, "cat-file", "blob", f"{published}:{git_name}"], env=env,
    )
    assert content == binary


@pytest.mark.parametrize("service", [False, True], ids=["ordinary", "service"])
def test_snapshot_round_trip_with_long_pack_paths(tmp_path, service, monkeypatch):
    # Restoring an empty variable via putenv deletes it on Windows.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.longpaths")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "false")
    binary = b"value = 42\n"
    payload = tmp_path / "source" / "candidate.py"
    payload.parent.mkdir()
    payload.write_bytes(binary)
    source = payload.parent if service else payload
    snapshot_id = identity(source)

    def snapshot(repo):
        if service:
            return seal_candidate(repo, source, snapshot_id)
        return import_snapshots(repo, (("candidate", source, snapshot_id),))

    # Git's SHA-1 pack .keep suffix adds 64 characters, crossing MAX_PATH at 196.
    short = tmp_path / "repo".ljust(195 - len(str(tmp_path)) - 1, "x")
    long = short.with_name(short.name + "x")
    expected = snapshot(short)
    _assert_published_candidate(short, expected, payload.name, binary)
    assert snapshot(long) == expected
    _assert_published_candidate(long, expected, payload.name, binary)


def test_streamed_blob_rejects_growth_before_sending_extra_bytes(tmp_path, monkeypatch):
    payload = tmp_path / "candidate.py"
    payload.write_bytes(b"before")
    fstat = _service_snapshot_git.fstat

    def grow_after_stat(fd):
        info = fstat(fd)
        with payload.open("ab") as candidate:
            candidate.write(b"after")
        return info

    monkeypatch.setattr(_service_snapshot_git, "fstat", grow_after_stat)
    stream = BytesIO()
    with pytest.raises(SnapshotChanged, match="length changed"):
        _service_snapshot_git._write_candidate_blob(stream, "candidate.py", payload)
    assert stream.getvalue() == b'M 100644 inline "candidate.py"\ndata 6\nbefore'


def test_changed_candidate_cannot_publish_a_git_ref(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    payload = source / "candidate.py"
    payload.write_bytes(b"original\n")
    snapshot_id = identity(source)
    payload.write_bytes(b"modified\n")
    repo = tmp_path / "snapshot.git"

    with pytest.raises(SnapshotChanged, match="retained snapshot"):
        seal_candidate(repo, source, snapshot_id)

    result = subprocess.run(
        ["git", "-C", str(repo), "show-ref", "--verify", "--quiet", "refs/heads/candidate"],
        env=private_git_environment(),
        check=False,
    )
    assert result.returncode == 1
