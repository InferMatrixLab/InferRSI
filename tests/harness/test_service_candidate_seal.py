"""Git object parity and rejected input for the single-candidate seal."""

import shutil
import subprocess
import tempfile

import pytest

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

    temporary_file = tempfile.TemporaryFile

    def verify_no_spool(*args, **kwargs):
        if kwargs.get("dir") == repo:
            pytest.fail("The Git import staged its input in the candidate repository")
        return temporary_file(*args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryFile", verify_no_spool)
    assert seal_candidate(repo, source, snapshot_id) == previous
    content = subprocess.check_output(
        ["git", "-C", str(repo), "cat-file", "blob", f"{previous}:{git_name}"],
        env=private_git_environment(),
    )
    assert content == binary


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
