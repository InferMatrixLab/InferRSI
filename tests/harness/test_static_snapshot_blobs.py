import hashlib
import os
import subprocess
import sys
import tracemalloc
from contextlib import closing

import pytest

from inferrsi.harness.evaluator._act_base import l0_snapshot as snapshot

OID = "a" * 40


@pytest.fixture
def git_children(monkeypatch):
    original = subprocess.Popen
    children = []

    def track(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(snapshot.subprocess, "Popen", track)
    return children


def _blob(repo, content):
    return snapshot.git(repo, "hash-object", "-w", "--stdin", stdin=content).decode().strip()


def _assert_reaped(child):
    assert child.poll() is not None
    assert child.stdin.closed
    assert child.stdout.closed


@pytest.mark.parametrize("object_format", ["sha1", "sha256"])
def test_batch_preserves_blob_bytes_and_deduplicates_in_request_order(
    tmp_path, git_children, object_format,
):
    snapshot.git(tmp_path, "init", "--quiet", "--bare", f"--object-format={object_format}")
    empty = _blob(tmp_path, b"")
    binary = b"body\n\x00\xff\n"
    nonempty = _blob(tmp_path, binary)

    git_children.clear()
    assert list(snapshot.blobs(tmp_path, [nonempty, empty, nonempty])) == [
        (nonempty, binary), (empty, b""),
    ]
    (child,) = git_children
    _assert_reaped(child)
    assert child.returncode == 0


def test_empty_batch_does_not_start_git(tmp_path, git_children):
    assert list(snapshot.blobs(tmp_path, [])) == []
    assert git_children == []


@pytest.mark.parametrize(("response", "status", "message"), [
    (b"", 9, "无法读取 Git blob"),
    (f'{"b" * 40} blob 0\n\n'.encode(), 0, "无法读取 Git blob"),
    (f"{OID} tree 0\n\n".encode(), 0, "无法读取 Git blob"),
    (f"{OID} blob -1\n".encode(), 0, "无法读取 Git blob"),
    (f"{OID} blob 5\nx".encode(), 0, "Git blob 不完整"),
    (f"{OID} blob 1\nx".encode(), 0, "Git blob 不完整"),
    (f"{OID} blob 1\nx\ny".encode(), 0, "Git blob 输出包含额外数据"),
    (f"{OID} blob 1\nx\n".encode(), 9, "退出码 9"),
], ids=[
    "early-exit", "wrong-id", "wrong-type", "invalid-size", "truncated-payload",
    "missing-delimiter", "trailing-output", "late-failure",
])
def test_invalid_batch_response_fails_and_reaps_child(
    tmp_path, git_children, monkeypatch, response, status, message,
):
    script = (
        "import sys; sys.stdin.buffer.readline(); "
        "sys.stdout.buffer.write(bytes.fromhex(sys.argv[1])); sys.exit(int(sys.argv[2]))"
    )
    monkeypatch.setattr(
        snapshot, "_git_command",
        lambda *_: [sys.executable, "-c", script, response.hex(), str(status)],
    )
    with pytest.raises(ValueError, match=message):
        list(snapshot.blobs(tmp_path, [OID]))
    (child,) = git_children
    _assert_reaped(child)


def test_closing_iterator_reaps_git_after_first_yield(tmp_path, git_children):
    snapshot.git(tmp_path, "init", "--quiet", "--bare")
    first = _blob(tmp_path, b"first")
    git_children.clear()

    with closing(snapshot.blobs(tmp_path, [first, OID])) as reader:
        assert next(reader) == (first, b"first")
        (child,) = git_children
        assert child.poll() is None
    _assert_reaped(child)


def test_python_source_reader_does_not_buffer_a_whole_batch(tmp_path):
    snapshot.git(tmp_path, "init", "--quiet", "--bare")
    expected = hashlib.sha256()
    entries = []
    blob_size = 256 * 1024
    for index in range(24):
        path = f"source_{index:02}_测试.py"
        content = f"# {index:02}\n".encode().ljust(blob_size, b" ")
        expected.update(os.fsencode(path))
        expected.update(content)
        mode = "100755" if index == 0 else "100644"
        entries.append(f"{mode} blob {_blob(tmp_path, content)}\t".encode()
                       + os.fsencode(path) + b"\0")
    tree = snapshot.git(tmp_path, "mktree", "-z", stdin=b"".join(entries)).decode().strip()

    actual = hashlib.sha256()
    tracemalloc.start()
    try:
        for path, data in snapshot.python_sources(tmp_path, tree, set()):
            actual.update(os.fsencode(path))
            actual.update(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert actual.digest() == expected.digest()
    assert peak <= 4 * blob_size
