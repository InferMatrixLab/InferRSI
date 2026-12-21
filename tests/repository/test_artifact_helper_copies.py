"""Every core's copy of the shared file helpers stays the same code with the same bytes.

#412 R2 gave Harness its own copies and #498 slice 1 gave Benchmark its own, so no core
imports another for them. This test fails when one copy drifts from the others.
"""

import errno
import importlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

# Each helper name and the modules that hold a copy. #498 slice 3b added the Apps copy
# and slice 5 deleted the Infra one, so Harness, Benchmark and Apps hold the three.
HARNESS = "inferrsi.harness.records.atomic_json"
ATOMIC = ("inferrsi.apps.storage.artifacts", HARNESS, "inferrsi.benchmark.artifacts")
COPIES = {
    "sha256": ("inferrsi.apps.storage.artifacts", "inferrsi.harness.records.artifact_primitives",
               "inferrsi.benchmark.artifacts"),
    "write_json": ("inferrsi.apps.storage.artifacts", "inferrsi.benchmark.artifacts"),
    "atomic_write_json": ATOMIC,
    "_windows_staging": ATOMIC,
    "_discard_staging": ATOMIC,
    "digest": ("inferrsi.apps.storage.artifacts", "inferrsi.harness.records.artifact_primitives"),
    "file_lock": (
        "inferrsi.apps.storage.artifacts", "inferrsi.harness.records.artifact_primitives",
    ),
}
CONSTANTS = ("REPLACE_ATTEMPTS", "REPLACE_DELAY_SECONDS")
VALUE = {"b": [1.5, None, True, 1e-07, 1e16], "a": "非 ASCII", "nested": {"z": 0.1 + 0.2}}


@pytest.mark.parametrize("name", sorted(COPIES))
def test_every_copy_has_the_same_source(name):
    sources = {module: inspect.getsource(getattr(importlib.import_module(module), name))
               for module in COPIES[name]}
    assert len(set(sources.values())) == 1, sorted(sources)


def test_the_atomic_writers_share_their_retry_constants():
    for constant in CONSTANTS:
        values = {getattr(importlib.import_module(module), constant)
                  for module in COPIES["atomic_write_json"]}
        assert len(values) == 1, constant


def test_the_benchmark_copy_imports_no_other_inferrsi_module():
    import ast

    from inferrsi.benchmark import artifacts

    tree = ast.parse(inspect.getsource(artifacts))
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                and (node.level or (node.module or "").split(".")[0] == "inferrsi")]
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Import)
                and any(alias.name.split(".")[0] == "inferrsi" for alias in node.names)]


def _assert_writer_copies(tmp_path, name, value):
    written = set()
    filenames = []
    for index, module in enumerate(COPIES[name]):
        path = tmp_path / f"{index}.json"
        filenames.append(path.name)
        getattr(importlib.import_module(module), name)(path, value)
        written.add(path.read_bytes())
    assert len(written) == 1
    assert json.loads(written.pop()) == value
    assert sorted(path.name for path in tmp_path.iterdir()) == filenames


@pytest.mark.parametrize("name", ["write_json", "atomic_write_json"])
def test_every_writer_writes_the_same_bytes(tmp_path, name):
    output = tmp_path / "output"
    output.mkdir()
    _assert_writer_copies(output, name, VALUE)
    for module in COPIES[name]:
        with pytest.raises(ValueError):
            getattr(importlib.import_module(module), name)(tmp_path / "nan.json",
                                                           {"value": float("nan")})
        assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("value", [
    {}, [], {"verdict": "PASS", "values": [1.0, 2, None, True]},
    {"文本": "未转义 ✓", "nested": {"path": "C:\\runs\\a", "quote": "\"", "line": "a\nb"}},
    {"float": 1e-308, "large": 1e308, "negative": -0.0},
])
def test_harness_writer_bytes_equal_the_apps_writer(tmp_path, value):
    _assert_writer_copies(tmp_path, "atomic_write_json", value)


@pytest.fixture(params=[(module, "atomic_write_json") for module in ATOMIC]
                + [(HARNESS, "durable_write_json")])
def json_writer(request):
    module, name = request.param
    return getattr(importlib.import_module(module), name)


def _deep(tmp_path, units=236):
    if os.name != "nt":
        pytest.skip("Win32 staging boundary")
    width = len(str(tmp_path).encode("utf-16-le")) // 2
    parent = tmp_path / ("📁" + "x" * (units - width - 3))
    assert len(str(parent).encode("utf-16-le")) == 2 * units
    Path("\\\\?\\" + str(parent)).mkdir()
    return parent


@pytest.mark.parametrize("length", [259, 260, 261])
def test_relative_staging_uses_absolute_utf16_boundary(tmp_path, monkeypatch, json_writer, length):
    target = Path("execution.json")
    suffix = ".12345678.tmp"
    if json_writer.__name__ == "atomic_write_json":
        suffix = f".{os.getpid()}" + suffix
    parent = _deep(tmp_path, length - len(suffix) - len(target.name) - 1)
    monkeypatch.chdir(parent)
    publish = Path.replace

    def replace(source, destination):
        assert source.parent.samefile(parent)
        assert str(source).startswith("\\\\?\\") == (length >= 260)
        assert not source.match("*.json")
        assert destination == target and not target.exists()
        return publish(source, destination)

    monkeypatch.setattr(Path, "replace", replace)
    json_writer(target, VALUE)
    expected = json.dumps(VALUE, ensure_ascii=False, indent=2) + "\n"
    assert target.read_bytes() == expected.replace("\n", os.linesep).encode()
    assert list(parent.iterdir()) == [parent / target]


def test_extended_staging_keeps_the_original_name(tmp_path, json_writer):
    target = Path("\\\\?\\" + str(_deep(tmp_path))) / "extended.json"
    with patch.object(Path, "replace", autospec=True, side_effect=Path.replace) as replace:
        json_writer(target, VALUE)
    assert replace.call_args.args[0].name.startswith("extended.json.")


def test_unverified_staging_parent_is_refused(tmp_path, monkeypatch, json_writer):
    parent = _deep(tmp_path)
    monkeypatch.setattr(os.path, "samefile", lambda *_: False)
    with pytest.raises(OSError, match="Staging directory"):
        json_writer(parent / "execution.json", VALUE)
    assert not list(parent.iterdir())


def test_live_stage_cannot_be_replaced_by_another_publisher(tmp_path, monkeypatch, json_writer):
    parent = _deep(tmp_path, 257)
    first = parent / "x"
    second = parent / "y"
    replace = os.replace
    # Start another real publisher exactly between the first flush and rename.
    probe = """
import os, sys
from pathlib import Path
from inferrsi.harness.records.atomic_json import atomic_write_json
stage, other = map(Path, sys.argv[1:])
atomic_write_json(other, "B")
try:
    atomic_write_json(stage, "overwrite")
except PermissionError as e:
    assert e.winerror == 5 and e.filename2 == str(stage)
else:
    raise AssertionError("replaced the active stage")
try:
    os.link(other, stage)
except FileExistsError as e:
    assert e.winerror == 183
else:
    raise AssertionError("linked over the active stage")
"""

    def publish(source, destination):
        assert destination == first and source.parent.samefile(first.parent)
        subprocess.run(
            [sys.executable, "-B", "-c", probe, str(source), str(second)],
            cwd=Path(__file__).resolve().parents[2] / "src", check=True, timeout=15,
        )
        replace(source, destination)
        assert json.loads(first.read_bytes()) == "A"
        monkeypatch.setattr(os, "replace", replace)
        json_writer(source, "reused")
        seen.append(source)

    seen = []
    monkeypatch.setattr(os, "replace", publish)
    json_writer(first, "A")
    assert json.loads(first.read_bytes()) == "A"
    assert json.loads(second.read_bytes()) == "B"
    assert json.loads(seen[0].read_bytes()) == "reused"
    seen[0].unlink()


@pytest.mark.parametrize("deep", [False, True])
def test_write_error_leaves_no_staging_file(tmp_path, json_writer, deep):
    parent = _deep(tmp_path) if deep else tmp_path
    target = parent / "execution.json"
    target.write_bytes(b"old")
    with pytest.raises(UnicodeEncodeError):
        json_writer(target, "\ud800")
    assert target.read_bytes() == b"old"
    assert list(parent.iterdir()) == [target]


def test_regular_staging_never_truncates_another_writer(tmp_path, monkeypatch):
    module = importlib.import_module(HARNESS)
    tokens = [SimpleNamespace(hex=token * 8) for token in "ab"]
    monkeypatch.setattr(module, "uuid", SimpleNamespace(uuid4=Mock(side_effect=tokens)))
    target = tmp_path / "record.json"
    other = tmp_path / f"record.json.{os.getpid()}.aaaaaaaa.tmp"
    other.write_bytes(b"partial")
    module.atomic_write_json(target, VALUE)
    assert json.loads(target.read_bytes()) == VALUE
    assert other.read_bytes() == b"partial"
    assert target.stat().st_mode == other.stat().st_mode


def test_live_stage_collision_is_not_an_exclusive_publish_conflict(tmp_path, monkeypatch):
    module = importlib.import_module(HARNESS)
    parent = _deep(tmp_path, 245)
    target = parent / "AAAAAAAA.tmp"
    tokens = [SimpleNamespace(hex=t * 8) for t in "abcde"]
    monkeypatch.setattr(module, "uuid", SimpleNamespace(uuid4=Mock(side_effect=tokens)))
    other = parent / "bbbbbbbb.tmp"
    other.write_bytes(b"partial")
    module.durable_write_json(target, VALUE, exclusive=True)
    with pytest.raises(FileExistsError):
        module.durable_write_json(target, {}, exclusive=True)
    assert json.loads(target.read_bytes()) == VALUE
    assert other.read_bytes() == b"partial"
    assert set(parent.iterdir()) == {other, target}


def test_concurrent_duplicate_dispatch_can_read_the_winning_link(tmp_path, monkeypatch):
    from inferrsi.harness.records.box_transactions import AttemptTransactions

    root = _deep(tmp_path, 200)
    (root / "first").mkdir()
    transactions = AttemptTransactions(root, "first", "1")
    command = SimpleNamespace(
        operation="reset_state", operation_id="op", transaction_id="transaction",
    )
    link = os.link
    checked = []
    duplicate = """
import sys
from pathlib import Path
from types import SimpleNamespace
from inferrsi.harness.records.box_transactions import AttemptTransactions

record = AttemptTransactions(Path(sys.argv[1]), "first", "1")
command = SimpleNamespace(operation="reset_state", operation_id="op", transaction_id="transaction")
record("dispatch", command, None)
"""

    def publish(source, destination):
        assert str(source).startswith("\\\\?\\")
        link(source, destination)
        # Retry in another process, while the winner still holds its write handle.
        subprocess.run(
            [sys.executable, "-B", "-c", duplicate, str(root)],
            cwd=Path(__file__).resolve().parents[2] / "src", check=True, timeout=15,
        )
        checked.append(destination)

    monkeypatch.setattr(os, "link", publish)
    transactions("dispatch", command, None)
    assert checked == list(transactions.directory.iterdir())
    assert json.loads(checked[0].read_bytes())["transaction_id"] == "transaction"


@pytest.mark.parametrize("reuse", [False, True], ids=["missing", "reused"])
def test_exclusive_cleanup_tolerates_missing_or_reused_name(tmp_path, monkeypatch, reuse):
    module = importlib.import_module(HARNESS)
    parent = _deep(tmp_path)
    target = parent / "execution.json"
    link = os.link

    def publish(stage, destination):
        link(stage, destination)
        stage.unlink()
        if reuse:
            stage.write_bytes(b"reused")
        seen.append(stage)

    seen = []
    monkeypatch.setattr(os, "link", publish)
    module.durable_write_json(target, VALUE, exclusive=True)
    assert json.loads(target.read_bytes()) == VALUE
    if reuse:
        assert seen[0].read_bytes() == b"reused"
    else:
        assert not seen[0].exists()


@pytest.mark.parametrize("existing", [False, True])
def test_staging_retry_exhaustion_never_publishes(tmp_path, monkeypatch, json_writer, existing):
    parent = _deep(tmp_path)
    target = parent / "execution.json"
    if existing:
        target.write_bytes(b"old")
    occupied = parent / "abcdef01.tmp"
    occupied.write_bytes(b"busy")
    module = inspect.getmodule(json_writer)
    token = SimpleNamespace(hex="abcdef01")
    monkeypatch.setattr(module, "uuid", SimpleNamespace(uuid4=lambda: token))
    with pytest.raises(OSError, match="No free JSON staging name"):
        json_writer(target, VALUE)
    assert occupied.read_bytes() == b"busy"
    assert target.read_bytes() == b"old" if existing else not target.exists()


@pytest.mark.parametrize("deep", [False, True])
def test_staging_preserves_replace_retries(tmp_path, monkeypatch, json_writer, deep):
    tmp_path = _deep(tmp_path, 240) if deep else tmp_path
    module = importlib.import_module(json_writer.__module__)
    target = tmp_path / "record.json"
    target.write_bytes(b"old")
    denied = PermissionError(errno.EACCES, "locked")
    replace = Mock(side_effect=denied)
    sleep = Mock()
    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(module, "time", SimpleNamespace(sleep=sleep))
    with pytest.raises(PermissionError) as error:
        json_writer(target, VALUE)
    assert error.value is denied
    assert replace.call_count == 8 and sleep.call_count == 7
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("published", [False, True])
def test_durable_sync_failure_preserves_the_visible_record(tmp_path, monkeypatch, published):
    module = importlib.import_module(HARNESS)
    if os.name == "nt":
        tmp_path = _deep(tmp_path, 240)
    target = tmp_path / "record.json"
    target.write_bytes(b"old")
    failure = OSError(errno.EIO, "sync failed")
    fsync = Mock(side_effect=None if published else failure)
    monkeypatch.setattr(os, "fsync", fsync)
    sync = Mock(side_effect=failure)
    monkeypatch.setattr(module, "sync_directory", sync)
    with pytest.raises(OSError) as error:
        module.durable_write_json(target, VALUE)
    assert error.value is failure
    fsync.assert_called_once()
    assert sync.call_count == int(published)
    if published:
        assert json.loads(target.read_bytes()) == VALUE
    else:
        assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


def test_every_digest_copy_reads_the_same_bytes(tmp_path):
    blob = tmp_path / "blob.bin"
    blob.write_bytes(bytes(range(256)) * 9000)  # crosses the 1 MiB read block
    digests = {getattr(importlib.import_module(module), "sha256")(blob)
               for module in COPIES["sha256"]}
    assert len(digests) == 1
    for module in COPIES["sha256"]:
        with pytest.raises(FileNotFoundError):
            importlib.import_module(module).sha256(tmp_path / "missing.bin")


@pytest.mark.parametrize("module_name", COPIES["file_lock"])
@pytest.mark.parametrize("code", [errno.EACCES, errno.EPERM, errno.EBADF])
def test_windows_only_translates_locking_contention(tmp_path, monkeypatch, module_name, code):
    module = importlib.import_module(module_name)
    failure = OSError(code, os.strerror(code))
    locking = Mock(side_effect=[failure, None, None])
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(
        locking=locking, LK_NBLCK=2, LK_UNLCK=0,
    ))
    monkeypatch.setattr(module, "os", SimpleNamespace(name="nt", fstat=os.fstat))

    path = tmp_path / ".session.lock"
    expected = BlockingIOError if code == errno.EACCES else type(failure)
    with pytest.raises(expected) as raised, module.file_lock(path):
        pytest.fail("acquired a lock after the OS refused it")
    assert locking.call_count == 1
    if code == errno.EACCES:
        assert raised.value.errno == errno.EAGAIN
        assert raised.value.__cause__ is failure
    else:
        assert raised.value is failure

    with module.file_lock(path):
        assert locking.call_count == 2
    assert locking.call_count == 3
    assert [call.args[1:] for call in locking.call_args_list] == [(2, 1), (2, 1), (0, 1)]


@pytest.mark.parametrize("module_name", COPIES["file_lock"])
def test_lock_preserves_errors_opening_the_file(tmp_path, module_name):
    acquire = importlib.import_module(module_name).file_lock
    with pytest.raises(FileNotFoundError), acquire(tmp_path / "missing" / ".session.lock"):
        pytest.fail("opened a lock in a missing directory")

    path = Mock(spec=Path)
    denied = PermissionError(errno.EACCES, "cannot open lock file")
    path.open.side_effect = denied
    with pytest.raises(PermissionError) as raised, acquire(path):
        pytest.fail("opened a lock without permission")
    assert raised.value is denied
