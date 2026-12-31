"""Real Box transactions around the nine isolated, device-independent preparation paths."""

import ast
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.benchmark.registry import builtin_tasks, task_resources
from inferrsi.box.python_worker import Interpreter
from inferrsi.harness.executor._task_protocol import prepare_task_protocol
from inferrsi.harness.executor.serving import packaged_python as box
from inferrsi.harness.executor.serving.packaged_runtime import assess_packaged_task
from inferrsi.harness.records.artifact_primitives import sha256
from tests.benchmark.test_http_iteration import (
    OMNI,
    SYNTHESIS,
    TTS,
    _omni_inputs,
    _patch,
    _tts_inputs,
    _write,
)

WORKERS = {"moe-forward-npu", "qwen21-denoise-npu"}
TASKS = [n for n in builtin_tasks() if n != "qwen4-35b-ttft-npu"]
SOURCE = "def compute():\n    return 10\n"
EDIT = SOURCE.replace("10", "8")
pytestmark = pytest.mark.skipif(os.name != "posix", reason="Private resident Unix socket")


def _read(path):
    return json.loads(path.read_bytes())


def _shared(source):
    shared = Path(str(task_resources(OMNI))).parents[1] / "box_sources.py"
    shutil.copyfile(shared, source / "box_sources.py")


def _policy(adapter):
    return {"round_execution": {"box": "on", "async_overlap": False, "adapter": adapter},
            "evaluation_timeout_seconds": 60}


def _cpu_case(root, name):
    frozen = root / "frozen"
    shutil.copytree(Path(str(task_resources(name))), frozen)
    settings = {}
    if name in WORKERS:
        _write(frozen / "baseline.py", SOURCE)
        candidate = EDIT
    else:
        _shared(frozen)
        project = root / "reference"
        if name == "vllm-gr-onerec-npu":
            module = "vllm_gr/platforms/npu/model.py"
            _write(project / "vllm_gr/__init__.py", "")
            _write(project / module, SOURCE)
            tree = runpy.run_path(str(frozen / "optimization.py"))["_tree"]
            identity = runpy.run_path(str(frozen / "baseline.py"))["_digest"]
            settings = {"args": {"baseline": str(project)},
                        "source": identity(tree(project / "vllm_gr"))}
        else:
            pd = name == "qwen4-35b-pd-decode-npu"
            module = ("vllm_ascend/" if pd else "vllm_omni/") + "model.py"
            _write(project / module, SOURCE)
            subprocess.run(["git", "init", "-q"], cwd=project, check=True)
            subprocess.run(["git", "add", module], cwd=project, check=True)
            tree = subprocess.check_output(["git", "write-tree"], cwd=project).decode().strip()
            settings = {"repo": str(project)}
            if pd:
                settings["baseline_vllm_ascend_commit"] = tree
            else:
                metadata = frozen / "task.json"
                _write(metadata, {**_read(metadata), "revision": tree})
        candidate = _patch(module, SOURCE, EDIT)
    files = {p.relative_to(frozen).as_posix(): sha256(p)
             for p in frozen.rglob("*") if p.is_file()}
    adapter = "python_worker" if name in WORKERS else "python_sources"
    return {**_policy(adapter), "evaluation_settings": settings, "frozen_files": files}, candidate


def _launch(root, plan, candidate, number):
    attempt = root / f"attempt-{number}"
    path = attempt / "candidate.py"
    _write(path, candidate)
    pending = {"candidate_sha256": sha256(path), "attempt_id": str(number)}
    box.run_entry(root / "frozen/benchmark.py", ["--candidate", str(path)], attempt / "execution",
                  None, plan, pending)
    return _read(attempt / "box-execution.json")


@pytest.mark.parametrize("name", [n for n in TASKS if n not in (TTS, OMNI)])
def test_box_materializes_real_code_for_original_evaluator(tmp_path, name, monkeypatch):
    plan, candidate = _cpu_case(tmp_path, name)
    launched = []

    def measure(entry, args, execute_trial):
        prepared = Path(args[1])
        assert prepared.parent.name == "box-prepared"
        assert prepared.read_text() == candidate
        launched.append(entry)

    monkeypatch.setattr(box, "_measure", measure)
    try:
        receipt = _launch(tmp_path, plan, candidate, 1)
        assert receipt["mode"] == "hot_patch"
        assert receipt["scope"] == "host_source_preparation"
        assert receipt["device_hot_update"] is False
        assert receipt["cleanup_verified"] is True
        target = receipt["modules"][0]["bindings"]["compute"]
        assert target["active_code"] != target["baseline_code"]
        assert launched == [tmp_path / "frozen/benchmark.py"]
        directory = tmp_path / "attempt-1"
        assert box.verify_preparation(tmp_path, directory, receipt, plan) == {
            "box-prepared/candidate.py": sha256(directory / "candidate.py"),
            "box-source-witness.json": sha256(directory / "box-source-witness.json"),
        }
        launch = directory / "protocol-box-sources-0001.json"
        assert launch.exists() == (name not in WORKERS)
        if launch.exists():
            record = _read(launch)
            assert record["pid"] != os.getpid() and record["domain_empty"] is True
    finally:
        assert box.retire(tmp_path)


def test_assessment_rebuilds_prepared_module_inventory_in_an_isolated_child(tmp_path, monkeypatch):
    plan, candidate = _cpu_case(tmp_path, "qwen4-35b-pd-decode-npu")
    monkeypatch.setattr(box, "_measure", lambda *_: None)
    try:
        receipt = _launch(tmp_path, plan, candidate, 1)
    finally:
        assert box.retire(tmp_path)
    directory = tmp_path / "attempt-1"
    (module,) = receipt["modules"]
    execution = {"status": "completed", "returncode": 0}
    monkeypatch.setattr(runpy, "run_path", lambda *_: pytest.fail("In-process protocol replay"))
    for forged in (
        [{**module, "name": "other.py"}], [{**module, "parent_sha256": "a" * 64}],
        [{**module, "candidate_sha256": "a" * 64}], [module, module],
    ):
        _write(directory / "box-execution.json", {**receipt, "modules": forged})
        with pytest.raises(ValueError, match="Prepared modules do not match"):
            assess_packaged_task(tmp_path, directory, plan, execution)

    def swap_receipt(*args, **kwargs):
        _write(directory / "box-execution.json", {**receipt, "cleanup_verified": False})
        return {}

    _write(directory / "box-execution.json", receipt)
    monkeypatch.setattr("inferrsi.harness.executor.serving.packaged_runtime.run_task_protocol",
                        swap_receipt)
    with pytest.raises(ValueError, match="receipt changed during assessment"):
        assess_packaged_task(tmp_path, directory, plan, execution)
    _write(tmp_path / "frozen/box_sources.py", "raise AssertionError('not frozen')")
    with pytest.raises(ValueError, match="Frozen task resources changed"):
        box.verify_preparation(tmp_path, directory, receipt, plan)


@pytest.mark.parametrize("name", [TTS, OMNI])
def test_box_preserves_actual_http_evaluation_and_assessment(tmp_path, monkeypatch, name):
    # The normal benchmark child receives PYTHONDONTWRITEBYTECODE=1 from execute_ordinary.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    if name == TTS:
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
        source, args = _tts_inputs(tmp_path)
        edit = SYNTHESIS.replace("sleep(0.01)", "sleep(0)")
        patch = _patch("inference.py", SYNTHESIS, edit)
    else:
        source, args = _omni_inputs(tmp_path)
        engine = tmp_path / "snapshot/vllm_omni"
        _write(engine / "__init__.py", SOURCE)
        _write(engine / "entrypoints/cli/main.py", "import vllm_omni\nprint(vllm_omni.compute())\n")
        patch = _patch("vllm_omni/__init__.py", SOURCE, EDIT)
    _shared(source)
    plan = {**_policy("python_sources"), **prepare_task_protocol(source, tmp_path / "frozen", args)}
    directory = tmp_path / "attempt-1"
    path = directory / "candidate.py"
    _write(path, patch)
    arguments = ["iterate", str(path), str(directory / "measurement"),
                 json.dumps(plan["evaluation_settings"])]
    try:
        with pytest.raises(SystemExit) as completed:
            box.run_entry(tmp_path / "frozen/benchmark.py", arguments, directory / "execution",
                          None, plan, {"candidate_sha256": sha256(path)})
        assert completed.value.code == 0
        receipt = _read(directory / "box-execution.json")
        assert receipt["mode"] == "hot_patch" and receipt["attempt_id"] == "1"
        result = assess_packaged_task(
            tmp_path, directory, plan, {"status": "completed", "returncode": 0},
        )
        assert result["changed"] and result["quality_passed"]
    finally:
        assert box.retire(tmp_path)


def test_reuse_reload_refusal_and_cold_cleanup(tmp_path, monkeypatch):
    plan, _ = _cpu_case(tmp_path, "moe-forward-npu")
    attempts = []
    monkeypatch.setattr(box, "_measure", lambda _e, args, _t: attempts.append(Path(args[1])))
    try:
        first = _launch(tmp_path, plan, EDIT, 1)
        second = _launch(tmp_path, plan, EDIT.replace("8", "7"), 2)
        assert first["worker_pid"] == second["worker_pid"]
        assert first["instance_id"] == second["instance_id"]
        assert not first["worker_reused"] and second["worker_reused"]
        assert second["modules"][0]["generation"] > first["modules"][0]["generation"]
        bindings = [item["modules"][0]["bindings"]["compute"] for item in (first, second)]
        assert bindings[0]["baseline_code"] == bindings[1]["baseline_code"]
        assert bindings[0]["active_code"] != bindings[1]["active_code"]
        assert bindings[0]["binding_id"] == bindings[1]["binding_id"]
        warm = _launch(tmp_path, plan, EDIT.replace("compute()", "compute(x=1)"), 3)
        assert warm["mode"] == "warm_restart" and warm["worker_reused"]
        assert warm["reason"] == "requires_module_reload"
        cold = _launch(tmp_path, plan, "raise RuntimeError()\n" + EDIT, 4)
        assert cold["mode"] == "cold" and cold["reason"] == "unsupported_module_initialization"
        assert attempts[-1].parent == tmp_path / "attempt-4"
        assert len(attempts) == 4
        with box._lease(tmp_path):
            with pytest.raises(BlockingIOError):
                _launch(tmp_path, plan, EDIT, 5)
            assert not box.retire(tmp_path)
        with pytest.raises(RuntimeError, match="Foreign"):
            _launch(tmp_path, {**plan, "evaluation_settings": {"new": True}}, EDIT, 6)
        assert len(attempts) == 4
    finally:
        assert box.retire(tmp_path)
    assert not box._alive(first["worker_pid"])
    assert not (tmp_path / ".python-box/owner.json").exists()


@pytest.mark.parametrize("name", [None, *sorted(WORKERS)])
@pytest.mark.parametrize(("newline", "mode"), [("\n", "warm_restart"), ("\r\n", "cold")])
def test_worker_reload_preserves_sealed_newlines(tmp_path, monkeypatch, name, newline, mode):
    plan, _ = _cpu_case(tmp_path, name or "moe-forward-npu")
    plan["round_execution"]["box"] = "auto"
    baseline = tmp_path / "frozen/baseline.py"
    if name:
        pytest.importorskip("torch")
        shutil.copyfile(task_resources(name).joinpath("baseline.py"), baseline)
        plan["frozen_files"]["baseline.py"] = sha256(baseline)
    candidate = (baseline.read_text() + "\ndef helper(x): return x\n").replace("\n", newline)
    measured = []

    def measure(entry, args, execute_trial):
        measured.append(Path(args[1]).read_bytes())

    monkeypatch.setattr(box, "_measure", measure)
    try:
        receipt = _launch(tmp_path, plan, candidate, 1)
        assert measured == [candidate.encode()]
        assert receipt["mode"] == mode
        if mode == "cold":
            assert receipt["reason"] == "source_newline_translation"
        assert receipt["cleanup_verified"] is True
        assert receipt["modules"][0]["reset_verified"] is True
        assert receipt["candidate_sha256"] == sha256(tmp_path / "attempt-1/candidate.py")
        box.verify_preparation(tmp_path, tmp_path / "attempt-1", receipt, plan)
    finally:
        assert box.retire(tmp_path)


@pytest.mark.parametrize("candidate", [EDIT, EDIT + "\ndef helper(x): return x\n"])
def test_source_worker_binds_replay_to_original_reply(tmp_path, monkeypatch, candidate):
    plan, _ = _cpu_case(tmp_path, "moe-forward-npu")
    monkeypatch.setattr(box, "_measure", lambda *_: None)
    try:
        receipt = _launch(tmp_path, plan, candidate, 1)
        second = _launch(tmp_path, plan, candidate, 2)
    finally:
        assert box.retire(tmp_path)
    directory = tmp_path / "attempt-1"
    verify = box.verify_preparation
    verify(tmp_path, directory, receipt, plan)
    for key in ("worker_pid", "binding", "instance_id", "worker_reused", "attempt_id"):
        other = {"worker_pid": receipt["worker_pid"] + 1, "worker_reused": True}
        with pytest.raises(ValueError, match="worker witness"):
            verify(tmp_path, directory, {**receipt, key: other.get(key, "a" * 32)}, plan)
    for key in ("activation_id", "response_sha256", "binding"):
        altered = json.loads(json.dumps(receipt))
        module = altered["modules"][0]
        if key == "binding":
            if module["mode"] == "warm_restart":
                module["reason"] = "other"
            else:
                module["bindings"]["compute"]["active_code"] = "b" * 64
        else:
            module[key] = "b" * 64
        with pytest.raises(ValueError, match="worker witness"):
            verify(tmp_path, directory, altered, plan)
    witness = directory / "box-source-witness.json"
    assert verify(tmp_path, directory, receipt, plan)[witness.name] == sha256(witness)
    assert verify(tmp_path, tmp_path / "attempt-2", second, plan)[witness.name]
    shutil.copyfile(tmp_path / "attempt-2" / witness.name, witness)
    with pytest.raises(ValueError, match="worker witness"):
        verify(tmp_path, directory, receipt, plan)
    witness.unlink()
    with pytest.raises(ValueError, match="worker witness"):
        verify(tmp_path, directory, receipt, plan)


def test_source_worker_mismatched_reply_blocks_measurement(tmp_path, monkeypatch):
    plan, candidate = _cpu_case(tmp_path, "moe-forward-npu")
    original = box._call

    def substituted(owner, action, **kwargs):
        response = original(owner, action, **kwargs)
        if action == "prepare":
            response["result"]["activation_id"] = "b" * 32
        return response

    monkeypatch.setattr(box, "_call", substituted)
    monkeypatch.setattr(box, "_measure", lambda *_: pytest.fail("unexpected measurement"))
    try:
        with pytest.raises(ValueError, match="worker witness"):
            _launch(tmp_path, plan, candidate, 1)
        assert not _read(tmp_path / "attempt-1/box-execution.json")["cleanup_verified"]
    finally:
        assert box.retire(tmp_path)


def test_source_worker_seals_all_modules_before_the_trial(tmp_path, monkeypatch):
    plan, first = _cpu_case(tmp_path, "qwen4-35b-pd-decode-npu")
    module = "vllm_ascend/ops.py"
    project = tmp_path / "reference"
    _write(project / module, SOURCE)
    subprocess.run(["git", "add", module], cwd=project, check=True)
    tree = subprocess.check_output(["git", "write-tree"], cwd=project).decode().strip()
    plan["evaluation_settings"]["baseline_vllm_ascend_commit"] = tree
    second = _patch(module, SOURCE, EDIT + "\ndef helper(x): return x\n")
    candidate = repr(ast.literal_eval(first) + ast.literal_eval(second))
    directory = tmp_path / "attempt-1"
    witness = directory / "box-source-witness.json"
    measured = []

    def measure(entry, args, execute_trial):
        measured.append((sha256(witness), Path(args[1]).read_bytes()))

    monkeypatch.setattr(box, "_measure", measure)
    try:
        receipt = _launch(tmp_path, plan, candidate, 1)
    finally:
        assert box.retire(tmp_path)
    assert measured == [(sha256(witness), candidate.encode())]
    assert receipt["mode"] == "warm_restart" and receipt["device_hot_update"] is False
    assert [m["mode"] for m in receipt["modules"]] == ["hot_patch", "warm_restart"]
    records = box.verify_preparation(tmp_path, directory, receipt, plan)
    assert records[witness.name] == sha256(witness)
    receipt["modules"][0]["activation_id"] = "b" * 32
    with pytest.raises(ValueError, match="worker witness"):
        box.verify_preparation(tmp_path, directory, receipt, plan)


def test_rejected_worker_cannot_disappear_from_cold_assessment(tmp_path, monkeypatch):
    plan, _ = _cpu_case(tmp_path, "moe-forward-npu")
    candidate = (SOURCE + "\ndef helper(x): return x\n").replace("\n", "\r\n")
    monkeypatch.setattr(box, "_measure", lambda *_: None)
    try:
        receipt = _launch(tmp_path, plan, candidate, 1)
    finally:
        assert box.retire(tmp_path)
    directory = tmp_path / "attempt-1"
    assert receipt["mode"] == "cold" and receipt["reason"] == "source_newline_translation"
    assert receipt["worker_pid"] and receipt["modules"][0]["reset_verified"]
    assert not (directory / "box-prepared").exists()
    witness = directory / "box-source-witness.json"
    assert box.verify_preparation(tmp_path, directory, receipt, plan) == {
        witness.name: sha256(witness),
    }
    for key in ("worker_pid", "instance_id", "worker_reused", "binding", "modules"):
        del receipt[key]
    witness.unlink()
    monkeypatch.setattr("inferrsi.harness.executor.serving.packaged_runtime.run_task_protocol",
                        lambda *a, **kw: pytest.fail("unexpected assessment"))
    for reason in ("source_newline_translation", "unchanged_baseline"):
        _write(directory / "box-execution.json", {**receipt, "reason": reason})
        with pytest.raises(ValueError, match="worker witness"):
            assess_packaged_task(tmp_path, directory, plan, {"returncode": 0})


def test_unchanged_submission_does_not_claim_a_worker(tmp_path, monkeypatch):
    plan, _ = _cpu_case(tmp_path, "moe-forward-npu")
    directory = tmp_path / "attempt-1"
    witness = directory / "box-source-witness.json"
    measured = []
    monkeypatch.setattr(box, "_acquire", lambda *_: pytest.fail("unexpected worker"))
    monkeypatch.setattr(box, "_measure", lambda *_: measured.append(sha256(witness)))
    receipt = _launch(tmp_path, plan, SOURCE, 1)
    assert receipt["mode"] == "cold" and receipt["reason"] == "unchanged_baseline"
    assert measured == [sha256(witness)] and _read(witness)["worker_acquired"] is False
    assert box.verify_preparation(tmp_path, directory, receipt, plan) == {
        witness.name: sha256(witness),
    }
    for fields in ({"reason": "source_newline_translation"}, {"worker_reused": False},
                   {"attempt_id": "other"}, {"candidate_sha256": "a" * 64}):
        with pytest.raises(ValueError, match="worker witness"):
            box.verify_preparation(tmp_path, directory, {**receipt, **fields}, plan)
    witness.unlink()
    with pytest.raises(ValueError, match="worker witness"):
        box.verify_preparation(tmp_path, directory, receipt, plan)


def test_worker_and_bypass_witnesses_are_not_interchangeable(tmp_path, monkeypatch):
    plan, _ = _cpu_case(tmp_path, "moe-forward-npu")
    monkeypatch.setattr(box, "_measure", lambda *_: None)
    try:
        first = _launch(tmp_path, plan, "raise RuntimeError()\n" + EDIT, 1)
        second = _launch(tmp_path, plan, SOURCE, 2)
    finally:
        assert box.retire(tmp_path)
    assert first["mode"] == second["mode"] == "cold"
    a, b = (tmp_path / f"attempt-{n}" for n in (1, 2))
    left, right = (d / "box-source-witness.json" for d in (a, b))
    assert _read(left)["worker_acquired"] is True
    assert _read(right)["worker_acquired"] is False
    saved = left.read_bytes()
    left.write_bytes(right.read_bytes())
    right.write_bytes(saved)
    for directory, receipt in ((a, first), (b, second)):
        with pytest.raises(ValueError, match="worker witness"):
            box.verify_preparation(tmp_path, directory, receipt, plan)


def test_unknown_source_reset_aborts_without_relaunch(tmp_path, monkeypatch):
    plan, candidate = _cpu_case(tmp_path, "moe-forward-npu")
    original = box._call

    def corrupt(owner, action, **kwargs):
        response = original(owner, action, **kwargs)
        if action == "prepare":
            response["result"]["reset_verified"] = False
        return response

    monkeypatch.setattr(box, "_call", corrupt)
    monkeypatch.setattr(box, "_measure", lambda *_: pytest.fail("unexpected cold attempt"))
    try:
        with pytest.raises(RuntimeError, match="reset unverified"):
            _launch(tmp_path, plan, candidate, 1)
        assert not _read(tmp_path / "attempt-1/box-execution.json")["cleanup_verified"]
    finally:
        assert box.retire(tmp_path)


@pytest.mark.parametrize(("name", "before", "after", "function"), [
    ("moe-forward-npu", "if x.shape[0] == 0:", "if not x.shape[0]:", "_mlp"),
    ("qwen21-denoise-npu", "value = x.float()", "value = x.float().contiguous()", "_rms"),
])
def test_real_packaged_torch_module(name, before, after, function):
    pytest.importorskip("torch")
    original = task_resources(name).joinpath("baseline.py").read_bytes().decode()
    edited = original.replace(before, after)
    worker = Interpreter("cpu")
    try:
        result = worker.prepare(original, edited)
        assert result["mode"] == "hot_patch"
        assert result["effective"] == edited
        assert function in result["bindings"]
        assert result["reset_verified"]
    finally:
        worker.close()


def test_missing_transport_only_auto_can_use_cold(tmp_path, monkeypatch):
    plan, candidate = _cpu_case(tmp_path, "moe-forward-npu")
    measured = []
    monkeypatch.setattr(box, "_measure", lambda *_: measured.append(True))
    monkeypatch.delattr(box.socket, "AF_UNIX")
    with pytest.raises(RuntimeError, match="Unix socket"):
        _launch(tmp_path, plan, candidate, 1)
    assert not measured
    plan["round_execution"]["box"] = "auto"
    result = _launch(tmp_path, plan, candidate, 2)
    assert result["mode"] == "cold" and result["reason"] == "unsupported_source_worker_platform"
    assert measured == [True]
    assert box.verify_preparation(tmp_path, tmp_path / "attempt-2", result, plan)


def test_rejected_source_never_executes_top_level_statements(tmp_path):
    marker = tmp_path / "candidate-ran"
    worker = Interpreter("cpu")
    try:
        for prefix in (f"open({str(marker)!r}, 'w').close()\n", "# coding: utf-7\n"):
            result = worker.prepare(SOURCE, prefix + EDIT)
            assert result["mode"] == "cold" and result["reset_verified"]
            assert not marker.exists()
    finally:
        worker.close()


def test_source_worker_binds_only_the_checked_bytes_and_owns_its_registration(monkeypatch):
    from inferrsi.box.python_worker import _MODULE

    worker = Interpreter("cpu")
    paths = list(sys.path)
    try:
        worker._load(SOURCE)
        module = sys.modules[_MODULE]
        assert module.__name__ == module.__spec__.name == _MODULE
        assert module.__file__ == module.__spec__.origin == module.compute.__code__.co_filename
        assert Path(module.__file__).read_bytes() == SOURCE.encode()
        assert sys.path == paths
        with pytest.raises(ImportError):
            worker._load("from math import missing_operator\n" + SOURCE)
        assert _MODULE not in sys.modules and worker.temporary is None
        write = Path.write_bytes
        with monkeypatch.context() as patch:
            patch.setattr(Path, "write_bytes", lambda path, raw: write(path, EDIT.encode()))
            with pytest.raises(RuntimeError, match="Staged Box source mismatch"):
                worker._load(SOURCE)
        assert _MODULE not in sys.modules and worker.temporary is None
        monkeypatch.setitem(sys.modules, _MODULE, module)
        with pytest.raises(RuntimeError, match="already in use"):
            worker._load(SOURCE)
        assert sys.modules[_MODULE] is module
    finally:
        worker.close()
