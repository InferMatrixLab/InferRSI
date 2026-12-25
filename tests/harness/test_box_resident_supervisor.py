"""Cross-process CPU contract tests for Resident Supervisor & Manager-locked state machine."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from inferrsi.apps.workflows.session import run
from inferrsi.box.protocol import SCHEMA_VERSION, Command, decode, encode
from inferrsi.box.serving import ServingAdmission
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.executor.serving.box_resident import (
    ROUND_PROFILE_PATH,
    read_owner_record,
    retire_resident_box,
)
from inferrsi.harness.executor.serving.box_search import (
    BoxSearchProfile,
    conditions_digest,
    protocol_digest,
)
from inferrsi.harness.manager import (
    BaselineSession,
    DiagnoseSession,
    EvaluateSessionRound,
    FinalizeSession,
    RecoverSession,
    ScreenServiceCandidates,
    SessionStatus,
    StartProjectSession,
)
from inferrsi.harness.records import service_io
from inferrsi.harness.records.atomic_json import atomic_write_json
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_evidence
from tests.fixtures.service_reuse import settings
from tests.fixtures.target_review import service_review

pytestmark = pytest.mark.skipif(
    os.name != "posix" or not hasattr(socket, "AF_UNIX"),
    reason="private Unix socket and flock fixture",
)

REPO_ROOT = Path(__file__).resolve().parents[2]


_DIAGNOSED_INSTALL = """
from dataclasses import asdict

from inferrsi.box.protocol import receipt as box_receipt

_original_handle = ServingAdmission.handle


def _diagnosed_install(admission, wire):
    reply = _original_handle(admission, wire)
    response = decode(reply)
    if "error" in response:
        return reply
    message = decode(wire)
    if message.get("action") != "transaction" or response["result"]["code"] != "ok":
        return reply
    command = Command.parse(encode(message["command"]))
    if command.operation != "install" or ", 75" not in command.payload.get("source", ""):
        return reply
    diagnostic = {
        "phase": "commit", "role": "worker", "rank": 1, "code": "conflict",
        "reason": "field_mismatch", "mismatched_fields": ["identity"],
        "operation_id": command.operation_id, "transaction_id": command.transaction_id,
        "identity": asdict(command.expected),
    }
    response["result"] = box_receipt(
        command, command.expected, "in_doubt", phase="in_doubt",
        details={"failure_diagnostics": {"omitted_count": 0, "entries": [diagnostic]}},
    )
    return encode(response)


ServingAdmission.handle = _diagnosed_install
"""


@pytest.mark.parametrize(
    ("wire", "error"), [
        (b"{", "malformed"),
        (encode({"schema_version": SCHEMA_VERSION}), "invalid_request"),
        (encode({"schema_version": SCHEMA_VERSION, "action": "transaction", "command": {}}),
         "unsupported_version"),
    ],
)
def test_diagnosed_install_preserves_invalid_requests(wire, error):
    class Admission(ServingAdmission):
        pass

    admission = Admission.__new__(Admission)
    expected = admission.handle(wire)
    assert decode(expected)["error"] == error

    exec(_DIAGNOSED_INSTALL, {
        "ServingAdmission": Admission, "Command": Command, "decode": decode, "encode": encode,
    })
    assert admission.handle(wire) == expected


def _git(repo, *argv):
    return subprocess.check_output(
        [
            "git", "-C", str(repo), "-c", "user.name=Fixture",
            "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", *argv,
        ],
        text=True,
    ).strip()


def _commit(repo, source):
    (repo / "engine.py").write_text("def predict(value):\n    return " + source + "\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "Synthetic service version")
    return _git(repo, "rev-parse", "HEAD")


def _op(request, **options):
    return run(request, project=None, **options)


def _resident_campaign(
    tmp_path,
    *,
    idle_timeout_seconds=60.0,
    fault=None,
    formal=None,
    omit_resident_idle=False,
    omit_box_resident=False,
    box_zygote=None,
):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    _git(repo, "init", "-q")
    baseline = _commit(repo, "value + 1, 100")
    candidates = []
    for name, source in (
        ("cand-a", "1 + value, 80"),
        ("cand-b", "value + 0 + 1, 100" if formal in ("reject", "static")
         else "value + 0 + 1, 75"),
    ):
        candidate = tmp_path / name
        _git(repo, "worktree", "add", "--quiet", "--detach", str(candidate), baseline)
        candidates.append((candidate, _commit(candidate, source)))

    if formal == "runtime":
        candidate, _ = candidates[-1]
        # A valid cold candidate changes the enrolled target signature.
        (candidate / "engine.py").write_text(
            "def predict(value, offset=0):\n    return value + 1 + offset, 73\n",
            encoding="utf-8",
        )
        _git(candidate, "add", ".")
        _git(candidate, "commit", "-qm", "Change the loaded signature")
        candidates[-1] = (candidate, _git(candidate, "rev-parse", "HEAD"))
    elif formal in ("preflight", "cleanup"):
        candidate, _ = candidates[-1]
        (candidate / "outside.txt").write_text("not enrolled\n", encoding="utf-8")
        _git(candidate, "add", ".")
        _git(candidate, "commit", "-qm", "Outside the registered module")
        candidates[-1] = (candidate, _git(candidate, "rev-parse", "HEAD"))

    configuration = settings()
    if formal:
        configuration["reference_guard"] = {"disabled": True, "reason": "CPU fixture"}
        if formal == "ambiguous":
            fault = "ambiguous_second_install"
        elif formal == "cleanup":
            fault = "unknown_cleanup"
    else:
        configuration["commands"].pop("profile")
    configuration["conditions"]["effective_config"] = {"fault": fault}
    configuration["sampling"]["stage_timeout_seconds"] = 10.0
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2}
    ]
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]
    if not omit_box_resident:
        configuration["box_resident"] = (
            {"enabled": True}
            if omit_resident_idle
            else {"enabled": True, "idle_timeout_seconds": idle_timeout_seconds}
        )
    if box_zygote is not None:
        configuration["box_zygote"] = box_zygote
    source = REPO_ROOT / "tests/fixtures/box_serving_protocol.py"
    target = protocol / "protocol.py"
    if formal == "diagnosed":
        content = source.read_text(encoding="utf-8")
        entry = 'if __name__ == "__main__":'
        assert content.count(entry) == 1
        program = content.replace(entry, _DIAGNOSED_INSTALL + "\n" + entry)
        target.write_text(program, encoding="utf-8")
    else:
        shutil.copyfile(source, target)
    profile = BoxSearchProfile(
        id="cpu-resident-fixture", qualification="synthetic-cpu-conformance",
        device="cpu-resident-device",
        conditions_digest=conditions_digest(configuration["conditions"]),
        protocol_digest=protocol_digest(
            protocol, configuration, python=sys.executable, prefix=[],
        ),
        module="engine", module_path="engine.py", targets=("predict",),
        workload="predict", workload_input=1, reset_items=("requests",),
        warmup_requests=1, participant="cpu-resident-process",
        round_qualification="synthetic-formal-cpu-conformance" if formal else None,
    )
    configuration["box_search_profile"] = profile.registration
    if formal == "off":
        configuration.pop("box_resident", None)
        configuration.pop("box_search_profile")
    config_path = tmp_path / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Resident Box fixture.\n", encoding="utf-8")
    review = service_review(
        root, configuration["conditions"], baseline, configuration, protocol,
        python=sys.executable, evaluation_prefix=[],
    )
    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    profile_path = tmp_path / "box-profile.json"
    profile_path.write_text(json.dumps(asdict(profile)) + "\n", encoding="utf-8")
    if formal:
        from inferrsi.apps.cli import main

        args = [
            "session", "start", "project", "--session", str(root),
            "--repo", str(repo), "--include", "engine.py", "--protocol", str(protocol),
            "--instructions", str(instructions), "--evaluation-config", str(config_path),
            "--target-review", str(review), "--rounds", "2", "--max-minutes", "4",
            "--evaluation-timeout-seconds", "40", "--final-reserve-seconds", "30",
            "--python", sys.executable, "--box-profile", str(profile_path),
        ]
        if formal == "static":
            args += ["--candidate-static-check"]
        choice = "off" if formal == "off" else "on"
        assert main(approved_start(args, overrides={"protocol.hot_reload_box": choice})) == 0
    else:
        _op(StartProjectSession(
            target_review=Path(review),
            session=root, repo=repo, include=["engine.py"], protocol=protocol,
            instructions=instructions, evaluation_config=config_path,
            evaluation_mode="service_reuse",
            condition="CPU resident fixture", rounds=3, max_minutes=4,
            evaluation_timeout_seconds=15, final_reserve_seconds=30, python=sys.executable,
            evaluation_prefix="",
        ))
    _op(BaselineSession(session=root))
    _op(DiagnoseSession(
        session=root, bottleneck="Synthetic op", evidence=diagnosis_evidence(root),
    ))
    return root, baseline, candidates, profile, profile_path, DeviceLease(lease_dir)


def _run_cli_screen(root, candidate_path, profile_path, lease_dir):
    env = {
        **os.environ,
        "INFERRSI_BOX_LEASE_DIR": str(lease_dir),
        "PYTHONPATH": str(REPO_ROOT / "src")
        + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
    }
    completed = subprocess.run(
        [
            sys.executable, "-m", "inferrsi",
            "session", "screen-candidates",
            "--session", str(root),
            "--candidate", str(candidate_path),
            "--box-profile", str(profile_path),
            "--box-lease-dir", str(lease_dir),
        ],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _run_cli_round(root, candidate):
    completed = subprocess.run(
        [
            sys.executable, "-m", "inferrsi", "session", "round",
            "--session", str(root), "--candidate", str(candidate),
            "--hypothesis", "Fixture code change",
        ],
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True, text=True, timeout=75, check=False,
    )
    return completed, json.loads(completed.stdout)


@pytest.mark.parametrize(
    "second", [
        "reject", "preflight", "runtime", "static", "ambiguous", "diagnosed", "cleanup",
        "missing_profile", "invalid_profile",
    ],
)
def test_formal_box_rounds_select_reject_or_fall_back(tmp_path, monkeypatch, second):
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    root, baseline, candidates, _, _, _ = _resident_campaign(tmp_path, formal=second)
    try:
        completed, view = _run_cli_round(root, candidates[0][0])
        first_path = next((root / "rounds/round-01").glob("attempt-*"))
        first = service_io.read(first_path / "observation.json")
        assert completed.returncode == 0, (first["assessment"], completed.stderr)
        assert first["selected"]
        run = first["execution"]
        assert run["evaluation_path"] == "box"
        assert first["initial"]["revision"] == first["parent"]["revision"] == baseline
        assert first["reference_epoch"] == 0
        assert not list(first_path.glob("*reference-*"))
        assert first["profiling"]["available"]
        first_revision = first["revision"]
        assert view["comparison_parent"]["revision"] == first_revision
        owner = read_owner_record(root)
        assert owner["state"] == "idle_ready"
        assert owner["patch_stack"] == [run["box"]["patch_id"]]

        if second == "missing_profile":
            (root / ROUND_PROFILE_PATH).unlink()
        elif second == "invalid_profile":
            atomic_write_json(root / ROUND_PROFILE_PATH, {})
        completed, view = _run_cli_round(root, candidates[1][0])
        second_path = next((root / "rounds/round-02").glob("attempt-*"))
        rejection = service_io.read(second_path / "observation.json")
        execution = rejection["execution"]
        if second in ("ambiguous", "diagnosed", "cleanup"):
            assert completed.returncode == 2, (rejection["assessment"], completed.stderr)
            assert view["state"] == "blocked"
            assert read_owner_record(root)["state"] == "unverified_terminal"
            assert execution["cleanup_verified"] is False
            assert "box_fallback" not in execution
            assert not (second_path / "service/owner.json").exists()
            if second == "diagnosed":
                assert rejection["assessment"]["verdict"] == "INCONCLUSIVE"
                assert view["completed_rounds"] == 1
                assert "box_recovery" not in view["latest_observation"]
                install = execution["box"]["install"]
                assert install["details"]["failure_diagnostics"] == {
                    "state": "in_doubt", "omitted_count": 0, "entries": [{
                        "phase": "commit", "role": "worker", "rank": 1, "code": "conflict",
                        "mismatched_fields": ["identity"],
                    }],
                }
                from inferrsi.harness.manager._attempt_recovery import retained_box

                retained = retained_box(
                    root, rejection["box_recovery"], rejection["path"], rejection["attempt_id"],
                )
                dispatch, settled = retained["box_transactions"]
                assert dispatch["event"] == "dispatch" and settled["event"] == "settled"
                assert settled["transaction_id"] == install["transaction_id"]
                assert settled["operation_id"] == install["operation_id"]
                private = json.loads((root / settled["path"]).read_text(encoding="utf-8"))
                [entry] = private["failure_diagnostics"]["entries"]
                assert entry["identity"] == install["identity"]
            return
        assert completed.returncode == 0, (rejection["assessment"], completed.stderr)
        if second != "static":
            assert rejection["revision"] == candidates[1][1]
        assert rejection["initial"]["revision"] == baseline
        assert rejection["parent"]["revision"] == first_revision
        assert rejection["reference_epoch"] == first["reference_epoch"]
        if second in ("reject", "static"):
            assert rejection["assessment"]["verdict"] == "FAIL"
            assert not rejection["selected"]
            assert execution["resident"]["reused"]
            assert execution["resident"]["service_pid"] == owner["service_pid"]
            identity = execution["box"]["activation"]["identity"]
            assert identity["instance_id"] == owner["instance_id"]
            first_activation = run["box"]["activation"]["identity"]["activation_id"]
            assert identity["activation_id"] != first_activation
            assert execution["box"]["uninstall"]["details"]["patch_stack"] == owner["patch_stack"]
            assert "parent_check" not in execution["box"]
            assert view["comparison_parent"]["revision"] == first_revision
            assert rejection["profiling"]["available"]
            assert read_owner_record(root)["patch_stack"] == owner["patch_stack"]
        elif second in ("missing_profile", "invalid_profile"):
            assert execution["evaluation_path"] == "cold"
            assert execution["box_fallback"] == {
                "reason": "invalid_frozen_box_round_profile",
                "retirement": {
                    "domain_empty": True, "lease_released": True,
                    "instance_id": owner["instance_id"],
                },
            }
            assert execution["cleanup_verified"] is True
            assert read_owner_record(root) is None
            assert rejection["profiling"]["available"]
        else:
            assert execution["evaluation_path"] == "cold"
            assert execution["box_fallback"]["retirement"]["domain_empty"]
            if second == "runtime":
                assert execution["box_fallback"]["reason"] == "restart_required"
            else:
                assert "outside" in execution["box_fallback"]["reason"]
            cold = read_owner_record(root)
            assert cold["state"] == "idle_ready"
            assert cold["binding"]["parent_revision"] == rejection["revision"]
            assert cold["service_pid"] != owner["service_pid"]
            assert cold["patch_stack"] == []
            assert rejection["profiling"]["available"]
        final = _op(FinalizeSession(session=root, reason="Fixture rounds complete"))["final"][
            "execution"
        ]
        assert final["assessment"]["verdict"] == "PASS"
        assert final["evaluation_path"] == "cold"
        assert final["binding"]["service_id"] != owner["service_id"]
        assert read_owner_record(root) is None
    finally:
        retire_resident_box(root)


def test_formal_box_and_cold_use_the_same_candidate_protocol(tmp_path, monkeypatch):
    observations = []
    for choice in ("off", "reject"):
        directory = tmp_path / choice
        monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(directory / "leases"))
        root, _, candidates, _, _, _ = _resident_campaign(directory, formal=choice)
        try:
            completed, _ = _run_cli_round(root, candidates[0][0])
            assert completed.returncode == 0, completed.stderr
            attempt = next((root / "rounds/round-01").glob("attempt-*"))
            observations.append(service_io.read(attempt / "observation.json"))
        finally:
            retire_resident_box(root)
    cold, hot = observations
    assert cold["selected"] == hot["selected"] is True
    assert cold["assessment"] == hot["assessment"]
    for key in ("measurements", "quality_score"):
        assert cold["execution"][key] == hot["execution"][key]
    for stage in ("warmup", "measure", "quality", "profile"):
        assert [step["id"] for step in cold["execution"]["steps"]
                if step["id"].split("-")[0] == stage] == [
            step["id"] for step in hot["execution"]["steps"]
            if step["id"].split("-")[0] == stage
        ]


def test_cross_process_cli_reuses_resident_box_and_retires_before_round(tmp_path):
    root, baseline, candidates, profile, profile_path, lease = _resident_campaign(tmp_path)
    try:
        # Process 1 starts resident supervisor and exits leaving service in idle_ready.
        first = _run_cli_screen(root, candidates[0][0], profile_path, lease.directory)
        assert first["status"] == "completed", first
        assert first["source"] == "box_hot_search"
        assert first["resident_reused"] is False
        assert first["resident_state"] == "idle_ready"
        assert first["cleanup_verified"] is True

        owner_after_first = read_owner_record(root)
        assert owner_after_first["mode"] == "resident"
        assert owner_after_first["state"] == "idle_ready"
        first_pid = owner_after_first["service_pid"]

        status = _op(SessionStatus(session=root))
        assert status["box_resident_state"] == "idle_ready"
        assert status["box_search_cleanup_pending"] is False

        # Lease stays exclusively held by the resident supervisor across CLI exits.
        with pytest.raises(LeaseError, match="device busy"):
            lease.acquire(profile.device)

        # Process 2 verifies full identity via Supervisor UDS and reuses the exact same service.
        second = _run_cli_screen(root, candidates[1][0], profile_path, lease.directory)
        assert second["status"] == "completed", second
        assert second["source"] == "box_hot_search"
        assert second["resident_reused"] is True
        assert second["resident_state"] == "idle_ready"
        assert second["cleanup_verified"] is True
        assert second["service_id"] == first["service_id"]
        assert second["instance_id"] == first["instance_id"]
        assert second["lease_id"] == first["lease_id"]
        owner_after_second = read_owner_record(root)
        assert owner_after_second["service_pid"] == first_pid

        # Formal session round automatically retires the resident Box and verifies cleanup first.
        _op(EvaluateSessionRound(
            session=root, candidate=candidates[0][0], hypothesis="Independent formal round",
        ))
        assert not (root / "service-search-owner.json").exists()
        with lease.acquire(profile.device):
            pass
        (attempt_dir,) = (root / "rounds/round-01").glob("attempt-*")
        round_exec = service_io.read(attempt_dir / "execution/execution.json")
        assert round_exec["assessment"]["verdict"] == "PASS"
        assert round_exec["cleanup_verified"] is True
        ready = next(step["result"] for step in round_exec["steps"] if step["id"] == "ready")
        assert ready["owner_pid"] != first_pid
    finally:
        retire_resident_box(root)


def test_compound_resident_reuses_service_and_rechecks_second_module(tmp_path):
    from inferrsi.box.protocol import runtime_manifest_digest
    from inferrsi.harness.executor.serving.box_resident import _rpc
    from tests.harness.test_managed_box_search import campaign

    root, _, candidates, profile, lease = campaign(tmp_path, compound=True, resident=True)
    profile_path = tmp_path / "box-profile.json"
    atomic_write_json(profile_path, asdict(profile))
    try:
        first = _run_cli_screen(root, candidates[1][0], profile_path, lease.directory)
        assert first["status"] == "completed" and first["resident_state"] == "idle_ready", first
        second = _run_cli_screen(root, candidates[3][0], profile_path, lease.directory)
        assert second["status"] == "completed" and second["resident_state"] == "idle_ready", second
        assert second["resident_reused"] and second["instance_id"] == first["instance_id"]
        owner = read_owner_record(root)
        binding = owner["binding"]
        modules = first["attempts"][0]["execution"]["box"]["activation"]["modules"]
        assert binding["parent_hashes"] == modules
        assert binding["parent_hash"] == runtime_manifest_digest(modules)
        (root / owner["path"] / "drift-second-module").touch()
        verify = _rpc(owner["supervisor_socket"], {
            "nonce": owner["supervisor_nonce"], "action": "verify_and_acquire",
            "instance_id": owner["instance_id"], "lease_id": owner["lease_id"],
            "service_pid": owner["service_pid"], "service_pgid": owner["service_pgid"],
            "expected_binding": binding,
        })
        assert verify["isolated"] is True and verify["acquired"] is False
    finally:
        assert retire_resident_box(root)


def test_compound_resident_retires_when_uninstalled_helper_is_still_registered(tmp_path):
    from tests.harness.test_managed_box_search import campaign, screen

    root, _, candidates, profile, lease = campaign(
        tmp_path, fault="residual_helper", compound=True, resident=True,
    )
    try:
        result = screen(root, candidates[3:], profile, lease)
        assert result["status"] == "inconclusive" and result["resident_state"] == "absent", result
        failed = result["attempts"][-1]["execution"]
        assert failed["box"]["uninstall"]["code"] == "ok"
        assert not failed["box"].get("parent_restored")
        assert not read_owner_record(root)
    finally:
        assert retire_resident_box(root)


def test_resident_box_refuses_reuse_on_parent_revision_drift(tmp_path):
    root, _, candidates, profile, profile_path, lease = _resident_campaign(tmp_path)
    try:
        first = _run_cli_screen(root, candidates[0][0], profile_path, lease.directory)
        assert first["status"] == "completed", first
        owner_before = read_owner_record(root)
        first_service_id = first["service_id"]
        first_pid = owner_before["service_pid"]

        # Simulate parent revision drift in state.json (e.g. a new incumbent became parent)
        # while the resident supervisor is still bound to the old baseline parent.
        state_path = root / "state.json"
        state_data = service_io.read(state_path)
        state_data["comparison_parent"]["revision"] = candidates[0][1]
        state_data["comparison_parent"]["source_repo"] = str(candidates[0][0])
        atomic_write_json(state_path, state_data)

        second = _run_cli_screen(root, candidates[1][0], profile_path, lease.directory)
        assert second["status"] == "completed", second
        assert second["resident_reused"] is False
        assert second["service_id"] != first_service_id
        owner_after = read_owner_record(root)
        assert owner_after["service_pid"] != first_pid
        assert owner_after["binding"]["parent_revision"] == candidates[0][1]
    finally:
        retire_resident_box(root)


def test_resident_box_unverified_terminal_blocks_reuse_and_cold_fallback(tmp_path):
    root, _, candidates, profile, profile_path, lease = _resident_campaign(tmp_path)
    first = _run_cli_screen(root, candidates[0][0], profile_path, lease.directory)
    assert first["status"] == "completed", first
    owner = read_owner_record(root)
    sup_pid = owner["supervisor_pid"]
    srv_pid = owner["service_pid"]

    # Kill the supervisor abruptly (SIGKILL) so domain_empty cannot be confirmed and lease stays
    # quarantined.
    os.kill(sup_pid, signal.SIGKILL)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(sup_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            break
    # Also clean up the orphaned fixture service process after verifying supervisor loss.
    try:
        os.kill(srv_pid, signal.SIGKILL)
    except ProcessLookupError:
        pass

    # Next screen-candidates MUST fail closed: no reuse, no cold replacement, lease quarantined.
    failed = _run_cli_screen(root, candidates[1][0], profile_path, lease.directory)
    assert failed["status"] == "inconclusive", failed
    assert failed["cleanup_verified"] is False
    assert failed["attempts"] == []
    assert "unverified_terminal" in failed.get("error", "")

    record = read_owner_record(root)
    assert record["state"] == "unverified_terminal"
    status = _op(SessionStatus(session=root))
    assert status["state"] == "blocked"
    assert status["box_search_cleanup_state"] == "unverified_terminal"

    with pytest.raises(LeaseError, match="device quarantined"):
        lease.acquire(profile.device)
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        _op(EvaluateSessionRound(
            session=root, candidate=candidates[0][0], hypothesis="Must remain blocked",
        ))
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        _op(FinalizeSession(session=root, reason="Must remain blocked"))
    with pytest.raises(ValueError, match="This campaign cannot resume"):
        _op(RecoverSession(session=root))
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        _op(
            ScreenServiceCandidates(session=root, candidates=(candidates[0][0],)),
            box_search_profiles={profile.registration: profile}, box_search_lease=lease,
        )


def test_resident_supervisor_independently_retires_on_idle_timeout(tmp_path):
    root, _, candidates, profile, profile_path, lease = _resident_campaign(
        tmp_path, idle_timeout_seconds=1.2,
    )
    first = _run_cli_screen(root, candidates[0][0], profile_path, lease.directory)
    assert first["status"] == "completed", first
    assert first["resident_state"] == "idle_ready"
    owner = read_owner_record(root)
    assert owner is not None and owner["state"] == "idle_ready"
    resident_owner_json = root / owner["path"] / "service/owner.json"

    # Without ANY second CLI call, the Resident Supervisor independently retires after idle timeout.
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline and (root / "service-search-owner.json").exists():
        time.sleep(0.1)

    assert not (root / "service-search-owner.json").exists()
    assert service_io.read(resident_owner_json)["domain_empty"] is True
    with lease.acquire(profile.device):
        pass
    status = _op(SessionStatus(session=root))
    assert status["state"] == "active"
    assert "box_search_cleanup_pending" not in status


def test_sync_retire_while_watchdog_races_for_session_lock_completes_cleanly_once(
    tmp_path, monkeypatch,
):
    """Manager-locked sync retire must never deadlock when idle watchdog also fires."""
    from contextlib import ExitStack, nullcontext

    from inferrsi.harness.manager import _state

    idle_timeout = 0.3
    root, _, candidates, profile, _, lease = _resident_campaign(
        tmp_path, idle_timeout_seconds=idle_timeout,
    )

    # Keep the Manager's real lock through retirement. Reacquiring it after a CLI
    # subprocess exits gives the watchdog an unprotected window to retire first.
    locked = _state._locked
    with ExitStack() as locks, monkeypatch.context() as patch:
        def retain_lock(session):
            return nullcontext(locks.enter_context(locked(session)))

        patch.setattr(_state, "_locked", retain_lock)
        first = _op(
            ScreenServiceCandidates(session=root, candidates=(candidates[0][0],)),
            box_search_profiles={profile.registration: profile}, box_search_lease=lease,
        )
        assert first["status"] == "completed", first
        owner = read_owner_record(root)
        assert owner is not None and owner["state"] == "idle_ready"
        sup_pid = owner["supervisor_pid"]
        resident_owner_json = root / owner["path"] / "service/owner.json"

        # The supervisor must yield on lock contention and still handle the retire RPC.
        time.sleep(2 * idle_timeout)
        assert read_owner_record(root)["state"] == "idle_ready"
        assert retire_resident_box(root, timeout=10.0) is True

    assert not (root / "service-search-owner.json").exists()
    assert service_io.read(resident_owner_json)["domain_empty"] is True
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(sup_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            break
    with lease.acquire(profile.device):
        pass
    status = _op(SessionStatus(session=root))
    assert status["state"] == "active"
    assert "box_search_cleanup_pending" not in status


def test_retirement_releases_device_before_supervisor_loop_exits(tmp_path):
    from inferrsi.harness.executor.serving.box_resident import _ResidentSupervisor

    root, _, _, profile, _, lease = _resident_campaign(tmp_path)
    with TemporaryDirectory() as socket_dir:
        supervisor = _ResidentSupervisor({
            "root": root, "resident_dir": tmp_path, "socket_path": Path(socket_dir) / "rpc",
            "device": profile.device, "lease_dir": lease.directory, "nonce": "fixture",
            "spec_kind": "profile", "spec_dict": asdict(profile), "settings": settings(),
            "binding": {}, "service_id": "fixture", "idle_timeout_seconds": 0,
        })
        supervisor.state = "idle_ready"

        def retire_at_idle():
            with pytest.raises(LeaseError, match="device busy"):
                lease.acquire(profile.device)
            reply = supervisor._handle({"action": "retire", "nonce": supervisor.nonce})
            assert reply["cleanup_verified"] is True
            with lease.acquire(profile.device):
                pass

        # Observe the real retire reply while serve() still owns its outer guard.
        supervisor._idle_retire = retire_at_idle
        assert supervisor.serve() == 0


def test_supervisor_isolates_broken_client_connections_without_orphaning_service(tmp_path):
    """Truncated or reset UDS clients must not terminate the supervisor or orphan the service."""
    import socket

    root, _, candidates, profile, profile_path, lease = _resident_campaign(tmp_path)
    try:
        first = _run_cli_screen(root, candidates[0][0], profile_path, lease.directory)
        assert first["status"] == "completed", first
        owner = read_owner_record(root)
        assert owner is not None and owner["state"] == "idle_ready"
        sock_path = owner["supervisor_socket"]

        # 1. Connect and immediately close without sending a frame.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(sock_path)

        # 2. Connect, send truncated invalid UTF-8 / JSON, and close.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(sock_path)
            client.sendall(b"{not-json\n")
            _ = client.recv(1024)

        # Supervisor must remain healthy and reuse the live service on the next CLI call.
        second = _run_cli_screen(root, candidates[1][0], profile_path, lease.directory)
        assert second["status"] == "completed", second
        assert second["resident_reused"] is True
        assert second["service_id"] == first["service_id"]
    finally:
        assert retire_resident_box(root, timeout=10.0) is True
    with lease.acquire(profile.device):
        pass


def test_supervisor_tears_down_service_on_idle_retire_error_and_stuck_busy_owner(
    tmp_path, monkeypatch,
):
    """Both _idle_retire I/O failures and stuck-busy owner records must still tear down the lab."""
    from inferrsi.harness.executor.serving import box_resident

    # Part A: injected OSError during _idle_retire still triggers _teardown() and marks exit.
    teardown_calls = []
    fake_root = tmp_path / "fake-session"
    fake_root.mkdir()
    nonce = "test-nonce-123"
    box_resident.write_owner_record(
        fake_root, {"mode": "resident", "state": "idle_ready", "supervisor_nonce": nonce},
    )
    sup = object.__new__(box_resident._ResidentSupervisor)
    sup.root = fake_root
    sup.nonce = nonce
    sup._should_exit = False
    sup._exit_code = 0

    def fake_teardown():
        teardown_calls.append(True)
        return True, True, None

    sup._teardown = fake_teardown
    original_write = box_resident.write_owner_record
    calls = {"n": 0}

    def fail_first_write(root_arg, record_arg):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("injected disk error")
        return original_write(root_arg, record_arg)

    monkeypatch.setattr(box_resident, "write_owner_record", fail_first_write)
    sup._idle_retire()
    assert teardown_calls == [True]
    assert sup._should_exit is True
    assert sup._exit_code == 1
    assert read_owner_record(fake_root)["state"] == "unverified_terminal"
    monkeypatch.setattr(box_resident, "write_owner_record", original_write)

    # Part B: live supervisor with owner record stuck in "busy" (simulated Manager crash after
    # end_batch) still tears down the service cleanly on idle_timeout and marks unverified_terminal.
    root, _, candidates, profile, profile_path, lease = _resident_campaign(
        tmp_path / "live", idle_timeout_seconds=0.5,
    )
    first = _run_cli_screen(root, candidates[0][0], profile_path, lease.directory)
    assert first["status"] == "completed", first
    owner = read_owner_record(root)
    assert owner is not None and owner["state"] == "idle_ready"
    sup_pid = owner["supervisor_pid"]
    resident_owner_json = root / owner["path"] / "service/owner.json"
    box_resident.write_owner_record(root, {**owner, "state": "busy"})

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            os.kill(sup_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            break

    assert service_io.read(resident_owner_json)["domain_empty"] is True
    assert read_owner_record(root)["state"] == "unverified_terminal"


def test_live_busy_batch_crossing_idle_timeout_is_not_interrupted(tmp_path):
    """A live busy batch holding .session.lock past idle_timeout must not be torn down."""
    from inferrsi.harness.executor.serving.box_resident import _rpc
    from inferrsi.harness.records.artifact_primitives import file_lock

    root, _, candidates, profile, profile_path, lease = _resident_campaign(
        tmp_path, idle_timeout_seconds=0.35,
    )
    try:
        first = _run_cli_screen(root, candidates[0][0], profile_path, lease.directory)
        assert first["status"] == "completed", first
        owner = read_owner_record(root)
        assert owner is not None and owner["state"] == "idle_ready"

        with file_lock(root / ".session.lock"):
            acq = _rpc(
                owner["supervisor_socket"],
                {
                    "action": "verify_and_acquire",
                    "nonce": owner["supervisor_nonce"],
                    "instance_id": owner["instance_id"],
                    "lease_id": owner["lease_id"],
                    "service_pid": owner["service_pid"],
                    "service_pgid": owner["service_pgid"],
                    "expected_binding": owner["binding"],
                },
                timeout=5.0,
            )
            assert acq["ok"] is True and acq["acquired"] is True
            # Sleep longer than idle_timeout while holding .session.lock (active batch).
            time.sleep(0.65)
            ping = _rpc(
                owner["supervisor_socket"],
                {"action": "ping", "nonce": owner["supervisor_nonce"]},
                timeout=5.0,
            )
            assert ping["ok"] is True and ping["state"] == "busy"
            done = _rpc(
                owner["supervisor_socket"],
                {
                    "action": "end_batch",
                    "nonce": owner["supervisor_nonce"],
                    "keep_alive": True,
                    "client_cleanup_verified": True,
                },
                timeout=5.0,
            )
            assert done["ok"] is True and done["state"] == "idle_ready"

            # Once the manager unlocks, idle retirement is legitimate.
            verified = _rpc(
                owner["supervisor_socket"],
                {"action": "verify", "nonce": owner["supervisor_nonce"]},
                timeout=5.0,
            )
            assert verified["service_live"] is True
            assert verified["service_id"] == first["service_id"]
    finally:
        assert retire_resident_box(root, timeout=10.0) is True
    with lease.acquire(profile.device):
        pass


def test_abandoned_busy_grant_reclaims_service_boundedly_without_cold_fallback(tmp_path):
    """If Manager disconnects after verify_and_acquire without end_batch, supervisor reclaims
    the live service boundedly and records unverified_terminal so cold fallback stays blocked."""
    from inferrsi.harness.executor.serving.box_resident import _rpc
    from inferrsi.harness.records.artifact_primitives import file_lock

    root, _, candidates, profile, profile_path, lease = _resident_campaign(
        tmp_path, idle_timeout_seconds=300.0,
    )
    first = _run_cli_screen(root, candidates[0][0], profile_path, lease.directory)
    assert first["status"] == "completed", first
    owner = read_owner_record(root)
    assert owner is not None and owner["state"] == "idle_ready"
    sup_pid = owner["supervisor_pid"]
    resident_owner_json = root / owner["path"] / "service/owner.json"

    # Acquire busy grant under .session.lock, then release lock WITHOUT calling end_batch.
    with file_lock(root / ".session.lock"):
        acq = _rpc(
            owner["supervisor_socket"],
            {
                "action": "verify_and_acquire",
                "nonce": owner["supervisor_nonce"],
                "instance_id": owner["instance_id"],
                "lease_id": owner["lease_id"],
                "service_pid": owner["service_pid"],
                "service_pgid": owner["service_pgid"],
                "expected_binding": owner["binding"],
            },
            timeout=5.0,
        )
        assert acq["ok"] is True and acq["acquired"] is True

    # Supervisor must reclaim the abandoned busy service well before the 300s idle timeout.
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        try:
            os.kill(sup_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            break
    else:
        pytest.fail("supervisor did not reclaim abandoned busy grant within bounded time")

    assert service_io.read(resident_owner_json)["domain_empty"] is True
    record = read_owner_record(root)
    assert record is not None and record["state"] == "unverified_terminal"
    assert record["domain_empty"] is True
    # Subsequent screen-candidates MUST NOT cold-start until explicit recovery.
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        _op(
            ScreenServiceCandidates(session=root, candidates=(candidates[1][0],)),
            box_search_profiles={profile.registration: profile}, box_search_lease=lease,
        )


def test_session_recover_requires_matching_cleanup_proof_and_clears_unverified_terminal(tmp_path):
    """session recover clears unverified_terminal + device quarantine ONLY with a matching
    instance_id/lease_id cleanup proof; round/final remain strictly fail-closed beforehand."""
    root, _, candidates, profile, profile_path, lease = _resident_campaign(tmp_path)
    first = _run_cli_screen(root, candidates[0][0], profile_path, lease.directory)
    assert first["status"] == "completed", first
    owner = read_owner_record(root)
    assert owner is not None
    sup_pid, srv_pid = owner["supervisor_pid"], owner["service_pid"]

    # Force unverified_terminal + quarantined DeviceLease.
    os.kill(sup_pid, signal.SIGKILL)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(sup_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            break
    try:
        os.kill(srv_pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    # Wait briefly for service PID to vanish.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(srv_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            break

    # Trigger unverified_terminal via failed screen-candidates.
    failed = _run_cli_screen(root, candidates[1][0], profile_path, lease.directory)
    assert failed["status"] == "inconclusive"
    assert read_owner_record(root)["state"] == "unverified_terminal"
    with pytest.raises(LeaseError, match="device quarantined"):
        lease.acquire(profile.device)

    # 1. Recover without proof stays blocked, as do round and final.
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        _op(RecoverSession(session=root))
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        _op(EvaluateSessionRound(
            session=root, candidate=candidates[0][0], hypothesis="Still blocked",
        ))
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        _op(FinalizeSession(session=root, reason="Still blocked"))

    valid_proof = {
        "schema_version": 1,
        "status": "completed",
        "domain_empty": True,
        "instance_id": owner["instance_id"],
        "lease_id": owner["lease_id"],
        "service_id": owner["service_id"],
        "device": owner["device"],
        "lease_dir": owner["lease_dir"],
    }

    # 2. Mismatched instance_id / lease_id / domain_empty proofs stay rejected.
    for name, bad_payload in (
        ("wrong-instance", {**valid_proof, "instance_id": "wrong-instance"}),
        ("wrong-lease", {**valid_proof, "lease_id": "wrong-lease"}),
        ("not-empty", {**valid_proof, "domain_empty": False}),
    ):
        bad_path = tmp_path / f"{name}.json"
        atomic_write_json(bad_path, bad_payload)
        with pytest.raises(ValueError, match="Resident cleanup receipt"):
            _op(RecoverSession(session=root, cleanup_receipt=bad_path))
        assert read_owner_record(root)["state"] == "unverified_terminal"
        with pytest.raises(LeaseError, match="device quarantined"):
            lease.acquire(profile.device)

    # 3. Valid matching proof clears service-search-owner.json and DeviceLease quarantine.
    proof_path = tmp_path / "valid-proof.json"
    atomic_write_json(proof_path, valid_proof)
    recovered = _op(RecoverSession(session=root, cleanup_receipt=proof_path))
    assert recovered["state"] == "active"
    assert recovered["resident_reconciled"]["instance_id"] == owner["instance_id"]
    assert recovered["resident_reconciled"]["lease_id"] == owner["lease_id"]
    assert recovered["resident_reconciled"]["quarantine_cleared"] is True
    assert not (root / "service-search-owner.json").exists()
    with lease.acquire(profile.device):
        pass

    # Campaign can screen again cleanly after verified recovery.
    try:
        again = _run_cli_screen(root, candidates[1][0], profile_path, lease.directory)
        assert again["status"] == "completed", again
    finally:
        assert retire_resident_box(root, timeout=10.0) is True


def test_session_recover_handles_early_startup_interruption_before_instance_id(
    tmp_path, monkeypatch,
):
    """When startup fails after writing the initial starting record and before instance_id is
    recorded, session recover accepts a proof bound to startup_id + lease_id + service_id
    without relaxing round/final or skipping binding checks."""
    from inferrsi.harness.executor.serving import box_resident

    root, _, candidates, profile, profile_path, lease = _resident_campaign(tmp_path)

    # Simulate supervisor process dying immediately before creating the UDS or startup-error file.
    real_popen = box_resident.subprocess.Popen

    def dead_supervisor(cmd, *args, **kwargs):
        if isinstance(cmd, list) and any("box_resident" in str(part) for part in cmd):
            return real_popen(
                [sys.executable, "-c", "import sys; sys.exit(1)"],
                cwd=kwargs.get("cwd"),
                stdin=kwargs.get("stdin"),
                stdout=kwargs.get("stdout"),
                stderr=kwargs.get("stderr"),
                start_new_session=True,
            )
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(box_resident.subprocess, "Popen", dead_supervisor)
    failed = _op(
        ScreenServiceCandidates(session=root, candidates=(candidates[0][0],)),
        box_search_profiles={profile.registration: profile}, box_search_lease=lease,
    )
    monkeypatch.setattr(box_resident.subprocess, "Popen", real_popen)
    assert failed["status"] == "inconclusive", failed
    assert failed["cleanup_verified"] is False

    record = read_owner_record(root)
    assert record is not None
    assert record["state"] == "unverified_terminal"
    assert record.get("instance_id") is None
    assert isinstance(record.get("startup_id"), str) and record["startup_id"]
    assert isinstance(record.get("lease_id"), str) and record["lease_id"]
    assert isinstance(record.get("supervisor_pid"), int) and record["supervisor_pid"] > 0
    assert record.get("supervisor_pgid") == record["supervisor_pid"]
    # Also simulate quarantine marker left by early startup failure.
    lease.quarantine(profile.device, "early startup interrupted")

    # Round, final, and proof-less recover stay blocked.
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        _op(RecoverSession(session=root))
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        _op(EvaluateSessionRound(
            session=root, candidate=candidates[0][0], hypothesis="Still blocked",
        ))
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        _op(FinalizeSession(session=root, reason="Still blocked"))

    valid_proof = {
        "schema_version": 1,
        "status": "completed",
        "domain_empty": True,
        "startup_incomplete": True,
        "startup_id": record["startup_id"],
        "instance_id": None,
        "lease_id": record["lease_id"],
        "service_id": record["service_id"],
        "device": record["device"],
        "lease_dir": record["lease_dir"],
    }

    # Mismatched startup_id, lease_id, or missing startup_incomplete stay rejected.
    for name, bad_payload in (
        ("wrong-startup", {**valid_proof, "startup_id": "wrong-startup"}),
        ("wrong-lease", {**valid_proof, "lease_id": "wrong-lease"}),
        ("missing-flag", {**valid_proof, "startup_incomplete": False}),
        ("fake-instance", {**valid_proof, "instance_id": "invented"}),
    ):
        bad_path = tmp_path / f"early-{name}.json"
        atomic_write_json(bad_path, bad_payload)
        with pytest.raises(ValueError, match="Resident cleanup receipt"):
            _op(RecoverSession(session=root, cleanup_receipt=bad_path))
        assert read_owner_record(root)["state"] == "unverified_terminal"
        with pytest.raises(LeaseError, match="device quarantined"):
            lease.acquire(profile.device)

    # Matching early-startup proof clears owner record and quarantine cleanly.
    proof_path = tmp_path / "early-valid-proof.json"
    atomic_write_json(proof_path, valid_proof)
    recovered = _op(RecoverSession(session=root, cleanup_receipt=proof_path))
    assert recovered["state"] == "active"
    assert recovered["resident_reconciled"]["startup_id"] == record["startup_id"]
    assert recovered["resident_reconciled"]["instance_id"] is None
    assert recovered["resident_reconciled"]["quarantine_cleared"] is True
    assert not (root / "service-search-owner.json").exists()
    with lease.acquire(profile.device):
        pass


def _wait_pid_exit(pid: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            return
    pytest.fail(f"process {pid} did not exit within {timeout}s")


def test_batch1_supervisor_sigkill_after_open_keeps_service_identity_and_blocks_recovery(
    tmp_path, monkeypatch,
):
    from inferrsi.harness.executor.serving import box_resident

    root, _, candidates, profile, _, lease = _resident_campaign(tmp_path)
    real_begin_stage = box_resident.ResidentBoxProxy.begin_stage
    captured: dict[str, int | dict | None] = {"mid": None, "service_pgid": None}

    def kill_supervisor_after_open(self, name, deadline):
        if captured["mid"] is None:
            mid = read_owner_record(root)
            assert mid is not None
            assert mid["state"] == "busy"
            assert type(mid.get("service_pid")) is int and mid["service_pid"] > 0
            assert type(mid.get("service_pgid")) is int and mid["service_pgid"] > 0
            captured["mid"] = mid
            captured["service_pgid"] = mid["service_pgid"]
            os.kill(mid["supervisor_pid"], signal.SIGKILL)
            os.waitpid(mid["supervisor_pid"], 0)
        return real_begin_stage(self, name, deadline)

    monkeypatch.setattr(
        box_resident.ResidentBoxProxy, "begin_stage", kill_supervisor_after_open,
    )
    try:
        failed = _op(
            ScreenServiceCandidates(session=root, candidates=(candidates[0][0],)),
            box_search_profiles={profile.registration: profile}, box_search_lease=lease,
        )
        assert failed["status"] == "inconclusive", failed
        assert failed["cleanup_verified"] is False

        record = read_owner_record(root)
        mid = captured["mid"]
        assert isinstance(mid, dict)
        assert record is not None
        assert record["state"] == "unverified_terminal"
        assert record["service_pid"] == mid["service_pid"]
        assert record["service_pgid"] == mid["service_pgid"]
        os.kill(record["service_pid"], 0)

        proof_path = tmp_path / "batch1-proof.json"
        atomic_write_json(
            proof_path,
            {
                "schema_version": 1,
                "status": "completed",
                "domain_empty": True,
                "instance_id": record["instance_id"],
                "lease_id": record["lease_id"],
                "service_id": record["service_id"],
                "device": record["device"],
                "lease_dir": record["lease_dir"],
            },
        )
        with pytest.raises(ValueError, match="still live"):
            _op(RecoverSession(session=root, cleanup_receipt=proof_path))
        assert read_owner_record(root)["state"] == "unverified_terminal"
        with pytest.raises(LeaseError, match="device quarantined"):
            lease.acquire(profile.device)

        os.killpg(record["service_pgid"], signal.SIGKILL)
        _wait_pid_exit(record["service_pid"])
        captured["service_pgid"] = None

        recovered = _op(RecoverSession(session=root, cleanup_receipt=proof_path))
        assert recovered["state"] == "active"
        assert recovered["resident_reconciled"]["quarantine_cleared"] is True
        assert not (root / "service-search-owner.json").exists()
        with lease.acquire(profile.device):
            pass
    finally:
        pgid = captured["service_pgid"]
        if isinstance(pgid, int) and pgid > 0:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_reconcile_resident_cleanup_checks_service_owner_receipt_defense_in_depth(tmp_path):
    from inferrsi.harness.executor.serving import box_resident

    root, _, _, profile, _, lease = _resident_campaign(tmp_path)
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        resident_rel = "search/resident-mid-open"
        service_dir = root / resident_rel / "service"
        service_dir.mkdir(parents=True)
        service_owner_path = service_dir / "owner.json"
        atomic_write_json(
            service_owner_path,
            {"pid": sleeper.pid, "process_group_id": sleeper.pid, "domain_empty": None},
        )
        lease.quarantine(profile.device, "mid-open supervisor lost")
        box_resident.write_owner_record(
            root,
            {
                "schema_version": box_resident.RESIDENT_SCHEMA_VERSION,
                "mode": box_resident.RESIDENT_MODE,
                "state": "unverified_terminal",
                "path": resident_rel,
                "supervisor_nonce": "mid-open-nonce",
                "service_id": "mid-open-service",
                "instance_id": "mid-open-instance",
                "lease_id": "mid-open-lease",
                "device": profile.device,
                "lease_dir": str(lease.directory.resolve()),
            },
        )
        proof_path = tmp_path / "mid-open-proof.json"
        atomic_write_json(
            proof_path,
            {
                "schema_version": 1,
                "status": "completed",
                "domain_empty": True,
                "instance_id": "mid-open-instance",
                "lease_id": "mid-open-lease",
                "service_id": "mid-open-service",
                "device": profile.device,
                "lease_dir": str(lease.directory.resolve()),
            },
        )

        with pytest.raises(ValueError, match="still live"):
            _op(RecoverSession(session=root, cleanup_receipt=proof_path))
        assert read_owner_record(root)["state"] == "unverified_terminal"
        with pytest.raises(LeaseError, match="device quarantined"):
            lease.acquire(profile.device)

        os.killpg(sleeper.pid, signal.SIGKILL)
        sleeper.wait(timeout=5.0)

        service_owner_path.write_text("{corrupt", encoding="utf-8")
        with pytest.raises(ValueError, match="unreadable"):
            _op(RecoverSession(session=root, cleanup_receipt=proof_path))

        service_owner_path.write_text("[1, 2]", encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object"):
            _op(RecoverSession(session=root, cleanup_receipt=proof_path))

        atomic_write_json(service_owner_path, {"pid": "bad", "process_group_id": None})
        with pytest.raises(ValueError, match="invalid"):
            _op(RecoverSession(session=root, cleanup_receipt=proof_path))

        outside = tmp_path / "outside-owner.json"
        atomic_write_json(outside, {"pid": None, "process_group_id": None})
        service_owner_path.unlink()
        service_owner_path.symlink_to(outside)
        with pytest.raises(ValueError, match="Symbolic"):
            _op(RecoverSession(session=root, cleanup_receipt=proof_path))

        service_owner_path.unlink()
        atomic_write_json(
            service_owner_path,
            {"pid": sleeper.pid, "process_group_id": sleeper.pid, "domain_empty": True},
        )
        recovered = _op(RecoverSession(session=root, cleanup_receipt=proof_path))
        assert recovered["state"] == "active"
        assert recovered["resident_reconciled"]["quarantine_cleared"] is True
        assert not (root / "service-search-owner.json").exists()
        with lease.acquire(profile.device):
            pass
    finally:
        if sleeper.poll() is None:
            try:
                os.killpg(sleeper.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            sleeper.wait(timeout=5.0)


def test_batch1_failure_persists_updated_post_launch_instance_id_matching_search_json(
    tmp_path, monkeypatch,
):
    from inferrsi.harness.executor.serving import box_resident

    root, _, candidates, profile, _, lease = _resident_campaign(tmp_path)
    real_rpc = box_resident._rpc
    real_begin_stage = box_resident.ResidentBoxProxy.begin_stage
    live_instance_id = "post-launch-live-instance-id"
    state: dict[str, object] = {"pre_launch_instance_id": None, "service_pgid": None}

    def rpc_with_post_launch_identity(socket_path, payload, timeout=15.0):
        reply = real_rpc(socket_path, payload, timeout)
        if payload.get("action") == "ping" and reply.get("ok"):
            state["pre_launch_instance_id"] = reply["instance_id"]
        elif payload.get("action") == "open" and reply.get("ok"):
            reply = {**reply, "instance_id": live_instance_id}
        return reply

    def kill_supervisor_on_first_stage(self, name, deadline):
        if state["service_pgid"] is None:
            mid = read_owner_record(root)
            assert mid is not None
            assert mid["instance_id"] == live_instance_id
            state["service_pgid"] = mid["service_pgid"]
            os.kill(mid["supervisor_pid"], signal.SIGKILL)
            os.waitpid(mid["supervisor_pid"], 0)
            os.killpg(mid["service_pgid"], signal.SIGKILL)
            _wait_pid_exit(mid["service_pid"])
        return real_begin_stage(self, name, deadline)

    monkeypatch.setattr(box_resident, "_rpc", rpc_with_post_launch_identity)
    monkeypatch.setattr(
        box_resident.ResidentBoxProxy, "begin_stage", kill_supervisor_on_first_stage,
    )
    try:
        failed = _op(
            ScreenServiceCandidates(session=root, candidates=(candidates[0][0],)),
            box_search_profiles={profile.registration: profile}, box_search_lease=lease,
        )
        assert failed["status"] == "inconclusive", failed
        assert failed["cleanup_verified"] is False
        assert state["pre_launch_instance_id"] != live_instance_id

        (search_json_path,) = (root / "search").glob("*/search.json")
        search_doc = service_io.read(search_json_path)
        owner = read_owner_record(root)
        assert owner is not None
        assert owner["state"] == "unverified_terminal"
        assert search_doc["instance_id"] == live_instance_id
        assert owner["instance_id"] == search_doc["instance_id"]
        assert type(owner.get("service_pid")) is int and owner["service_pid"] > 0
        assert type(owner.get("service_pgid")) is int and owner["service_pgid"] > 0

        stale_proof = tmp_path / "stale-instance-proof.json"
        atomic_write_json(
            stale_proof,
            {
                "schema_version": 1,
                "status": "completed",
                "domain_empty": True,
                "instance_id": state["pre_launch_instance_id"],
                "lease_id": owner["lease_id"],
                "service_id": owner["service_id"],
                "device": owner["device"],
                "lease_dir": owner["lease_dir"],
            },
        )
        with pytest.raises(ValueError, match="instance_id"):
            _op(RecoverSession(session=root, cleanup_receipt=stale_proof))

        live_proof = tmp_path / "live-instance-proof.json"
        atomic_write_json(
            live_proof,
            {
                "schema_version": 1,
                "status": "completed",
                "domain_empty": True,
                "instance_id": search_doc["instance_id"],
                "lease_id": owner["lease_id"],
                "service_id": owner["service_id"],
                "device": owner["device"],
                "lease_dir": owner["lease_dir"],
            },
        )
        recovered = _op(RecoverSession(session=root, cleanup_receipt=live_proof))
        assert recovered["state"] == "active"
        assert recovered["resident_reconciled"]["instance_id"] == live_instance_id
        assert not (root / "service-search-owner.json").exists()
        with lease.acquire(profile.device):
            pass
    finally:
        pgid = state["service_pgid"]
        if isinstance(pgid, int) and pgid > 0:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    fake_root = tmp_path / "supervisor-post-spawn-error"
    fake_root.mkdir()
    nonce = "sup-nonce-post-spawn"
    box_resident.write_owner_record(
        fake_root,
        {
            "schema_version": box_resident.RESIDENT_SCHEMA_VERSION,
            "mode": box_resident.RESIDENT_MODE,
            "state": "busy",
            "supervisor_nonce": nonce,
            "instance_id": "pre-launch-id",
            "lease_id": "lease-1",
        },
    )
    sup = object.__new__(box_resident._ResidentSupervisor)
    sup.root = fake_root
    sup.nonce = nonce
    sup.state = "busy"
    sup.last_activity = 0.0
    sup.parent_restored = False
    sup.isolated = False
    sup.stop_meta = None
    sup.settings = {"sampling": {"stage_timeout_seconds": 5.0}}

    class _FakeManaged:
        formal = False

        def __init__(self):
            self.process = None
            self.owner = None
            self.box = None
            self.start_identity = type(
                "_Id", (), {"instance_id": "pre-launch-id", "lease_id": "lease-1"}
            )()
            self.loaded_root = fake_root
            self.loaded_revision = "rev-1"
            self.service_receipt = fake_root / "service-endpoint.json"

        def open(self, *args, **kwargs):
            self.process = type("_Proc", (), {"pid": 424242})()
            self.owner = {"pid": 424242, "process_group_id": 424242}
            self.start_identity = type(
                "_Id", (), {"instance_id": live_instance_id, "lease_id": "lease-1"}
            )()
            raise RuntimeError("post-spawn readiness check failed")

    sup.managed = _FakeManaged()
    reply = sup._handle(
        {
            "action": "open",
            "nonce": nonce,
            "workspace": str(fake_root),
            "argv": ["true"],
            "environment": {},
            "expected": {},
            "pending": {"role": "baseline"},
            "remaining_seconds": 5.0,
            "evidence": {},
        }
    )
    assert reply["ok"] is False
    assert reply["service_pid"] == 424242
    assert reply["service_pgid"] == 424242
    assert reply["instance_id"] == live_instance_id
    persisted = read_owner_record(fake_root)
    assert persisted["service_pid"] == 424242
    assert persisted["service_pgid"] == 424242
    assert persisted["instance_id"] == live_instance_id


def test_reconcile_resident_cleanup_allows_missing_service_owner_and_blocks_nonregular(
    tmp_path, monkeypatch,
):
    from inferrsi.harness.executor.serving import box_resident

    root, _, _, profile, _, lease = _resident_campaign(tmp_path)
    exited_sup = subprocess.Popen(
        [sys.executable, "-c", "pass"],
        start_new_session=True,
    )
    exited_sup.wait(timeout=5.0)
    resident_rel = "search/resident-pre-spawn"
    resident_dir = root / resident_rel
    service_dir = resident_dir / "service"
    service_dir.mkdir(parents=True)
    service_owner_path = service_dir / "owner.json"
    lease.quarantine(profile.device, "spawn failed before creating service owner")
    box_resident.write_owner_record(
        root,
        {
            "schema_version": box_resident.RESIDENT_SCHEMA_VERSION,
            "mode": box_resident.RESIDENT_MODE,
            "state": "unverified_terminal",
            "path": resident_rel,
            "supervisor_nonce": "pre-spawn-nonce",
            "supervisor_pid": exited_sup.pid,
            "supervisor_pgid": exited_sup.pid,
            "service_id": "pre-spawn-service",
            "instance_id": "pre-spawn-instance",
            "lease_id": "pre-spawn-lease",
            "device": profile.device,
            "lease_dir": str(lease.directory.resolve()),
        },
    )
    proof_path = tmp_path / "pre-spawn-proof.json"
    atomic_write_json(
        proof_path,
        {
            "schema_version": 1,
            "status": "completed",
            "domain_empty": True,
            "instance_id": "pre-spawn-instance",
            "lease_id": "pre-spawn-lease",
            "service_id": "pre-spawn-service",
            "device": profile.device,
            "lease_dir": str(lease.directory.resolve()),
        },
    )

    service_owner_path.mkdir()
    with pytest.raises(ValueError, match="regular JSON file"):
        _op(RecoverSession(session=root, cleanup_receipt=proof_path))
    assert read_owner_record(root)["state"] == "unverified_terminal"
    service_owner_path.rmdir()

    service_owner_path.symlink_to(tmp_path / "missing-target-owner.json")
    with pytest.raises(ValueError, match="Symbolic"):
        _op(RecoverSession(session=root, cleanup_receipt=proof_path))
    assert read_owner_record(root)["state"] == "unverified_terminal"
    service_owner_path.unlink()

    service_owner_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        _op(RecoverSession(session=root, cleanup_receipt=proof_path))
    assert read_owner_record(root)["state"] == "unverified_terminal"

    service_owner_path.write_text("[" * 2000 + "]" * 2000, encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable|JSON object"):
        _op(RecoverSession(session=root, cleanup_receipt=proof_path))
    assert read_owner_record(root)["state"] == "unverified_terminal"
    with pytest.raises(LeaseError, match="device quarantined"):
        lease.acquire(profile.device)

    deep_proof_path = tmp_path / "deep-proof.json"
    deep_proof_path.write_text("[" * 2000 + "]" * 2000, encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable|JSON object"):
        _op(RecoverSession(session=root, cleanup_receipt=deep_proof_path))
    assert read_owner_record(root)["state"] == "unverified_terminal"
    with pytest.raises(LeaseError, match="device quarantined"):
        lease.acquire(profile.device)

    real_loads = json.loads
    owner_sentinel = '{"sentinel": "service-owner-recursion"}'
    proof_sentinel = '{"sentinel": "cleanup-proof-recursion"}'

    def _loads_with_recursion(text, *args, **kwargs):
        if text in (owner_sentinel, proof_sentinel):
            raise RecursionError("simulated depth limit")
        return real_loads(text, *args, **kwargs)

    service_owner_path.write_text(owner_sentinel, encoding="utf-8")
    recursion_proof_path = tmp_path / "recursion-proof.json"
    recursion_proof_path.write_text(proof_sentinel, encoding="utf-8")
    with monkeypatch.context() as scoped:
        scoped.setattr(box_resident.json, "loads", _loads_with_recursion)
        with pytest.raises(ValueError, match="unreadable"):
            _op(RecoverSession(session=root, cleanup_receipt=proof_path))
        assert read_owner_record(root)["state"] == "unverified_terminal"
        with pytest.raises(LeaseError, match="device quarantined"):
            lease.acquire(profile.device)
        with pytest.raises(ValueError, match="unreadable"):
            _op(RecoverSession(session=root, cleanup_receipt=recursion_proof_path))
        assert read_owner_record(root)["state"] == "unverified_terminal"
        with pytest.raises(LeaseError, match="device quarantined"):
            lease.acquire(profile.device)

    shutil.rmtree(service_dir)
    service_dir.write_text("not-a-directory", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        _op(RecoverSession(session=root, cleanup_receipt=proof_path))
    assert read_owner_record(root)["state"] == "unverified_terminal"
    service_dir.unlink()

    assert not service_owner_path.exists()
    recovered = _op(RecoverSession(session=root, cleanup_receipt=proof_path))
    assert recovered["state"] == "active"
    assert recovered["resident_reconciled"]["quarantine_cleared"] is True
    assert not (root / "service-search-owner.json").exists()
    with lease.acquire(profile.device):
        pass


def test_retire_resident_box_waits_for_supervisor_lease_release_and_fails_closed(
    tmp_path, monkeypatch,
):
    from inferrsi.harness.executor.serving import box_resident

    root, _, _, profile, _, lease = _resident_campaign(tmp_path)
    exited_sup = subprocess.Popen(
        [sys.executable, "-c", "pass"],
        start_new_session=True,
    )
    exited_sup.wait(timeout=5.0)
    monkeypatch.setattr(
        box_resident,
        "_rpc",
        lambda *_args, **_kwargs: {
            "ok": True,
            "retired": True,
            "cleanup_verified": True,
            "domain_empty": True,
        },
    )

    def _write_idle(**overrides) -> None:
        record = {
            "schema_version": box_resident.RESIDENT_SCHEMA_VERSION,
            "mode": box_resident.RESIDENT_MODE,
            "state": "idle_ready",
            "path": "search/resident-retire-wait",
            "supervisor_nonce": "retire-wait-nonce",
            "supervisor_socket": str(tmp_path / "fake.sock"),
            "supervisor_pid": exited_sup.pid,
            "supervisor_pgid": exited_sup.pid,
            "service_id": "retire-wait-service",
            "instance_id": "retire-wait-instance",
            "lease_id": "retire-wait-lease",
            "device": profile.device,
            "lease_dir": str(lease.directory.resolve()),
        }
        record.update(overrides)
        box_resident.write_owner_record(root, record)

    _write_idle()
    acquired = threading.Event()
    released = threading.Event()

    def _hold_temporarily() -> None:
        with lease.acquire(profile.device):
            acquired.set()
            time.sleep(0.2)
        released.set()

    holder = threading.Thread(target=_hold_temporarily, daemon=True)
    holder.start()
    try:
        assert acquired.wait(timeout=5.0)
        assert retire_resident_box(root, timeout=5.0) is True
        assert released.is_set()
    finally:
        holder.join(timeout=5.0)
    assert not (root / "service-search-owner.json").exists()
    with lease.acquire(profile.device):
        pass

    zombie_holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess, sys, time; "
                "p = subprocess.Popen([sys.executable, '-c', 'pass']); "
                "time.sleep(0.15); "
                "print(p.pid, flush=True); "
                "time.sleep(30)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert zombie_holder.stdout is not None
        zombie_pid = int(zombie_holder.stdout.readline().strip())
        _write_idle(supervisor_pid=zombie_pid, supervisor_pgid=zombie_pid)
        assert retire_resident_box(root, timeout=2.0) is True
        assert not (root / "service-search-owner.json").exists()
    finally:
        zombie_holder.kill()
        zombie_holder.wait(timeout=5.0)

    _write_idle()
    with lease.acquire(profile.device):
        assert retire_resident_box(root, timeout=0.15) is False
    stuck = read_owner_record(root)
    assert stuck is not None
    assert stuck["state"] == "unverified_terminal"
    assert "release device lease" in stuck.get("terminal_reason", "")

    symlink_lease_dir = tmp_path / "lease-link"
    symlink_lease_dir.symlink_to(lease.directory)
    for bad_fields in (
        {"lease_dir": None},
        {"device": None},
        {"lease_dir": str(tmp_path / "nonexistent-lease-dir")},
        {"lease_dir": str(symlink_lease_dir)},
    ):
        _write_idle(**bad_fields)
        assert retire_resident_box(root, timeout=0.2) is False
        failed_rec = read_owner_record(root)
        assert failed_rec is not None
        assert failed_rec["state"] == "unverified_terminal"


def test_resolve_resident_idle_timeout_seconds_precedence_and_validation():
    from inferrsi.harness.executor.serving._plan import (
        DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS,
        parse_box_zygote_settings,
        resolve_resident_idle_timeout_seconds,
        validate_service_settings,
    )

    assert resolve_resident_idle_timeout_seconds(None) == DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS
    assert resolve_resident_idle_timeout_seconds({}) == DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS
    assert (
        resolve_resident_idle_timeout_seconds({"box_resident": None})
        == DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS
    )
    assert (
        resolve_resident_idle_timeout_seconds({"box_resident": {"enabled": True}})
        == DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS
    )
    assert (
        resolve_resident_idle_timeout_seconds(
            {"box_resident": {"enabled": True, "idle_timeout_seconds": None}},
        )
        == DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS
    )
    # Default Zygote timeout (no explicit box_zygote.idle_timeout_seconds) preserves 300s default.
    assert (
        resolve_resident_idle_timeout_seconds({"box_zygote": {"enabled": True}})
        == DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS
    )
    assert (
        resolve_resident_idle_timeout_seconds(
            {"box_zygote": {"enabled": True, "idle_timeout_seconds": None}},
        )
        == DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS
    )
    # Disabled Zygote does not override the resident default.
    assert (
        resolve_resident_idle_timeout_seconds(
            {"box_zygote": {"enabled": False, "idle_timeout_seconds": 1800}},
        )
        == DEFAULT_RESIDENT_IDLE_TIMEOUT_SECONDS
    )

    # Enabled Zygote with explicit idle_timeout_seconds aligns omitted resident idle timeout.
    assert resolve_resident_idle_timeout_seconds(
        {"box_zygote": {"enabled": True, "idle_timeout_seconds": 1800}},
    ) == 1800.0
    assert resolve_resident_idle_timeout_seconds(
        {"box_zygote": {"idle_timeout_seconds": 120}},
    ) == 120.0
    assert resolve_resident_idle_timeout_seconds(
        {
            "box_resident": {"enabled": True},
            "box_zygote": {"enabled": True, "idle_timeout_seconds": 1800},
        },
    ) == 1800.0
    assert resolve_resident_idle_timeout_seconds(
        {
            "box_resident": {"enabled": True, "idle_timeout_seconds": None},
            "box_zygote": {"enabled": True, "idle_timeout_seconds": 1800},
        },
    ) == 1800.0

    # Explicit box_resident.idle_timeout_seconds always wins (shorter or longer).
    assert resolve_resident_idle_timeout_seconds(
        {
            "box_resident": {"enabled": True, "idle_timeout_seconds": 45},
            "box_zygote": {"enabled": True, "idle_timeout_seconds": 1800},
        },
    ) == 45.0
    assert resolve_resident_idle_timeout_seconds(
        {
            "box_resident": {"enabled": True, "idle_timeout_seconds": 3600},
            "box_zygote": {"enabled": True, "idle_timeout_seconds": 1800},
        },
    ) == 3600.0

    for bad in (
        {"box_resident": "invalid"},
        {"box_resident": 123},
        {"box_resident": ["bad"]},
        {"box_resident": True},
        {"box_resident": {"enabled": "yes"}},
        {"box_resident": {"enabled": 1}},
        {"box_resident": {"enabled": None}},
        {"box_resident": {"enabled": True, "idle_timeout_seconds": 0}},
        {"box_resident": {"enabled": True, "idle_timeout_seconds": -5}},
        {"box_resident": {"enabled": True, "idle_timeout_seconds": True}},
        {"box_resident": {"enabled": True, "idle_timeout_seconds": False}},
        {"box_resident": {"enabled": True, "idle_timeout_seconds": float("nan")}},
        {"box_resident": {"enabled": True, "idle_timeout_seconds": float("inf")}},
        {"box_resident": {"enabled": True, "idle_timeout_seconds": 10**400}},
        {"box_resident": {"enabled": True, "idle_timeout_seconds": "60"}},
        {"box_resident": {"enabled": False, "idle_timeout_seconds": -1}},
    ):
        with pytest.raises(ValueError, match="box_resident"):
            resolve_resident_idle_timeout_seconds(bad)

    with pytest.raises(ValueError, match="finite"):
        parse_box_zygote_settings({"box_zygote": {"idle_timeout_seconds": 10**400}})

    cfg = settings()
    cfg["box_resident"] = {"enabled": True}
    cfg["box_zygote"] = {"enabled": True, "idle_timeout_seconds": 1800}
    validate_service_settings(cfg)

    for bad_resident in (
        "invalid",
        {"enabled": "yes"},
        {"enabled": True, "idle_timeout_seconds": True},
        {"enabled": True, "idle_timeout_seconds": 0},
    ):
        bad_cfg = {**settings(), "box_resident": bad_resident}
        with pytest.raises(ValueError, match="box_resident"):
            validate_service_settings(bad_cfg)


def test_resident_supervisor_inherits_explicit_zygote_idle_timeout_in_screen_and_round(
    tmp_path, monkeypatch,
):
    # 1. screen-candidates with box_resident.idle_timeout_seconds omitted inherits Zygote timeout.
    screen_dir = tmp_path / "screen"
    root, _, candidates, _, profile_path, lease = _resident_campaign(
        screen_dir,
        omit_resident_idle=True,
        box_zygote={"enabled": True, "idle_timeout_seconds": 1800.0},
    )
    try:
        screen_res = _run_cli_screen(root, candidates[0][0], profile_path, lease.directory)
        assert screen_res["status"] == "completed", screen_res
        owner = read_owner_record(root)
        assert owner is not None and owner["state"] == "idle_ready"
        assert owner["idle_timeout_seconds"] == 1800.0
        bootstrap = json.loads(
            (root / owner["path"] / "supervisor-bootstrap.json").read_text(encoding="utf-8"),
        )
        assert bootstrap["idle_timeout_seconds"] == 1800.0
    finally:
        assert retire_resident_box(root, timeout=10.0) is True

    # 2. formal session round with box_resident omitted completely also inherits Zygote timeout.
    round_dir = tmp_path / "round"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(round_dir / "leases"))
    round_root, _, round_candidates, _, _, _ = _resident_campaign(
        round_dir,
        formal="reject",
        omit_box_resident=True,
        box_zygote={"enabled": True, "idle_timeout_seconds": 1800.0},
    )
    try:
        completed, _ = _run_cli_round(round_root, round_candidates[0][0])
        assert completed.returncode == 0, completed.stderr
        owner = read_owner_record(round_root)
        assert owner is not None and owner["state"] == "idle_ready"
        assert owner["idle_timeout_seconds"] == 1800.0
        bootstrap = json.loads(
            (round_root / owner["path"] / "supervisor-bootstrap.json").read_text(encoding="utf-8"),
        )
        assert bootstrap["idle_timeout_seconds"] == 1800.0
    finally:
        assert retire_resident_box(round_root, timeout=10.0) is True


_NATIVE_UDS_PROFILE_PROTOCOL = '''import json
import os
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

from inferrsi.harness.records.atomic_json import atomic_write_json


def _post(endpoint, payload):
    req = Request(
        endpoint + "/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    phase, receipt_path, result_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    binding = json.loads(Path(os.environ["INFERRSI_ATTEMPT_REQUEST"]).read_text(encoding="utf-8"))
    if phase == "precheck":
        atomic_write_json(result_path, {"status": "completed", "passed": True})
        return
    until = time.monotonic() + 10.0
    while not receipt_path.is_file() and time.monotonic() < until:
        time.sleep(0.01)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    endpoint = receipt["endpoint"]
    if phase == "ready":
        with urlopen(endpoint + "/health", timeout=5) as resp:
            assert resp.status == 200
        atomic_write_json(
            result_path,
            {
                "status": "completed",
                "binding": binding,
                "ready": True,
                "ownership": "local_process_domain",
                "owner_pid": receipt["owner_pid"],
                "loaded_root": receipt["loaded_root"],
                "loaded_revision": receipt["loaded_revision"],
                "profiler": {
                    "trace_directory": receipt.get("profile_trace_directory", "profile-traces"),
                },
            },
        )
        return
    if phase == "stop":
        atomic_write_json(
            result_path,
            {"status": "completed", "binding": binding, "cleanup_complete": True},
        )
        return
    if phase == "profile_workload":
        window = json.loads(os.environ["INFERRSI_PROFILE_WINDOW"])
        workload = os.environ["INFERRSI_PROFILE_WORKLOAD"]
        sleep_s = float(os.environ.get("TEST_PROFILE_ACTIVE_SLEEP", "0"))
        if sleep_s > 0 and window["phase"] == "active":
            time.sleep(sleep_s)
        for _ in range(window["count"]):
            _post(
                endpoint,
                {
                    "prompt": "graph-narrow",
                    "max_tokens": 2,
                    "return_token_ids": True,
                    "n": 1,
                },
            )
        atomic_write_json(
            result_path,
            {
                "status": "completed",
                "binding": binding,
                "workload": workload,
                "window": window,
            },
        )
        return
    resp = _post(
        endpoint,
        {
            "prompt": "graph-narrow",
            "max_tokens": 2,
            "return_token_ids": True,
            "n": 1,
        },
    )
    tokens = resp["choices"][0]["token_ids"]
    latency = {6: 80.0, 8: 60.0}.get(tokens[0], 100.0)
    body = {"status": "completed", "binding": binding}
    if phase == "measure":
        body["scenarios"] = {
            "a": {
                "workload": "synthetic",
                "requests": 1,
                "successes": 1,
                "latency": latency,
                "units": {"latency": "ms"},
            }
        }
    elif phase == "quality":
        body.update(
            dataset="synthetic",
            scorer="exact-v1",
            unit="points",
            samples=1,
            quality=1,
        )
    atomic_write_json(result_path, body)


if __name__ == "__main__":
    main()
'''


def _native_uds_profile_campaign(
    tmp_path,
    *,
    formal=True,
    allow_box_search=None,
    profile_timeout_seconds=15.0,
    fixture_flags=None,
):
    from inferrsi.apps.cli import main as cli_main

    native_fixture_dir = REPO_ROOT / "tests/box/vllm_common"
    src_dir = REPO_ROOT / "src"
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    _git(repo, "init", "-q")

    fixture_src = (native_fixture_dir / "native_fixture.py").read_text(encoding="utf-8")
    (repo / "fake_jit.py").write_text(
        (native_fixture_dir / "fake_jit.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (repo / "native_fixture.py").write_text(fixture_src, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "Native baseline")
    baseline = _git(repo, "rev-parse", "HEAD")

    candidates = []
    for name, replacement in (("cand-1", "return value + 6"), ("cand-2", "return value + 8")):
        cand = tmp_path / name
        _git(repo, "worktree", "add", "--quiet", "--detach", str(cand), baseline)
        edited = fixture_src.replace("return value + 1", replacement, 1)
        (cand / "native_fixture.py").write_text(edited, encoding="utf-8")
        _git(cand, "add", ".")
        _git(cand, "commit", "-qm", f"Native {name}")
        candidates.append((cand, _git(cand, "rev-parse", "HEAD")))

    http_cli = tmp_path / "vllm-http-cli"
    http_cli.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.path.append({str(native_fixture_dir)!r})\n"
        "from test_native_http_lab import _serve_public_http\n"
        "if __name__ == '__main__':\n"
        "    _serve_public_http(sys.argv[1:])\n",
        encoding="utf-8",
    )
    http_cli.chmod(0o700)

    (protocol / "protocol.py").write_text(_NATIVE_UDS_PROFILE_PROTOCOL, encoding="utf-8")
    (protocol / "independent_srv.py").write_text(
        "import json, os, sys\n"
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
        "from pathlib import Path\n"
        "import native_fixture\n"
        "from inferrsi.harness.records.atomic_json import atomic_write_json\n"
        "receipt_path = Path(sys.argv[1])\n"
        "binding = json.loads(Path(os.environ['INFERRSI_ATTEMPT_REQUEST']).read_text())\n"
        "loaded_root = str(Path(native_fixture.__file__).resolve().parent)\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.end_headers()\n"
        "    def do_POST(self):\n"
        "        n = int(self.headers.get('Content-Length', '0'))\n"
        "        self.rfile.read(n)\n"
        "        toks = [native_fixture.render_token(0), native_fixture.render_token(1)]\n"
        "        body = json.dumps({'choices': [{'token_ids': toks}]}).encode()\n"
        "        self.send_response(200); self.send_header('Content-Length', str(len(body)))\n"
        "        self.end_headers(); self.wfile.write(body)\n"
        "with ThreadingHTTPServer(('127.0.0.1', 0), H) as s:\n"
        "    atomic_write_json(receipt_path, {'endpoint': f'http://127.0.0.1:{s.server_port}',\n"
        "        'owner_pid': os.getpid(), 'loaded_root': loaded_root,\n"
        "        'loaded_revision': binding['revision']})\n"
        "    s.serve_forever()\n",
        encoding="utf-8",
    )

    flags = {
        "state_dir": str(tmp_path),
        "write_profile_trace": True,
        "nested_profile_trace": True,
        **(fixture_flags or {}),
    }
    configuration = settings()
    configuration["commands"] = {
        "precheck": [
            "{python}", "{protocol}/protocol.py", "precheck", "{service_receipt}", "{result}"
        ],
        "service": ["{python}", "{protocol}/independent_srv.py", "{service_receipt}"],
        "ready": ["{python}", "{protocol}/protocol.py", "ready", "{service_receipt}", "{result}"],
        "warmup": [
            "{python}", "{protocol}/protocol.py", "warmup", "{service_receipt}", "{result}"
        ],
        "measure": [
            "{python}", "{protocol}/protocol.py", "measure", "{service_receipt}", "{result}"
        ],
        "quality": [
            "{python}", "{protocol}/protocol.py", "quality", "{service_receipt}", "{result}"
        ],
        "stop": ["{python}", "{protocol}/protocol.py", "stop", "{service_receipt}", "{result}"],
        "profile_workload": [
            "{python}",
            "{protocol}/protocol.py",
            "profile_workload",
            "{service_receipt}",
            "{result}",
        ],
    }
    profiler_cfg = {
        "version": 1,
        "driver": "http",
        "backend": "torch-cuda",
        "decoder_version": "kineto-dir-tar-v1",
        "workload": "diag-uds",
        "window": {"kind": "requests", "warmup": 0, "active": 1},
        "scopes": ["stage"],
        "timeout_seconds": profile_timeout_seconds,
        "max_raw_bytes": 1 << 20,
    }
    if allow_box_search is not None:
        profiler_cfg["allow_box_search"] = allow_box_search
    configuration["profiler"] = profiler_cfg
    configuration["conditions"]["effective_config"] = {"native_uds_profile": True}
    configuration["sampling"]["baseline"]["repetitions"] = 1
    configuration["sampling"]["candidate"]["repetitions"] = 1
    configuration["sampling"]["stage_timeout_seconds"] = 10.0
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 1, "required_successes": 1}
    ]
    configuration["quality"]["samples"] = 1
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]
    configuration["reference_guard"] = {"disabled": True, "reason": "CPU fixture"}
    configuration["box_resident"] = {"enabled": True, "idle_timeout_seconds": 60.0}

    native_serve = {
        "backend": "vllm",
        "model": "fixture",
        "executable": str(http_cli),
        "drain": "quiesce",
        "control_plane": "native_http",
        "engine_args": {
            "worker_extension_cls": "native_fixture.CudaExtension",
            "enable_prefix_caching": False,
            "enforce_eager": True,
            "tensor_parallel_size": 1,
            "enable_expert_parallel": False,
        },
        "env": {
            "PYTHONPATH": str(src_dir),
            "BOX_HTTP_FIXTURE_FLAGS": json.dumps(flags),
            "VLLM_TORCH_PROFILER_DIR": "{trace_dir}",
        },
    }
    profile = BoxSearchProfile(
        id="cpu-native-uds-profiler",
        qualification="CPU UDS profiler fixture",
        round_qualification="CPU UDS profiler formal fixture" if formal else None,
        device="cpu-native-uds-device",
        conditions_digest=conditions_digest(configuration["conditions"]),
        protocol_digest=protocol_digest(
            protocol, configuration, python=sys.executable, prefix=[],
        ),
        module="native_fixture",
        module_path="native_fixture.py",
        targets=("render_token",),
        workload="generate",
        workload_input={"prompt": "graph-narrow", "sampling_params": {"max_tokens": 2}},
        reset_items=("kv_cache",),
        warmup_requests=1,
        participant="worker-0",
        native_serve=native_serve,
    )
    configuration["box_search_profile"] = profile.registration
    config_path = tmp_path / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Native UDS profiler fixture.\n", encoding="utf-8")
    review = service_review(
        root,
        configuration["conditions"],
        baseline,
        configuration,
        protocol,
        python=sys.executable,
        evaluation_prefix=[],
    )
    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    profile_path = tmp_path / "box-profile.json"
    atomic_write_json(profile_path, asdict(profile))
    if formal:
        args = [
            "session", "start", "project", "--session", str(root), "--repo", str(repo),
            "--include", "native_fixture.py", "--include", "fake_jit.py",
            "--protocol", str(protocol), "--instructions", str(instructions),
            "--evaluation-config", str(config_path), "--target-review", str(review),
            "--rounds", "3", "--max-minutes", "4",
            "--evaluation-timeout-seconds", "40", "--final-reserve-seconds", "30",
            "--python", sys.executable, "--box-profile", str(profile_path),
        ]
        assert cli_main(approved_start(args, overrides={"protocol.hot_reload_box": "on"})) == 0
    else:
        _op(
            StartProjectSession(
                target_review=Path(review),
                session=root,
                repo=repo,
                include=["native_fixture.py", "fake_jit.py"],
                protocol=protocol,
                instructions=instructions,
                evaluation_config=config_path,
                evaluation_mode=None,
                condition="CPU native UDS search profiler fixture",
                rounds=3,
                max_minutes=4,
                evaluation_timeout_seconds=25,
                final_reserve_seconds=30,
                python=sys.executable,
                evaluation_prefix="",
            )
        )
    _op(BaselineSession(session=root))
    _op(
        DiagnoseSession(
            session=root, bottleneck="Synthetic op", evidence=diagnosis_evidence(root),
        )
    )
    return root, baseline, candidates, profile, DeviceLease(lease_dir)


def _read_fixture_state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "fixture_state.json").read_text(encoding="utf-8"))


def test_resident_uds_profiler_multi_round_formal_and_auth_guards(tmp_path, monkeypatch, capsys):
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from inferrsi.apps.cli import main as cli_main
    from inferrsi.harness.executor.serving.box_resident import _rpc

    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    root, _, candidates, profile, lease = _native_uds_profile_campaign(tmp_path, formal=True)

    def run_round(number, candidate):
        capsys.readouterr()
        status = cli_main(
            [
                "session", "round", "--session", str(root),
                "--candidate", str(candidate), "--hypothesis", f"UDS profile round {number}",
            ]
        )
        out = capsys.readouterr()
        assert status == 0, (out.out, out.err)
        attempt_dir = next((root / f"rounds/round-{number:02d}").glob("attempt-*"))
        return attempt_dir, service_io.read(attempt_dir / "observation.json")

    try:
        _, obs1 = run_round(1, candidates[0][0])
        exec1 = obs1["execution"]
        assert exec1["evaluation_path"] == "box"
        assert exec1["profile_cleanup_verified"] is True
        assert obs1["profiling"]["available"] is True
        owner1 = read_owner_record(root)
        assert owner1 is not None and owner1["state"] == "idle_ready"
        resident_dir = root / owner1["path"]
        trace_dir = resident_dir / "profile-traces"
        assert trace_dir.is_dir() and list(trace_dir.iterdir()) == []
        state1 = _read_fixture_state(tmp_path)
        assert state1["profile_start_calls"] == 1
        assert state1["profile_stop_calls"] == 1

        receipt = service_io.read(resident_dir / "service-endpoint.json")
        for route in ("/start_profile", "/stop_profile"):
            with pytest.raises(HTTPError) as rejected:
                urlopen(
                    Request(
                        receipt["endpoint"] + route,
                        data=b"{}",
                        headers={
                            "Content-Type": "application/json",
                            "X-Inferrsi-Box-Profiler": "forged-stage",
                        },
                    ),
                    timeout=3,
                )
            assert rejected.value.code == 403

        bad_nonce_reply = _rpc(
            owner1["supervisor_socket"],
            {
                "action": "profile_start",
                "nonce": "wrong-nonce",
                "stage_id": "any",
                "remaining_seconds": 5.0,
            },
        )
        assert bad_nonce_reply["ok"] is False
        assert "unauthorized" in bad_nonce_reply["error"]

        out_of_window_reply = _rpc(
            owner1["supervisor_socket"],
            {
                "action": "profile_start",
                "nonce": owner1["supervisor_nonce"],
                "stage_id": "any",
                "remaining_seconds": 5.0,
            },
        )
        assert out_of_window_reply["ok"] is False
        assert "idle_ready" in out_of_window_reply["error"]
        assert _read_fixture_state(tmp_path)["profile_start_calls"] == 1

        _, obs2 = run_round(2, candidates[1][0])
        exec2 = obs2["execution"]
        assert exec2["evaluation_path"] == "box"
        assert exec2["resident"]["reused"] is True
        assert exec2["resident"]["service_pid"] == owner1["service_pid"]
        assert exec2["resident"]["instance_id"] == owner1["instance_id"]
        assert exec2["profile_cleanup_verified"] is True
        assert obs2["profiling"]["available"] is True
        assert obs2["profiling"]["capture_id"] != obs1["profiling"]["capture_id"]
        assert list(trace_dir.iterdir()) == []
        state2 = _read_fixture_state(tmp_path)
        assert state2["profile_start_calls"] == 2
        assert state2["profile_stop_calls"] == 2

        owner2 = read_owner_record(root)
        assert owner2 is not None and owner2["state"] == "idle_ready"
        begin_busy = _rpc(
            owner2["supervisor_socket"],
            {"action": "begin_batch", "nonce": owner2["supervisor_nonce"]},
        )
        assert begin_busy["ok"] is True and begin_busy["state"] == "busy"
        busy_out_of_window = _rpc(
            owner2["supervisor_socket"],
            {
                "action": "profile_start",
                "nonce": owner2["supervisor_nonce"],
                "stage_id": "not-profile-active",
                "remaining_seconds": 5.0,
            },
        )
        assert busy_out_of_window["ok"] is False
        assert "outside authenticated profile-active stage" in busy_out_of_window["error"]
        assert _read_fixture_state(tmp_path)["profile_start_calls"] == 2
        end_busy = _rpc(
            owner2["supervisor_socket"],
            {
                "action": "end_batch",
                "nonce": owner2["supervisor_nonce"],
                "keep_alive": True,
                "client_cleanup_verified": True,
            },
        )
        assert end_busy["ok"] is True and end_busy["state"] == "idle_ready"
    finally:
        assert retire_resident_box(root, timeout=10.0) is True
    with lease.acquire(profile.device):
        pass


def test_resident_uds_profiler_active_timeout_stops_and_drains_without_publishing(
    tmp_path, monkeypatch, capsys,
):
    from inferrsi.apps.cli import main as cli_main

    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    monkeypatch.setenv("TEST_PROFILE_ACTIVE_SLEEP", "3.0")
    root, _, candidates, profile, lease = _native_uds_profile_campaign(
        tmp_path, formal=True, profile_timeout_seconds=1.0,
    )
    try:
        capsys.readouterr()
        status = cli_main(
            [
                "session", "round", "--session", str(root),
                "--candidate", str(candidates[0][0]), "--hypothesis", "Active timeout drain",
            ]
        )
        out = capsys.readouterr()
        assert status == 0, (out.out, out.err)
        attempt_dir = next((root / "rounds/round-01").glob("attempt-*"))
        obs = service_io.read(attempt_dir / "observation.json")
        execution = obs["execution"]
        assert execution["profiling_error"]["status"] == "timed_out"
        assert execution["profile"] is None
        assert not (attempt_dir / "execution/profile/capture.raw").exists()
        assert not (attempt_dir / "execution/profile/artifact-ready.json").exists()
        assert not (attempt_dir / "execution/profile/result.json").exists()
        state = _read_fixture_state(tmp_path)
        assert state["profile_start_calls"] == 1
        assert state["profile_stop_calls"] == 1
        owner = read_owner_record(root)
        assert owner is not None and owner["state"] == "idle_ready"
        trace_dir = root / owner["path"] / "profile-traces"
        assert trace_dir.is_dir() and list(trace_dir.iterdir()) == []
    finally:
        assert retire_resident_box(root, timeout=10.0) is True
    with lease.acquire(profile.device):
        pass


@pytest.mark.parametrize("fault_kind", ["stop_http_500", "drain_symlink"])
def test_resident_uds_profiler_failed_stop_or_drain_forces_service_box_retirement(
    tmp_path, monkeypatch, capsys, fault_kind,
):
    from inferrsi.apps.cli import main as cli_main

    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    flags = (
        {"stop_profile_fail_on_call": 2}
        if fault_kind == "stop_http_500"
        else {"inject_profile_symlink_on_call": 2}
    )
    root, _, candidates, profile, lease = _native_uds_profile_campaign(
        tmp_path, formal=True, fixture_flags=flags,
    )
    try:
        capsys.readouterr()
        assert (
            cli_main(
                [
                    "session", "round", "--session", str(root),
                    "--candidate", str(candidates[0][0]), "--hypothesis", "Round 1 healthy",
                ]
            )
            == 0
        )
        owner1 = read_owner_record(root)
        assert owner1 is not None and owner1["state"] == "idle_ready"

        capsys.readouterr()
        status2 = cli_main(
            [
                "session", "round", "--session", str(root),
                "--candidate", str(candidates[1][0]), "--hypothesis", f"Round 2 {fault_kind}",
            ]
        )
        out2 = capsys.readouterr()
        assert status2 == 0, (out2.out, out2.err)
        attempt2 = next((root / "rounds/round-02").glob("attempt-*"))
        obs2 = service_io.read(attempt2 / "observation.json")
        exec2 = obs2["execution"]
        assert exec2["resident"]["reused"] is True
        assert exec2["profile_cleanup_verified"] is False
        assert exec2["profile"] is None
        assert exec2["resident"]["state"] == "absent"
        assert exec2["cleanup_verified"] is True
        assert read_owner_record(root) is None
        assert not (attempt2 / "execution/profile/capture.raw").exists()
        assert not (attempt2 / "execution/profile/artifact-ready.json").exists()
        with lease.acquire(profile.device):
            pass
    finally:
        retire_resident_box(root, timeout=10.0)


def test_resident_search_profiler_opt_in_off_unchanged_and_opt_in_on_captures_non_formal(
    tmp_path,
):
    from inferrsi.harness.analyzer import replay_profile
    from inferrsi.harness.records import load_profile_receipt

    off_dir = tmp_path / "opt-in-off"
    off_dir.mkdir()
    root_off, _, cands_off, profile_off, lease_off = _native_uds_profile_campaign(
        off_dir, formal=False, allow_box_search=None,
    )
    try:
        res_off = _op(
            ScreenServiceCandidates(session=root_off, candidates=(cands_off[0][0],)),
            box_search_profiles={profile_off.registration: profile_off},
            box_search_lease=lease_off,
        )
        assert res_off["status"] == "completed", res_off
        assert res_off["resident_state"] == "idle_ready"
        cand_exec = res_off["attempts"][1]["execution"]
        profile_step = next(s for s in cand_exec["steps"] if s["id"] == "profile")
        assert profile_step == {
            "id": "profile", "status": "skipped", "reason": "diagnostic_search",
        }
        assert cand_exec["profile"] is None
        state_off = _read_fixture_state(off_dir)
        assert state_off["profile_start_calls"] == 0
        assert state_off["profile_stop_calls"] == 0
    finally:
        assert retire_resident_box(root_off, timeout=10.0) is True

    on_dir = tmp_path / "opt-in-on"
    on_dir.mkdir()
    root_on, _, cands_on, profile_on, lease_on = _native_uds_profile_campaign(
        on_dir, formal=False, allow_box_search=True,
    )
    try:
        res_on = _op(
            ScreenServiceCandidates(
                session=root_on, candidates=(cands_on[0][0], cands_on[1][0]),
            ),
            box_search_profiles={profile_on.registration: profile_on},
            box_search_lease=lease_on,
        )
        assert res_on["status"] == "completed", res_on
        assert res_on["resident_state"] == "idle_ready"
        assert res_on["cleanup_verified"] is True
        owner_on = read_owner_record(root_on)
        assert owner_on is not None and owner_on["state"] == "idle_ready"
        trace_dir = root_on / owner_on["path"] / "profile-traces"
        assert trace_dir.is_dir() and list(trace_dir.iterdir()) == []
        state_on = _read_fixture_state(on_dir)
        assert state_on["profile_start_calls"] == 2
        assert state_on["profile_stop_calls"] == 2

        capture_ids = set()
        for row in res_on["attempts"][1:]:
            execution = row["execution"]
            assert execution["qualification"] == "search_only"
            assert execution["assessment"]["eligible"] is False
            assert execution["profile_cleanup_verified"] is True
            capture_id = execution["profile"]["profile_evidence"]["capture_id"]
            capture_ids.add(capture_id)
            receipt = load_profile_receipt(root_on, capture_id)
            replayed = replay_profile(root_on, receipt)
            assert replayed["decoder_version"] == "kineto-dir-tar-v1"
        assert len(capture_ids) == 2
    finally:
        assert retire_resident_box(root_on, timeout=10.0) is True
    with lease_on.acquire(profile_on.device):
        pass
