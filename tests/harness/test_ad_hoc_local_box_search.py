"""CPU contract tests for ad_hoc_local_search_only and NativeHttpVllmLab wiring."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from inferrsi.apps.cli import main as cli_main
from inferrsi.apps.workflows.session import run
from inferrsi.harness.evaluator.service_evidence import evaluation_reason
from inferrsi.harness.executor.device_lease import DeviceLease
from inferrsi.harness.executor.serving.box_resident import read_owner_record, retire_resident_box
from inferrsi.harness.executor.serving.box_search import (
    ENROLLMENT_AD_HOC_LOCAL,
    ENROLLMENT_QUALIFIED_RESULT,
    ENROLLMENT_REGISTERED,
    BoxSearchProfile,
    NativeVllmBoxSearch,
    conditions_digest,
    protocol_digest,
    runtime_box_round_adapter,
)
from inferrsi.harness.manager import (
    BaselineSession,
    DiagnoseSession,
    FinalizeSession,
    ScreenServiceCandidates,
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
NATIVE_FIXTURE_DIR = REPO_ROOT / "tests/box/vllm_common"
SRC_DIR = REPO_ROOT / "src"


def _git(repo, *argv):
    return subprocess.check_output(
        [
            "git", "-C", str(repo), "-c", "user.name=Fixture",
            "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", *argv,
        ],
        text=True,
    ).strip()


def _commit(repo, rel_path, source):
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "Synthetic service version")
    return _git(repo, "rev-parse", "HEAD")


def _op(request, **options):
    return run(request, project=None, **options)


def _attached_campaign(tmp_path, *, enrollment_mode=ENROLLMENT_AD_HOC_LOCAL, add_profile=False):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    _git(repo, "init", "-q")
    baseline = _commit(repo, "engine.py", "def predict(value):\n    return value + 1, 100\n")
    candidate = tmp_path / "cand-1"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(candidate), baseline)
    cand_rev = _commit(candidate, "engine.py", "def predict(value):\n    return 1 + value, 80\n")

    configuration = settings()
    configuration["commands"].pop("profile")
    configuration["conditions"]["effective_config"] = {"fault": None}
    configuration["sampling"]["stage_timeout_seconds"] = 10.0
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2}
    ]
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]
    cpu_protocol = REPO_ROOT / "tests/fixtures/box_serving_protocol.py"
    shutil.copyfile(cpu_protocol, protocol / "protocol.py")

    if enrollment_mode is not None:
        configuration["box_enrollment_mode"] = enrollment_mode
    configuration["box_local_spec"] = {
        "device": "cpu-local-device",
        "module": "engine",
        "module_path": "engine.py",
        "targets": ["predict"],
        "workload": "predict",
        "workload_input": 1,
        "reset_items": ["requests"],
        "warmup_requests": 1,
        "participant": "cpu-local-process",
    }
    profile = None
    if add_profile:
        profile = BoxSearchProfile(
            id="cpu-fixture", qualification="synthetic-cpu-conformance",
            device="cpu-local-device",
            conditions_digest=conditions_digest(configuration["conditions"]),
            protocol_digest=protocol_digest(
                protocol, configuration, python=sys.executable, prefix=[],
            ),
            module="engine", module_path="engine.py", targets=("predict",),
            workload="predict", workload_input=1, reset_items=("requests",),
            warmup_requests=1, participant="cpu-local-process",
        )
        configuration["box_search_profile"] = profile.registration

    config_path = tmp_path / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Ad-hoc local Box fixture.\n", encoding="utf-8")
    review = service_review(
        root, configuration["conditions"], baseline, configuration, protocol,
        python=sys.executable, evaluation_prefix=[],
    )
    _op(StartProjectSession(
        target_review=Path(review),
        session=root, repo=repo, include=["engine.py"], protocol=protocol,
        instructions=instructions, evaluation_config=config_path,
        evaluation_mode="service_reuse",
        condition="CPU ad-hoc local fixture", rounds=2, max_minutes=4,
        evaluation_timeout_seconds=15, final_reserve_seconds=30, python=sys.executable,
        evaluation_prefix="",
    ))
    _op(BaselineSession(session=root))
    _op(DiagnoseSession(
        session=root, bottleneck="Synthetic op", evidence=diagnosis_evidence(root),
    ))
    lease = DeviceLease(tmp_path / "leases")
    return root, baseline, (candidate, cand_rev), profile, lease


def test_compound_local_spec_validates_roles_and_exclusive_module_shapes(tmp_path):
    from inferrsi.harness.executor.serving.box_search import local_box_search_spec

    protocol = tmp_path / "protocol"
    protocol.mkdir()
    (protocol / "run.py").touch()
    parent = {"protocol_path": "protocol", "conditions": {}}
    raw = {
        "device": "cpu", "workload": "predict", "workload_input": 1,
        "reset_items": [], "warmup_requests": 0, "participant": "fixture",
        "modules": [{"module": "pkg.a", "module_path": "a.py", "role": "worker"}],
        "create_module_roots": {"pkg.helpers": "pkg/helpers"},
        "companion_test_paths": ["tests/"],
        "adapter": "native_vllm_serve", "native_serve": {"model": "fixture"},
    }
    plan = {
        "evaluation_settings": {"box_enrollment_mode": ENROLLMENT_AD_HOC_LOCAL, "quality": {}},
        "service_lifetime": {"scope": "attempt"}, "python": sys.executable,
        "comparison": {"protocol": "reference_then_candidate"}, "evaluation_prefix": [],
    }

    def parse(data):
        plan["evaluation_settings"]["box_local_spec"] = data
        return local_box_search_spec(tmp_path, plan, parent, [])

    spec = parse(raw)
    assert spec is not None
    assert spec.runtime_modules[0].keys == ("pkg.a",)
    assert spec.create_module_roots == (("pkg.helpers", "pkg/helpers"),)
    assert spec.companion_test_paths == ("tests/",)
    assert parse({**raw, "worker_check_evidence": True}) is None
    # Native HTTP control plane rejects core/all roles fail-closed.
    for disallowed_role in ("all", "core"):
        bad_mods = [{"module": "pkg.a", "module_path": "a.py", "role": disallowed_role}]
        assert parse({**raw, "modules": bad_mods}) is None
    attached = {k: v for k, v in raw.items() if k not in ("adapter", "native_serve")}
    assert parse({
        **attached, "modules": [{"module": "pkg.a", "module_path": "a.py", "role": "all"}],
    }) is None
    worker_check = parse({**attached, "worker_check_evidence": True})
    assert worker_check.worker_check_evidence is True
    assert worker_check.registration != parse(attached).registration
    assert parse({**raw, "targets": []}) is None
    assert parse({**raw, "modules": [
        *raw["modules"], {"module": "pkg.a", "module_path": "other.py", "role": "worker"},
    ]}) is None


def test_ad_hoc_local_attached_serving_via_python_and_cli(tmp_path, capsys, monkeypatch):
    root, baseline, (candidate, cand_rev), _, lease = _attached_campaign(tmp_path)

    # Python API with ad_hoc_local_search_only and no pre-enrolled profile.
    result = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None, box_search_lease=lease,
    )
    assert result["status"] == "completed", result
    assert result["source"] == "box_hot_search"
    assert result["enrollment_mode"] == ENROLLMENT_AD_HOC_LOCAL
    assert result["qualification"] == "search_only"
    assert result["profile"] is None
    assert result["local_spec_digest"].startswith("sha256:")
    assert result["conditions_digest"].startswith("sha256:")
    assert result["protocol_digest"].startswith("sha256:")
    assert result["cleanup_verified"] is True
    assert [row["revision"] for row in result["attempts"]] == [baseline, cand_rev]
    for row in result["attempts"]:
        execution = row["execution"]
        assert execution["assessment"]["eligible"] is False
        box = execution["box"]
        assert box["enrollment_mode"] == ENROLLMENT_AD_HOC_LOCAL
        assert box["parent_restored"] is True
        dwv = box["drain_window_verification"]
        assert dwv["mode"] == "serving_admission_stage_ledger"
        assert dwv["verified"] is True
        assert dwv["activation_id"] == box["activation"]["identity"]["activation_id"]
        assert len(dwv["stages"]) >= 3
        assert all(stage["verified"] is True for stage in dwv["stages"])
    assert not (root / "service-search-owner.json").exists()
    with lease.acquire("cpu-local-device"):
        pass

    # CLI fails closed if --box-lease-dir is passed without INFERRSI_BOX_LEASE_DIR.
    monkeypatch.delenv("INFERRSI_BOX_LEASE_DIR", raising=False)
    cli_lease_dir = tmp_path / "cli-leases"
    with pytest.raises(SystemExit) as exc:
        cli_main([
            "session", "screen-candidates",
            "--session", str(root),
            "--candidate", str(candidate),
            "--box-lease-dir", str(cli_lease_dir),
        ])
    assert exc.value.code == 2
    assert "INFERRSI_BOX_LEASE_DIR" in capsys.readouterr().err

    # CLI with absolute INFERRSI_BOX_LEASE_DIR (no --box-profile) on ad_hoc_local_search_only.
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))
    assert cli_main([
        "session", "screen-candidates",
        "--session", str(root),
        "--candidate", str(candidate),
        "--box-lease-dir", str(lease.directory),
    ]) == 0
    cli_result = json.loads(capsys.readouterr().out)
    assert cli_result["status"] == "completed", cli_result
    assert cli_result["source"] == "box_hot_search"
    assert cli_result["enrollment_mode"] == ENROLLMENT_AD_HOC_LOCAL
    assert cli_result["profile"] is None
    assert cli_result["cleanup_verified"] is True


@pytest.mark.parametrize("mode", [ENROLLMENT_REGISTERED, None])
def test_registered_profile_mismatch_never_silently_downgrades_to_ad_hoc_local(tmp_path, mode):
    root, _, (candidate, _), profile, lease = _attached_campaign(
        tmp_path, enrollment_mode=mode, add_profile=True,
    )
    # Even though box_local_spec exists in settings, missing/mismatched registered profile
    # MUST fail closed to independent_search and never switch to ad_hoc_local_search_only.
    wrong = BoxSearchProfile(**{**asdict(profile), "id": "wrong-id"})
    for supplied in (None, {wrong.registration: wrong}):
        result = _op(
            ScreenServiceCandidates(session=root, candidates=(candidate,)),
            box_search_profiles=supplied, box_search_lease=lease,
        )
        assert result["status"] == "completed", result
        assert result["source"] == "independent_search"
        assert result["fallback_reason"] == "profile_or_frozen_policy_not_enrolled"
        assert "enrollment_mode" not in result

    # Matching registered profile succeeds with qualified_profile enrollment_mode.
    matched = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles={profile.registration: profile}, box_search_lease=lease,
    )
    assert matched["status"] == "completed", matched
    assert matched["source"] == "box_hot_search"
    assert matched["enrollment_mode"] == ENROLLMENT_QUALIFIED_RESULT
    assert matched["profile"] == profile.registration


def test_ad_hoc_local_conflicts_missing_lease_and_multifile_delta(tmp_path, capsys):
    # 1. Conflicting settings: ad_hoc_local_search_only + box_search_profile both set.
    root_conflict, _, (cand_c, _), profile_c, lease_c = _attached_campaign(
        tmp_path / "conflict", enrollment_mode=ENROLLMENT_AD_HOC_LOCAL, add_profile=True,
    )
    res_c = _op(
        ScreenServiceCandidates(session=root_conflict, candidates=(cand_c,)),
        box_search_profiles=None, box_search_lease=lease_c,
    )
    assert res_c["source"] == "independent_search"
    assert res_c["fallback_reason"] == "conflicting_box_enrollment_policy"

    # 2. Clean ad_hoc_local_search_only session: passing profile in Python or CLI fails closed.
    root, _, (candidate, _), _, lease = _attached_campaign(tmp_path / "clean")
    res_py = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles={profile_c.registration: profile_c}, box_search_lease=lease,
    )
    assert res_py["source"] == "independent_search"
    assert res_py["fallback_reason"] == "conflicting_box_enrollment_policy"

    profile_file = tmp_path / "p.json"
    profile_file.write_text(json.dumps(asdict(profile_c)) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli_main([
            "session", "screen-candidates",
            "--session", str(root),
            "--candidate", str(candidate),
            "--box-profile", str(profile_file),
            "--box-lease-dir", str(tmp_path / "leases-cli"),
        ])
    assert exc.value.code == 2
    assert "cannot be combined with ad_hoc_local_search_only" in capsys.readouterr().err

    # 3. Missing lease falls back honestly.
    res_no_lease = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None, box_search_lease=None,
    )
    assert res_no_lease["source"] == "independent_search"
    assert res_no_lease["fallback_reason"] == "box_lease_unavailable"

    # 4. Multi-file candidate diff falls back honestly (single-module Option A enforced).
    (candidate / "extra.py").write_text("# second changed file\n", encoding="utf-8")
    _git(candidate, "add", "extra.py")
    _git(candidate, "commit", "-qm", "Multi-file candidate")
    res_multi = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None, box_search_lease=lease,
    )
    assert res_multi["source"] == "independent_search"
    assert res_multi["fallback_reason"] == "candidate_delta_outside_enrolled_module"


_NATIVE_PROTOCOL_SCRIPT = '''\
"""Minimal HTTP client protocol for NativeHttpVllmLab CPU fixture."""
import json
import os
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

from inferrsi.harness.records.atomic_json import atomic_write_json


def _post(url, body):
    req = Request(
        url + "/v1/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=5) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return json.loads(resp.read().decode("utf-8")), headers


def main():
    phase = sys.argv[1]
    receipt_path = Path(sys.argv[2])
    result_path = Path(sys.argv[3])
    binding = json.loads(Path(os.environ["INFERRSI_ATTEMPT_REQUEST"]).read_text(encoding="utf-8"))
    if phase == "precheck":
        atomic_write_json(result_path, {"status": "completed", "passed": True})
        return
    until = time.monotonic() + 8
    while not receipt_path.is_file() and time.monotonic() < until:
        time.sleep(0.01)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    endpoint = receipt["endpoint"]
    if phase == "ready":
        with urlopen(endpoint + "/health", timeout=5) as resp:
            assert resp.status == 200
        atomic_write_json(result_path, {
            "status": "completed",
            "binding": binding,
            "ready": True,
            "ownership": "local_process_domain",
            "owner_pid": receipt["owner_pid"],
            "loaded_root": receipt["loaded_root"],
            "loaded_revision": receipt["loaded_revision"],
        })
        return
    if phase == "stop":
        (receipt_path.parent / "stop-called").touch()
        atomic_write_json(result_path, {
            "status": "completed", "binding": binding, "cleanup_complete": True,
        })
        return
    if phase == "measure" and os.environ.get("TEST_NATIVE_SKIP_MEASURE_HTTP") == "1":
        body = {
            "status": "completed",
            "binding": binding,
            "scenarios": {"a": {
                "workload": "synthetic",
                "requests": 1,
                "successes": 1,
                "latency": 80.0,
                "units": {"latency": "ms"},
            }},
        }
        if os.environ.get("TEST_NATIVE_FORGE_BOX_REQUESTS") == "1":
            body["box_requests"] = [{
                "stage_id": "forged-stage",
                "activation_id": "forged-activation",
                "request_id": "forged-request",
            }]
        atomic_write_json(result_path, body)
        return
    if phase == "profile":
        started = time.time()
        _post(endpoint, {"prompt": "graph-narrow", "max_tokens": 2})
        trace = result_path.parents[2] / "profile.trace"
        trace.write_text("synthetic profile")
        atomic_write_json(result_path, {
            "status": "completed", "binding": binding, "validated": True,
            "profiler_stopped": True, "artifacts": [trace.name],
            "capture_started_at": started, "capture_ended_at": time.time(),
        })
        return
    resp, _headers = _post(endpoint, {
        "prompt": "graph-narrow",
        "max_tokens": 2,
        "return_token_ids": True,
        "n": 1,
    })
    tokens = resp["choices"][0]["token_ids"]
    # Candidate shifts render_token output from [1, 2] to [6, 7], lowering synthetic latency.
    latency = {6: 80.0, 8: 60.0, 9: 50.0}.get(tokens[0], 100.0)
    body = {"status": "completed", "binding": binding}
    if phase == "measure":
        body["scenarios"] = {"a": {
            "workload": "synthetic",
            "requests": 1,
            "successes": 1,
            "latency": latency,
            "units": {"latency": "ms"},
        }}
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


def _native_campaign(
    tmp_path,
    *,
    compound=False,
    pd=False,
    pd_decode_graph=False,
    pd_plan=None,
    release_old=False,
    resident=False,
    control_plane=None,
    formal_ranks=None,
    runtime_adapter=False,
    runtime_fault="",
):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    _git(repo, "init", "-q")

    # Copy native_fixture.py and fake_jit.py into the repo as the materialized checkout.
    fixture_src = (NATIVE_FIXTURE_DIR / "native_fixture.py").read_text(encoding="utf-8")
    (repo / "fake_jit.py").write_text(
        (NATIVE_FIXTURE_DIR / "fake_jit.py").read_text(encoding="utf-8"), encoding="utf-8",
    )
    if compound:
        (repo / "native_helpers").mkdir()
        (repo / "native_helpers/__init__.py").touch()
        (repo / "native_worker.py").write_text("def offset(value):\n    return value\n")
        fixture_src = (
            fixture_src.replace(
                "from fake_jit", "import native_worker, native_helpers\nfrom fake_jit"
            )
            .replace("return value + 1", "return native_worker.offset(value) + 1", 1)
        )
    if runtime_adapter:
        worker_source = "def offset(value):\n    return value\n"
        (repo / "native_worker.py").write_text(worker_source)
        (repo / "native_other").mkdir()
        (repo / "native_other/__init__.py").touch()
        (repo / "native_other/native_other.py").write_text(
            "def bias(value):\n    return value\n\ndef gain(value):\n    return value\n",
        )
        fixture_src = fixture_src.replace(
            "from fake_jit",
            "from native_other import native_other\nimport native_worker\nfrom fake_jit",
        ).replace(
            "return value + 1",
            "return native_other.gain(native_other.bias(native_worker.offset(value))) + 1", 1,
        )
        fixture_src += """
class RuntimeExtension(CudaExtension):
    def __init__(self, caching, rank):
        import sys

        super().__init__(caching, rank)
        if rank == 1 and os.environ.get("BOX_RUNTIME_FAULT") == "missing_rank":
            sys.modules.pop("native_other.native_other")

    def box_set_instrumentation_json(self, payload_json):
        reply = super().box_set_instrumentation_json(payload_json)
        if self.rank == 1:
            fault = os.environ.get("BOX_RUNTIME_FAULT")
            if fault == "unproved_hook_removal":
                reply["enabled"] = True
            elif fault == "boolean_hook_rank":
                reply["rank"] = True
            elif fault == "float_hook_pid":
                reply["pid"] = float(reply["pid"])
            elif fault == "float_hook_generation":
                identity = reply["identity"]
                identity["generation"] = float(identity["generation"])
        return reply

    def box_boot(self, *args):
        reply = super().box_boot(*args)
        fault = os.environ.get("BOX_RUNTIME_FAULT")
        if "error" in reply or self.rank != 1 or fault not in ("partial_commit", "rollback_loss"):
            return reply
        commit = self.box_service.group_commit
        rollback = self.box_service.group_rollback

        def commit_fault(data, cache_cleared):
            command = Command.parse(data)
            edits = command.payload.get("edits", [])
            if any(edit["module"] == "native_other.native_other" for edit in edits):
                raise RuntimeError("injected runtime binding commit fault")
            return commit(data, cache_cleared)

        def rollback_fault(data):
            if fault == "rollback_loss":
                raise RuntimeError("injected unverified runtime binding rollback")
            return rollback(data)

        self.box_service.group_commit = commit_fault
        self.box_service.group_rollback = rollback_fault
        return reply
"""
        if runtime_adapter == "local":
            fixture_src += "\nAscendWorkerExtension = AscendExtension\n"
    if pd:
        package = repo / "vllm_ascend"
        package.mkdir()
        (package / "__init__.py").touch()
        for name in ("shared", "prefill", "decode"):
            (package / f"{name}.py").write_text(
                f"def render(value):\n    return value + {int(name == 'shared')}\n"
            )
    baseline = _commit(repo, "native_fixture.py", fixture_src)
    candidate = tmp_path / "cand-native"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(candidate), baseline)
    edited_src = fixture_src.replace("return value + 1", "return value + 6", 1)
    if compound:
        (candidate / "native_helpers/extra.py").write_text(
            "def add_two(value):\n    return value + 2\n"
        )
        (candidate / "native_worker.py").write_text(
            "from native_helpers.extra import add_two\n\n"
            "def offset(value):\n    return add_two(value)\n"
        )
        edited_src = fixture_src
    elif not runtime_adapter:
        assert edited_src != fixture_src
    if pd:
        cand_rev = _commit(candidate, "vllm_ascend/shared.py",
                           "def render(value):\n    return value + 6\n")
    elif runtime_adapter:
        changed_worker = worker_source.replace("return value", "return value + 5")
        cand_rev = _commit(candidate, "native_worker.py", changed_worker)
    else:
        cand_rev = _commit(candidate, "native_fixture.py", edited_src)

    http_cli = tmp_path / "vllm-http-cli"
    http_cli.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.path.append({str(NATIVE_FIXTURE_DIR)!r})\n"
        "from test_native_http_lab import _serve_public_http\n"
        "if __name__ == '__main__':\n"
        "    _serve_public_http(sys.argv[1:])\n",
        encoding="utf-8",
    )
    http_cli.chmod(0o700)

    script = _NATIVE_PROTOCOL_SCRIPT
    (protocol / "protocol.py").write_text(script, encoding="utf-8")
    # Independent baseline uses the same simple protocol via a tiny HTTP server wrapper.
    base_srv = protocol / "independent_srv.py"
    base_srv.write_text(
        "import json, os, socket, sys\n"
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

    configuration = settings()
    configuration["commands"] = {
        "precheck": ["{python}", "{protocol}/protocol.py", "precheck",
                     "{service_receipt}", "{result}"],
        "service": ["{python}", "{protocol}/independent_srv.py", "{service_receipt}"],
        "ready": ["{python}", "{protocol}/protocol.py", "ready",
                  "{service_receipt}", "{result}"],
        "warmup": ["{python}", "{protocol}/protocol.py", "warmup",
                   "{service_receipt}", "{result}"],
        "measure": ["{python}", "{protocol}/protocol.py", "measure",
                    "{service_receipt}", "{result}"],
        "quality": ["{python}", "{protocol}/protocol.py", "quality",
                    "{service_receipt}", "{result}"],
        "stop": ["{python}", "{protocol}/protocol.py", "stop",
                 "{service_receipt}", "{result}"],
    }
    configuration["conditions"]["effective_config"] = {"native": True}
    configuration["sampling"]["baseline"]["repetitions"] = 1
    configuration["sampling"]["candidate"]["repetitions"] = 1
    configuration["sampling"]["stage_timeout_seconds"] = 12.0
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 1, "required_successes": 1}
    ]
    configuration["quality"]["samples"] = 1
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]
    if resident:
        configuration["box_resident"] = {
            "enabled": True,
            "idle_timeout_seconds": 60.0,
        }
    configuration["box_enrollment_mode"] = ENROLLMENT_AD_HOC_LOCAL
    configuration["box_local_spec"] = {
        "device": "cpu-native-device",
        "module": "native_fixture",
        "module_path": "native_fixture.py",
        "targets": ["render_token"],
        "workload": "generate",
        "workload_input": {"prompt": "graph-narrow", "sampling_params": {"max_tokens": 2}},
        "reset_items": ["kv_cache"],
        "warmup_requests": 1,
        "participant": "worker-0",
        "adapter": "native_vllm_serve",
        "rebuild": ["recapture"],
        "sizes": [1],
        **({"release_old": True} if release_old else {}),
        "native_serve": {
            "backend": "vllm",
            "model": "fixture",
            "executable": str(http_cli),
            "drain": "quiesce",
            **({"control_plane": control_plane} if control_plane is not None else {}),
            "engine_args": {
                "worker_extension_cls": "native_fixture.CudaExtension",
                "enable_prefix_caching": False,
                "enforce_eager": False,
                "tensor_parallel_size": 2,
                "enable_expert_parallel": True,
            },
            "env": {
                "PYTHONPATH": str(SRC_DIR),
                "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path)}),
            },
        },
    }

    include = ["native_fixture.py", "fake_jit.py"]
    if compound:
        local = configuration["box_local_spec"]
        local.pop("module")
        local.pop("module_path")
        local.pop("targets")
        local["modules"] = [
            {"module": "native_fixture", "module_path": "native_fixture.py",
             "targets": ["render_token"]},
            {"module": "native_worker", "module_path": "native_worker.py"},
        ]
        local["create_module_roots"] = {"native_helpers": "native_helpers"}
        include.extend(["native_worker.py", "native_helpers"])
        local.pop("rebuild")
        local.pop("sizes")
        local["native_serve"]["engine_args"].update(tensor_parallel_size=1, enforce_eager=True)
    if pd:
        local = configuration["box_local_spec"]
        for key in ("module", "module_path", "targets"):
            local.pop(key)
        if not pd_decode_graph:
            for key in ("rebuild", "sizes"):
                local.pop(key)
        local.update(
            participant="pd", reset_items=["requests", "prefix_cache", "connector"],
            modules=[{"module": "vllm_ascend." + name,
                      "module_path": "vllm_ascend/" + name + ".py", "targets": ["render"]}
                     for name in ("prefill", "decode", "shared")],
        )
        local["workload_input"].update(
            sampling_params={"max_tokens": 2, "temperature": 0}, witness_policy="all_ranks",
        )
        decode_plan = {"devices": [2, 3], "kv_port": 9302, "prefix_caching": False}
        shared_engine_args = {"enforce_eager": True}
        if pd_decode_graph:
            decode_plan.update(
                enforce_eager=False,
                compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
            )
            shared_engine_args["speculative_config"] = {
                "method": "mtp",
                "num_speculative_tokens": 3,
            }
        default_pd = {
            "prefill": {"devices": [0, 1], "kv_port": 9301},
            "decode": decode_plan,
            "kv_lease_duration": 20,
        }
        local["native_serve"].update(
            backend="vllm_ascend",
            engine_args=shared_engine_args,
            pd=pd_plan if pd_plan is not None else default_pd,
        )
        include.append("vllm_ascend")
    if formal_ranks:
        assert not compound
        local = configuration.pop("box_local_spec")
        configuration.pop("box_enrollment_mode")
        configuration["reference_guard"] = {"disabled": True, "reason": "CPU fixture"}
        configuration["commands"]["profile"] = [
            "{python}", "{protocol}/protocol.py", "profile", "{service_receipt}", "{result}",
        ]
        local["native_serve"]["engine_args"].update(
            tensor_parallel_size=formal_ranks, enforce_eager=True,
        )
        local["workload_input"]["witness_policy"] = "all_ranks"
        local.pop("adapter")
        local.pop("rebuild")
        local.pop("sizes")
        qualification = {
            **local, "id": "cpu-native-formal", "qualification": "CPU HTTP fixture",
            "round_qualification": "CPU managed rounds",
        }
        profile_args = []
        if runtime_adapter:
            include.extend(("native_worker.py", "native_other"))
        if runtime_adapter == "local":
            configuration["conditions"].update(
                runtime="vllm_ascend", model="fixture",
                effective_config={
                    "vllm": str(http_cli),
                    "serve_args": ["--enforce-eager", "-tp", str(formal_ranks),
                                   "--disable-prefix-caching"],
                },
            )
        elif runtime_adapter:
            qualification["native_serve"]["source_roots"] = {
                "native_worker": "{candidate}",
                "native_other": "{candidate}/native_other",
            }
            qualification["native_serve"]["env"]["BOX_RUNTIME_FAULT"] = runtime_fault
            qualification["native_serve"]["engine_args"]["worker_extension_cls"] = (
                "native_fixture.RuntimeExtension"
            )
            for key in ("module", "module_path", "targets"):
                qualification.pop(key)
            adapter = configuration["box_adapter"] = qualification
            adapter["qualified_registration"] = runtime_box_round_adapter(
                adapter,
                conditions=conditions_digest(configuration["conditions"]),
                protocol=protocol_digest(protocol, configuration, python=sys.executable, prefix=[]),
            ).registration
            if runtime_fault == "bad_probe":
                adapter["workload_input"].pop("prompt")
            elif runtime_fault == "qualification_drift":
                (protocol / "protocol.py").write_text(script + "\n# Changed collector\n")
        else:
            profile = BoxSearchProfile(
                **qualification,
                conditions_digest=conditions_digest(configuration["conditions"]),
                protocol_digest=protocol_digest(
                    protocol, configuration, python=sys.executable, prefix=[],
                ),
            )
            configuration["box_search_profile"] = profile.registration
            profile_path = tmp_path / "box-profile.json"
            atomic_write_json(profile_path, asdict(profile))
            profile_args = ["--box-profile", str(profile_path)]
    config_path = tmp_path / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("NativeHttpVllmLab ad-hoc local fixture.\n", encoding="utf-8")
    review = service_review(
        root, configuration["conditions"], baseline, configuration, protocol,
        python=sys.executable, evaluation_prefix=[],
    )
    if formal_ranks:
        args = [
            "session", "start", "project", "--session", str(root), "--repo", str(repo),
            *[arg for path in include for arg in ("--include", path)],
            "--protocol", str(protocol),
            "--instructions", str(instructions), "--evaluation-config", str(config_path),
            "--target-review", str(review), "--rounds", "3", "--max-minutes", "4",
            "--evaluation-timeout-seconds", "40", "--final-reserve-seconds", "30",
            "--python", sys.executable, *profile_args,
        ]
        assert cli_main(approved_start(args, overrides={"protocol.hot_reload_box": "on"})) == 0
    else:
        _op(StartProjectSession(
            target_review=Path(review),
            session=root, repo=repo, include=include, protocol=protocol,
            instructions=instructions, evaluation_config=config_path,
            evaluation_mode="service_reuse",
            condition="CPU NativeHttpVllmLab fixture", rounds=2, max_minutes=4,
            evaluation_timeout_seconds=25, final_reserve_seconds=30, python=sys.executable,
            evaluation_prefix="",
        ))
    _op(BaselineSession(session=root))
    _op(DiagnoseSession(
        session=root, bottleneck="Graph op", evidence=diagnosis_evidence(root),
    ))
    lease = DeviceLease(tmp_path / "leases")
    return root, baseline, (candidate, cand_rev), lease


def test_ad_hoc_local_native_vllm_serve_lab_multi_rank_recapture(tmp_path):
    root, baseline, (candidate, cand_rev), lease = _native_campaign(tmp_path)
    result = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None, box_search_lease=lease,
    )
    assert result["status"] == "completed", result
    assert result["source"] == "box_hot_search"
    assert result["enrollment_mode"] == ENROLLMENT_AD_HOC_LOCAL
    assert result["qualification"] == "search_only"
    assert result["profile"] is None
    assert result["cleanup_verified"] is True
    assert [row["revision"] for row in result["attempts"]] == [baseline, cand_rev]

    parent_exec, cand_exec = (row["execution"] for row in result["attempts"])
    assert parent_exec["measurements"]["values"]["latency"] == 100.0
    assert cand_exec["measurements"]["values"]["latency"] == 80.0
    assert cand_exec["assessment"]["verdict"] == "PASS"
    assert cand_exec["assessment"]["eligible"] is False

    cand_box = cand_exec["box"]
    assert cand_box["enrollment_mode"] == ENROLLMENT_AD_HOC_LOCAL
    assert cand_box["parent_restored"] is True
    install_parts = cand_box["install"]["details"]["participants"]
    assert sorted(install_parts) == ["workers/rank0", "workers/rank1"]
    for rank in ("workers/rank0", "workers/rank1"):
        assert install_parts[rank]["graphs"]["captured_sizes"] == [1]
        assert install_parts[rank]["graphs"]["eager_sizes"] == [2]
    assert cand_box["uninstall"]["details"]["participants"]["workers/rank0"]["graphs"][
        "captured_sizes"
    ] == [1, 2]
    dwv = cand_box["drain_window_verification"]
    assert dwv["mode"] == "native_vllm_pause"
    assert dwv["control_plane"] == "native_http"
    assert dwv["verified"] is True
    assert len(dwv["stages"]) >= 3
    assert all(
        stage["verified"] is True
        and stage["completed_requests_delta"] >= 1
        and stage["metrics_delta"] >= 1.0
        for stage in dwv["stages"]
    )
    assert not (root / "service-search-owner.json").exists()
    with lease.acquire("cpu-native-device"):
        pass


def test_native_compound_worker_preloads_and_create_module_roots(tmp_path):
    root, _, (candidate, _), lease = _native_campaign(tmp_path, compound=True)
    result = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None, box_search_lease=lease,
    )
    assert result["status"] == "completed", result
    parent, switched = (row["execution"]["box"] for row in result["attempts"])
    modules = {"native_fixture", "native_worker", "native_helpers.extra"}
    details = switched["install"]["details"]
    assert set(details["participants"]) == {"workers/rank0"}
    assert details["participants"]["workers/rank0"]["source_hashes"].keys() == modules
    assert details["source_hashes"] == switched["activation"]["modules"]
    assert switched["activation"]["modules"].keys() == modules
    assert switched["activation"]["artifact_id"] != parent["activation"]["artifact_id"]
    assert "native_helpers.extra" not in parent["activation"]["modules"]
    assert switched["check"]["details"]["witnesses"]["native_worker:offset"]["hit"]
    assert details["bindings"]["native_fixture"].keys() == {"render_token"}
    assert switched["check"]["details"]["witnesses"]["native_helpers.extra:add_two"]["hit"]
    assert switched["uninstall"]["details"]["source_hashes"] == parent["activation"]["modules"]
    for stage in switched["drain_window_verification"]["stages"]:
        assert stage["verified"] and stage["completed_requests_delta"] >= 1


def test_native_vllm_box_search_fails_closed_when_control_plane_isolated(tmp_path, monkeypatch):
    root, _, (candidate, _), lease = _native_campaign(tmp_path)
    original_finish = NativeVllmBoxSearch.finish_stage

    def isolate_before_finish(self, scope, document, deadline, definition):
        if scope is not None and scope[1].startswith("measure-"):
            self._lab.isolate()
        return original_finish(self, scope, document, deadline, definition)

    monkeypatch.setattr(NativeVllmBoxSearch, "finish_stage", isolate_before_finish)
    result = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None, box_search_lease=lease,
    )
    assert result["status"] == "inconclusive", result
    assert result["source"] == "box_hot_search"
    assert result["enrollment_mode"] == ENROLLMENT_AD_HOC_LOCAL
    assert result["cleanup_verified"] is True
    failed = result["attempts"][0]["execution"]
    assert failed["assessment"]["verdict"] == "INCONCLUSIVE"
    assert failed["assessment"]["eligible"] is False
    assert "isolated" in failed["assessment"]["reason"]
    batch = (root / result["attempts"][0]["path"]).parent
    assert service_io.read(batch / "service/owner.json")["domain_empty"] is True
    with lease.acquire("cpu-native-device"):
        assert not (root / "service-search-owner.json").exists()


@pytest.mark.parametrize("fault", ["missing", "forged"])
def test_native_vllm_box_search_inconclusive_when_check_passes_but_stage_lacks_window_evidence(
    tmp_path, monkeypatch, fault,
):
    """Box.check() succeeding must NOT verify a stage lacking stage-owned proxy completions
    or carrying forged client box_requests."""
    root, _, (candidate, _), lease = _native_campaign(tmp_path)
    monkeypatch.setenv("TEST_NATIVE_SKIP_MEASURE_HTTP", "1")
    if fault == "forged":
        monkeypatch.setenv("TEST_NATIVE_FORGE_BOX_REQUESTS", "1")
    result = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None, box_search_lease=lease,
    )
    assert result["status"] == "inconclusive", result
    assert result["source"] == "box_hot_search"
    assert result["enrollment_mode"] == ENROLLMENT_AD_HOC_LOCAL
    assert result["cleanup_verified"] is True
    failed = result["attempts"][0]["execution"]
    assert failed["assessment"]["verdict"] == "INCONCLUSIVE"
    assert failed["assessment"]["eligible"] is False
    assert "native HTTP Box" in failed["assessment"]["reason"]
    assert failed["box"]["check"]["code"] == "ok"
    assert not any(
        stage.get("stage", "").startswith("measure-") and stage.get("verified") is True
        for stage in failed["box"]["drain_window_verification"]["stages"]
    )
    batch = (root / result["attempts"][0]["path"]).parent
    assert service_io.read(batch / "service/owner.json")["domain_empty"] is True
    with lease.acquire("cpu-native-device"):
        assert not (root / "service-search-owner.json").exists()


def test_local_box_search_spec_release_old_validation_forwarding_and_rejects_reuse_graph_pool(
    tmp_path,
):
    from dataclasses import asdict

    from inferrsi.box.protocol import encode, source_hash
    from inferrsi.harness.executor.serving.box_resident import _reconstruct_spec
    from inferrsi.harness.executor.serving.box_search import (
        LocalBoxSearchSpec,
        local_box_search_spec,
    )

    proto = tmp_path / "proto"
    proto.mkdir()
    (proto / "run.py").write_text("print('ok')\n", encoding="utf-8")
    parent = {"conditions": {"device": "ascend-a5"}, "protocol_path": "proto"}
    base_local = {
        "device": "cpu-native-device",
        "module": "native_fixture",
        "module_path": "native_fixture.py",
        "targets": ["render_token"],
        "workload": "generate",
        "workload_input": {"prompt": "graph-narrow", "sampling_params": {"max_tokens": 2}},
        "reset_items": ["kv_cache"],
        "warmup_requests": 1,
        "participant": "worker-0",
        "adapter": "native_vllm_serve",
        "rebuild": ["recapture"],
        "sizes": [1],
        "native_serve": {
            "backend": "vllm_ascend",
            "model": "fixture",
            "executable": "vllm",
            "drain": "quiesce",
            "engine_args": {"enable_prefix_caching": False, "enforce_eager": False},
            "env": {},
        },
    }

    def parse(local_data: dict):
        plan = {
            "evaluation_settings": {
                "box_enrollment_mode": ENROLLMENT_AD_HOC_LOCAL,
                "box_local_spec": local_data,
                "quality": {},
            },
            "service_lifetime": {"scope": "attempt"},
            "python": sys.executable,
            "comparison": {"protocol": "reference_then_candidate"},
            "evaluation_prefix": [],
        }
        return local_box_search_spec(tmp_path, plan, parent, (parent,))

    # 1. Default False preserves exact registration digest with key omitted.
    base_spec = parse(base_local)
    assert base_spec is not None
    assert base_spec.release_old is False
    assert not hasattr(base_spec, "reuse_graph_pool")

    base_payload = asdict(base_spec)
    for key in (
        "modules",
        "create_module_roots",
        "companion_test_paths",
        "release_old",
        "drain_seconds",
        "worker_check_evidence",
    ):
        base_payload.pop(key, None)
    assert base_spec.registration == "sha256:" + source_hash(encode(base_payload).decode("ascii"))

    # 2. Validation rejections on local_box_search_spec() and LocalBoxSearchSpec,
    #    including fail-closed rejection of removed reuse_graph_pool.
    bad_mutations = [
        {"release_old": "yes"},
        {"reuse_graph_pool": True},
        {"reuse_graph_pool": False},
        {"reuse_graph_pool": 1},
        {"rebuild": [], "sizes": None, "release_old": True},
        {
            "adapter": "attached_serving",
            "native_serve": None,
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        },
    ]
    for patch in bad_mutations:
        mutated = json.loads(json.dumps(base_local))
        for key, value in patch.items():
            if value is None:
                mutated.pop(key, None)
            else:
                mutated[key] = value
        assert parse(mutated) is None

    with pytest.raises(ValueError, match="release_old"):
        LocalBoxSearchSpec(**{**asdict(base_spec), "rebuild": (), "release_old": True})
    with pytest.raises(TypeError, match="reuse_graph_pool"):
        LocalBoxSearchSpec(**{**asdict(base_spec), "reuse_graph_pool": True})

    # 3. Enabling release_old changes registration digest and round-trips
    #    through ResidentSupervisor spec reconstruction.
    enabled_spec = parse({**base_local, "release_old": True})
    assert enabled_spec is not None
    assert enabled_spec.release_old is True
    assert enabled_spec.registration != base_spec.registration
    assert _reconstruct_spec("local", asdict(enabled_spec)) == enabled_spec

    # 4. End-to-end NativeVllmBoxSearch forwards release_old=True to Box.install(...)
    #    and always allocates a fresh graph pool.
    campaign_dir = tmp_path / "native_release_old"
    campaign_dir.mkdir()
    root, baseline, (candidate, cand_rev), lease = _native_campaign(
        campaign_dir, release_old=True
    )
    result = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None,
        box_search_lease=lease,
    )
    assert result["status"] == "completed", result
    assert [row["revision"] for row in result["attempts"]] == [baseline, cand_rev]
    cand_box = result["attempts"][1]["execution"]["box"]
    install_graphs = cand_box["install"]["details"]["participants"]["workers/rank0"]["graphs"]
    assert install_graphs["release_old"] is True
    assert "pool_reused" not in install_graphs
    assert install_graphs["captured_sizes"] == [1]
    assert install_graphs["eager_sizes"] == [2]
    uninstall_graphs = cand_box["uninstall"]["details"]["participants"]["workers/rank0"]["graphs"]
    assert uninstall_graphs["release_old"] is True
    assert uninstall_graphs["captured_sizes"] == [1]
    assert uninstall_graphs["eager_sizes"] == [2]
    assert "graphs_released" not in uninstall_graphs
    assert "pool_reused" not in uninstall_graphs
    assert cand_box["parent_restored"] is True


def test_native_vllm_box_search_release_old_uninstall_recapture_and_core_only_skip(tmp_path):
    # 1. release_old=False keeps zero-recapture snapshot restore (both initial buckets restored).
    no_rel_dir = tmp_path / "no_release_old"
    no_rel_dir.mkdir()
    root0, _, (cand0, _), lease0 = _native_campaign(no_rel_dir, release_old=False)
    res0 = _op(
        ScreenServiceCandidates(session=root0, candidates=(cand0,)),
        box_search_profiles=None,
        box_search_lease=lease0,
    )
    assert res0["status"] == "completed", res0
    un0 = res0["attempts"][1]["execution"]["box"]["uninstall"]["details"]["participants"][
        "workers/rank0"
    ]["graphs"]
    assert "release_old" not in un0
    assert un0["captured_sizes"] == [1, 2]
    assert un0["eager_sizes"] == []

    # 1b. Resident NativeVllmBoxSearch with release_old=True and graph-narrow:
    #     after candidate uninstall recaptures parent bucket [1], the follow-up batch reuses the
    #     same live service and replays the recaptured parent graph (replay_buckets={"1": 2},
    #     2 replay calls per rank / 4 aggregated, eager_calls=0, latency=100.0) instead of
    #     falling back to eager mode.
    from inferrsi.harness.executor.serving.box_resident import retire_resident_box

    res_dir = tmp_path / "resident_release_old_replay"
    res_dir.mkdir()
    root_res, _, (cand_res, _), lease_res = _native_campaign(
        res_dir, release_old=True, resident=True,
    )
    try:
        batch1 = _op(
            ScreenServiceCandidates(session=root_res, candidates=(cand_res,)),
            box_search_profiles=None,
            box_search_lease=lease_res,
        )
        assert batch1["status"] == "completed", batch1
        assert batch1["resident_state"] == "idle_ready"
        b1_uninstall = batch1["attempts"][1]["execution"]["box"]["uninstall"]["details"][
            "participants"
        ]["workers/rank0"]["graphs"]
        assert b1_uninstall["release_old"] is True
        assert b1_uninstall["captured_sizes"] == [1]
        assert b1_uninstall["eager_sizes"] == [2]
        assert "graphs_released" not in b1_uninstall

        batch2 = _op(
            ScreenServiceCandidates(session=root_res, candidates=(cand_res,)),
            box_search_profiles=None,
            box_search_lease=lease_res,
        )
        assert batch2["status"] == "completed", batch2
        assert batch2["resident_reused"] is True
        assert batch2["instance_id"] == batch1["instance_id"]
        b2_parent_exec = batch2["attempts"][0]["execution"]
        assert b2_parent_exec["measurements"]["values"]["latency"] == 100.0
        b2_parent_check = b2_parent_exec["box"]["check"]["details"]
        assert b2_parent_check["replay_buckets"] == {"1": 2}
        b2_witness = b2_parent_check["witnesses"]["native_fixture:render_token"]
        assert b2_witness["hit"] is True
        assert b2_witness["replay_calls"] == 4
        assert b2_witness["eager_calls"] == 0
        for rank in ("workers/rank0", "workers/rank1"):
            gw = b2_parent_check["participants"][rank]["graph_witnesses"][
                "native_fixture:render_token"
            ]
            assert gw["replay_calls"] == 2
            assert gw["eager_calls"] == 0
    finally:
        retire_resident_box(root_res)

    # 2. Compound worker-only NativeVllmBoxSearch with release_old=True:
    #    worker candidate releases old graphs on install, replays candidate bucket [1]
    #    (latency 80.0), and recaptures parent bucket [1] on uninstall cleanly.
    comp_dir = tmp_path / "compound_release_old"
    comp_dir.mkdir()
    repo, protocol, root = (comp_dir / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    _git(repo, "init", "-q")

    fixture_src = (NATIVE_FIXTURE_DIR / "native_fixture.py").read_text(encoding="utf-8")
    (repo / "fake_jit.py").write_text(
        (NATIVE_FIXTURE_DIR / "fake_jit.py").read_text(encoding="utf-8"), encoding="utf-8",
    )
    (repo / "native_worker.py").write_text("def offset(value):\n    return value\n")
    fixture_src = fixture_src.replace(
        "from fake_jit", "import native_worker\nfrom fake_jit"
    ).replace("return value + 1", "return native_worker.offset(value) + 1", 1)
    baseline = _commit(repo, "native_fixture.py", fixture_src)

    worker_cand = comp_dir / "cand-worker"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(worker_cand), baseline)
    _commit(worker_cand, "native_worker.py", "def offset(value):\n    return value + 5\n")

    http_cli = comp_dir / "vllm-http-cli"
    http_cli.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.path.append({str(NATIVE_FIXTURE_DIR)!r})\n"
        "from test_native_http_lab import _serve_public_http\n"
        "if __name__ == '__main__':\n"
        "    _serve_public_http(sys.argv[1:])\n",
        encoding="utf-8",
    )
    http_cli.chmod(0o700)
    (protocol / "protocol.py").write_text(_NATIVE_PROTOCOL_SCRIPT, encoding="utf-8")
    base_srv = protocol / "independent_srv.py"
    base_srv.write_text(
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
        "        self.rfile.read(int(self.headers.get('Content-Length', '0')))\n"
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

    configuration = settings()
    configuration["commands"] = {
        "precheck": ["{python}", "{protocol}/protocol.py", "precheck",
                     "{service_receipt}", "{result}"],
        "service": ["{python}", "{protocol}/independent_srv.py", "{service_receipt}"],
        "ready": ["{python}", "{protocol}/protocol.py", "ready",
                  "{service_receipt}", "{result}"],
        "warmup": ["{python}", "{protocol}/protocol.py", "warmup",
                   "{service_receipt}", "{result}"],
        "measure": ["{python}", "{protocol}/protocol.py", "measure",
                    "{service_receipt}", "{result}"],
        "quality": ["{python}", "{protocol}/protocol.py", "quality",
                    "{service_receipt}", "{result}"],
        "stop": ["{python}", "{protocol}/protocol.py", "stop",
                 "{service_receipt}", "{result}"],
    }
    configuration["conditions"]["effective_config"] = {"native": True, "compound_release_old": True}
    configuration["sampling"]["baseline"]["repetitions"] = 1
    configuration["sampling"]["candidate"]["repetitions"] = 1
    configuration["sampling"]["stage_timeout_seconds"] = 15.0
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 1, "required_successes": 1}
    ]
    configuration["quality"]["samples"] = 1
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]
    configuration["box_enrollment_mode"] = ENROLLMENT_AD_HOC_LOCAL
    configuration["box_local_spec"] = {
        "device": "cpu-native-device",
        "modules": [
            {"module": "native_fixture", "module_path": "native_fixture.py",
             "targets": ["render_token"]},
            {"module": "native_worker", "module_path": "native_worker.py"},
        ],
        "workload": "generate",
        "workload_input": {"prompt": "eager", "sampling_params": {"max_tokens": 2}},
        "reset_items": ["kv_cache"],
        "warmup_requests": 1,
        "participant": "worker-0",
        "adapter": "native_vllm_serve",
        "rebuild": ["recapture"],
        "sizes": [1],
        "release_old": True,
        "native_serve": {
            "backend": "vllm",
            "model": "fixture",
            "executable": str(http_cli),
            "drain": "quiesce",
            "engine_args": {
                "worker_extension_cls": "native_fixture.CudaExtension",
                "enable_prefix_caching": False,
                "enforce_eager": False,
                "tensor_parallel_size": 2,
                "enable_expert_parallel": True,
            },
            "env": {
                "PYTHONPATH": str(SRC_DIR),
                "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(comp_dir)}),
            },
        },
    }
    config_path = comp_dir / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = comp_dir / "TASK.md"
    instructions.write_text("Compound release_old uninstall recapture fixture.\n", encoding="utf-8")
    include = ["native_fixture.py", "fake_jit.py", "native_worker.py"]
    review = service_review(
        root, configuration["conditions"], baseline, configuration, protocol,
        python=sys.executable, evaluation_prefix=[],
    )
    _op(StartProjectSession(
        target_review=Path(review),
        session=root, repo=repo, include=include, protocol=protocol,
        instructions=instructions, evaluation_config=config_path,
        evaluation_mode="service_reuse",
        condition="CPU compound release_old fixture", rounds=2, max_minutes=4,
        evaluation_timeout_seconds=30, final_reserve_seconds=30, python=sys.executable,
        evaluation_prefix="",
    ))
    _op(BaselineSession(session=root))
    _op(DiagnoseSession(
        session=root, bottleneck="Graph op", evidence=diagnosis_evidence(root),
    ))
    lease = DeviceLease(comp_dir / "leases")

    res = _op(
        ScreenServiceCandidates(session=root, candidates=(worker_cand,)),
        box_search_profiles=None,
        box_search_lease=lease,
    )
    assert res["status"] == "completed", res
    assert res["source"] == "box_hot_search"
    assert res["cleanup_verified"] is True
    assert len(res["attempts"]) == 2

    # Worker attempt: install released old graphs and replayed candidate bucket [1] (latency 80.0);
    # uninstall recaptured parent bucket [1] instead of leaving graphs released.
    worker_exec = res["attempts"][1]["execution"]
    assert worker_exec["measurements"]["values"]["latency"] == 80.0
    worker_box = worker_exec["box"]
    w_install = worker_box["install"]["details"]["participants"]["workers/rank0"]["graphs"]
    w_uninstall = worker_box["uninstall"]["details"]["participants"]["workers/rank0"]["graphs"]
    assert w_install["release_old"] is True
    assert w_install["captured_sizes"] == [1]
    assert w_uninstall["release_old"] is True
    assert w_uninstall["captured_sizes"] == [1]
    assert w_uninstall["eager_sizes"] == [2]
    assert "graphs_released" not in w_uninstall
    assert "pool_reused" not in w_uninstall
    assert worker_box["parent_restored"] is True

    # 3. Direct unit checks for NativeVllmBoxSearch._uninstall_kwargs (sizes=None and top-level).
    from types import SimpleNamespace

    top_released = {"install": {"details": {"graphs": {"release_old": True}}}}
    top_kept = {"install": {"details": {"graphs": {"release_old": False}}}}
    part_released = {
        "install": {
            "details": {"participants": {"workers/rank0": {"graphs": {"release_old": True}}}}
        }
    }

    dummy_all = object.__new__(NativeVllmBoxSearch)
    dummy_all.profile = SimpleNamespace(release_old=True, rebuild=("recapture",), sizes=None)
    assert dummy_all._uninstall_kwargs(top_released) == {"rebuild": ["recapture"]}
    assert dummy_all._uninstall_kwargs(top_kept) == {}
    assert dummy_all._uninstall_kwargs({}) == {}

    dummy_sized = object.__new__(NativeVllmBoxSearch)
    dummy_sized.profile = SimpleNamespace(release_old=True, rebuild=("recapture",), sizes=(6,))
    assert dummy_sized._uninstall_kwargs(part_released) == {
        "rebuild": ["recapture"],
        "sizes": [6],
    }

    dummy_off = object.__new__(NativeVllmBoxSearch)
    dummy_off.profile = SimpleNamespace(release_old=False, rebuild=("recapture",), sizes=(6,))
    assert dummy_off._uninstall_kwargs(top_released) == {}


def test_native_vllm_box_search_pythonpath_precedence_workspace_opt_out_and_drain_seconds(
    tmp_path, monkeypatch,
):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from inferrsi.box.protocol import Identity
    from inferrsi.harness.executor import local_process
    from inferrsi.harness.executor.serving import box_resident, box_search
    from inferrsi.harness.executor.serving.box_search import (
        LocalBoxSearchSpec,
        ManagedBoxSearch,
        local_box_search_spec,
    )

    proto = tmp_path / "proto"
    proto.mkdir()
    (proto / "run.py").write_text("print('ok')\n", encoding="utf-8")
    parent = {"conditions": {"device": "generic-device"}, "protocol_path": "proto"}

    def make_local(
        backend: str,
        *,
        extra_local: dict | None = None,
        extra_native: dict | None = None,
    ):
        return {
            "device": "cpu-native-device",
            "module": "native_fixture",
            "module_path": "native_fixture.py",
            "targets": ["render_token"],
            "workload": "generate",
            "workload_input": {"prompt": "graph-narrow", "sampling_params": {"max_tokens": 2}},
            "reset_items": ["kv_cache"],
            "warmup_requests": 1,
            "participant": "worker-0",
            "adapter": "native_vllm_serve",
            "rebuild": ["recapture"],
            "sizes": [1],
            **(extra_local or {}),
            "native_serve": {
                "backend": backend,
                "model": "fixture",
                "executable": "vllm",
                "drain": "quiesce",
                "engine_args": {"enable_prefix_caching": False, "enforce_eager": False},
                "env": {},
                **(extra_native or {}),
            },
        }

    def parse(local_data: dict):
        plan = {
            "evaluation_settings": {
                "box_enrollment_mode": ENROLLMENT_AD_HOC_LOCAL,
                "box_local_spec": local_data,
                "quality": {},
            },
            "service_lifetime": {"scope": "attempt"},
            "python": sys.executable,
            "comparison": {"protocol": "reference_then_candidate"},
            "evaluation_prefix": [],
        }
        return local_box_search_spec(tmp_path, plan, parent, (parent,))

    # 1. Defaults omit optional keys and preserve registration digests across both backends.
    for backend in ("vllm", "vllm_ascend"):
        base_spec = parse(make_local(backend))
        explicit_default = parse(
            make_local(
                backend,
                extra_local={"drain_seconds": None},
                extra_native={"workspace_on_pythonpath": True},
            )
        )
        assert base_spec is not None and explicit_default is not None
        assert base_spec.drain_seconds is None
        assert explicit_default.drain_seconds is None
        assert "workspace_on_pythonpath" not in base_spec.native_serve
        assert "workspace_on_pythonpath" not in explicit_default.native_serve
        assert explicit_default.native_serve == base_spec.native_serve
        # Registration omits default drain_seconds=None and workspace_on_pythonpath=True.
        normalized_default = LocalBoxSearchSpec(
            **{**asdict(explicit_default), "protocol_digest": base_spec.protocol_digest}
        )
        assert normalized_default == base_spec
        assert normalized_default.registration == base_spec.registration

        opt_out_spec = parse(
            make_local(
                backend,
                extra_local={"drain_seconds": 30},
                extra_native={"workspace_on_pythonpath": False},
            )
        )
        assert opt_out_spec is not None
        assert opt_out_spec.drain_seconds == 30.0
        assert isinstance(opt_out_spec.drain_seconds, float)
        assert opt_out_spec.native_serve["workspace_on_pythonpath"] is False
        assert opt_out_spec.registration != base_spec.registration
        assert box_resident._reconstruct_spec("local", asdict(opt_out_spec)) == opt_out_spec

    # 2. Validation rejects non-bool workspace_on_pythonpath and invalid drain_seconds.
    for bad_flag in ("false", 0, 1, None):
        assert parse(make_local("vllm", extra_native={"workspace_on_pythonpath": bad_flag})) is None
        with pytest.raises(ValueError, match="workspace_on_pythonpath"):
            LocalBoxSearchSpec(
                **{
                    **asdict(parse(make_local("vllm"))),
                    "native_serve": {
                        **parse(make_local("vllm")).native_serve,
                        "workspace_on_pythonpath": bad_flag,
                    },
                }
            )
    for bad_drain in (0, -5.0, True, "30", float("nan"), float("inf")):
        assert parse(make_local("vllm", extra_local={"drain_seconds": bad_drain})) is None
        with pytest.raises(ValueError, match="drain_seconds"):
            LocalBoxSearchSpec(**{**asdict(parse(make_local("vllm"))), "drain_seconds": bad_drain})
    assert local_process._DRAIN_SECONDS == 10.0

    # 3. _build_lab PYTHONPATH ordering, workspace opt-out, and drain_seconds forwarding
    #    work identically for both vllm and vllm_ascend backends.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ws_link = tmp_path / "workspace_link"
    ws_link.symlink_to(workspace)
    overlay = tmp_path / "compiled_overlay"
    overlay.mkdir()
    runtime_site = tmp_path / "runtime_site"
    runtime_site.mkdir()

    captured_calls: list[dict] = []

    @contextmanager
    def fake_supervised_service(argv, cwd, env, service_dir, expected, **kwargs):
        captured_calls.append(
            {"argv": argv, "cwd": cwd, "env": dict(env), "kwargs": dict(kwargs)}
        )
        yield SimpleNamespace(poll=lambda: 0), {"pid": 12345}

    monkeypatch.setattr(box_search, "supervised_service", fake_supervised_service)

    def invoke_launch(spec: LocalBoxSearchSpec, inherited_env: dict[str, str]):
        captured_calls.clear()
        search = object.__new__(NativeVllmBoxSearch)
        search.profile = spec
        search.directory = tmp_path / "run_dir"
        search.start_identity = SimpleNamespace(lease_id="lease-test")
        lab = search._build_lab(workspace, inherited_env, {"revision": "r1"}, lambda: None)
        with lab.launch(["vllm", "serve"], 1):
            pass
        assert len(captured_calls) == 1
        return captured_calls[0]

    for backend in ("vllm", "vllm_ascend"):
        # 3a. Default workspace_on_pythonpath=True: native_serve.env.PYTHONPATH precedes workspace.
        spec_default = parse(
            make_local(backend, extra_native={"env": {"PYTHONPATH": str(overlay)}})
        )
        call = invoke_launch(
            spec_default,
            {"PYTHONPATH": os.pathsep.join([str(workspace), str(runtime_site)])},
        )
        assert call["env"]["PYTHONPATH"].split(os.pathsep) == [
            str(overlay),
            str(workspace),
            str(runtime_site),
        ]
        assert call["kwargs"]["drain_seconds"] is None

        # 3b. workspace_on_pythonpath=False: strips workspace, ".", "", and symlink aliases,
        #     keeps explicit overlay first + inherited entries, and forwards drain_seconds.
        spec_opt_out = parse(
            make_local(
                backend,
                extra_local={"drain_seconds": 30.0},
                extra_native={
                    "workspace_on_pythonpath": False,
                    "env": {"PYTHONPATH": str(overlay)},
                },
            )
        )
        call = invoke_launch(
            spec_opt_out,
            {
                "PYTHONPATH": os.pathsep.join(
                    [str(workspace), "", ".", str(ws_link), str(runtime_site)]
                )
            },
        )
        assert call["env"]["PYTHONPATH"].split(os.pathsep) == [str(overlay), str(runtime_site)]
        assert call["kwargs"]["drain_seconds"] == 30.0

        # 3c. workspace_on_pythonpath=False with no remaining entries removes PYTHONPATH cleanly
        #     (never leaves empty PYTHONPATH="" which Python treats as cwd).
        spec_opt_out_empty = parse(
            make_local(backend, extra_native={"workspace_on_pythonpath": False, "env": {}})
        )
        call = invoke_launch(
            spec_opt_out_empty,
            {"PYTHONPATH": os.pathsep.join([str(workspace), "", "."])},
        )
        assert "PYTHONPATH" not in call["env"]

    # 3d. Real subprocess import proof: when workspace has an uncompiled package shell without
    #     compiled helper while site_dir has the full package, workspace_on_pythonpath=False
    #     prevents workspace shadowing so the compiled package imports cleanly.
    pkg_ws = workspace / "demo_compiled_pkg"
    pkg_ws.mkdir()
    (pkg_ws / "__init__.py").write_text("# uncompiled checkout without _C\n", encoding="utf-8")
    pkg_installed = runtime_site / "demo_compiled_pkg"
    pkg_installed.mkdir()
    (pkg_installed / "__init__.py").write_text("from . import _C\n", encoding="utf-8")
    (pkg_installed / "_C.py").write_text("ABI = 'compiled'\n", encoding="utf-8")

    probe_dir = tmp_path / "probe_bin"
    probe_dir.mkdir()
    probe_script = probe_dir / "probe.py"
    probe_script.write_text(
        "import demo_compiled_pkg\nprint(demo_compiled_pkg._C.ABI)\n",
        encoding="utf-8",
    )
    inherited_shadow = {"PYTHONPATH": os.pathsep.join([str(workspace), str(runtime_site)])}

    # Control: default workspace_on_pythonpath=True shadows the compiled package.
    spec_shadowed = parse(make_local("vllm", extra_native={"env": {}}))
    env_shadowed = invoke_launch(spec_shadowed, inherited_shadow)["env"]
    shadowed_probe = subprocess.run(
        [sys.executable, str(probe_script)],
        cwd=workspace,
        env={**os.environ, **env_shadowed},
        capture_output=True,
        text=True,
        check=False,
    )
    assert shadowed_probe.returncode != 0

    spec_import = parse(
        make_local("vllm", extra_native={"workspace_on_pythonpath": False, "env": {}})
    )
    env_for_child = invoke_launch(spec_import, inherited_shadow)["env"]
    probe = subprocess.run(
        [sys.executable, str(probe_script)],
        cwd=workspace,
        env={**os.environ, **env_for_child},
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "compiled"

    # 4. Attached ManagedBoxSearch also forwards drain_seconds to supervised_service.
    attached_local = {
        "device": "cpu-local-device",
        "module": "native_fixture",
        "module_path": "native_fixture.py",
        "targets": ["render_token"],
        "workload": "generate",
        "workload_input": 1,
        "reset_items": [],
        "warmup_requests": 0,
        "participant": "worker-0",
        "drain_seconds": 25.0,
    }
    attached_spec = parse(attached_local)
    assert attached_spec is not None and attached_spec.drain_seconds == 25.0

    monkeypatch.setattr(box_search, "Box", lambda lab, timeout: SimpleNamespace())
    captured_calls.clear()
    attached_search = object.__new__(ManagedBoxSearch)
    attached_search.profile = attached_spec
    attached_search.directory = tmp_path / "attached_dir"
    attached_search.directory.mkdir()
    attached_search.process = None
    attached_search.socket = attached_search.directory / "box.sock"
    attached_search.bootstrap = attached_search.directory / "bootstrap.json"
    attached_search.start_identity = Identity("i", "lease-a", "worker-0", 0, "a")
    attached_search._timeout = 5.0
    attached_search._load_parent = lambda ws, rev: None
    attached_search.loaded_root = workspace
    attached_search.loaded_revision = "r1"
    attached_search.parent_hash = "h1"
    attached_search.parent_hashes = {"native_fixture": "h1"}
    attached_search.require_owner = lambda: None
    attached_search._activate = lambda *a, **kw: None
    attached_search._provenance = {"identity": {"activation_id": "a"}}
    attached_search.open(
        workspace, ["python", "srv.py"], {}, {"revision": "r1"}, {"role": "parent"},
        1e9, lambda: None, {}, on_launch_rejected=lambda: None,
    )
    assert len(captured_calls) == 1
    assert captured_calls[0]["kwargs"]["drain_seconds"] == 25.0


def test_native_http_control_plane_spec_validation_and_stage_accounting(tmp_path):
    """Verify native_serve.control_plane parsing, registration stability, and stage accounting."""
    import time
    from dataclasses import asdict
    from types import SimpleNamespace

    from inferrsi.harness.executor.serving.box_resident import _reconstruct_spec
    from inferrsi.harness.executor.serving.box_search import (
        BoxSearchError,
        LocalBoxSearchSpec,
        local_box_search_spec,
    )

    proto = tmp_path / "proto"
    proto.mkdir()
    (proto / "run.py").write_text("print('ok')\n", encoding="utf-8")
    parent = {"conditions": {"device": "generic-device"}, "protocol_path": "proto"}
    base_local = {
        "device": "cpu-native-device",
        "module": "native_fixture",
        "module_path": "native_fixture.py",
        "targets": ["render_token"],
        "workload": "generate",
        "workload_input": {"prompt": "public", "sampling_params": {"max_tokens": 2}},
        "reset_items": ["requests"],
        "warmup_requests": 1,
        "participant": "worker-0",
        "adapter": "native_vllm_serve",
        "native_serve": {
            "backend": "vllm_ascend",
            "model": "fixture",
            "executable": "vllm",
            "drain": "quiesce",
            "engine_args": {"enable_prefix_caching": False, "enforce_eager": True},
            "env": {},
        },
    }

    def parse(local_data: dict):
        plan = {
            "evaluation_settings": {
                "box_enrollment_mode": ENROLLMENT_AD_HOC_LOCAL,
                "box_local_spec": local_data,
                "quality": {},
            },
            "service_lifetime": {"scope": "attempt"},
            "python": sys.executable,
            "comparison": {"protocol": "reference_then_candidate"},
            "evaluation_prefix": [],
        }
        return local_box_search_spec(tmp_path, plan, parent, (parent,))

    default_spec = parse(base_local)
    http_local = json.loads(json.dumps(base_local))
    http_local["native_serve"]["control_plane"] = "native_http"
    http_spec = parse(http_local)
    assert default_spec is not None and http_spec is not None
    assert default_spec.native_serve["control_plane"] == "native_http"
    assert http_spec.native_serve["control_plane"] == "native_http"
    assert default_spec.native_serve == http_spec.native_serve
    assert _reconstruct_spec("local", asdict(http_spec)) == http_spec

    # Fail-closed rejections: retired core_hook_strict, unknown control_plane, step_gap, core role.
    for bad_ns in (
        {"control_plane": "core_hook_strict"},
        {"control_plane": "unknown"},
        {"drain": "step_gap"},
        {"control_plane": "native_http", "drain": "step_gap"},
    ):
        mutated = json.loads(json.dumps(base_local))
        mutated["native_serve"].update(bad_ns)
        assert parse(mutated) is None

    compound_core = json.loads(json.dumps(http_local))
    for key in ("module", "module_path", "targets"):
        compound_core.pop(key)
    compound_core["modules"] = [
        {
            "module": "native_fixture",
            "module_path": "native_fixture.py",
            "targets": ["core_value"],
            "role": "core",
        }
    ]
    assert parse(compound_core) is None

    with pytest.raises(ValueError, match="control_plane must be native_http"):
        LocalBoxSearchSpec(
            **{
                **asdict(http_spec),
                "native_serve": {**http_spec.native_serve, "control_plane": "core_hook_strict"},
            }
        )
    with pytest.raises(ValueError, match="drain='quiesce'"):
        LocalBoxSearchSpec(
            **{
                **asdict(http_spec),
                "native_serve": {**http_spec.native_serve, "drain": "step_gap"},
            }
        )

    # Unit check on NativeVllmBoxSearch.begin_stage / finish_stage in native_http mode:
    # stage-owned proxy receipt is authoritative (aggregate /metrics alone fails closed),
    # and /metrics corroborates successful finishes when exposed.
    identity = SimpleNamespace(activation_id="act-http-1", generation=1)
    search = NativeVllmBoxSearch.__new__(NativeVllmBoxSearch)
    search.formal = False
    search._stage_identity = identity
    search.box = SimpleNamespace(identity=identity, isolated=False)
    search.require_owner = lambda: None
    search.profile = http_spec
    search.settings = {"scenarios": [{"requests": 2}], "quality": {"samples": 1}}
    search._timeout = 5.0
    search.end = time.monotonic() + 30.0
    search._current_evidence = {"drain_window_verification": {"verified": False, "stages": []}}

    # Aggregate /metrics delta alone (10 -> 12) WITHOUT stage-owned receipts MUST fail closed.
    bare_counter = {"value": 10.0}
    search._lab = SimpleNamespace(
        isolated=False,
        is_paused=lambda _deadline: False,
        request_success_total=lambda _deadline: bare_counter["value"],
    )
    scope_bare = search.begin_stage("measure-bare-metrics", time.monotonic() + 10.0)
    bare_counter["value"] = 12.0
    with pytest.raises(BoxSearchError, match="missing native HTTP Box stage-owned request-count"):
        search.finish_stage(scope_bare, {"status": "completed"}, time.monotonic() + 10.0, {})

    # Stage-owned receipt + /metrics corroboration: both must satisfy >= required.
    stage_state = {"metrics": 10.0, "active": None, "counts": {}}

    def fake_begin(stage_id: str) -> bool:
        stage_state["active"] = stage_id
        stage_state["counts"][stage_id] = 0
        return True

    def fake_finish(stage_id: str, _deadline=None) -> int | None:
        if stage_state["active"] == stage_id:
            stage_state["active"] = None
        return stage_state["counts"].pop(stage_id, None)

    search._lab = SimpleNamespace(
        isolated=False,
        is_paused=lambda _deadline: False,
        request_success_total=lambda _deadline: stage_state["metrics"],
        begin_inference_stage=fake_begin,
        finish_inference_stage=fake_finish,
    )

    # Completed stage with sufficient stage-owned completions AND /metrics delta passes.
    scope = search.begin_stage("measure-a", time.monotonic() + 10.0)
    stage_state["counts"][scope[0]] = 2
    stage_state["metrics"] = 12.0
    defn: dict = {}
    search.finish_stage(scope, {"status": "completed"}, time.monotonic() + 10.0, defn)
    assert defn["box_request_audit"]["verified"] is True
    assert defn["box_request_audit"]["mode"] == "native_vllm_pause"
    assert defn["box_request_audit"]["counter_source"] == "proxy_stage+metrics"
    assert defn["box_request_audit"]["completed_requests_delta"] == 2
    assert defn["box_request_audit"]["metrics_delta"] == 2.0

    # Sufficient /metrics delta (12 -> 14) with 0 stage-owned completions MUST fail closed.
    scope_stale_metrics = search.begin_stage("measure-stale-metrics", time.monotonic() + 10.0)
    stage_state["metrics"] = 14.0
    with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
        search.finish_stage(
            scope_stale_metrics, {"status": "completed"}, time.monotonic() + 10.0, {}
        )

    # Sufficient stage-owned completions (2) with short /metrics delta (14 -> 15) MUST fail closed.
    scope_short_metrics = search.begin_stage("measure-short-metrics", time.monotonic() + 10.0)
    stage_state["counts"][scope_short_metrics[0]] = 2
    stage_state["metrics"] = 15.0
    with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
        search.finish_stage(
            scope_short_metrics, {"status": "completed"}, time.monotonic() + 10.0, {}
        )

    # Candidate failure / aborted stage closes active stage and records verified=False cleanly.
    scope_fail = search.begin_stage("quality-a", time.monotonic() + 10.0)
    defn_fail: dict = {}
    search.finish_stage(
        scope_fail, {"status": "candidate_failure"}, time.monotonic() + 10.0, defn_fail
    )
    assert defn_fail["box_request_audit"]["verified"] is False
    assert defn_fail["box_request_audit"]["stage_status"] == "candidate_failure"
    assert stage_state["active"] is None

    # Absent /metrics verifies cleanly from authoritative stage-owned completions and fails closed
    # when stage-owned count is short or unavailable.
    stage_state["metrics"] = None
    scope_fb = search.begin_stage("measure-fb", time.monotonic() + 10.0)
    stage_state["counts"][scope_fb[0]] = 2
    defn_fb: dict = {}
    search.finish_stage(scope_fb, {"status": "completed"}, time.monotonic() + 10.0, defn_fb)
    assert defn_fb["box_request_audit"]["verified"] is True
    assert defn_fb["box_request_audit"]["counter_source"] == "proxy_stage"
    assert defn_fb["box_request_audit"]["metrics_delta"] is None
    assert defn_fb["box_request_audit"]["completed_requests_delta"] == 2

    scope_fb_short = search.begin_stage("measure-fb-short", time.monotonic() + 10.0)
    with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
        search.finish_stage(scope_fb_short, {"status": "completed"}, time.monotonic() + 10.0, {})

    search._lab = SimpleNamespace(
        isolated=False,
        is_paused=lambda _deadline: False,
        request_success_total=lambda _deadline: None,
        begin_inference_stage=lambda _stage_id: False,
        finish_inference_stage=lambda _stage_id, _deadline=None: None,
    )
    scope_none = search.begin_stage("measure-none", time.monotonic() + 10.0)
    with pytest.raises(BoxSearchError, match="missing native HTTP Box stage-owned request-count"):
        search.finish_stage(scope_none, {"status": "completed"}, time.monotonic() + 10.0, {})


def test_native_http_box_search_end_to_end(tmp_path):
    """Run NativeVllmBoxSearch end-to-end with control_plane='native_http' and zero middleware."""
    root, baseline, (candidate, cand_rev), lease = _native_campaign(
        tmp_path, release_old=True, control_plane="native_http"
    )
    res = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None,
        box_search_lease=lease,
    )
    assert res["status"] == "completed", res
    assert res["source"] == "box_hot_search"
    assert res["cleanup_verified"] is True
    assert [row["revision"] for row in res["attempts"]] == [baseline, cand_rev]
    parent_exec, cand_exec = (row["execution"] for row in res["attempts"])
    assert parent_exec["measurements"]["values"]["latency"] == 100.0
    assert cand_exec["measurements"]["values"]["latency"] == 80.0
    cand_box = cand_exec["box"]
    dwv = cand_box["drain_window_verification"]
    assert dwv["mode"] == "native_vllm_pause"
    assert dwv["control_plane"] == "native_http"
    assert dwv["verified"] is True
    assert len(dwv["stages"]) >= 3
    assert all(
        stage["verified"] is True
        and stage["completed_requests_delta"] >= 1
        and stage["metrics_delta"] >= 1.0
        for stage in dwv["stages"]
    )
    assert cand_box["parent_restored"] is True


@pytest.mark.parametrize(
    ("ranks", "select_cold", "reject_followup"),
    [(2, True, False), (8, True, False), (2, False, False), (2, False, True)],
)
def test_native_formal_cold_round_handoff(
    tmp_path, monkeypatch, capsys, ranks, select_cold, reject_followup,
):
    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))
    root, baseline, (hot, hot_rev), _ = _native_campaign(tmp_path, formal_ranks=ranks)
    cold = tmp_path / "cand-cold"
    _git(hot, "worktree", "add", "--quiet", "--detach", str(cold), hot_rev)
    jit = (cold / "fake_jit.py").read_text()
    _commit(cold, "fake_jit.py", jit + "\n# change outside the enrolled module\n")
    source = (cold / "native_fixture.py").read_text()
    cold_rev = _commit(
        cold, "native_fixture.py", source.replace("return value + 6", (
            "return value + 8" if select_cold else "return value + 1"
        ), 1),
    )
    followup = tmp_path / "cand-next"
    _git(hot, "worktree", "add", "--quiet", "--detach", str(followup),
         cold_rev if select_cold else hot_rev)
    source = (followup / "native_fixture.py").read_text()
    source = source.replace(
        "return value + 8" if select_cold else "return value + 6", "return value + 9", 1,
    )
    if reject_followup:
        source = source.replace("self.released = False", "self.released = bool(0)", 1)
    next_rev = _commit(followup, "native_fixture.py", source)

    def round_record(number, candidate):
        capsys.readouterr()
        status = cli_main([
            "session", "round", "--session", str(root), "--candidate", str(candidate),
            "--hypothesis", "Verify native managed cold-to-hot handoff",
        ])
        output = capsys.readouterr()
        assert status == 0, f"session round {number} exited {status}\n{output.out}\n{output.err}"
        record_path = next((root / f"rounds/round-{number:02d}").glob("attempt-*"))
        record = service_io.read(record_path / "observation.json")
        assert record["profiling"]["available"], next(
            (step for step in record["execution"]["steps"] if step["id"] == "profile"),
            record["execution"]["steps"],
        )
        return record

    try:
        first = round_record(1, hot)["execution"]
        assert first["evaluation_path"] == "box"
        second = round_record(2, cold)
        cold_run = second["execution"]
        owner = read_owner_record(root)
        assert second["selected"] is select_cold
        assert cold_run["evaluation_path"] == "cold" and cold_run["box"]["cold_loaded"]
        assert cold_run["box_fallback"]["reason"] == "candidate_delta_outside_enrolled_module"
        cold_pid = cold_run["resident"]["service_pid"]
        assert cold_pid != first["resident"]["service_pid"]
        launch = next(step for step in cold_run["steps"] if step["id"] == "service")
        resident = (root / launch["owner_path"]).parent.parent
        assert len(cold_run["box"]["workers"]) == ranks
        if select_cold:
            assert owner["state"] == "idle_ready" and owner["patch_stack"] == []
            assert owner["binding"]["parent_revision"] == cold_rev
            assert cold_run["box"]["handoff"]["retained"] is True
            assert not (resident / "stop-called").exists()
            receipt = service_io.read(resident / "service-endpoint.json")
            capture = next(step for step in cold_run["steps"] if step["id"] == "profile")
            token = capture["box_request_audit"]["stage_id"]
            with pytest.raises(HTTPError) as rejected:
                urlopen(Request(receipt["endpoint"] + "/start_profile", data=b"{}",
                                headers={"X-Inferrsi-Box-Profiler": token}), timeout=3)
            assert rejected.value.code == 403
        else:
            assert owner is None and cold_run["resident"]["state"] == "absent"
            assert (resident / "stop-called").is_file()

        third = round_record(3, followup)
        result = third["execution"]
        assert third["revision"] == next_rev
        assert third["parent"]["revision"] == (cold_rev if select_cold else hot_rev)
        started_revisions = [baseline, cold_rev]
        if select_cold:
            assert result["evaluation_path"] == "box" and result["resident"]["reused"]
            assert result["resident"]["service_pid"] == cold_pid
            assert result["resident"]["instance_id"] == owner["instance_id"]
            assert result["box"]["workers"] == cold_run["box"]["workers"]
            assert result["box"]["activation"]["loaded_revision"] == cold_rev
            assert not (resident / "stop-called").exists()
        elif reject_followup:
            assert result["evaluation_path"] == "cold" and result["box"]["cold_loaded"]
            fallback = result["box_fallback"]
            assert fallback["reason"] == "restart_required"
            assert fallback["source_rejection"] == (
                "constructors of existing classes require restart"
            )
            assert "admission_receipt" not in fallback
            started_revisions.append(next_rev)
        else:
            assert result["evaluation_path"] == "box" and not result["resident"]["reused"]
            assert result["box"]["activation"]["loaded_revision"] == hot_rev
            assert result["box"]["install"]["code"] == "ok"
            started_revisions.append(hot_rev)
        assert sorted(
            service_io.read(path)["revision"] for path in root.glob("search/*/service/owner.json")
        ) == sorted(started_revisions)
    finally:
        retire_resident_box(root)



@pytest.mark.parametrize(
    "case", [
        "", "local", "missing_rank", "partial_commit", "rollback_loss", "unproved_hook_removal",
        "boolean_hook_rank", "float_hook_pid", "float_hook_generation",
        "bad_probe", "qualification_drift",
    ],
)
def test_formal_round_binds_previously_unregistered_modules(
    tmp_path, monkeypatch, capsys, case,
):
    local = case == "local"
    fault = "" if local else case
    hook_removal_fault = fault in (
        "unproved_hook_removal", "boolean_hook_rank", "float_hook_pid", "float_hook_generation",
    )
    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))
    if local:
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
        monkeypatch.delenv("ASCEND_VISIBLE_DEVICES", raising=False)
        monkeypatch.delenv("NPU_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr(
            "inferrsi.box.repos.vllm_ascend.zygote_campaign.discover_ascend_container_devices",
            lambda: None,
        )
    root, _, (first, first_rev), _ = _native_campaign(
        tmp_path, formal_ranks=2, runtime_adapter="local" if local else True,
        runtime_fault=fault,
    )
    if local:
        plan = service_io.read(root / "plan.json")
        assert not any(key.startswith("box_") for key in plan["evaluation_settings"])
        assert plan["box_round"]["enrollment_mode"] == "local_runtime"
        assert "reason" not in plan["box_round"]
        assert "registration" not in plan["box_round"]
        assert not {"qualification", "round_qualification"} & plan["box_round"]["adapter"].keys()
    assert not (root / "frozen/box-round-profile.json").exists()
    second = tmp_path / "candidate-new-module"
    _git(first, "worktree", "add", "--quiet", "--detach", str(second), first_rev)
    _commit(
        second, "native_other/native_other.py",
        "def bias(value):\n    return value - 3\n\ndef gain(value):\n    return value - 2\n",
    )

    def evaluate(number, candidate, *, drift=False, retry=None):
        capsys.readouterr()
        extra = [
            "--retry-of", retry, "--repair-reason", "Restored the frozen device allocation",
            "--repair-protocol", str(root / "frozen/protocol"),
        ] if retry else []
        status = cli_main([
            "session", "round", "--session", str(root), "--candidate", str(candidate),
            "--hypothesis", "Verify Box runtime bindings", *extra,
        ])
        output = capsys.readouterr()
        path, = (p for p in (root / f"rounds/round-{number:02d}").glob("attempt-*")
                 if p.name != f"attempt-{retry}")
        record = service_io.read(path / "observation.json")
        assert status == (2 if drift else 0) or fault == "rollback_loss" or hook_removal_fault, (
            output.out, output.err, record
        )
        return record

    def assert_hooks_disabled(box, key, identity):
        assert box[key] == [
            {
                "rank": worker["rank"], "pid": worker["pid"], "identity": identity,
                "enabled": False, "reset_items": box["evaluation_reset"]["details"]["reset_items"],
            }
            for worker in box["workers"]
        ]

    try:
        record = evaluate(1, first)
        first_run = record["execution"]
        if hook_removal_fault:
            assert not record["selected"]
            assert first_run["assessment"]["verdict"] == "INCONCLUSIVE"
            assert first_run["box"]["check"]["code"] == "ok"
            assert not any(
                step["id"].startswith(("warmup-", "measure-")) for step in first_run["steps"]
            )
            assert "box_fallback" not in first_run
            assert first_run["cleanup_verified"] and not read_owner_record(root)
            return
        assert record["selected"], first_run
        intake_reasons = {
            "bad_probe": "invalid_box_adapter",
            "qualification_drift": "unqualified_box_adapter",
        }
        if fault in intake_reasons:
            assert first_run["evaluation_path"] == "cold"
            assert first_run["box_fallback"]["reason"] == intake_reasons[fault]
            assert not read_owner_record(root)
            return
        assert first_run["evaluation_path"] == "box", first_run.get("box_fallback")
        initial = first_run["box"]
        assert initial["install"]["details"]["first_bindings"] == ["native_worker"]
        assert initial["runtime_targets"] == {"native_worker": ["offset"]}
        assert_hooks_disabled(
            initial, "measurement_instrumentation", initial["activation"]["identity"],
        )
        assert first_run["measurements"]["values"] == {"latency": 80.0}
        assert [
            step["id"]
            for step in first_run["steps"] if step["id"].startswith(("warmup-", "measure-"))
        ] == ["warmup-001", "measure-001"]

        if not fault:
            plan = service_io.read(root / "plan.json")
            assert evaluation_reason(root, plan, record) is None
            if local:
                from inferrsi.harness.executor.device_lease import LeaseError

                assert initial["enrollment_mode"] == "local_runtime"
                owner = read_owner_record(root)
                assert owner["device"] == "npu-0,npu-1"
                assert owner["lease_devices"] == ["npu-0", "npu-1", "0", "1"]
                for key in owner["lease_devices"]:
                    with pytest.raises(LeaseError, match="busy"):
                        DeviceLease(lease_dir).acquire(key)
                with monkeypatch.context() as patch:
                    patch.setitem(initial, "enrollment_mode", ENROLLMENT_AD_HOC_LOCAL)
                    assert evaluation_reason(root, plan, record) == "unverifiable_box_activation"
            receipt = initial["measurement_instrumentation"][1]
            identity = receipt["identity"]
            invalid_fields = (
                ("rank", True),
                ("pid", float(receipt["pid"])),
                ("identity", {**identity, "generation": float(identity["generation"])}),
            )
            for field, value in invalid_fields:
                with monkeypatch.context() as patch:
                    patch.setitem(receipt, field, value)
                    assert evaluation_reason(root, plan, record) == "unverifiable_box_activation"

        result = evaluate(2, second)
        run = result["execution"]
        assert not result["selected"]
        if fault == "rollback_loss":
            assert not run["cleanup_verified"] or run["assessment"]["verdict"] == "INCONCLUSIVE"
            assert "box_fallback" not in run
            return
        if fault in ("missing_rank", "partial_commit"):
            assert run["evaluation_path"] == "cold" and run["cleanup_verified"]
            assert run["box_fallback"]["retirement"]["domain_empty"]
            assert run["box_fallback"]["retirement"]["lease_released"]
            attempt = service_io.read(root / run["box_fallback"]["admission_receipt"])
            install = attempt["box"]["install"]
            assert install["phase"] == (
                "rejected" if fault == "missing_rank" else "rolled_back"
            )
            assert not read_owner_record(root)
            return
        active = run["box"]
        assert run["evaluation_path"] == "box", run.get("box_fallback")
        assert run["resident"]["reused"]
        assert active["workers"] == initial["workers"]
        assert active["install"]["details"]["first_bindings"] == ["native_other.native_other"]
        assert active["runtime_targets"] == {"native_other.native_other": ["bias", "gain"]}
        assert all(active["check"]["details"]["witnesses"][f"native_other.native_other:{name}"][
            "policy_satisfied"
        ] for name in ("bias", "gain"))
        assert active["check"]["details"]["witnesses"]["native_worker:offset"]["policy_satisfied"]
        assert_hooks_disabled(
            active, "measurement_instrumentation", active["activation"]["identity"],
        )
        assert active["uninstall"]["details"]["source_hashes"] == (
            initial["activation"]["modules"]
        )
        assert_hooks_disabled(active, "rollback_instrumentation", active["handoff"]["identity"])
        owner = read_owner_record(root)
        assert owner["binding"]["parent_revision"] == first_rev
        assert owner["patch_stack"] == [initial["patch_id"]]
        assert active["source_after"]["native_worker"]["details"]["bindings"] == (
            initial["source_retained"]["native_worker"]["details"]["bindings"]
        )
        if local:
            _commit(
                second, "native_other/native_other.py",
                "def bias(value):\n    return value - 1\n\ndef gain(value):\n    return value\n",
            )
            with monkeypatch.context() as patch:
                patch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,3")
                blocked = evaluate(3, second, drift=True)
            refused = blocked["execution"]
            assert refused["assessment"]["verdict"] == "INCONCLUSIVE"
            assert refused["assessment"]["reason"] == "box_lease_unavailable"
            assert refused["steps"] == []
            assert refused["box_fallback"]["retirement"]["lease_released"]
            assert not read_owner_record(root)
            cold = evaluate(3, second, retry=blocked["attempt_id"])["execution"]
            assert cold["evaluation_path"] == "cold" and cold["cleanup_verified"]
            assert cold["box_fallback"]["reason"] == "incompatible_local_box_deployment"
            _op(FinalizeSession(session=root, reason="Independent confirmation"))
            (final,) = (root / "final").glob("attempt-*")
            execution = service_io.read(final / "execution/execution.json")
            assert execution["assessment"]["verdict"] == "PASS" and "box" not in execution
            assert not read_owner_record(root)
            for key in owner["lease_devices"]:
                with DeviceLease(lease_dir).acquire(key):
                    pass
    finally:
        retire_resident_box(root)


@pytest.mark.parametrize("keys", [["npu-2", "npu-3"], ["npu-2", "npu-3", "0", "1"]])
def test_local_resident_recovery_requires_every_recorded_key(tmp_path, keys):
    from inferrsi.harness.executor.device_lease import LeaseError
    from inferrsi.harness.executor.serving import box_resident

    lease = DeviceLease(tmp_path / "leases")
    identity = {
        "lease_id": "lease", "instance_id": "instance", "service_id": "service",
        "device": "npu-2,npu-3", "lease_devices": keys, "lease_dir": str(lease.directory),
    }
    box_resident.write_owner_record(tmp_path, {
        **identity, "mode": "resident", "state": "unverified_terminal", "path": "search/resident",
        "enrollment_mode": service_io.LOCAL_BOX_ROUND,
    })
    with lease.guard_many(keys):
        pass  # Interrupted without cleanup confirmation.
    proof = {**identity, "schema_version": 1, "status": "completed", "domain_empty": True}
    receipt = tmp_path / "cleanup.json"
    atomic_write_json(receipt, {**proof, "lease_devices": keys[:-1]})
    with pytest.raises(ValueError, match="lease_devices"):
        box_resident.reconcile_resident_cleanup(tmp_path, receipt)
    for key in keys:
        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire(key)
    atomic_write_json(receipt, proof)
    assert box_resident.reconcile_resident_cleanup(tmp_path, receipt)["lease_devices"] == keys
    for key in keys:
        with lease.acquire(key):
            pass


def _pd_campaign(
    tmp_path, monkeypatch, *, decode_graph=False, release_old=False, pd_plan=None, visible="0,1,2,3"
):
    from inferrsi.harness.executor.serving import pd_search

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible)
    monkeypatch.setattr(pd_search, "discover_ascend_container_devices", lambda: None)
    monkeypatch.setattr(pd_search, "probe_ascend_hbm_mb",
                        lambda devices, **kw: {str(i): 0 for i in devices})
    monkeypatch.setattr(pd_search, "_port_free", lambda port: True)
    return _native_campaign(
        tmp_path,
        pd=True,
        pd_decode_graph=decode_graph,
        pd_plan=pd_plan,
        release_old=release_old,
    )


def test_pd_cli_screen(tmp_path, monkeypatch, capsys):
    root, baseline, (candidate, _), lease = _pd_campaign(tmp_path, monkeypatch)
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))
    others = []
    for name in ("prefill", "decode"):
        checkout = tmp_path / name
        _git(candidate, "worktree", "add", "--quiet", "--detach", str(checkout), baseline)
        _commit(checkout, f"vllm_ascend/{name}.py", "def render(value):\n    return value + 7\n")
        others.append(checkout)
    capsys.readouterr()
    code = cli_main([
        "session", "screen-candidates", "--session", str(root),
        *[arg for path in (candidate, *others) for arg in ("--candidate", str(path))],
        "--box-lease-dir", str(lease.directory),
    ])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    result = json.loads(captured.out)
    assert result["status"] == "completed", json.dumps(result)[:1500]
    assert result["source"] == "box_hot_search"
    assert result["qualification"] == "search_only"
    assert result["cleanup_verified"] and result["pd_cleanup"]["domain_empty"]
    parent, *trials = [row["execution"]["box"] for row in result["attempts"]]
    assert len(trials) == 3
    for trial, changed in zip(trials, ({"prefill", "decode"}, {"prefill"}, {"decode"})):
        assert parent["pd_processes"] == trial["pd_processes"]
        assert trial["parent_restored"]
        install = trial["install"]["details"]
        ranks = list(install["participants"].values())
        assert {(r["side"], r["dp_rank"], r["tp_rank"]) for r in ranks} == {
            (side, 0, rank) for side in ("prefill", "decode") for rank in range(2)
        }
        assert {r["side"] for r in ranks if not r["abstain"]} == changed
        assert all("pd_role" not in r for r in ranks)
        for key in ("check", "parent_check", "reset_check"):
            details = trial[key]["details"]
            assert len(details["kv_handoff_witness"]) == 2
            assert details["drain"]["prefill"]["clean"]
            assert details["drain"]["decode"]["clean"]
            generation = details["pd_group"]["group_generation"]
            assert generation == details["transfer"]["group_generation"]
            assert "transfers" not in details
            assert set(details["transfer"]) == {
                "ext_id",
                "group_generation",
                "p_req_id",
                "d_prefix",
                "remote_engine_id",
                "remote_block_ids",
                "d_req_id",
            }
            for row in details["participants"].values():
                assert "pd_role" not in row
                assert set(row) == {
                    "rank",
                    "pid",
                    "role",
                    "device",
                    "code",
                    "phase",
                    "operation_id",
                    "transaction_id",
                    "instance_id",
                    "generation",
                    "activation_id",
                    "witnesses",
                    "side",
                    "dp_rank",
                    "tp_rank",
                    "abstain",
                }


@pytest.mark.parametrize("fault", [
    "prepare", "decode_commit", "lost_reply", "recompute", "restore", "startup",
])
def test_pd_managed_failure_has_no_score(tmp_path, monkeypatch, fault):
    from inferrsi.box.protocol import BoxError
    from inferrsi.box.repos.vllm_ascend.pd import PDHttpSide
    from inferrsi.box.repos.vllm_common.participants import Participants

    root, _, (candidate, _), lease = _pd_campaign(tmp_path, monkeypatch)
    events = []
    prepare, call = Participants.prepare, Participants.call
    workers, start = PDHttpSide.workers, PDHttpSide.start

    def launch(side, deadline):
        if fault == "startup" and side.config.pd_role == "kv_consumer":
            raise BoxError("restart_required", "decode boot rejected")
        return start(side, deadline)

    def vote(participants, command):
        result = prepare(participants, command)
        if (fault == "prepare" and command.operation == "install"
                and participants.workers.lab.config.pd_role == "kv_consumer"):
            # The role owner vetoes after worker preparation. Every rank must cancel.
            return b"role refusal", result[1]
        return result

    def rpc(participants, action, command, *args, **kwargs):
        side = participants.workers.lab
        role, op = side.config.pd_role, command.operation
        events.append((role, action, op))
        if role == "kv_consumer" and action == "commit":
            assert not side.config.prefix_caching_enabled
            if (fault == "decode_commit" and op == "install") or (
                fault == "restore" and op == "uninstall"
            ):
                raise BoxError("in_doubt", "decode commit failed")
        frames = call(participants, action, command, *args, **kwargs)
        if (fault == "lost_reply" and role == "kv_consumer"
                and action == "commit" and op == "install"):
            raise TimeoutError("decode committed but the response was lost")
        return frames

    def transfer(side, deadline, action="status", prefix=None):
        rows = workers(side, deadline, action, prefix)
        if fault == "recompute" and action == "finish" and (
            ("kv_consumer", "finalize", "install") in events
            and ("kv_consumer", "commit", "uninstall") not in events
        ):
            # Preserve the HTTP completion, token IDs and worker code hits.
            rows[1]["kv_handoff_witness"][0]["bytes_transferred"] = 0
        return rows

    monkeypatch.setattr(PDHttpSide, "start", launch)
    monkeypatch.setattr(PDHttpSide, "workers", transfer)
    monkeypatch.setattr(Participants, "prepare", vote)
    monkeypatch.setattr(Participants, "call", rpc)
    result = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None, box_search_lease=lease,
    )
    assert result["status"] == "inconclusive"
    assert not any(action == "rollback" for _, action, _ in events)
    if fault == "startup":
        assert result["pd_cleanup"]["prefill"]["domain_empty"]
        assert len(result["attempts"]) <= 1
        return
    execution = result["attempts"][-1]["execution"]
    assert execution["assessment"]["verdict"] == "INCONCLUSIVE"
    assert not execution["assessment"]["eligible"]
    box = execution["box"]
    if fault in {"decode_commit", "lost_reply"}:
        assert box["install"]["code"] == "in_doubt"
        assert ("kv_producer", "commit", "install") in events
        assert not any(action == "finalize" and op == "install" for _, action, op in events)
    elif fault == "restore":
        assert box["uninstall"]["code"] == "in_doubt"
        assert not box.get("parent_restored")
    elif fault == "prepare":
        assert not any(action == "commit" and op == "install" for _, action, op in events)
        assert sum(action == "cancel_prepare" for _, action, _ in events) == 2
        assert box["parent_restored"]
    else:
        assert box["check"]["code"] == "workload_error"
        assert box["check"]["details"]["kv_handoff_witness"] is None
        assert box["parent_restored"] and box["candidate_rejected"]
    assert result["pd_cleanup"]["domain_empty"]


@pytest.mark.parametrize("release_old", [False, True])
def test_pd_cli_screen_decode_aclgraph_and_mtp(tmp_path, monkeypatch, capsys, release_old):
    root, baseline, (candidate, _), lease = _pd_campaign(
        tmp_path, monkeypatch, decode_graph=True, release_old=release_old
    )
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))
    others = []
    for name in ("prefill", "decode"):
        checkout = tmp_path / name
        _git(candidate, "worktree", "add", "--quiet", "--detach", str(checkout), baseline)
        _commit(checkout, f"vllm_ascend/{name}.py", "def render(value):\n    return value + 7\n")
        others.append(checkout)
    capsys.readouterr()
    code = cli_main([
        "session", "screen-candidates", "--session", str(root),
        *[arg for path in (candidate, *others) for arg in ("--candidate", str(path))],
        "--box-lease-dir", str(lease.directory),
    ])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    result = json.loads(captured.out)
    assert result["status"] == "completed", json.dumps(result)[:1500]
    assert result["source"] == "box_hot_search"
    assert result["cleanup_verified"] and result["pd_cleanup"]["domain_empty"]
    parent, *trials = [row["execution"]["box"] for row in result["attempts"]]
    assert len(trials) == 3
    for trial, changed in zip(trials, ({"prefill", "decode"}, {"prefill"}, {"decode"})):
        assert parent["pd_processes"] == trial["pd_processes"]
        assert trial["parent_restored"]
        install = trial["install"]["details"]
        uninstall = trial["uninstall"]["details"]
        ranks = list(install["participants"].values())
        assert {r["side"] for r in ranks if not r["abstain"]} == changed
        if "decode" in changed:
            assert install["graphs"]["captured_sizes"] == [1]
            assert install["graphs"]["eager_sizes"] == [2]
            if release_old:
                assert install["graphs"]["release_old"] is True
                assert uninstall["graphs"]["captured_sizes"] == [1]
                assert uninstall["graphs"]["release_old"] is True
            else:
                assert uninstall["graphs"]["captured_sizes"] == [1, 2]
            for r in ranks:
                if r["side"] == "prefill":
                    assert "graphs" not in r
                else:
                    assert r["graphs"]["captured_sizes"] == [1]
        else:
            assert "graphs" not in install
            assert "graphs" not in uninstall
        check = trial["check"]["details"]
        assert len(check["kv_handoff_witness"]) == 2
        d_participants = [
            row for row in check["participants"].values() if row["side"] == "decode"
        ]
        assert all(row.get("replay_buckets") for row in d_participants)
        if changed == {"prefill", "decode"}:
            shared_witness = check["witnesses"]["vllm_ascend.shared:render"]
            assert shared_witness["policy_satisfied"] is True
            assert shared_witness["replay_calls"] > 0
            assert shared_witness["eager_calls"] > 0
            assert (
                shared_witness["eager_calls"] + shared_witness["replay_calls"]
                == shared_witness["calls"]
            )
        elif changed == {"decode"}:
            decode_witness = check["witnesses"]["vllm_ascend.decode:render"]
            assert decode_witness["policy_satisfied"] is True
            assert decode_witness["replay_calls"] > 0
            assert decode_witness["calls"] == decode_witness["replay_calls"]


def test_pd_decode_aclgraph_capture_fault_and_silent_eager_fail_closed(tmp_path, monkeypatch):
    # 1. Decode capture failure during commit isolates the group with verified cleanup.
    cap_dir = tmp_path / "capture_fault"
    cap_dir.mkdir()
    root, _, (candidate, _), lease = _pd_campaign(
        cap_dir, monkeypatch, decode_graph=True, release_old=True
    )
    monkeypatch.setenv("BOX_PD_GRAPH_FAULT", "capture")
    result = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None,
        box_search_lease=lease,
    )
    assert result["status"] == "inconclusive"
    assert result["pd_cleanup"]["domain_empty"]
    execution = result["attempts"][-1]["execution"]
    assert execution["assessment"]["verdict"] == "INCONCLUSIVE"
    assert execution["box"]["install"]["code"] == "in_doubt"

    # 2. Decode worker silently falling back to eager fails closed at startup.
    eager_dir = tmp_path / "silent_eager"
    eager_dir.mkdir()
    root2, _, (cand2, _), lease2 = _pd_campaign(
        eager_dir, monkeypatch, decode_graph=True, release_old=False
    )
    monkeypatch.setenv("BOX_PD_GRAPH_FAULT", "silent_eager")
    result2 = _op(
        ScreenServiceCandidates(session=root2, candidates=(cand2,)),
        box_search_profiles=None,
        box_search_lease=lease2,
    )
    assert result2["status"] == "inconclusive"
    assert result2["pd_cleanup"]["domain_empty"]
    assert len(result2["attempts"]) <= 1


def test_pd_cli_screen_xpyd_2p1d_and_1p2d_decode_aclgraph(tmp_path, monkeypatch, capsys):
    # 1. 2P1D eager: prefill-0 (dev 0), prefill-1 (dev 1), decode (dev 2,3).
    dir_2p1d = tmp_path / "xpyd_2p1d"
    dir_2p1d.mkdir()
    plan_2p1d = {
        "prefill": [
            {"devices": [0], "kv_port": 9401},
            {"devices": [1], "kv_port": 9402},
        ],
        "decode": {"devices": [2, 3], "kv_port": 9403, "prefix_caching": False},
        "kv_lease_duration": 20,
    }
    root, baseline, (candidate, _), lease = _pd_campaign(
        dir_2p1d, monkeypatch, pd_plan=plan_2p1d
    )
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))
    others = []
    for name in ("prefill", "decode"):
        checkout = dir_2p1d / name
        _git(candidate, "worktree", "add", "--quiet", "--detach", str(checkout), baseline)
        _commit(checkout, f"vllm_ascend/{name}.py", "def render(value):\n    return value + 7\n")
        others.append(checkout)
    capsys.readouterr()
    code = cli_main([
        "session", "screen-candidates", "--session", str(root),
        *[arg for path in (candidate, *others) for arg in ("--candidate", str(path))],
        "--box-lease-dir", str(lease.directory),
    ])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    res_2p1d = json.loads(captured.out)
    assert res_2p1d["status"] == "completed", json.dumps(res_2p1d)[:1500]
    assert res_2p1d["pd_devices"] == {"prefill-0": [0], "prefill-1": [1], "decode": [2, 3]}
    assert res_2p1d["cleanup_verified"] and res_2p1d["pd_cleanup"]["domain_empty"]
    parent, *trials = [row["execution"]["box"] for row in res_2p1d["attempts"]]
    assert set(parent["pd_processes"]) == {"prefill-0", "prefill-1", "decode"}
    for trial, changed in zip(
        trials,
        ({"prefill-0", "prefill-1", "decode"}, {"prefill-0", "prefill-1"}, {"decode"}),
    ):
        assert parent["pd_processes"] == trial["pd_processes"]
        assert trial["parent_restored"]
        ranks = list(trial["install"]["details"]["participants"].values())
        assert {r["side"] for r in ranks if not r["abstain"]} == changed
        assert all(
            r["pd_role"] == ("prefill" if r["side"].startswith("prefill") else "decode")
            for r in ranks
        )
        for key in ("check", "parent_check", "reset_check"):
            details = trial[key]["details"]
            assert len(details["transfers"]) == 2
            assert {
                (t["prefill_name"], t["decode_name"]) for t in details["transfers"]
            } == {("prefill-0", "decode"), ("prefill-1", "decode")}
            assert {"prefill_name", "decode_name"} <= set(details["transfer"])
            assert all(
                row["pd_role"] == ("prefill" if row["side"].startswith("prefill") else "decode")
                for row in details["participants"].values()
            )
            assert len(details["kv_handoff_witness"]) == 4

    # 2. 1P2D Decode ACLGraph + MTP + release_old: prefill (dev 0,1), decode-0 (2), decode-1 (3).
    dir_1p2d = tmp_path / "xpyd_1p2d"
    dir_1p2d.mkdir()
    comp = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    plan_1p2d = {
        "prefill": {"devices": [0, 1], "kv_port": 9411},
        "decode": [
            {
                "devices": [2],
                "kv_port": 9412,
                "prefix_caching": False,
                "enforce_eager": False,
                "compilation_config": dict(comp),
            },
            {
                "devices": [3],
                "kv_port": 9413,
                "prefix_caching": False,
                "enforce_eager": False,
                "compilation_config": dict(comp),
            },
        ],
        "kv_lease_duration": 20,
    }
    root2, baseline2, (cand2, _), lease2 = _pd_campaign(
        dir_1p2d, monkeypatch, decode_graph=True, release_old=True, pd_plan=plan_1p2d
    )
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease2.directory))
    decode_only = dir_1p2d / "decode_only"
    _git(cand2, "worktree", "add", "--quiet", "--detach", str(decode_only), baseline2)
    _commit(decode_only, "vllm_ascend/decode.py", "def render(value):\n    return value + 7\n")
    capsys.readouterr()
    code2 = cli_main([
        "session", "screen-candidates", "--session", str(root2),
        "--candidate", str(cand2), "--candidate", str(decode_only),
        "--box-lease-dir", str(lease2.directory),
    ])
    captured2 = capsys.readouterr()
    assert code2 == 0, captured2.err
    res_1p2d = json.loads(captured2.out)
    assert res_1p2d["status"] == "completed", json.dumps(res_1p2d)[:1500]
    assert res_1p2d["pd_devices"] == {"prefill": [0, 1], "decode-0": [2], "decode-1": [3]}
    assert res_1p2d["cleanup_verified"] and res_1p2d["pd_cleanup"]["domain_empty"]
    parent2, *trials2 = [row["execution"]["box"] for row in res_1p2d["attempts"]]
    assert set(parent2["pd_processes"]) == {"prefill", "decode-0", "decode-1"}
    for trial, changed in zip(
        trials2, ({"prefill", "decode-0", "decode-1"}, {"decode-0", "decode-1"})
    ):
        assert trial["parent_restored"]
        install = trial["install"]["details"]
        uninstall = trial["uninstall"]["details"]
        assert install["graphs"]["captured_sizes"] == [1]
        assert install["graphs"]["release_old"] is True
        assert uninstall["graphs"]["captured_sizes"] == [1]
        assert uninstall["graphs"]["release_old"] is True
        ranks = list(install["participants"].values())
        assert {r["side"] for r in ranks if not r["abstain"]} == changed
        for r in ranks:
            if r["side"] == "prefill":
                assert "graphs" not in r
            else:
                assert r["graphs"]["captured_sizes"] == [1]
        check = trial["check"]["details"]
        assert {
            (t["prefill_name"], t["decode_name"]) for t in check["transfers"]
        } == {("prefill", "decode-0"), ("prefill", "decode-1")}
        assert len(check["kv_handoff_witness"]) == 2
        d_rows = [r for r in check["participants"].values() if r["side"].startswith("decode-")]
        assert len(d_rows) == 2 and all(r.get("replay_buckets") for r in d_rows)


def _alloc_free_ports(count: int) -> list[int]:
    sockets = []
    ports = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            ports.append(sock.getsockname()[1])
            sockets.append(sock)
    finally:
        for sock in sockets:
            sock.close()
    return ports


def _install_fake_npu_smi(tmp_path: Path, monkeypatch, devices=(0, 1, 2, 3)) -> None:
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    lines = []
    for dev in devices:
        lines.append(f"| {dev} NPU | OK |")
        lines.append("| 0 | 8 / 65536 |")
    for dev in devices:
        lines.append(f"| No running processes found in NPU {dev} |")
    script = fake_bin / "npu-smi"
    script.write_text(
        f"#!{sys.executable}\n"
        f"print({chr(10).join(lines)!r})\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake_bin) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", ",".join(str(d) for d in devices))


def _pd_formal_campaign(
    tmp_path: Path,
    monkeypatch,
    *,
    pd_plan: dict,
    decode_graph: bool = False,
    release_old: bool = False,
):
    from inferrsi.harness.executor.device_lease import BOX_LEASE_DIR_ENV

    devices = sorted(
        {
            dev
            for role in ("prefill", "decode")
            for row in (pd_plan[role] if isinstance(pd_plan[role], list) else [pd_plan[role]])
            for dev in row["devices"]
        }
    )
    _install_fake_npu_smi(tmp_path, monkeypatch, devices=devices)
    lease = DeviceLease(tmp_path / "leases")
    monkeypatch.setenv(BOX_LEASE_DIR_ENV, str(lease.directory))

    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    _git(repo, "init", "-q")
    fixture_src = (NATIVE_FIXTURE_DIR / "native_fixture.py").read_text(encoding="utf-8")
    (repo / "fake_jit.py").write_text(
        (NATIVE_FIXTURE_DIR / "fake_jit.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    pkg = repo / "vllm_ascend"
    pkg.mkdir()
    (pkg / "__init__.py").touch()
    for name in ("shared", "prefill", "decode"):
        (pkg / f"{name}.py").write_text(
            f"def render(value):\n    return value + {int(name == 'shared')}\n",
            encoding="utf-8",
        )
    kv_pkg = pkg / "distributed" / "kv_transfer"
    kv_pkg.mkdir(parents=True)
    (pkg / "distributed" / "__init__.py").touch()
    (kv_pkg / "__init__.py").touch()
    (kv_pkg / "mooncake.py").write_text("def transfer_hook():\n    return 1\n", encoding="utf-8")
    baseline = _commit(repo, "native_fixture.py", fixture_src)

    http_cli = tmp_path / "vllm-http-cli"
    http_cli.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.path.append({str(NATIVE_FIXTURE_DIR)!r})\n"
        "from test_native_http_lab import _serve_public_http\n"
        "if __name__ == '__main__':\n"
        "    _serve_public_http(sys.argv[1:])\n",
        encoding="utf-8",
    )
    http_cli.chmod(0o700)
    (protocol / "protocol.py").write_text(_NATIVE_PROTOCOL_SCRIPT, encoding="utf-8")
    base_srv = protocol / "independent_srv.py"
    base_srv.write_text(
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

    configuration = settings()
    configuration["commands"] = {
        "precheck": ["{python}", "{protocol}/protocol.py", "precheck",
                     "{service_receipt}", "{result}"],
        "service": ["{python}", "{protocol}/independent_srv.py", "{service_receipt}"],
        "ready": ["{python}", "{protocol}/protocol.py", "ready",
                  "{service_receipt}", "{result}"],
        "warmup": ["{python}", "{protocol}/protocol.py", "warmup",
                   "{service_receipt}", "{result}"],
        "measure": ["{python}", "{protocol}/protocol.py", "measure",
                    "{service_receipt}", "{result}"],
        "quality": ["{python}", "{protocol}/protocol.py", "quality",
                    "{service_receipt}", "{result}"],
        "profile": ["{python}", "{protocol}/protocol.py", "profile",
                    "{service_receipt}", "{result}"],
        "stop": ["{python}", "{protocol}/protocol.py", "stop",
                 "{service_receipt}", "{result}"],
    }
    configuration["conditions"]["effective_config"] = {"native": True, "pd": True}
    configuration["reference_guard"] = {"disabled": True, "reason": "CPU PD fixture"}
    configuration["sampling"]["baseline"]["repetitions"] = 1
    configuration["sampling"]["candidate"]["repetitions"] = 1
    configuration["sampling"]["stage_timeout_seconds"] = 20.0
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 1, "required_successes": 1}
    ]
    configuration["quality"]["samples"] = 1
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]

    shared_engine_args = {"enforce_eager": True}
    if decode_graph:
        shared_engine_args["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": 3,
        }
    adapter = {
        "id": "cpu-pd-formal-runtime",
        "qualification": "CPU PD HTTP fixture",
        "round_qualification": "CPU managed PD rounds",
        "device": f"npu-{devices[0]}",
        "workload": "generate",
        "workload_input": {
            "prompt": "graph-narrow",
            "sampling_params": {"max_tokens": 2, "temperature": 0},
            "witness_policy": "all_ranks",
        },
        "reset_items": ["requests", "prefix_cache", "connector"],
        "warmup_requests": 1,
        "participant": "pd",
        **(
            {"rebuild": ["recapture"], "sizes": [1], "release_old": release_old}
            if decode_graph
            else {}
        ),
        "native_serve": {
            "backend": "vllm_ascend",
            "model": "fixture",
            "executable": str(http_cli),
            "drain": "quiesce",
            "engine_args": shared_engine_args,
            "env": {
                "PYTHONPATH": str(SRC_DIR),
                "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path)}),
            },
            "source_roots": {"vllm_ascend": "{candidate}/vllm_ascend"},
            "pd": pd_plan,
        },
    }
    configuration["box_adapter"] = adapter
    adapter["qualified_registration"] = runtime_box_round_adapter(
        adapter,
        conditions=conditions_digest(configuration["conditions"]),
        protocol=protocol_digest(protocol, configuration, python=sys.executable, prefix=[]),
    ).registration

    config_path = tmp_path / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("CPU PD formal async Box fixture.\n", encoding="utf-8")
    review = service_review(
        root, configuration["conditions"], baseline, configuration, protocol,
        python=sys.executable, evaluation_prefix=[],
    )
    include = ["native_fixture.py", "fake_jit.py", "vllm_ascend"]
    args = [
        "session", "start", "project", "--session", str(root), "--repo", str(repo),
        *[arg for path in include for arg in ("--include", path)],
        "--protocol", str(protocol),
        "--instructions", str(instructions), "--evaluation-config", str(config_path),
        "--target-review", str(review), "--rounds", "4", "--max-minutes", "4",
        "--evaluation-timeout-seconds", "45", "--final-reserve-seconds", "30",
        "--python", sys.executable,
    ]
    assert cli_main(approved_start(args, overrides={"protocol.hot_reload_box": "on"})) == 0
    _op(BaselineSession(session=root))
    _op(DiagnoseSession(
        session=root, bottleneck="PD decode op", evidence=diagnosis_evidence(root),
    ))
    return root, repo, baseline, lease


def test_pd_formal_box_round_async_1p1d_decode_aclgraph_and_xpyd_resident_reuse(
    tmp_path, monkeypatch, capsys
):
    from inferrsi.harness.executor.device_lease import LeaseError

    def run_cli(argv):
        capsys.readouterr()
        code = cli_main(argv)
        out = capsys.readouterr()
        assert code == 0, out.err
        return json.loads(out.out)

    # Part A: 1P1D Decode ACLGraph + MTP + release_old=True with --async + multi-round reuse.
    dir_a = tmp_path / "formal_1p1d_graph"
    dir_a.mkdir()
    p_port, d_port = _alloc_free_ports(2)
    plan_1p1d = {
        "prefill": {"devices": [0, 1], "kv_port": p_port, "prefix_caching": True},
        "decode": {
            "devices": [2, 3],
            "kv_port": d_port,
            "prefix_caching": False,
            "enforce_eager": False,
            "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        },
        "kv_lease_duration": 20,
        "idle_hbm_mb": {"0": 100, "1": 100, "2": 100, "3": 100},
    }
    root_a, repo_a, base_a, lease_a = _pd_formal_campaign(
        dir_a, monkeypatch, pd_plan=plan_1p1d, decode_graph=True, release_old=True
    )
    try:
        plan_doc_a = service_io.read(root_a / "plan.json")
        assert plan_doc_a["box_round"]["pd_ranks"] == {
            "prefill": {"role": "prefill", "ranks": 2},
            "decode": {"role": "decode", "ranks": 2},
        }
        assert "native_tensor_parallel_size" not in plan_doc_a["box_round"]

        # Round 0: rejected first-bound shared edit (latency 100.0 -> FAIL, selected=False).
        # Proves clean uninstall of the sole first-bound module preserves empty structure_hashes
        # and leaves the resident idle_ready for Round 1 reuse.
        cand0 = dir_a / "cand0"
        _git(repo_a, "worktree", "add", "--quiet", "--detach", str(cand0), base_a)
        _commit(cand0, "vllm_ascend/shared.py", "def render(value):\n    return value + 4\n")
        submit0 = run_cli([
            "session", "round", "--session", str(root_a), "--candidate", str(cand0),
            "--hypothesis", "Rejected first-bound shared edit", "--async",
        ])
        settled0 = run_cli([
            "session", "wait", "--session", str(root_a),
            "--until", "settled", "--attempt", submit0["attempt_id"], "--timeout", "40",
        ])
        assert (
            settled0["authoritative"] is True
            and settled0["verdict"] == "FAIL"
            and settled0["observation"]["selected"] is False
        )
        r0 = service_io.read(root_a / "state.json")["attempts"][-1]
        assert evaluation_reason(root_a, plan_doc_a, r0) is None
        run0 = r0["execution"]
        assert run0["evaluation_path"] == "box" and run0["cleanup_verified"] is True
        assert run0["resident"]["reused"] is False
        assert run0["box"]["uninstall"]["code"] == "ok"
        assert run0["box"]["uninstall"]["details"]["structure_hashes"] == {}
        owner0 = read_owner_record(root_a)
        assert owner0["state"] == "idle_ready" and owner0["patch_stack"] == []

        # Round 1: shared edit (latency 80.0 < 100.0 -> PASS, selected=True, resident reused!).
        cand1 = dir_a / "cand1"
        _git(repo_a, "worktree", "add", "--quiet", "--detach", str(cand1), base_a)
        rev1 = _commit(cand1, "vllm_ascend/shared.py", "def render(value):\n    return value + 6\n")
        submit1 = run_cli([
            "session", "round", "--session", str(root_a), "--candidate", str(cand1),
            "--hypothesis", "Optimize shared op", "--async",
        ])
        assert (
            submit1["status"] == "submitted"
            and submit1["snapshot_committed"] is True
            and submit1["attempt_id"]
        )
        measured1 = run_cli([
            "session", "wait", "--session", str(root_a),
            "--until", "measured", "--attempt", submit1["attempt_id"], "--timeout", "40",
        ])
        assert measured1["reached"] in ("measured", "quality", "settling", "settled")
        settled1 = run_cli([
            "session", "wait", "--session", str(root_a),
            "--until", "settled", "--attempt", submit1["attempt_id"], "--timeout", "40",
        ])
        assert (
            settled1["authoritative"] is True
            and settled1["verdict"] == "PASS"
            and settled1["observation"]["selected"] is True
        )
        state_a = service_io.read(root_a / "state.json")
        r1 = state_a["attempts"][-1]
        assert evaluation_reason(root_a, plan_doc_a, r1) is None
        run1 = r1["execution"]
        assert run1["evaluation_path"] == "box" and run1["cleanup_verified"] is True
        assert run1["resident"]["reused"] is True
        box1 = run1["box"]
        assert box1["install"]["details"]["graphs"]["captured_sizes"] == [1]
        assert box1["install"]["details"]["graphs"]["release_old"] is True
        assert box1["install"]["details"]["first_bindings"] == ["vllm_ascend.shared"]
        assert len(box1["measurement_instrumentation"]) == 4
        assert all(s["enabled"] is False for s in box1["measurement_instrumentation"])
        assert len(box1["check"]["details"]["kv_handoff_witness"]) == 2
        owner1 = read_owner_record(root_a)
        assert owner1["state"] == "idle_ready"
        assert owner1["lease_devices"] == ["npu-0", "npu-1", "npu-2", "npu-3"]
        assert owner1["pd_devices"] == {"prefill": [0, 1], "decode": [2, 3]}
        assert owner1["patch_stack"] == [box1["patch_id"]]
        for dev in ("npu-0", "npu-1", "npu-2", "npu-3"):
            with pytest.raises(LeaseError, match="busy"):
                with lease_a.acquire(dev):
                    pytest.fail(f"expected {dev} to be leased by PD resident supervisor")

        # Round 2: stacked decode-only edit (latency 60.0 < 80.0 -> PASS, selected=True, reused!).
        cand2 = dir_a / "cand2"
        _git(repo_a, "worktree", "add", "--quiet", "--detach", str(cand2), rev1)
        rev2 = _commit(cand2, "vllm_ascend/decode.py", "def render(value):\n    return value + 2\n")
        submit2 = run_cli([
            "session", "round", "--session", str(root_a), "--candidate", str(cand2),
            "--hypothesis", "Optimize decode op", "--async",
        ])
        settled2 = run_cli([
            "session", "wait", "--session", str(root_a),
            "--until", "settled", "--attempt", submit2["attempt_id"], "--timeout", "40",
        ])
        assert (
            settled2["authoritative"] is True
            and settled2["verdict"] == "PASS"
            and settled2["observation"]["selected"] is True
        )
        r2 = service_io.read(root_a / "state.json")["attempts"][-1]
        assert evaluation_reason(root_a, plan_doc_a, r2) is None
        run2 = r2["execution"]
        assert run2["evaluation_path"] == "box" and run2["resident"]["reused"] is True
        box2 = run2["box"]
        assert box2["pd_processes"] == box1["pd_processes"]
        assert box2["workers"] == box1["workers"]
        assert box2["install"]["details"]["first_bindings"] == ["vllm_ascend.decode"]
        assert box2["install"]["details"]["runtime_targets"] == {"vllm_ascend.decode": ["render"]}
        # Stacked Decode recapture must stamp both prior shared:render and new decode:render.
        assert box2["check"]["details"]["witnesses"]["vllm_ascend.shared:render"][
            "policy_satisfied"
        ] is True
        assert box2["check"]["details"]["witnesses"]["vllm_ascend.decode:render"][
            "policy_satisfied"
        ] is True
        assert (
            box2["check"]["details"]["participants"]["decode/workers/rank0:0"]["graph_witnesses"][
                "vllm_ascend.shared:render"
            ]["replay_calls"]
            > 0
        )
        owner2 = read_owner_record(root_a)
        assert owner2["patch_stack"] == [box1["patch_id"], box2["patch_id"]]

        # Round 3: regressed decode-only edit (latency 100.0 -> FAIL, rolled back with recapture!).
        cand3 = dir_a / "cand3"
        _git(repo_a, "worktree", "add", "--quiet", "--detach", str(cand3), rev2)
        _commit(cand3, "vllm_ascend/decode.py", "def render(value):\n    return value + 1\n")
        submit3 = run_cli([
            "session", "round", "--session", str(root_a), "--candidate", str(cand3),
            "--hypothesis", "Regressed decode tweak", "--async",
        ])
        settled3 = run_cli([
            "session", "wait", "--session", str(root_a),
            "--until", "settled", "--attempt", submit3["attempt_id"], "--timeout", "40",
        ])
        assert (
            settled3["authoritative"] is True
            and settled3["verdict"] == "FAIL"
            and settled3["observation"]["selected"] is False
        )
        r3 = service_io.read(root_a / "state.json")["attempts"][-1]
        run3 = r3["execution"]
        assert run3["evaluation_path"] == "box" and run3["resident"]["reused"] is True
        box3 = run3["box"]
        assert box3["uninstall"]["details"]["graphs"]["captured_sizes"] == [1]
        assert box3["uninstall"]["details"]["graphs"]["release_old"] is True
        assert len(box3["rollback_instrumentation"]) == 4
        assert read_owner_record(root_a)["patch_stack"] == [box1["patch_id"], box2["patch_id"]]

        assert retire_resident_box(root_a) is True
        assert read_owner_record(root_a) is None
        for dev in ("npu-0", "npu-1", "npu-2", "npu-3"):
            with lease_a.acquire(dev):
                pass
    finally:
        retire_resident_box(root_a)

    # Part B: 2P1D xPyD formal box_round + --async + resident reuse + forbidden kv_transfer edit.
    dir_b = tmp_path / "formal_2p1d_xpyd"
    dir_b.mkdir()
    p0_port, p1_port, d_port_b = _alloc_free_ports(3)
    plan_2p1d = {
        "prefill": [
            {"devices": [0], "kv_port": p0_port, "prefix_caching": True},
            {"devices": [1], "kv_port": p1_port, "prefix_caching": True},
        ],
        "decode": {"devices": [2, 3], "kv_port": d_port_b, "prefix_caching": False},
        "kv_lease_duration": 20,
    }
    root_b, repo_b, base_b, lease_b = _pd_formal_campaign(
        dir_b, monkeypatch, pd_plan=plan_2p1d, decode_graph=False
    )
    try:
        plan_doc_b = service_io.read(root_b / "plan.json")
        assert plan_doc_b["box_round"]["pd_ranks"] == {
            "prefill-0": {"role": "prefill", "ranks": 1},
            "prefill-1": {"role": "prefill", "ranks": 1},
            "decode": {"role": "decode", "ranks": 2},
        }
        cand_b1 = dir_b / "cand_b1"
        _git(repo_b, "worktree", "add", "--quiet", "--detach", str(cand_b1), base_b)
        rev_b1 = _commit(
            cand_b1, "vllm_ascend/shared.py", "def render(value):\n    return value + 6\n"
        )
        sub_b1 = run_cli([
            "session", "round", "--session", str(root_b), "--candidate", str(cand_b1),
            "--hypothesis", "2P1D shared optimization", "--async",
        ])
        set_b1 = run_cli([
            "session", "wait", "--session", str(root_b),
            "--until", "settled", "--attempt", sub_b1["attempt_id"], "--timeout", "40",
        ])
        assert (
            set_b1["authoritative"] is True
            and set_b1["verdict"] == "PASS"
            and set_b1["observation"]["selected"] is True
        )
        rb1 = service_io.read(root_b / "state.json")["attempts"][-1]
        assert evaluation_reason(root_b, plan_doc_b, rb1) is None
        box_b1 = rb1["execution"]["box"]
        assert set(box_b1["pd_processes"]) == {"prefill-0", "prefill-1", "decode"}
        assert {
            (t["prefill_name"], t["decode_name"]) for t in box_b1["check"]["details"]["transfers"]
        } == {("prefill-0", "decode"), ("prefill-1", "decode")}
        assert len(box_b1["measurement_instrumentation"]) == 4

        # Round 2: prefill-only edit reuses 2P1D resident and updates both prefill-0 and prefill-1.
        cand_b2 = dir_b / "cand_b2"
        _git(repo_b, "worktree", "add", "--quiet", "--detach", str(cand_b2), rev_b1)
        _commit(cand_b2, "vllm_ascend/prefill.py", "def render(value):\n    return value + 2\n")
        sub_b2 = run_cli([
            "session", "round", "--session", str(root_b), "--candidate", str(cand_b2),
            "--hypothesis", "2P1D prefill tweak", "--async",
        ])
        set_b2 = run_cli([
            "session", "wait", "--session", str(root_b),
            "--until", "settled", "--attempt", sub_b2["attempt_id"], "--timeout", "40",
        ])
        assert (
            set_b2["authoritative"] is True
            and set_b2["verdict"] == "FAIL"
            and set_b2["observation"]["selected"] is False
        )
        rb2 = service_io.read(root_b / "state.json")["attempts"][-1]
        assert rb2["execution"]["evaluation_path"] == "box"
        assert rb2["execution"]["resident"]["reused"] is True
        assert rb2["execution"]["box"]["pd_processes"] == box_b1["pd_processes"]
        assert rb2["execution"]["box"]["install"]["details"]["first_bindings"] == [
            "vllm_ascend.prefill"
        ]

        # Round 3: editing forbidden vllm_ascend.distributed.kv_transfer retires resident -> cold.
        cand_b3 = dir_b / "cand_b3"
        _git(repo_b, "worktree", "add", "--quiet", "--detach", str(cand_b3), rev_b1)
        _commit(
            cand_b3,
            "vllm_ascend/distributed/kv_transfer/mooncake.py",
            "def transfer_hook():\n    return 2\n",
        )
        sub_b3 = run_cli([
            "session", "round", "--session", str(root_b), "--candidate", str(cand_b3),
            "--hypothesis", "Forbidden kv_transfer edit", "--async",
        ])
        run_cli([
            "session", "wait", "--session", str(root_b),
            "--until", "settled", "--attempt", sub_b3["attempt_id"], "--timeout", "40",
        ])
        rb3 = service_io.read(root_b / "state.json")["attempts"][-1]
        assert rb3["execution"]["evaluation_path"] == "cold"
        assert rb3["execution"]["box_fallback"]["reason"] == (
            "candidate_delta_outside_box_source_scope"
        )
        assert rb3["execution"]["box_fallback"]["retirement"]["domain_empty"] is True
        assert read_owner_record(root_b) is None
        for dev in ("npu-0", "npu-1", "npu-2", "npu-3"):
            with lease_b.acquire(dev):
                pass
    finally:
        retire_resident_box(root_b)


def test_pd_resident_screen_candidates_reuses_and_reconciles_multi_device_leases(
    tmp_path, monkeypatch, capsys
):
    from inferrsi.harness.executor.serving.box_resident import (
        OWNER_RECORD_NAME,
        RESIDENT_MODE,
        RESIDENT_SCHEMA_VERSION,
        reconcile_resident_cleanup,
        write_owner_record,
    )

    _install_fake_npu_smi(tmp_path, monkeypatch, devices=(0, 1, 2, 3))
    p_port, d0_port, d1_port = _alloc_free_ports(3)
    plan_1p2d = {
        "prefill": {"devices": [0, 1], "kv_port": p_port},
        "decode": [
            {"devices": [2], "kv_port": d0_port, "prefix_caching": False},
            {"devices": [3], "kv_port": d1_port, "prefix_caching": False},
        ],
        "kv_lease_duration": 20,
    }
    root, baseline, (candidate, _), lease = _native_campaign(
        tmp_path, pd=True, pd_plan=plan_1p2d, resident=True
    )
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))
    cand2 = tmp_path / "cand-decode"
    _git(candidate, "worktree", "add", "--quiet", "--detach", str(cand2), baseline)
    _commit(cand2, "vllm_ascend/decode.py", "def render(value):\n    return value + 7\n")
    try:
        capsys.readouterr()
        assert cli_main([
            "session", "screen-candidates", "--session", str(root),
            "--candidate", str(candidate), "--box-lease-dir", str(lease.directory),
        ]) == 0
        batch1 = json.loads(capsys.readouterr().out)
        assert batch1["status"] == "completed"
        assert batch1["resident_reused"] is False
        assert batch1["pd_devices"] == {"prefill": [0, 1], "decode-0": [2], "decode-1": [3]}

        assert cli_main([
            "session", "screen-candidates", "--session", str(root),
            "--candidate", str(cand2), "--box-lease-dir", str(lease.directory),
        ]) == 0
        batch2 = json.loads(capsys.readouterr().out)
        assert batch2["status"] == "completed"
        assert batch2["resident_reused"] is True
        assert batch2["service_id"] == batch1["service_id"]
        assert batch2["instance_id"] == batch1["instance_id"]
        assert (
            batch2["attempts"][0]["execution"]["box"]["pd_processes"]
            == batch1["attempts"][0]["execution"]["box"]["pd_processes"]
        )
        assert retire_resident_box(root) is True
        assert read_owner_record(root) is None
    finally:
        retire_resident_box(root)

    # Multi-device reconcile_resident_cleanup verifies EVERY PD instance owner receipt fail-closed.
    from inferrsi.harness.executor.device_lease import LeaseError

    def _dead_pid() -> int:
        proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        proc.wait(timeout=5)
        return proc.pid

    rec_root = tmp_path / "reconcile_pd"
    rec_root.mkdir()
    rec_lease = DeviceLease(tmp_path / "reconcile_leases")
    devs = ["npu-0", "npu-1", "npu-2", "npu-3"]
    pd_devs = {"prefill": [0, 1], "decode-0": [2], "decode-1": [3]}
    resident_rel = "search/resident-dead"
    resident_dir = rec_root / resident_rel
    for dev in devs:
        rec_lease.quarantine(dev, "injected PD crash")
    dead_p = _dead_pid()
    dead_d0 = _dead_pid()
    dead_d1 = _dead_pid()
    (resident_dir / "service").mkdir(parents=True)
    (resident_dir / "service-decode-0").mkdir(parents=True)
    atomic_write_json(
        resident_dir / "service/owner.json",
        {"service_id": "svc-1", "pid": dead_p, "process_group_id": dead_p},
    )
    atomic_write_json(
        resident_dir / "service-decode-0/owner.json",
        {"service_id": "svc-1", "pid": dead_d0, "process_group_id": dead_d0},
    )
    owner_base = {
        "schema_version": RESIDENT_SCHEMA_VERSION,
        "mode": RESIDENT_MODE,
        "state": "unverified_terminal",
        "path": resident_rel,
        "service_id": "svc-1",
        "lease_id": "lease-1",
        "instance_id": "inst-1",
        "lease_dir": str(rec_lease.directory.resolve()),
        "device": "npu-0",
        "lease_devices": devs,
        "pd_devices": pd_devs,
    }
    proof_base = {
        "schema_version": 1,
        "status": "completed",
        "domain_empty": True,
        "lease_id": "lease-1",
        "service_id": "svc-1",
        "instance_id": "inst-1",
        "device": "npu-0",
        "lease_dir": str(rec_lease.directory.resolve()),
        "lease_devices": devs,
        "pd_devices": pd_devs,
    }

    # 1. Started PD group missing decode-1 owner.json MUST keep owner + all quarantines.
    write_owner_record(rec_root, {**owner_base, "service_pid": dead_p, "service_pgid": dead_p})
    missing_proof = tmp_path / "missing-member-proof.json"
    atomic_write_json(missing_proof, {**proof_base, "unstarted_pd_instances": ["decode-1"]})
    with pytest.raises(ValueError, match="decode-1.*missing verified owner receipt"):
        reconcile_resident_cleanup(rec_root, missing_proof)
    assert (rec_root / OWNER_RECORD_NAME).is_file()
    for dev in devs:
        with pytest.raises(LeaseError, match="quarantined"):
            rec_lease.acquire(dev)

    # 2. Partial-startup crash with decode-1 launch marker but missing owner.json fails closed.
    write_owner_record(rec_root, owner_base)
    launch_marker = resident_dir / "pd-launch-decode-1.json"
    atomic_write_json(
        launch_marker,
        {"instance": "decode-1", "service_id": "svc-1", "lease_id": "lease-1"},
    )
    with pytest.raises(ValueError, match="decode-1.*missing verified owner receipt"):
        reconcile_resident_cleanup(rec_root, missing_proof)
    assert (rec_root / OWNER_RECORD_NAME).is_file()
    for dev in devs:
        with pytest.raises(LeaseError, match="quarantined"):
            rec_lease.acquire(dev)
    launch_marker.unlink()

    # 3. Partial-startup with unstarted decode-1 requires explicit unstarted_pd_instances proof.
    plain_proof = tmp_path / "plain-proof.json"
    atomic_write_json(plain_proof, proof_base)
    with pytest.raises(ValueError, match="decode-1.*missing verified owner receipt"):
        reconcile_resident_cleanup(rec_root, plain_proof)
    partial_ok = reconcile_resident_cleanup(rec_root, missing_proof)
    assert partial_ok["quarantine_cleared"] is True
    assert not (rec_root / OWNER_RECORD_NAME).exists()

    # 4. Full started PD group with all 3 instance owner receipts clears all 4 device quarantines.
    for dev in devs:
        rec_lease.quarantine(dev, "injected full PD crash")
    write_owner_record(rec_root, {**owner_base, "service_pid": dead_p, "service_pgid": dead_p})
    (resident_dir / "service-decode-1").mkdir(parents=True)
    atomic_write_json(
        resident_dir / "service-decode-1/owner.json",
        {"service_id": "svc-1", "pid": dead_d1, "process_group_id": dead_d1},
    )
    bad_proof = tmp_path / "bad-proof.json"
    atomic_write_json(bad_proof, {**proof_base, "lease_devices": ["npu-0"]})
    with pytest.raises(ValueError, match="lease_devices"):
        reconcile_resident_cleanup(rec_root, bad_proof)
    reconciled = reconcile_resident_cleanup(rec_root, plain_proof)
    assert reconciled["quarantine_cleared"] is True
    assert reconciled["lease_devices"] == devs
    assert not (rec_root / OWNER_RECORD_NAME).exists()
    for dev in devs:
        with rec_lease.acquire(dev):
            pass


def test_managed_pd_search_stamps_service_id_on_side_owner_receipts(tmp_path, monkeypatch):
    from inferrsi.harness.executor.serving import pd_search
    from inferrsi.harness.executor.serving.box_resident import (
        OWNER_RECORD_NAME,
        RESIDENT_MODE,
        RESIDENT_SCHEMA_VERSION,
        reconcile_resident_cleanup,
        write_owner_record,
    )
    from inferrsi.harness.executor.serving.box_search import EnrolledModule, LocalBoxSearchSpec

    rec_root = tmp_path / "pd-stamped-recovery"
    resident_rel = "search/resident-stamped"
    resident_dir = rec_root / resident_rel
    resident_dir.mkdir(parents=True)
    workspace = tmp_path / "repo"
    (workspace / "vllm_ascend").mkdir(parents=True)
    lease = DeviceLease(tmp_path / "leases")
    devs = ["npu-0", "npu-1", "npu-2", "npu-3"]
    pd_devs = {"prefill": [0, 1], "decode": [2, 3]}
    for dev in devs:
        lease.quarantine(dev, "injected PD crash")

    spec = LocalBoxSearchSpec(
        device="npu-0",
        conditions_digest="cond-1",
        protocol_digest="proto-1",
        module=None,
        module_path=None,
        targets=(),
        workload="generate",
        workload_input={"prompt": "hi", "max_tokens": 1},
        reset_items=(),
        warmup_requests=0,
        participant="pd",
        modules=(EnrolledModule("vllm_ascend.sample", "vllm_ascend/sample.py", ("run",)),),
        native_serve={
            "model": "fake-model",
            "executable": sys.executable,
            "env": {},
            "serve_args": (),
            "engine_args": {},
            "default_sampling_params": {},
            "pd": {
                "kv_lease_duration": 60,
                "prefill": {"devices": [0, 1], "kv_port": 31001},
                "decode": {"devices": [2, 3], "kv_port": 31002},
            },
        },
    )
    settings = {"sampling": {"stage_timeout_seconds": 30.0}}
    search = pd_search.ManagedPDSearch(resident_dir, spec, settings, None)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(pd_search, "discover_ascend_container_devices", lambda: None)
    monkeypatch.setattr(
        pd_search, "_baseline", lambda plan, devices, error_cls: {"npu-0": 0.0}
    )
    monkeypatch.setattr(pd_search, "_port_free", lambda port: True)

    expected = {"attempt_id": "att-1", "revision": "rev-1"}
    lab = search._build_lab(
        workspace,
        {"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3"},
        expected,
        on_launch_rejected=lambda: None,
        launch=None,
    )
    for side in lab.sides.values():
        with side.launch([sys.executable, "-c", "pass"], 1) as (proc, _):
            proc.wait(timeout=10)

    prefill_owner = json.loads((resident_dir / "service/owner.json").read_text(encoding="utf-8"))
    decode_owner = json.loads(
        (resident_dir / "service-decode/owner.json").read_text(encoding="utf-8")
    )
    assert prefill_owner["service_id"] == search.service_id
    assert decode_owner["service_id"] == search.service_id
    assert prefill_owner["attempt_id"] == "att-1"
    assert decode_owner["attempt_id"] == "att-1"
    assert "service_id" not in expected

    write_owner_record(
        rec_root,
        {
            "schema_version": RESIDENT_SCHEMA_VERSION,
            "mode": RESIDENT_MODE,
            "state": "unverified_terminal",
            "path": resident_rel,
            "service_id": search.service_id,
            "lease_id": search.start_identity.lease_id,
            "instance_id": "inst-stamped",
            "lease_dir": str(lease.directory.resolve()),
            "device": "npu-0",
            "lease_devices": devs,
            "pd_devices": pd_devs,
            "service_pid": prefill_owner["pid"],
            "service_pgid": prefill_owner["process_group_id"],
        },
    )
    proof_path = tmp_path / "stamped-proof.json"
    atomic_write_json(
        proof_path,
        {
            "schema_version": 1,
            "status": "completed",
            "domain_empty": True,
            "lease_id": search.start_identity.lease_id,
            "service_id": search.service_id,
            "instance_id": "inst-stamped",
            "device": "npu-0",
            "lease_dir": str(lease.directory.resolve()),
            "lease_devices": devs,
            "pd_devices": pd_devs,
        },
    )
    reconciled = reconcile_resident_cleanup(rec_root, proof_path)
    assert reconciled is not None and reconciled["quarantine_cleared"] is True
    assert not (rec_root / OWNER_RECORD_NAME).exists()
    for dev in devs:
        with lease.acquire(dev):
            pass


def test_pd_reconcile_resident_cleanup_legacy_owner_receipts_and_fail_closed(tmp_path):
    from inferrsi.harness.executor.serving.box_resident import (
        OWNER_RECORD_NAME,
        RESIDENT_MODE,
        RESIDENT_SCHEMA_VERSION,
        reconcile_resident_cleanup,
        write_owner_record,
    )

    rec_root = tmp_path / "pd-legacy-recovery"
    resident_rel = "search/resident-legacy"
    resident_dir = rec_root / resident_rel
    (resident_dir / "service").mkdir(parents=True)
    (resident_dir / "service-decode").mkdir(parents=True)
    lease = DeviceLease(tmp_path / "legacy_leases")
    devs = ["npu-0", "npu-1", "npu-2", "npu-3"]
    pd_devs = {"prefill": [0, 1], "decode": [2, 3]}
    def _dead_pid() -> int:
        proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        proc.wait(timeout=10)
        return proc.pid

    dead_p, dead_d = _dead_pid(), _dead_pid()

    owner_record = {
        "schema_version": RESIDENT_SCHEMA_VERSION,
        "mode": RESIDENT_MODE,
        "state": "unverified_terminal",
        "path": resident_rel,
        "service_id": "svc-legacy",
        "lease_id": "lease-legacy",
        "instance_id": "inst-legacy",
        "lease_dir": str(lease.directory.resolve()),
        "device": "npu-0",
        "lease_devices": devs,
        "pd_devices": pd_devs,
        "service_pid": dead_p,
        "service_pgid": dead_p,
    }
    proof_path = tmp_path / "legacy-proof.json"
    atomic_write_json(
        proof_path,
        {
            "schema_version": 1,
            "status": "completed",
            "domain_empty": True,
            "lease_id": "lease-legacy",
            "service_id": "svc-legacy",
            "instance_id": "inst-legacy",
            "device": "npu-0",
            "lease_dir": str(lease.directory.resolve()),
            "lease_devices": devs,
            "pd_devices": pd_devs,
        },
    )

    def reset_quarantine():
        for dev in devs:
            lease.quarantine(dev, "legacy PD crash")
        write_owner_record(rec_root, owner_record)

    atomic_write_json(
        resident_dir / "service/owner.json",
        {"attempt_id": "att-1", "pid": dead_p, "process_group_id": dead_p, "domain_empty": True},
    )
    atomic_write_json(
        resident_dir / "service-decode/owner.json",
        {"attempt_id": "att-1", "pid": dead_d, "process_group_id": dead_d, "domain_empty": True},
    )

    reset_quarantine()
    with pytest.raises(ValueError, match="service_id mismatch \\(prefill\\)"):
        reconcile_resident_cleanup(rec_root, proof_path)

    atomic_write_json(
        resident_dir / "pd-launch-prefill.json",
        {"instance": "prefill", "service_id": "svc-legacy", "lease_id": "lease-legacy"},
    )
    atomic_write_json(
        resident_dir / "pd-launch-decode.json",
        {"instance": "decode", "service_id": "svc-wrong", "lease_id": "lease-legacy"},
    )
    with pytest.raises(ValueError, match="service_id mismatch \\(decode\\)"):
        reconcile_resident_cleanup(rec_root, proof_path)

    atomic_write_json(
        resident_dir / "pd-launch-decode.json",
        {"instance": "decode", "service_id": "svc-legacy", "lease_id": "lease-wrong"},
    )
    with pytest.raises(ValueError, match="service_id mismatch \\(decode\\)"):
        reconcile_resident_cleanup(rec_root, proof_path)

    atomic_write_json(
        resident_dir / "pd-launch-decode.json",
        {"instance": "decode", "service_id": "svc-legacy", "lease_id": "lease-legacy"},
    )
    atomic_write_json(
        resident_dir / "service-decode/owner.json",
        {"service_id": None, "pid": dead_d, "process_group_id": dead_d, "domain_empty": True},
    )
    with pytest.raises(ValueError, match="service_id mismatch \\(decode\\)"):
        reconcile_resident_cleanup(rec_root, proof_path)

    atomic_write_json(
        resident_dir / "service-decode/owner.json",
        {"attempt_id": "att-1", "pid": dead_d, "process_group_id": dead_d, "domain_empty": True},
    )
    write_owner_record(rec_root, {**owner_record, "service_pid": _dead_pid()})
    with pytest.raises(ValueError, match="service_id mismatch \\(prefill\\)"):
        reconcile_resident_cleanup(rec_root, proof_path)

    write_owner_record(rec_root, {**owner_record, "service_pgid": _dead_pid()})
    with pytest.raises(ValueError, match="service_id mismatch \\(prefill\\)"):
        reconcile_resident_cleanup(rec_root, proof_path)

    write_owner_record(rec_root, owner_record)
    cleared = reconcile_resident_cleanup(rec_root, proof_path)
    assert cleared is not None and cleared["quarantine_cleared"] is True
    assert not (rec_root / OWNER_RECORD_NAME).exists()
    for dev in devs:
        with lease.acquire(dev):
            pass
