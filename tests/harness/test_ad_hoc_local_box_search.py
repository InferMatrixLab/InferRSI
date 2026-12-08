"""CPU contract tests for ad_hoc_local_search_only and NativeVllmServeLab wiring."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from inferrsi.apps.cli import main as cli_main
from inferrsi.apps.workflows.session import run
from inferrsi.harness.executor.device_lease import DeviceLease
from inferrsi.harness.executor.serving.box_search import (
    ENROLLMENT_AD_HOC_LOCAL,
    ENROLLMENT_QUALIFIED_RESULT,
    ENROLLMENT_REGISTERED,
    BoxSearchProfile,
    NativeVllmBoxSearch,
    conditions_digest,
    protocol_digest,
)
from inferrsi.harness.manager import (
    BaselineSession,
    DiagnoseSession,
    ScreenServiceCandidates,
    StartProjectSession,
)
from inferrsi.harness.records import service_io
from inferrsi.harness.records.atomic_json import atomic_write_json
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
        "modules": [{"module": "pkg.a", "module_path": "a.py", "role": "all"}],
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
    assert spec.runtime_modules[0].keys == ("pkg.a", "core@pkg.a")
    assert spec.create_module_roots == (("pkg.helpers", "pkg/helpers"),)
    assert spec.companion_test_paths == ("tests/",)
    assert parse({**raw, "worker_check_evidence": True}) is None
    attached = {k: v for k, v in raw.items() if k not in ("adapter", "native_serve")}
    assert parse(attached) is None
    attached["modules"] = [{**raw["modules"][0], "role": "worker"}]
    worker_check = parse({**attached, "worker_check_evidence": True})
    assert worker_check.worker_check_evidence is True
    assert worker_check.registration != parse(attached).registration
    assert parse({**raw, "targets": []}) is None
    assert parse({**raw, "modules": [
        *raw["modules"], {"module": "pkg.a", "module_path": "other.py", "role": "core"},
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
"""Minimal HTTP client protocol for NativeVllmServeLab CPU fixture."""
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
    if phase == "service":
        # Used only on independent baseline/round runs; launch native_fixture directly.
        from native_fixture import serve
        serve(sys.argv[4:])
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
    resp, headers = _post(endpoint, {
        "prompt": "graph-narrow",
        "max_tokens": 2,
        "return_token_ids": True,
        "n": 1,
    })
    tokens = resp["choices"][0]["token_ids"]
    # Candidate shifts render_token output from [1, 2] to [6, 7], lowering synthetic latency.
    latency = 80.0 if tokens == [6, 7] else 100.0
    body = {"status": "completed", "binding": binding}
    if "x-inferrsi-box-request-id" in headers:
        body["box_requests"] = [{
            "stage_id": headers["x-inferrsi-box-stage-id"],
            "activation_id": headers["x-inferrsi-box-activation-id"],
            "request_id": headers["x-inferrsi-box-request-id"],
        }]
        if "x-inferrsi-box-artifact-id" in headers:
            body["box_requests"][0]["artifact_id"] = headers["x-inferrsi-box-artifact-id"]
            if phase == "measure" and os.environ.get("TEST_NATIVE_STALE_ARTIFACT") == "1":
                body["box_requests"][0]["artifact_id"] = "sha256:" + "0" * 64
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
    release_old=False,
    resident=False,
    control_plane=None,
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
        # The core and worker enroll different bindings of the same import name.
        (repo / "core_fixture.py").write_text(fixture_src)
    baseline = _commit(repo, "native_fixture.py", fixture_src)
    candidate = tmp_path / "cand-native"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(candidate), baseline)
    edited_src = fixture_src.replace(
        "return value + 1", "return value + 6", 1
    )
    if compound:
        (candidate / "native_helpers/extra.py").write_text(
            "def add_two(value):\n    return value + 2\n"
        )
        (candidate / "native_worker.py").write_text(
            "from native_helpers.extra import add_two\n\n"
            "def offset(value):\n    return add_two(value)\n"
        )
        (candidate / "core_fixture.py").write_text(fixture_src.replace(
            "def core_value(value):\n    return value",
            "def core_value(value):\n    return value + 3",
        ))
        edited_src = fixture_src
    else:
        assert edited_src != fixture_src
    cand_rev = _commit(candidate, "native_fixture.py", edited_src)

    # Prepare stub vllm.v1.engine.core and executable under protocol/native-runtime.
    runtime_dir = tmp_path / "native-runtime"
    engine_pkg = runtime_dir / "vllm" / "v1" / "engine"
    engine_pkg.mkdir(parents=True)
    for pkg in (engine_pkg, engine_pkg.parent, engine_pkg.parent.parent):
        (pkg / "__init__.py").touch()
    (engine_pkg / "core.py").write_text(
        "from native_fixture import EngineCoreProc\n", encoding="utf-8",
    )
    (runtime_dir / "sitecustomize.py").write_text(
        "import os\nos.environ['DOWNSTREAM_SITECUSTOMIZE'] = 'loaded'\n", encoding="utf-8",
    )
    executable = runtime_dir / "vllm-cli"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import sys\nfrom native_fixture import serve\n"
        "if __name__ == '__main__':\n    serve(sys.argv[1:])\n",
        encoding="utf-8",
    )
    executable.chmod(0o700)

    (protocol / "protocol.py").write_text(_NATIVE_PROTOCOL_SCRIPT, encoding="utf-8")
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
            "executable": str(executable),
            "drain": "quiesce",
            "engine_args": {
                "worker_extension_cls": "native_fixture.CudaExtension",
                "enable_prefix_caching": False,
                "enforce_eager": False,
                "tensor_parallel_size": 2,
                "enable_expert_parallel": True,
            },
            "env": {
                "PYTHONPATH": os.pathsep.join(map(str, (runtime_dir, SRC_DIR))),
                "VLLM_SERVER_DEV_MODE": "1",
                "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
            },
        },
    }
    if control_plane == "native_http":
        http_cli = tmp_path / "vllm-http-cli"
        http_cli.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "from test_native_http_lab import _serve_public_http\n"
            "if __name__ == '__main__':\n"
            "    _serve_public_http(sys.argv[1:])\n",
            encoding="utf-8",
        )
        http_cli.chmod(0o700)
        ns = configuration["box_local_spec"]["native_serve"]
        ns["executable"] = str(http_cli)
        ns["control_plane"] = "native_http"
        ns["env"]["PYTHONPATH"] = os.pathsep.join(
            map(str, (runtime_dir, SRC_DIR, NATIVE_FIXTURE_DIR))
        )
        ns["env"]["BOX_HTTP_FIXTURE_FLAGS"] = json.dumps({"state_dir": str(tmp_path)})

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
            {"module": "native_fixture", "module_path": "core_fixture.py", "role": "core",
             "targets": ["core_value"]},
        ]
        local["create_module_roots"] = {"native_helpers": "native_helpers"}
        include.extend(["core_fixture.py", "native_worker.py", "native_helpers"])
        local.pop("rebuild")
        local.pop("sizes")
        local["native_serve"]["engine_args"].update(tensor_parallel_size=1, enforce_eager=True)
    config_path = tmp_path / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("NativeVllmServeLab ad-hoc local fixture.\n", encoding="utf-8")
    review = service_review(
        root, configuration["conditions"], baseline, configuration, protocol,
        python=sys.executable, evaluation_prefix=[],
    )
    _op(StartProjectSession(
        target_review=Path(review),
        session=root, repo=repo, include=include, protocol=protocol,
        instructions=instructions, evaluation_config=config_path,
        evaluation_mode="service_reuse",
        condition="CPU NativeVllmServeLab fixture", rounds=2, max_minutes=4,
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
    assert sorted(install_parts) == ["core", "workers/rank0", "workers/rank1"]
    for rank in ("workers/rank0", "workers/rank1"):
        assert install_parts[rank]["graphs"]["captured_sizes"] == [1]
        assert install_parts[rank]["graphs"]["eager_sizes"] == [2]
    assert cand_box["uninstall"]["details"]["participants"]["workers/rank0"]["graphs"][
        "captured_sizes"
    ] == [1, 2]
    dwv = cand_box["drain_window_verification"]
    assert dwv["mode"] == "native_admission_stage_ledger"
    assert dwv["window_header"] == "x-inferrsi-box-window"
    assert dwv["verified"] is True
    assert len(dwv["stages"]) >= 3
    assert all(
        stage["verified"] is True
        and stage["server_ledger_verified"] is True
        and stage["requests_verified"] == 1
        and stage["gate_isolated"] is False
        for stage in dwv["stages"]
    )
    assert not (root / "service-search-owner.json").exists()
    with lease.acquire("cpu-native-device"):
        pass


def test_native_compound_stage_ledger_and_role_specific_preloads(tmp_path):
    root, _, (candidate, _), lease = _native_campaign(tmp_path, compound=True)
    result = _op(
        ScreenServiceCandidates(session=root, candidates=(candidate,)),
        box_search_profiles=None, box_search_lease=lease,
    )
    assert result["status"] == "completed", result
    parent, switched = (row["execution"]["box"] for row in result["attempts"])
    modules = {"native_fixture", "native_worker", "core@native_fixture", "native_helpers.extra"}
    details = switched["install"]["details"]
    assert details["participants"]["core"]["source_hashes"].keys() == {"native_fixture"}
    assert details["participants"]["workers/rank0"]["source_hashes"].keys() == {
        "native_worker", "native_fixture", "native_helpers.extra",
    }
    assert details["source_hashes"] == switched["activation"]["modules"]
    assert switched["activation"]["modules"].keys() == modules
    assert switched["activation"]["artifact_id"] != parent["activation"]["artifact_id"]
    assert "native_helpers.extra" not in parent["activation"]["modules"]
    assert switched["check"]["details"]["witnesses"]["native_worker:offset"]["hit"]
    assert switched["check"]["details"]["witnesses"]["core@native_fixture:core_value"]["hit"]
    assert details["bindings"]["core@native_fixture"].keys() == {"core_value"}
    assert details["bindings"]["native_fixture"].keys() == {"render_token"}
    assert switched["check"]["details"]["witnesses"]["native_helpers.extra:add_two"]["hit"]
    assert switched["uninstall"]["details"]["source_hashes"] == parent["activation"]["modules"]
    for stage in switched["drain_window_verification"]["stages"]:
        assert stage["verified"] and stage["server_ledger_verified"]


def test_native_vllm_box_search_fails_closed_when_admission_gate_isolated(tmp_path, monkeypatch):
    root, _, (candidate, _), lease = _native_campaign(tmp_path)
    original_finish = NativeVllmBoxSearch.finish_stage

    def isolate_before_finish(self, scope, document, deadline, definition):
        if scope is not None and scope[1].startswith("measure-"):
            (self._lab._socket.parent / "gate.isolated").write_text("fault\n", encoding="utf-8")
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
    assert "admission window is isolated" in failed["assessment"]["reason"]
    batch = (root / result["attempts"][0]["path"]).parent
    assert service_io.read(batch / "service/owner.json")["domain_empty"] is True
    with lease.acquire("cpu-native-device"):
        assert not (root / "service-search-owner.json").exists()


@pytest.mark.parametrize("fault", ["missing", "forged", "stale_artifact"])
def test_native_vllm_box_search_inconclusive_when_check_passes_but_stage_lacks_window_evidence(
    tmp_path, monkeypatch, fault,
):
    """Box.check() succeeding with gate_isolated=False must NOT verify a stage lacking server
    ledger request attribution or carrying forged box_requests."""
    stale_artifact = fault == "stale_artifact"
    root, _, (candidate, _), lease = _native_campaign(tmp_path, compound=stale_artifact)
    if stale_artifact:
        monkeypatch.setenv("TEST_NATIVE_STALE_ARTIFACT", "1")
    else:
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
    assert "native Box" in failed["assessment"]["reason"]
    if stale_artifact:
        assert "mismatched native Box request attribution" in failed["assessment"]["reason"]
    assert failed["box"]["check"]["code"] == "ok"
    assert not any(
        stage.get("stage", "").startswith("measure-") and stage.get("verified") is True
        for stage in failed["box"]["drain_window_verification"]["stages"]
    )
    batch = (root / result["attempts"][0]["path"]).parent
    assert service_io.read(batch / "service/owner.json")["domain_empty"] is True
    with lease.acquire("cpu-native-device"):
        assert not (root / "service-search-owner.json").exists()


def test_native_admission_stage_ledger_commits_before_terminal_response_frame(
    tmp_path, monkeypatch,
):
    """Server-side ledger attribution must commit before the terminal 2xx frame is delivered,
    even if the ASGI app suspends before returning, while failures/timeouts/isolation stay 0."""
    import asyncio
    import time

    from inferrsi.box.repos.vllm_common.admission import Admission, BoxAdmissionMiddleware
    from inferrsi.box.repos.vllm_common.core_hook import SOCKET_ENV

    sock = tmp_path / "control.sock"
    monkeypatch.setenv(SOCKET_ENV, str(sock))
    gate = Admission(tmp_path)
    gate.initialize()

    async def exercise():
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/completions",
            "headers": [],
        }

        async def receive():
            return {"type": "http.request", "body": b"{}"}

        # 1. Immediate return after 200 terminal frame -> 1 verified record.
        async def immediate_app(_scope, _receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok", "more_body": False})

        mw_immediate = BoxAdmissionMiddleware(immediate_app)
        gate.begin_stage(
            stage_id="st-immediate", activation_id="act-1", generation=1,
            limit=1, deadline_epoch=time.time() + 10.0,
        )
        sent = []

        async def collect(msg):
            sent.append(msg)

        await mw_immediate(scope, receive, collect)
        records = gate.finish_stage("st-immediate")
        assert len(records) == 1
        assert records[0]["stage_id"] == "st-immediate"
        assert records[0]["activation_id"] == "act-1"

        # 2. App suspends AFTER terminal 200 frame while client immediately runs finish_stage().
        release_app = asyncio.Event()
        app_suspended = asyncio.Event()

        async def delayed_return_app(_scope, _receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok", "more_body": False})
            app_suspended.set()
            await release_app.wait()

        async def noop_send(_message):
            pass

        mw_delayed = BoxAdmissionMiddleware(delayed_return_app)
        gate.begin_stage(
            stage_id="st-delayed", activation_id="act-1", generation=1,
            limit=1, deadline_epoch=time.time() + 10.0,
        )
        task = asyncio.create_task(mw_delayed(scope, receive, noop_send))
        await app_suspended.wait()
        # Client runs finish_stage BEFORE delayed_return_app returns!
        delayed_records = gate.finish_stage("st-delayed")
        release_app.set()
        await task
        assert len(delayed_records) == 1
        assert delayed_records[0]["stage_id"] == "st-delayed"

        # 2b. Concurrent finish_stage() invoked while terminal frame send is still pending waits
        # boundedly for confirmation and still observes the committed record.
        import threading

        send_entered = threading.Event()
        allow_send_return = threading.Event()

        async def slow_send(message):
            if message.get("type") == "http.response.body" and not message.get("more_body", False):
                send_entered.set()
                await asyncio.to_thread(allow_send_return.wait, 5.0)

        gate.begin_stage(
            stage_id="st-concurrent-finish", activation_id="act-1", generation=1,
            limit=1, deadline_epoch=time.time() + 10.0,
        )
        concurrent_result = {}

        def run_finish():
            assert send_entered.wait(timeout=5.0)
            concurrent_result["records"] = gate.finish_stage(
                "st-concurrent-finish", wait_seconds=2.0,
            )

        finisher = threading.Thread(target=run_finish)
        finisher.start()
        send_task = asyncio.create_task(mw_immediate(scope, receive, slow_send))
        await asyncio.to_thread(send_entered.wait, 5.0)
        await asyncio.sleep(0.05)
        allow_send_return.set()
        await send_task
        await asyncio.to_thread(finisher.join, 5.0)
        assert len(concurrent_result["records"]) == 1
        assert concurrent_result["records"][0]["stage_id"] == "st-concurrent-finish"

        # 2c. Terminal frame BrokenPipeError MUST NOT consume committed quota; a subsequent
        # successful 200 request in the same limit=1 window MUST be recorded with its own ID.
        gate.begin_stage(
            stage_id="st-broken-then-ok", activation_id="act-1", generation=1,
            limit=1, deadline_epoch=time.time() + 10.0,
        )
        failed_headers = {}

        async def broken_terminal_send(message):
            if message.get("type") == "http.response.start":
                for k, v in message["headers"]:
                    failed_headers[k.decode()] = v.decode()
            elif (
                message.get("type") == "http.response.body"
                and not message.get("more_body", False)
            ):
                raise BrokenPipeError("client disconnected on terminal frame")

        with pytest.raises(BrokenPipeError):
            await mw_immediate(scope, receive, broken_terminal_send)
        assert "x-inferrsi-box-request-id" in failed_headers

        ok_headers = {}

        async def ok_send(message):
            if message.get("type") == "http.response.start":
                for k, v in message["headers"]:
                    ok_headers[k.decode()] = v.decode()

        await mw_immediate(scope, receive, ok_send)
        recovered_records = gate.finish_stage("st-broken-then-ok")
        assert len(recovered_records) == 1
        assert recovered_records[0]["request_id"] == ok_headers["x-inferrsi-box-request-id"]
        assert recovered_records[0]["request_id"] != failed_headers["x-inferrsi-box-request-id"]

        # 3. Negative controls: 500 error, exception before terminal frame, expired stage, isolated.
        async def failing_app(_scope, _receive, send):
            await send({"type": "http.response.start", "status": 500, "headers": []})
            await send({"type": "http.response.body", "body": b"err", "more_body": False})

        gate.begin_stage(
            stage_id="st-500", activation_id="act-1", generation=1,
            limit=1, deadline_epoch=time.time() + 10.0,
        )
        await BoxAdmissionMiddleware(failing_app)(scope, receive, lambda _m: asyncio.sleep(0))
        assert gate.finish_stage("st-500") == []

        async def crashing_app(_scope, _receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"part", "more_body": True})
            raise RuntimeError("mid-stream failure")

        gate.begin_stage(
            stage_id="st-crash", activation_id="act-1", generation=1,
            limit=1, deadline_epoch=time.time() + 10.0,
        )
        with pytest.raises(RuntimeError, match="mid-stream failure"):
            await BoxAdmissionMiddleware(crashing_app)(scope, receive, lambda _m: asyncio.sleep(0))
        assert gate.finish_stage("st-crash") == []

        # Expired stage deadline -> 503 and 0 records.
        gate.begin_stage(
            stage_id="st-expired", activation_id="act-1", generation=1,
            limit=1, deadline_epoch=time.time() - 1.0,
        )
        expired_msgs = []

        async def collect_expired(msg):
            expired_msgs.append(msg)

        await mw_immediate(scope, receive, collect_expired)
        assert expired_msgs[0]["status"] == 503
        assert gate.finish_stage("st-expired") == []

        # Isolated gate mid-request -> 0 records.
        async def isolate_mid_request(_scope, _receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            gate.isolate()
            await send({"type": "http.response.body", "body": b"ok", "more_body": False})

        gate.begin_stage(
            stage_id="st-isolated", activation_id="act-1", generation=1,
            limit=1, deadline_epoch=time.time() + 10.0,
        )
        await BoxAdmissionMiddleware(isolate_mid_request)(
            scope, receive, lambda _m: asyncio.sleep(0),
        )
        assert gate.finish_stage("st-isolated") == []

    asyncio.run(exercise())


@pytest.mark.parametrize("tighter", ["stage", "attempt"])
def test_native_box_search_finish_stage_caps_wait_to_stage_and_attempt_deadlines(
    tmp_path, tighter,
):
    """finish_stage must cap pending-handoff wait to min(stage_deadline, attempt_end) and reject
    commits that complete after the frozen deadline."""
    import time
    from types import SimpleNamespace

    from inferrsi.box.repos.vllm_common.admission import Admission
    from inferrsi.harness.executor.serving.box_search import BoxSearchError

    gate = Admission(tmp_path)
    gate.initialize()

    identity = SimpleNamespace(activation_id="act-near", generation=1)
    search = NativeVllmBoxSearch.__new__(NativeVllmBoxSearch)
    search._lab = SimpleNamespace(_socket=tmp_path / "control.sock")
    search._stage_identity = identity
    search.box = SimpleNamespace(identity=identity, isolated=False)
    search._observed_requests = set()
    search.require_owner = lambda: None
    search._assert_admission_open = lambda: None
    search.profile = SimpleNamespace(warmup_requests=1, is_compound=False)
    search.settings = {"scenarios": [{"requests": 1}], "quality": {"samples": 1}}

    now = time.monotonic()
    if tighter == "stage":
        stage_deadline = now + 0.08
        search.end = now + 30.0
    else:
        stage_deadline = now + 30.0
        search.end = now + 0.08

    scope = search.begin_stage("measure-a", stage_deadline)
    stage_id = scope[0]
    ticket = gate.admit_stage_request()
    assert ticket is not None and not ticket.get("reject")
    assert gate.begin_stage_commit(ticket, route="/v1/completions", status=200) is True

    definition = {}
    started = time.monotonic()
    with pytest.raises(BoxSearchError, match="incomplete native Box stage window"):
        search.finish_stage(
            scope,
            {
                "box_requests": [{
                    "stage_id": stage_id,
                    "activation_id": identity.activation_id,
                    "request_id": ticket["request_id"],
                }],
            },
            stage_deadline,
            definition,
        )
    elapsed = time.monotonic() - started
    assert elapsed < 0.8, f"finish_stage waited {elapsed:.3f}s past remaining budget"
    assert definition["box_request_audit"]["requests"] == []
    assert gate.confirm_stage_commit(ticket) is False

    # Late confirm after deadline_epoch must also abort even before finish_stage clears the log.
    gate.begin_stage(
        stage_id="st-late-confirm", activation_id="act-near", generation=1,
        limit=1, deadline_epoch=time.time() + 0.05,
    )
    late_ticket = gate.admit_stage_request()
    assert late_ticket is not None and not late_ticket.get("reject")
    assert gate.begin_stage_commit(late_ticket, route="/v1/completions", status=200) is True
    time.sleep(0.08)
    assert gate.confirm_stage_commit(late_ticket) is False
    assert gate.finish_stage("st-late-confirm", wait_seconds=0.0) == []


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

    # 2. Compound NativeVllmBoxSearch with release_old=True:
    #    - Core-only candidate (workers abstain -> no graphs released on install) skips uninstall
    #      recapture instead of failing with invalid_request.
    #    - Worker candidate recaptures parent bucket [1] on uninstall and restores cleanly.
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
    (repo / "core_fixture.py").write_text(fixture_src, encoding="utf-8")
    baseline = _commit(repo, "native_fixture.py", fixture_src)

    core_cand = comp_dir / "cand-core-only"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(core_cand), baseline)
    _commit(
        core_cand,
        "core_fixture.py",
        fixture_src.replace(
            "def core_value(value):\n    return value",
            "def core_value(value):\n    return value + 3",
        ),
    )

    worker_cand = comp_dir / "cand-worker"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(worker_cand), baseline)
    _commit(worker_cand, "native_worker.py", "def offset(value):\n    return value + 5\n")

    core_cand_after = comp_dir / "cand-core-after"
    _git(repo, "worktree", "add", "--quiet", "--detach", str(core_cand_after), baseline)
    _commit(
        core_cand_after,
        "core_fixture.py",
        fixture_src.replace(
            "def core_value(value):\n    return value",
            "def core_value(value):\n    return value + 4",
        ),
    )

    runtime_dir = comp_dir / "native-runtime"
    engine_pkg = runtime_dir / "vllm" / "v1" / "engine"
    engine_pkg.mkdir(parents=True)
    for pkg in (engine_pkg, engine_pkg.parent, engine_pkg.parent.parent):
        (pkg / "__init__.py").touch()
    (engine_pkg / "core.py").write_text(
        "from native_fixture import EngineCoreProc\n", encoding="utf-8",
    )
    (runtime_dir / "sitecustomize.py").write_text(
        "import os\nos.environ['DOWNSTREAM_SITECUSTOMIZE'] = 'loaded'\n", encoding="utf-8",
    )
    executable = runtime_dir / "vllm-cli"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import sys\nfrom native_fixture import serve\n"
        "if __name__ == '__main__':\n    serve(sys.argv[1:])\n",
        encoding="utf-8",
    )
    executable.chmod(0o700)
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
            {"module": "native_fixture", "module_path": "core_fixture.py", "role": "core",
             "targets": ["core_value"]},
        ],
        "workload": "generate",
        # Compound parent check validates all enrolled targets on epoch 0, where FakeManager's
        # startup graphs have no Box capture records yet; _NATIVE_PROTOCOL_SCRIPT still sends
        # "graph-narrow" for measure/quality requests.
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
            "executable": str(executable),
            "drain": "quiesce",
            "engine_args": {
                "worker_extension_cls": "native_fixture.CudaExtension",
                "enable_prefix_caching": False,
                "enforce_eager": False,
                "tensor_parallel_size": 2,
                "enable_expert_parallel": True,
            },
            "env": {
                "PYTHONPATH": os.pathsep.join(map(str, (runtime_dir, SRC_DIR))),
                "VLLM_SERVER_DEV_MODE": "1",
                "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
            },
        },
    }
    config_path = comp_dir / "evaluation.json"
    atomic_write_json(config_path, configuration)
    instructions = comp_dir / "TASK.md"
    instructions.write_text("Compound release_old uninstall recapture fixture.\n", encoding="utf-8")
    include = ["native_fixture.py", "fake_jit.py", "core_fixture.py", "native_worker.py"]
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
        ScreenServiceCandidates(
            session=root, candidates=(core_cand, worker_cand, core_cand_after)
        ),
        box_search_profiles=None,
        box_search_lease=lease,
    )
    assert res["status"] == "completed", res
    assert res["source"] == "box_hot_search"
    assert res["cleanup_verified"] is True
    assert len(res["attempts"]) == 4

    # Core-only attempt: workers abstained -> no install release_old -> uninstall skipped recapture.
    core_box = res["attempts"][1]["execution"]["box"]
    assert "graphs" not in core_box["install"]["details"]["participants"]["workers/rank0"]
    assert "graphs" not in core_box["uninstall"]["details"]["participants"]["workers/rank0"]
    assert core_box["parent_restored"] is True

    # Worker attempt: install released old graphs and replayed candidate bucket [1] (latency 80.0);
    # uninstall recaptured parent bucket [1] instead of leaving graphs released.
    worker_exec = res["attempts"][2]["execution"]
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

    # Follow-up core-only attempt right after worker uninstall sees parent latency (100.0)
    # on its graph-narrow measure request and again skips uninstall recapture cleanly.
    after_exec = res["attempts"][3]["execution"]
    assert after_exec["measurements"]["values"]["latency"] == 100.0
    after_box = after_exec["box"]
    assert "graphs" not in after_box["install"]["details"]["participants"]["workers/rank0"]
    assert "graphs" not in after_box["uninstall"]["details"]["participants"]["workers/rank0"]
    assert after_box["parent_restored"] is True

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
    explicit_strict = json.loads(json.dumps(base_local))
    explicit_strict["native_serve"]["control_plane"] = "core_hook_strict"
    strict_spec = parse(explicit_strict)
    assert default_spec is not None and strict_spec is not None
    assert "control_plane" not in default_spec.native_serve
    assert "control_plane" not in strict_spec.native_serve
    assert default_spec.native_serve == strict_spec.native_serve

    http_local = json.loads(json.dumps(base_local))
    http_local["native_serve"]["control_plane"] = "native_http"
    http_spec = parse(http_local)
    assert http_spec is not None
    assert http_spec.native_serve["control_plane"] == "native_http"
    assert http_spec.registration != default_spec.registration
    assert _reconstruct_spec("local", asdict(http_spec)) == http_spec

    # Fail-closed rejections: unknown control_plane, step_gap, core role.
    for bad_ns in (
        {"control_plane": "unknown"},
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

    with pytest.raises(ValueError, match="step_gap"):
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


