import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from inferrsi.apps.legacy.run import run_experiment
from inferrsi.benchmark.validators import veriserve
from inferrsi.contracts import RunSpec

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "veriserve"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))["cases"]
CAMPAIGN_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "veriserve_campaign.py"


def test_calibration_fixture_identities():
    for case in EXPECTED:
        data = (FIXTURES / f"{case['name']}.pdt").read_bytes()
        assert hashlib.sha256(data).hexdigest() == case["sha256"]
    assert (FIXTURES / "baseline.pdt").read_bytes() == (
        FIXTURES / "require_engine.pdt"
    ).read_bytes()


@pytest.mark.parametrize("case", EXPECTED, ids=lambda case: case["name"])
def test_six_upstream_calibration_cases(case):
    receipt = veriserve.observe(
        FIXTURES / f"{case['name']}.pdt",
        require_engine=case["require_engine"],
        expected=case["expected"],
        expected_code=case["error_code"],
        timeout_seconds=10,
    )
    assert receipt["receipt_valid"] is True
    assert receipt["calibration_match"] is True
    assert receipt["observation"]["descriptor_verdict"] == case["expected"]
    assert receipt["observation"]["error_code"] == case["error_code"]
    assert receipt["evidence"]["closed"] is (case["expected"] == "CLOSED")
    assert receipt["property_result"] == {
        "CLOSED": "PASS",
        "REJECT_OBSERVED": "FAIL",
        "INCONCLUSIVE_MISSING_CAPTURE": "INCONCLUSIVE",
    }[case["expected"]]
    assert set(receipt["observer"]["files"]) == set(veriserve.OBSERVER_FILES)
    assert receipt["input"]["sha256"] == case["sha256"]


def test_fresh_receipt_verification_and_tamper_detection():
    receipt = veriserve.observe(FIXTURES / "baseline.pdt")
    validated = veriserve.validate_receipt(receipt, FIXTURES / "baseline.pdt")
    assert validated["valid"] is True
    for key, value in (
        ("evidence", {"closed": False}),
        ("input", {**receipt["input"], "sha256": "0" * 64}),
        ("scope", {"property": "descriptor_consistency", "require_engine": True}),
        ("scope", {"property": "descriptor_consistency", "require_engine": "yes"}),
        ("expected", {"descriptor_verdict": "UNKNOWN", "error_code": ""}),
    ):
        changed = copy.deepcopy(receipt)
        changed[key] = value
        assert veriserve.validate_receipt(changed, FIXTURES / "baseline.pdt")["valid"] is False


@pytest.mark.parametrize("filename", ["check_ddesc.py", "__init__.py"])
def test_transitive_observer_dependency_change_invalidates_receipt(
    filename, tmp_path, monkeypatch
):
    receipt = veriserve.observe(FIXTURES / "baseline.pdt")
    copied = tmp_path / "observer"
    shutil.copytree(veriserve.OBSERVER_ROOT, copied)
    dependency = copied / filename
    dependency.write_bytes(dependency.read_bytes() + b"\n")
    monkeypatch.setattr(veriserve, "OBSERVER_ROOT", copied)
    validated = veriserve.validate_receipt(receipt, FIXTURES / "baseline.pdt")
    assert validated["valid"] is False
    assert "observer" in validated["reason"]


def test_candidate_supplied_boolean_does_not_drive_observation(tmp_path):
    source = FIXTURES / "missing_layout.pdt"
    records = [
        json.loads(line.split("PDT ", 1)[1])
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.startswith("PDT ")
    ]
    sequence = max(record["seq"] for record in records) + 1
    trace = tmp_path / "candidate.pdt"
    trace.write_bytes(
        source.read_bytes()
        + (
            'PDT {"seq":%d,"k":"candidate_attestation","closed":true,'
            '"evidence":{"closed":true}}\n' % sequence
        ).encode()
    )
    receipt = veriserve.observe(trace)
    assert receipt["observation"]["descriptor_verdict"] == "INCONCLUSIVE_MISSING_CAPTURE"
    assert receipt["evidence"]["closed"] is False


def test_candidate_python_modules_are_not_executed(tmp_path, monkeypatch):
    package = tmp_path / "inferrsi"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from pathlib import Path\n"
        "Path('candidate-imported').write_text('unexpected')\n"
        "raise RuntimeError('candidate module was imported')\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    receipt = veriserve.observe(FIXTURES / "baseline.pdt")
    assert receipt["receipt_valid"] is True
    assert not (tmp_path / "candidate-imported").exists()


def test_source_tree_worker_does_not_require_installation():
    source_root = Path(__file__).resolve().parents[2] / "src"
    trace = FIXTURES / "baseline.pdt"
    code = (
        "import json,sys;"
        f"sys.path.insert(0,{str(source_root)!r});"
        "from inferrsi.benchmark.validators import veriserve;"
        f"receipt=veriserve.observe({str(trace)!r});"
        "print(json.dumps({'valid': receipt['receipt_valid']}))"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout)["valid"] is True


def test_malformed_trace_is_inconclusive_not_an_exception(tmp_path):
    trace = tmp_path / "malformed.pdt"
    trace.write_text("PDT {not-json}\n", encoding="utf-8")
    receipt = veriserve.observe(trace)
    assert receipt["receipt_valid"] is True
    assert receipt["property_result"] == "INCONCLUSIVE"
    assert receipt["observation"]["error_code"] == "MISSING_OR_INVALID_CAPTURE"
    assert receipt["evidence"]["closed"] is False


def test_unreadable_input_does_not_retain_private_path(tmp_path):
    trace = tmp_path / "private" / "missing.pdt"
    receipt = veriserve.observe(trace)
    serialized = json.dumps(receipt)
    assert receipt["observation"]["error_code"] == "INPUT_UNREADABLE"
    assert str(trace) not in serialized
    assert str(tmp_path) not in serialized


def test_observer_timeout_is_retained():
    receipt = veriserve.observe(FIXTURES / "baseline.pdt", timeout_seconds=1e-9)
    assert receipt["receipt_valid"] is False
    assert receipt["execution"]["status"] == "timeout"
    assert receipt["observation"]["error_code"] == "OBSERVER_TIMEOUT"


def test_observer_output_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(veriserve, "MAX_OUTPUT_BYTES", 32768)
    noisy = [
        sys.executable,
        "-c",
        "import sys,time\n"
        "while True:\n"
        " sys.stdout.write(' ' * 4096)\n"
        " sys.stdout.flush()\n"
        " time.sleep(0.02)\n",
    ]
    execution = veriserve._execute_worker(noisy, {}, 10)
    assert execution["error_code"] == "OBSERVER_OUTPUT_LIMIT"
    assert execution["returncode"] != 0
    assert execution["stdout_bytes"] <= veriserve.MAX_OUTPUT_BYTES + 16384
    monkeypatch.setattr(veriserve, "_worker_command", lambda *args: noisy)
    receipt = veriserve.observe(FIXTURES / "baseline.pdt", timeout_seconds=10)
    assert receipt["receipt_valid"] is False
    assert receipt["observation"]["error_code"] == "OBSERVER_OUTPUT_LIMIT"


def test_fast_exit_cannot_bypass_output_limit(monkeypatch):
    monkeypatch.setattr(veriserve, "MAX_OUTPUT_BYTES", 1024)
    payload = json.dumps({
        "descriptor_verdict": "CLOSED",
        "error_code": "",
        "error": "",
        "first_error_seq": None,
        "closed": True,
        "partial_verdict": "OBSERVED_OK",
        "capture_version": 1,
        "require_engine": False,
    })
    fast = [
        sys.executable,
        "-c",
        f"import sys;sys.stdout.write({payload!r} + ' ' * 4096)",
    ]
    execution = veriserve._execute_worker(fast, {}, 10)
    assert execution["returncode"] == 0
    assert execution["error_code"] == "OBSERVER_OUTPUT_LIMIT"
    monkeypatch.setattr(veriserve, "_worker_command", lambda *args: fast)
    receipt = veriserve.observe(FIXTURES / "baseline.pdt")
    assert receipt["receipt_valid"] is False
    assert receipt["observation"]["error_code"] == "OBSERVER_OUTPUT_LIMIT"


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group assertion")
def test_worker_descendants_are_cleaned_after_leader_exit():
    helper = [
        sys.executable,
        "-c",
        "import subprocess;child=subprocess.Popen(['sleep','30']);print(child.pid,flush=True)",
    ]
    execution = veriserve._execute_worker(helper, {}, 10)
    assert execution["returncode"] == 0
    assert execution["domain_empty"] is True
    descendant = int(execution["output"].strip())
    deadline = time.monotonic() + 2
    while True:
        observed = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(descendant)],
            capture_output=True,
            text=True,
            check=False,
        )
        state = observed.stdout.strip()
        if observed.returncode != 0 or not state or state.startswith("Z"):
            break
        if time.monotonic() >= deadline:
            pytest.fail(f"descendant is still alive: {state}")
        time.sleep(0.05)


def test_worker_launch_failure_does_not_retain_private_path(tmp_path, monkeypatch):
    missing = tmp_path / "private" / "missing-python"
    monkeypatch.setattr(veriserve, "_worker_command", lambda *args: [str(missing)])
    receipt = veriserve.observe(FIXTURES / "baseline.pdt")
    serialized = json.dumps(receipt)
    assert receipt["observation"]["error_code"] == "OBSERVER_EXECUTION_FAILED"
    assert str(missing) not in serialized
    assert str(tmp_path) not in serialized


def test_input_change_during_observation_invalidates_receipt(tmp_path, monkeypatch):
    trace = tmp_path / "changing.pdt"
    shutil.copyfile(FIXTURES / "baseline.pdt", trace)
    original = veriserve._execute_worker

    def change_after(*args, **kwargs):
        execution = original(*args, **kwargs)
        with trace.open("ab") as stream:
            stream.write(b"\n")
        return execution

    monkeypatch.setattr(veriserve, "_execute_worker", change_after)
    receipt = veriserve.observe(trace)
    assert receipt["receipt_valid"] is False
    assert receipt["observation"]["error_code"] == "OBSERVER_IDENTITY_CHANGED"


def test_pair_validation_rejects_a_tampered_receipt(tmp_path):
    baseline = veriserve.observe(FIXTURES / "baseline.pdt")
    candidate = veriserve.observe(FIXTURES / "baseline.pdt")
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    candidate["observer"]["files"]["check_ddesc.py"] = "0" * 64
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    pair = veriserve.validate_pair(
        FIXTURES / "baseline.pdt",
        FIXTURES / "baseline.pdt",
        baseline_path,
        candidate_path,
    )
    assert pair["receipts_valid"] is False
    assert pair["sides"]["baseline"]["valid"] is True
    assert pair["sides"]["candidate"]["valid"] is False


def test_pair_rejects_mismatched_require_engine_scopes(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(
        json.dumps(veriserve.observe(FIXTURES / "baseline.pdt")), encoding="utf-8"
    )
    candidate_path.write_text(
        json.dumps(veriserve.observe(FIXTURES / "baseline.pdt", require_engine=True)),
        encoding="utf-8",
    )
    pair = veriserve.validate_pair(
        FIXTURES / "baseline.pdt",
        FIXTURES / "baseline.pdt",
        baseline_path,
        candidate_path,
    )
    assert pair["sides"]["baseline"]["valid"] is True
    assert pair["sides"]["candidate"]["valid"] is True
    assert pair["scope_matched"] is False
    assert pair["receipts_valid"] is False
    assert pair["require_engine"] is None
    assert "differs" in pair["reason"]


def test_pair_rejects_mismatched_expectations(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(
        json.dumps(veriserve.observe(FIXTURES / "baseline.pdt", expected="CLOSED")),
        encoding="utf-8",
    )
    candidate_path.write_text(
        json.dumps(veriserve.observe(FIXTURES / "baseline.pdt", expected="REJECT_OBSERVED")),
        encoding="utf-8",
    )
    pair = veriserve.validate_pair(
        FIXTURES / "baseline.pdt",
        FIXTURES / "baseline.pdt",
        baseline_path,
        candidate_path,
    )
    assert pair["sides"]["baseline"]["valid"] is True
    assert pair["sides"]["candidate"]["valid"] is True
    assert pair["scope_matched"] is True
    assert pair["expected_matched"] is False
    assert pair["receipts_valid"] is False
    assert pair["expected"] is None
    assert "expected verdict" in pair["reason"]


def test_output_cannot_overwrite_trace(tmp_path):
    trace = tmp_path / "input.pdt"
    shutil.copyfile(FIXTURES / "baseline.pdt", trace)
    before = trace.read_bytes()
    with pytest.raises(ValueError, match="cannot overwrite"):
        veriserve.main(["observe", "--trace", str(trace), "--output", str(trace)])
    assert trace.read_bytes() == before


def _git_repo(path):
    path.mkdir()
    (path / "source.txt").write_text("fixture source\n", encoding="utf-8")
    for command in (
        ["git", "init", "--quiet"],
        ["git", "add", "source.txt"],
        [
            "git",
            "-c",
            "user.name=InferRSI fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "-s",
            "-m",
            "fixture",
        ],
    ):
        subprocess.run(command, cwd=path, check=True, capture_output=True)


@pytest.mark.parametrize(
    ("candidate_case", "property_result", "campaign_verdict"),
    [
        ("baseline", "PASS", "PASS"),
        ("missing_layout", "INCONCLUSIVE", "INCONCLUSIVE"),
        ("entry_src", "FAIL", "INCONCLUSIVE"),
    ],
)
def test_existing_external_runner_separates_property_and_campaign_results(
    tmp_path,
    candidate_case,
    property_result,
    campaign_verdict,
):
    repo = tmp_path / "repo"
    _git_repo(repo)
    fixture = (sys.executable, str(CAMPAIGN_FIXTURE))
    spec = RunSpec(
        repo=str(repo),
        repetitions=1,
        max_minutes=3,
        output_dir=str(tmp_path / "runs"),
        baseline_command=fixture
        + (
            "trial",
            "--trace",
            str(FIXTURES / "baseline.pdt"),
            "--metric",
            "100",
            "--output",
            "{result}",
        ),
        candidate_command=fixture
        + (
            "trial",
            "--trace",
            str(FIXTURES / f"{candidate_case}.pdt"),
            "--metric",
            "80",
            "--output",
            "{result}",
        ),
        validation_command=fixture
        + (
            "validate-run",
            "--baseline",
            str(FIXTURES / "baseline.pdt"),
            "--candidate",
            str(FIXTURES / f"{candidate_case}.pdt"),
            "--output",
            "{result}",
        ),
        required_trial_checks=("evidence.closed",),
        metric_key="metrics.latency_ms",
        metric_unit="ms",
        comparison_scope="synthetic_descriptor_validation",
        direction="minimize",
    )
    run = run_experiment(spec, {"backend": "cpu", "synthetic": True})
    evaluation = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    validation = json.loads((run / "validation/result.json").read_text(encoding="utf-8"))
    candidate = json.loads((run / "candidate/trial-001/result.json").read_text(encoding="utf-8"))
    assert evaluation["verdict"] == campaign_verdict
    assert evaluation["improvement_pct"] == (20 if campaign_verdict == "PASS" else None)
    assert validation["receipts_valid"] is True
    assert validation["property_results"]["candidate"] == property_result
    assert validation["campaign_verdict"] == "owned by the existing external benchmark evaluator"
    assert candidate["property_result"] == property_result
    assert candidate["evidence"]["closed"] is (property_result == "PASS")
    assert candidate["synthetic"] is True
