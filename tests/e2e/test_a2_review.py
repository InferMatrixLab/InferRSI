"""Offline fixtures exercise the real trial arithmetic, with no model or service."""

import hashlib
import json
import subprocess
import sys

import a2_review as review
import pytest

FIRST, SECOND = review.LOADS
BASE = "execution/measurement-001-baseline/result.json"
FINAL = "execution/measurement-001-candidate/result.json"


def encoded(value):
    return json.dumps(value).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def example(tmp_path, monkeypatch):
    def build(latencies=(90, 99), throughput=100):
        workload = {load: {"num_prompts": 20, "configured_warmups": 8} for load in review.LOADS}
        source = {
            "repository": "example/project", "pr": 12, "head": "1" * 40, "verifier": "2" * 40,
            "build": 42, "job": "01234567-89ab-cdef-0123-456789abcdef", "attempt": 2,
            "baseline_revision": "3" * 40, "launch_sha256": "4" * 64, "policy_sha256": "5" * 64,
            "workload": workload,
        }
        reference = tmp_path / "reference"
        (tmp_path / "omni-bench.json").write_bytes(encoded(review.BENCH))

        def reports(snapshot, *args, **kwargs):
            return {load: {**workload[load], "completed": 20, "failed": 0,
                           "mean_e2el_ms": 100 if snapshot == reference else latencies[i],
                           "request_throughput": 100 if snapshot == reference else throughput,
                           "log": "PRIVATE"}
                    for i, load in enumerate(review.LOADS)}

        monkeypatch.setattr(review.trial, "run_upstream", reports)

        def measure(snapshot):
            path = tmp_path / "result.json"
            review.trial.run_trial(snapshot, path, tmp_path, score=False, reference=reference,
                                   campaign=tmp_path)
            return path.read_bytes()

        baseline = measure(reference)
        base_path = tmp_path / BASE
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base_path.write_bytes(baseline)
        hashes = {BASE: digest(baseline)}
        observation = encoded({"assessment": {"evidence_files": hashes}})
        (tmp_path / "observation.json").write_bytes(observation)
        (tmp_path / "state.json").write_bytes(encoded({
            "initial_reference": {"observation": "observation.json", "attempt_id": "initial"},
            "attempts": [{"attempt_id": "initial", "observation_sha256": digest(observation)}],
        }))
        candidate = measure(tmp_path / "selected")
        gate = json.loads(candidate)["performance_gate"]
        passed = gate["passed"]
        verdict = "PASS" if passed else "FAIL"
        attempt = "a" * 32
        provenance = {"verification": "verified", "kind": "retained_observation",
                      "json_pointer": "/assessment",
                      "artifact_ref": f"source:final/attempt-{attempt}/observation.json"}
        bound = {"assessment_provenance": provenance, "assessment_ref": provenance["artifact_ref"]}
        campaign = encoded({
            "completion": {"status": "completed"},
            "baseline": {"verified": True, "fingerprint": "b" * 64,
                         "observed_fingerprint": "b" * 64},
            "selected_candidate": {"verified": True, "fingerprint": "c" * 64, "kind": "candidate",
                                   "observed_fingerprint": "c" * 64,
                                   "sha256": "c" * 64, "path": "PRIVATE"},
            "final": {**bound, "attempt_id": attempt, "fingerprint": "c" * 64,
                      "execution": {"status": "completed", "returncode": 0},
                      "status": "completed", "binding": {"verified": True, "kind": "fingerprint"}},
            "metrics": [{"phase": "final", "name": "performance_gate.score", "baseline": 1.0,
                         "evidence_refs": [provenance["artifact_ref"]],
                         "candidate": gate["score"], "direction": "maximize",
                         "comparability": {"comparable": True}}],
            "acceptance": {**bound, "delivery_accepted": passed, "verdict": verdict},
            "checks": [{"phase": "final", "name": "frozen_assessment", "verdict": verdict,
                        "evidence_refs": [provenance["artifact_ref"]],
                        "assessment_provenance": provenance, "execution_state": "completed",
                        "observation": {"quality_passed": True, "verdict": verdict,
                                        "status": "completed",
                                        "evidence_files": {FINAL: digest(candidate)}}}],
        })
        common = {"buildkite_job_id": source["job"],
                  "baseline_revision": source["baseline_revision"]}
        launch = {**common, "intake_sha256": "0" * 64, "authorization": {
            "rule": "qwen-a2-nightly", "inferrsi_revision": source["head"],
            "launch_sha256": source["launch_sha256"], "policy_sha256": source["policy_sha256"],
        }}
        retest = {**common, "binding_verified": True, "campaign_result_sha256": digest(campaign),
                  "final_attempt_id": attempt, "final_retest_initiator": "agent",
                  "attempt_initiators": {attempt: "agent"}, "verdict": verdict}
        return dict(source=source, launch=launch, retest=retest, campaign=campaign,
                    baseline_digests=hashes, baseline={BASE: baseline},
                    candidate={FINAL: candidate})

    return build


def publish(inputs):
    output = review.prepare(**inputs)
    job = "12345678-89ab-cdef-0123-456789abcdef"
    check = {"name": review.NAME, "head_sha": "1" * 40, "id": 43,
             "app": {"id": 7, "slug": "buildkite"}, "status": "completed",
             "details_url": f"https://buildkite.com/example/a2/builds/42#{job}",
             "conclusion": "success", "output": output}
    pin = {"run_id": 43, "app_id": 7, "source": inputs["source"], "pipeline": "example/a2",
           "publisher_job": job, "build_commit": "1" * 40,
           "definition_ref": "refs/heads/main", "definition_sha": "2" * 40,
           "report_sha256": digest(output["text"].splitlines()[1].encode())}
    return pin, check


def test_read_only_round_trip(example, tmp_path):
    pin, check = publish(example())
    assert "PRIVATE" not in json.dumps(check)
    pin_path, check_path = tmp_path / "pin.json", tmp_path / "check.json"
    pin_path.write_bytes(encoded(pin))
    check_path.write_bytes(encoded(check))
    command = [sys.executable, "-X", "utf8", review.__file__, pin_path, check_path]
    result = subprocess.run(command, capture_output=True, encoding="utf-8", check=True)
    body = check["output"]["summary"]
    assert result.stdout.strip() == body
    assert len(body) < 8000 and FIRST in body and SECOND in body and "20 / 20" in body
    assert "8 configured" in body and "pytest collection only" in body and "PASS" in body
    check_path.write_text('{"id":43,"id":43,"private":"PRIVATE"}', encoding="utf-8")
    failed = subprocess.run(command, capture_output=True, encoding="utf-8")
    assert failed.returncode == 2 and not failed.stdout
    assert "INCONCLUSIVE" in failed.stderr and "PRIVATE" not in failed.stderr


def test_gate_reuses_full_precision_and_separates_job_from_experiment(example):
    assert "PASS" in review.review(*publish(example(throughput=95)))
    report = review.review(*publish(example(throughput=94.9999999995)))
    assert "FAIL" in report and "request_throughput" in report
    assert "FAIL" in review.review(*publish(example(latencies=(100, 100))))


@pytest.mark.parametrize("fault", ["campaign", "baseline", "candidate", "fallback", "job",
                                   "launch", "candidate_swap", "search", "cached", "duplicate"])
def test_wrong_private_evidence_cannot_publish(example, fault):
    inputs = example()
    if fault == "campaign":
        inputs["campaign"] += b" "
    elif fault == "baseline":
        inputs["baseline"][BASE] += b" "
    elif fault == "candidate":
        inputs["candidate"][FINAL] += b" "
    elif fault == "fallback":
        inputs["retest"]["final_retest_initiator"] = "pytest_fallback"
    elif fault == "job":
        inputs["launch"]["buildkite_job_id"] = "wrong"
    elif fault == "launch":
        inputs["launch"]["authorization"]["launch_sha256"] = "0" * 64
    else:
        report = json.loads(inputs["campaign"])
        if fault == "candidate_swap":
            report["final"]["fingerprint"] = "e" * 64
        elif fault == "search":
            report["checks"][0]["phase"] = "search"
        elif fault == "cached":
            report["final"]["assessment_provenance"]["kind"] = "cached_state"
        else:
            report["checks"] *= 2
        inputs["campaign"] = encoded(report)
        inputs["retest"]["campaign_result_sha256"] = digest(inputs["campaign"])
    with pytest.raises(ValueError):
        review.prepare(**inputs)


@pytest.mark.parametrize("fault", ["incomplete", "wrong_gate", "extra", "duplicate", "score"])
def test_rehashed_measurements_still_have_to_agree(example, fault):
    inputs = example()
    report = json.loads(inputs["campaign"])
    receipt = json.loads(inputs["candidate"][FINAL])
    if fault == "incomplete":
        receipt["requests"][FIRST]["completed"] -= 1
    elif fault == "wrong_gate":
        receipt["performance_gate"]["passed"] = False
    elif fault == "extra":
        receipt["metrics"][FIRST]["private"] = 1
    elif fault == "score":
        report["metrics"][0]["candidate"] = 2.0
    raw = encoded(receipt)
    if fault == "duplicate":
        raw = raw.replace(b'"metrics":', b'"metrics": {}, "metrics":')
    inputs["candidate"][FINAL] = raw
    report["checks"][0]["observation"]["evidence_files"][FINAL] = digest(raw)
    inputs["campaign"] = encoded(report)
    inputs["retest"]["campaign_result_sha256"] = digest(inputs["campaign"])
    with pytest.raises(ValueError):
        review.prepare(**inputs)


def test_pr_pipeline_and_comment_copy_cannot_substitute_for_the_publisher(example):
    # A manual NIGHTLY=1 build with a PR-edited test-nightly.yml copies the entire output.
    pin, check = publish(example())
    other = check["details_url"].replace("builds/42", "builds/43")
    job = check["details_url"].replace(pin["publisher_job"], pin["source"]["job"])
    different_pipeline = check["details_url"].replace("example/a2", "other/a2")
    for url in (other, job, different_pipeline, check["details_url"] + "0"):
        with pytest.raises(review.EvidenceError, match="check.details_url"):
            review.review(pin, {**check, "details_url": url})
    with pytest.raises(review.EvidenceError, match="build.definition"):
        review.review({**pin, "definition_ref": "refs/pull/12/head"}, check)
    with pytest.raises(review.EvidenceError, match="build.commit"):
        review.review({**pin, "build_commit": "9" * 40}, check)
    with pytest.raises(review.EvidenceError, match="check.name"):
        review.review(pin, {"id": check["id"], "body": check["output"]["summary"]})


@pytest.mark.parametrize("fault", ["app", "head", "older", "pending", "attempt", "summary",
                                   "missing", "partial", "field", "gate", "digest"])
def test_check_identity_and_recalculation(example, fault):
    pin, check = publish(example())
    output = check["output"]
    if fault == "app":
        check["app"]["id"] += 1
    elif fault == "head":
        check["head_sha"] = "0" * 40
    elif fault == "older":
        pin["run_id"] += 1
    elif fault == "pending":
        check["status"] = "in_progress"
    elif fault == "attempt":
        pin["source"]["attempt"] += 1
    elif fault == "summary":
        output["summary"] += " forged"
    elif fault == "digest":
        pin["report_sha256"] = "f" * 64
    else:
        packet = json.loads(output["text"].splitlines()[1])
        sample = packet["data"]["candidate"]
        if fault == "missing":
            del sample["metrics"][SECOND]
        elif fault == "partial":
            sample["requests"][FIRST]["completed"] -= 1
        elif fault == "field":
            sample["requests"][FIRST]["log"] = "PRIVATE"
        else:
            packet["performance_gate"]["passed"] = False
        text = json.dumps(packet, sort_keys=True, separators=(",", ":"))
        output["text"] = f"```json\n{text}\n```"
        updated = digest(text.encode())
        output["summary"] = output["summary"].replace(pin["report_sha256"], updated)
        pin["report_sha256"] = updated
    with pytest.raises(ValueError):
        review.review(pin, check)


@pytest.mark.parametrize("fault", ["redirect", "pointer", "metric", "exit", "status"])
def test_same_digest_chain_must_name_the_actual_final(example, fault):
    inputs = example()
    report = json.loads(inputs["campaign"])
    final, acceptance = report["final"], report["acceptance"]
    check, = report["checks"]
    metric, = report["metrics"]
    previous = f"source:final/attempt-{'9' * 32}/observation.json"
    if fault == "redirect":
        check["evidence_refs"] = metric["evidence_refs"] = [previous]
        final["assessment_ref"] = acceptance["assessment_ref"] = previous
        for row in (check, final, acceptance):
            row["assessment_provenance"]["artifact_ref"] = previous
    elif fault == "pointer":
        for row in (check, final, acceptance):
            row["assessment_provenance"]["json_pointer"] = "/cached"
    elif fault == "metric":
        metric["evidence_refs"] = [previous]
    elif fault == "exit":
        final["execution"]["returncode"] = 1
    else:
        final["execution"]["status"] = "failed"
    inputs["campaign"] = encoded(report)
    inputs["retest"]["campaign_result_sha256"] = digest(inputs["campaign"])
    with pytest.raises(review.EvidenceError, match="final|metric"):
        review.prepare(**inputs)


@pytest.mark.parametrize("fault", [None, "intake", "observation", "newer", "baseline", "files",
                                  "drift", "integrity"])
def test_collect_keeps_originals_private(example, tmp_path, fault):
    from a2_collect import collect

    def save(name, raw):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
        return path

    inputs = example()
    launch = inputs["launch"]
    intake = encoded({"ci_authorization": launch["authorization"], "private": "PRIVATE"})
    launch["intake_sha256"] = digest(intake)
    save("intake.json", intake + (b" " if fault == "intake" else b""))
    save("ci-authorization.json", encoded(launch))
    save("final-retest.json", encoded(inputs["retest"]))
    save("campaign-result.json", inputs["campaign"])
    attempts = []
    for kind, attempt, files in [("baseline", "b" * 32, inputs["baseline"]),
                                 ("final", "a" * 32, inputs["candidate"])]:
        path = f"{kind}/attempt-{attempt}"
        hashes = {}
        for name, raw in files.items():
            hashes[name] = digest(raw)
            if kind == "baseline" and fault == "baseline":
                raw += b"\n"
            save(f"{path}/{name}", raw)
        if fault == "files" and kind == "final":
            hashes[FINAL] = "d" * 64
        row = {"path": path, "attempt_id": attempt, "kind": kind,
               "execution": {"status": "completed", "returncode": 0},
               "candidate_sha256": "c" * 64, "assessment": {"evidence_files": hashes}}
        raw = encoded(row)
        save(f"{path}/observation.json", raw + (b"\n" if fault == "observation" else b""))
        attempts.append({**row, "observation_sha256": digest(raw)})
    initial = attempts[0]
    state = {"state": "completed", "pending": None, "final": attempts[-1], "attempts": attempts,
             "initial_reference": {**initial, "observation": initial["path"] + "/observation.json"}}
    if fault == "newer":
        attempts.append({"kind": "final", "attempt_id": "d" * 32})
    if fault == "drift":
        initial["execution"]["returncode"] = 1
    if fault == "integrity":
        state["integrity_error"] = "changed"
    save("state.json", encoded(state))
    roots = dict(receipts=tmp_path, export=tmp_path, session=tmp_path)
    if fault:
        with pytest.raises(review.EvidenceError):
            collect(inputs["source"], **roots)
        return
    output, private = collect(inputs["source"], **roots)
    assert output == review.prepare(**inputs)
    assert "PRIVATE" not in json.dumps(output)
    assert private["campaign-result.json"] == inputs["campaign"]
    assert len(private) == 7 and "intake.json" not in private
    assert all((tmp_path / name).read_bytes() == data for name, data in private.items())
