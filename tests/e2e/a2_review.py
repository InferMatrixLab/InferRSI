"""Prepare and recheck a Qwen-Image A2 report without network access or credentials."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from uuid import UUID

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from inferrsi.benchmark.omni_http import trial  # noqa: E402

NAME = "A2 / Qwen-Image evidence"
TASK = trial.read_json(HERE / "task" / "qwen-image-21-turbo-agent.json")
BENCH = TASK["omni_bench"]
LOADS = [f"{name}.c{BENCH['concurrency']}" for name in BENCH["upstream_cases"]]
METRICS = BENCH["metrics"]


class EvidenceError(ValueError):
    """Only constant field names can appear in public diagnostics."""


def _require(valid, field="report"):
    if not valid:
        raise EvidenceError(field)


def _encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _unique(items):
    row = dict(items)
    _require(len(row) == len(items))
    return row


def _decode(raw):
    return json.loads(raw, object_pairs_hook=_unique)


def _validate_source(source):
    # The protected caller supplies these independently of the PR and its artifacts.
    _require(source.keys() == {
        "repository", "pr", "head", "verifier", "build", "job", "attempt", "baseline_revision",
        "policy_sha256", "launch_sha256", "workload",
    })
    _require(re.fullmatch(r"[\w.-]+/[\w.-]+", source["repository"], re.ASCII))
    for key in ("pr", "build", "attempt"):
        _require(type(source[key]) is int and source[key] > 0)
    _require(str(UUID(source["job"])) == source["job"])
    for key in ("head", "verifier", "baseline_revision"):
        _require(re.fullmatch("[a-f0-9]{40}", source[key]))
    for key in ("policy_sha256", "launch_sha256"):
        _require(re.fullmatch("[a-f0-9]{64}", source[key]))
    _require(source["workload"].keys() == set(LOADS))
    for row in source["workload"].values():
        _require(row.keys() == {"num_prompts", "configured_warmups"})
        _require(all(type(n) is int and n >= 0 for n in row.values()) and row["num_prompts"])


def _calculate(data):
    source = data["source"]
    _validate_source(source)
    _require(data.keys() == {
        "source", "baseline", "candidate", "fingerprint", "campaign_sha256", "final_attempt",
    })
    _require(re.fullmatch("[a-f0-9]{32}", data["final_attempt"]))
    for key in ("fingerprint", "campaign_sha256"):
        _require(re.fullmatch("[a-f0-9]{64}", data[key]))
    baseline = data["baseline"]
    _require(len(baseline) == TASK["session"]["repetitions"])
    for sample in [*baseline, data["candidate"]]:
        _require(sample.keys() == {"metrics", "requests", "sha256"})
        _require(re.fullmatch("[a-f0-9]{64}", sample["sha256"]))
        _require(sample["metrics"].keys() == sample["requests"].keys() == set(LOADS))
        for load, row in sample["metrics"].items():
            _require(row.keys() == METRICS.keys())
            trial.compare_metrics(row, row, METRICS)  # Validate before taking the median.
            plan = source["workload"][load]
            expected = {**plan, "completed": plan["num_prompts"], "failed": 0}
            _require(_encode(sample["requests"][load]) == _encode(expected))
    reference = trial.reference_medians([s["metrics"] for s in baseline], METRICS)
    comparison = {
        load: trial.compare_metrics(data["candidate"]["metrics"][load], reference[load], METRICS)
        for load in LOADS
    }
    gate = trial.performance_gate(comparison, **BENCH["performance_gate"])
    return {"comparison": comparison, "performance_gate": gate}


def _samples(files, evidence, side):
    # Never open a path from an artifact. The collector supplies only the named bytes.
    names = {name for name in evidence if name.startswith("execution/measurement-")
             and name.endswith(f"-{side}/result.json")}
    count = TASK["session"]["repetitions"] if side == "baseline" else 1
    expected = {f"execution/measurement-{i:03d}-{side}/result.json" for i in range(1, count + 1)}
    _require(files.keys() == names == expected)
    for name in sorted(names):
        raw = files[name]
        _require(_digest(raw) == evidence[name])
        receipt = _decode(raw)
        _require(receipt["dataset"] == BENCH["dataset_id"])
        # Reuse the frozen trial's numeric projection; never publish the full upstream report.
        reports = receipt["benchmark_metrics"]
        _require(reports.keys() == set(LOADS), "measurement.loads")
        requests = {}
        for load, row in reports.items():
            _require(_encode({k: row[k] for k in METRICS}) == _encode(receipt["metrics"][load]),
                     "measurement.metrics")
            requests[load] = {key: row[key] for key in (
                "num_prompts", "completed", "failed", "configured_warmups",
            )}
        sample = {"metrics": receipt["metrics"], "requests": requests, "sha256": evidence[name]}
        yield sample, receipt


def prepare(source, *, launch, retest, campaign, baseline_digests, baseline, candidate):
    """Project a protected collector's job-bound receipts into GitHub Check output.

    The caller verifies the effective job, authorization and initial observation first.
    Only candidate measurements from the retained final assessment are eligible.
    """
    _validate_source(source)
    auth = launch["authorization"]
    _require(re.fullmatch("[a-f0-9]{64}", launch["intake_sha256"]), "launch.intake")
    _require(launch["buildkite_job_id"] == retest["buildkite_job_id"] == source["job"])
    _require(launch["baseline_revision"] == retest["baseline_revision"]
             == source["baseline_revision"])
    _require(auth["rule"] == "qwen-a2-nightly" and auth["inferrsi_revision"] == source["head"])
    if "upstream_revision" in auth:
        _require(auth["upstream_revision"] == source["baseline_revision"])
    _require(all(auth[k] == source[k] for k in ("policy_sha256", "launch_sha256")))
    _require(_digest(campaign) == retest["campaign_result_sha256"])
    report = _decode(campaign)
    final, selected, acceptance = (report[k] for k in ("final", "selected_candidate", "acceptance"))
    attempt = final["attempt_id"]
    _require(attempt == retest["final_attempt_id"])
    ref = f"source:final/attempt-{attempt}/observation.json"
    execution = final["execution"]
    _require(execution["status"] == "completed" and type(execution["returncode"]) is int
             and execution["returncode"] == 0, "final.execution")
    _require(retest["final_retest_initiator"] == retest["attempt_initiators"][attempt] == "agent")
    _require(report["completion"]["status"] == final["status"] == "completed")
    _require(selected["kind"] == "candidate" and final["binding"]["kind"] == "fingerprint")
    _require(report["baseline"]["verified"] is selected["verified"] is
             retest["binding_verified"] is final["binding"]["verified"] is True)
    _require(report["baseline"]["fingerprint"] == report["baseline"]["observed_fingerprint"])
    _require(report["baseline"]["fingerprint"] != selected["fingerprint"]
             == selected["observed_fingerprint"] == selected["sha256"] == final["fingerprint"])
    check, = [row for row in report["checks"]
              if row["phase"] == "final" and row["name"] == "frozen_assessment"]
    provenance = check["assessment_provenance"]
    _require(provenance == acceptance["assessment_provenance"] == final["assessment_provenance"])
    _require(provenance["kind"] == "retained_observation"
             and provenance["verification"] == "verified"
             and provenance["artifact_ref"] == final["assessment_ref"]
             == acceptance["assessment_ref"] == ref and provenance["json_pointer"] == "/assessment"
             and ref in check["evidence_refs"], "final.assessment")
    observation = check["observation"]
    _require(observation["status"] == check["execution_state"] == "completed")
    _require(observation["quality_passed"] is True)
    (sample, receipt), = _samples(candidate, observation["evidence_files"], "candidate")
    data = {
        "source": source, "final_attempt": attempt, "fingerprint": final["fingerprint"],
        "campaign_sha256": retest["campaign_result_sha256"],
        "baseline": [s for s, _ in _samples(baseline, baseline_digests, "baseline")],
        "candidate": sample,
    }
    result = _calculate(data)
    _require(all(_encode(receipt[k]) == _encode(v) for k, v in result.items()))
    primary, = [row for row in report["metrics"]
                if row["phase"] == "final" and row["name"] == "performance_gate.score"]
    _require(primary["evidence_refs"] == [ref], "metric.evidence_refs")
    _require(primary["comparability"]["comparable"] is True and primary["direction"] == "maximize")
    _require(type(primary["baseline"]) in (float, int) and primary["baseline"] == 1 and
             _encode(primary["candidate"]) == _encode(result["performance_gate"]["score"]))
    passed = result["performance_gate"]["passed"]
    verdict = "PASS" if passed else "FAIL"
    _require(acceptance["delivery_accepted"] is passed and
             acceptance["verdict"] == retest["verdict"] == check["verdict"]
             == observation["verdict"] == verdict)
    return _output(data, result)


def _output(data, result):
    src = data["source"]
    gate = result["performance_gate"]
    verdict = "PASS" if gate["passed"] else "FAIL"
    reason = "frozen gate met" if gate["passed"] else "no qualifying improvement"
    if gate["regressions"]:
        reason = "regression beyond limit in " + ", ".join(gate["regressions"])
    elif gate.get("unmet_scenarios"):
        reason = "insufficient primary improvement in " + ", ".join(gate["unmet_scenarios"])
    text = _encode({"data": data, **result})
    digest = _digest(text.encode())
    lines = [
        f"**{NAME} · {verdict}** — {reason}",
        "",
        f"{src['repository']} #{src['pr']} at `{src['head']}` · build {src['build']} · "
        f"job `{src['job']}` · attempt {src['attempt']}",
        "",
        f"Upstream baseline `{src['baseline_revision']}` · final attempt `{data['final_attempt']}`",
        "",
        "| Case | Metric | Direction | Baseline | Final | Change |",
        "|---|---|---|---:|---:|---:|",
    ]
    for load, metrics in result["comparison"].items():
        for key, row in metrics.items():
            pct = row["change_pct"]
            change = "n/a" if pct is None else f"{pct:+}%"
            lines.append(f"| {load} | {key} | {row['direction']} | {row['baseline']} "
                         f"| {row['candidate']} | {change} |")
    lines.extend(["", "Per sample, baseline and final (completed / planned, failed, "
                  "configured warmups):"])
    for load in LOADS:
        counts = data["candidate"]["requests"][load]
        lines.append(f"- {load} — {counts['completed']} / {counts['num_prompts']}, "
                     f"{counts['failed']} failed, {counts['configured_warmups']} configured")
    lines.extend([
        "", f"Recomputed from {len(data['baseline'])} baseline sample(s) and one final retest. "
        f"Frozen gate: `{_encode(BENCH['performance_gate'])}`.",
        "",
        "Collector attests to agent-initiated retest and receipt binding. "
        "Quality coverage is pytest collection only. Verify the protected Check before use.",
        "",
        f"Verifier `{src['verifier']}` · candidate `{data['fingerprint']}`",
        "",
        f"Report SHA-256 `{digest}`",
    ])
    return {"title": f"Qwen-Image A2 · {verdict}", "summary": "\n".join(lines),
            "text": f"```json\n{text}\n```"}


def report_bytes(output):
    return output["text"].removeprefix("```json\n").removesuffix("\n```").encode()


def review(pin, check):
    """Check a GitHub API response against the protected resolver's current authorization."""
    source = pin["source"]
    _validate_source(source)
    _require(check.get("name") == NAME, "check.name")
    _require(check.get("head_sha") == source["head"], "check.head_sha")
    _require(check.get("status") == "completed" and check.get("conclusion") == "success",
             "check.delivery")
    app = check.get("app") or {}
    _require(app.get("slug") == "buildkite" and type(pin["app_id"]) is type(app.get("id")) is int
             and app["id"] == pin["app_id"] > 0, "check.app")
    # A separate publishing job may attest to the experiment in this same build.
    # The URL carries the job UUID. Only the protected resolver maps it to an attempt.
    job = pin["publisher_job"]
    _require(str(UUID(job)) == job and re.fullmatch(r"[\w.-]+/[\w.-]+", pin["pipeline"], re.ASCII),
             "publisher")
    url = f"https://buildkite.com/{pin['pipeline']}/builds/{source['build']}#{job}"
    _require(check.get("details_url") == url, "check.details_url")
    _require(pin["definition_ref"] == "refs/heads/main" and
             pin["definition_sha"] == source["verifier"], "build.definition")
    _require(pin["build_commit"] == source["head"], "build.commit")
    _require(type(pin["run_id"]) is type(check.get("id")) is int
             and check["id"] == pin["run_id"] > 0, "check.id")
    output = check["output"]
    text = report_bytes(output)
    _require(_digest(text) == pin["report_sha256"], "report.sha256")
    data = _decode(text)["data"]
    _require(_encode(data["source"]) == _encode(source), "report.source")
    rebuilt = _output(data, _calculate(data))
    _require(all(output[k] == v for k, v in rebuilt.items()))
    return rebuilt["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin", type=Path, help="latest protected run and report identity")
    parser.add_argument("check", type=Path, help="GitHub Check Run JSON from that repository")
    args = parser.parse_args()
    try:
        summary = review(_decode(args.pin.read_bytes()), _decode(args.check.read_bytes()))
        sys.stdout.buffer.write((summary + "\n").encode())
    except EvidenceError as exc:
        parser.exit(2, f"INCONCLUSIVE: A2 evidence mismatch in {exc}\n")
    except (OSError, ValueError, TypeError, LookupError, ArithmeticError, AttributeError,
            RecursionError):
        parser.exit(2, "INCONCLUSIVE: missing, mismatched or malformed A2 evidence\n")
