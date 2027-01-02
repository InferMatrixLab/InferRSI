"""Explicit, serial H3 comparison on an already allocated Ascend host; never schedules devices."""

import argparse
import json
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path
from threading import Event

import benchmark_profile
from optimization_artifacts import (
    h3_final_status,
    packaged_attempt,
    packaged_metrics,
    packaged_reason,
)

from inferrsi.apps.delivery import project
from inferrsi.apps.delivery.schema import decode
from inferrsi.benchmark import registry
from inferrsi.benchmark.comparison import TOKEN_COVERAGE_RULE
from inferrsi.harness.executor import candidates
from inferrsi.harness.executor.trials.external import execute_trial
from inferrsi.harness.indexer.refs import verify_knowledge_refs
from inferrsi.harness.records.artifact_primitives import digest as record_digest
from inferrsi.harness.records.artifact_primitives import sha256 as digest
from inferrsi.harness.records.atomic_json import atomic_write_json
from inferrsi.harness.records.knowledge_capture import delivered_contexts, verify_capture

TASK = "minimax-h3-t2va"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INVALID = (ValueError, LookupError, OSError, TypeError, AttributeError,
           OverflowError, RecursionError)
ARM_CLEANUP_S = 300


def linked(path):
    return path.is_symlink() or any(p.is_symlink() for p in path.absolute().parents)


def load(path):
    if not path.is_file() or linked(path):
        raise ValueError("Expected a regular local record")
    return decode(path.read_bytes())


def task_files():
    root = Path(str(registry.task_resources(TASK)))
    return {k: digest(p) for k, p in candidates.members(root).items()}


def reference_files(root):
    if root.is_symlink():
        raise ValueError("Linked reference")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Unsafe reference member")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = digest(path)
    return files


def output_path(path):
    if linked(path):
        raise ValueError("Refusing a linked output path")
    root = path.resolve()
    if root.is_relative_to(ROOT):
        raise ValueError("Choose an output outside the source checkout")
    return root


def plan(args):
    from test_benchmark_optimization import h3_budget

    task = registry.describe_task(TASK)["manifest"]
    h3_budget(args.rounds, args.arm_minutes, args.evaluation_timeout, args.profile_timeout, task)
    if (
        type(args.target_speedup) not in (int, float)
        or not math.isfinite(args.target_speedup)
        or args.target_speedup <= 1
    ):
        raise ValueError("Supply a finite calibrated target speedup greater than one")
    if args.effort not in ("low", "medium", "high", "xhigh"):
        raise ValueError("Invalid requested effort")
    if args.weak_model == args.strong_model:
        raise ValueError("Use distinct tiers, or omit --weak-model for a matched pair")
    arms = []
    for tier, model in (("strong", args.strong_model), ("weak", args.weak_model)):
        if tier == "weak" and model is None:
            continue
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./:-]{0,127}", model):
            raise ValueError("Expected a nonempty model identifier without whitespace")
        for mode in ("direct", "rsi"):
            arms.append({"id": f"{tier}-{mode}", "mode": mode, "requested_model": model})
    seconds = args.evaluation_timeout + len(arms) * (args.arm_minutes * 60 + ARM_CLEANUP_S)
    if getattr(args, "deadline", None) is not None and args.deadline - time.time() < seconds:
        raise ValueError("Allocated deadline cannot accommodate all arms, reference and cleanup")
    if getattr(args, "output", None) and output_path(args.output).exists():
        raise FileExistsError("Use a new output directory")
    files = task_files()
    return {
        "task": TASK,
        "task_files": files,
        "task_sha256": files["task.json"],
        "baseline_sha256": files["baseline.py"],
        "id": task["id"],
        "revision": task["revision"],
        "arms": arms,
        "requested_effort": args.effort,
        "rounds": args.rounds,
        "tier": "strict",
        "arm_minutes": args.arm_minutes,
        "evaluation_timeout_s": args.evaluation_timeout,
        "profile_timeout_s": args.profile_timeout,
        "target_speedup": args.target_speedup,
        "max_execution_s": seconds,
        "max_device_hours": seconds * task["devices"] / 3600,
    }


def estimate(usage, rates):
    # An optional caller-supplied tariff for non-cached input, cached input and output.
    if (
        not rates
        or usage.get("turn_coverage") != "complete"
        or usage.get("token_coverage_rule") != TOKEN_COVERAGE_RULE
        or usage.get("scope") != "codex_exec_turns"
        or usage.get("total_tokens") is not None
    ):
        return None
    values = [usage.get(k) for k in ("input_tokens", "cached_input_tokens", "output_tokens")]
    if not all(type(n) is int and n >= 0 for n in values):
        return None
    inputs, cached, outputs = values
    if cached > inputs or usage.get("observed_tokens") != inputs + outputs:
        return None
    fields = validate_rates(rates)
    amount = sum(n * rates[k] for n, k in zip((inputs - cached, cached, outputs), fields)) / 1e6
    if not math.isfinite(amount):
        raise ValueError("Nonfinite estimated token cost")
    return {
        "amount": amount,
        "currency": rates["currency"],
        "source": rates["source"],
        "scope": "estimated Codex turn tokens only, not an invoice",
    }


def validate_rates(rates):
    fields = ("input_per_million", "cache_read_per_million", "output_per_million")
    if (
        not isinstance(rates, dict)
        or set(rates) != {*fields, "source", "currency"}
        or not all(
            type(rates.get(k)) in (int, float) and math.isfinite(rates[k]) and rates[k] >= 0
            for k in fields
        )
        or not isinstance(rates["currency"], str)
        or not isinstance(rates["source"], str)
        or not re.fullmatch("[A-Z]{3}", rates["currency"])
        or not re.fullmatch("[a-zA-Z0-9_.:-]{1,100}", str(rates["source"]))
    ):
        raise ValueError("Expected three nonnegative rates, currency and source label")
    return fields


def _adopt_services():
    # msprof and Omni can create new sessions outside the trial's process group.
    # Only the dedicated, single-threaded matrix CLI may adopt their orphaned workers.
    import ctypes

    children = Path("/proc/thread-self/children")
    if (
        len(list(Path("/proc/self/task").iterdir())) != 1
        or children.read_bytes().strip()
        or signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL
    ):
        raise RuntimeError("Use a dedicated H3 matrix process without existing children")
    pr_set_child_subreaper = 36
    if ctypes.CDLL(None).prctl(pr_set_child_subreaper, 1, 0, 0, 0) != 0:
        raise RuntimeError("Cannot supervise detached H3 services on this worker")
    return children


def _reap_services(children):
    until = time.monotonic() + 10
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if time.monotonic() >= until:
            raise RuntimeError("Cannot verify cleanup of detached H3 services")
        if pid:
            continue
        for raw in children.read_bytes().split():
            # A live direct child cannot be recycled until this single owner reaps it.
            child = int(raw)
            try:
                if child > 1 and os.waitpid(child, os.WNOHANG)[0] == 0:
                    os.kill(child, signal.SIGKILL)
            except (ChildProcessError, ProcessLookupError):
                continue
        time.sleep(0.02)


def metrics_file(artifacts):
    (path,) = artifacts.glob("*_optimization-metrics.json")
    return path


def accounting(metrics, rates):
    # Controller data is outside the native evaluation. Bind it at arm exit, not during export.
    return {
        "timing": record_digest(metrics.get("timing")),
        "usage": record_digest([metrics.get("codex_usage"), rates]),
    }


def run_trial(command, directory, seconds, environment, *, rates=None):
    children = _adopt_services()
    cancel = Event()
    previous = signal.signal(signal.SIGTERM, lambda *_: cancel.set())
    try:
        try:
            result = execute_trial(
                command,
                ROOT,
                directory,
                time.monotonic() + seconds,
                None,
                environment=environment,
                cancellation=cancel,
                include_cleanup=True,
            )
        finally:
            _reap_services(children)
    finally:
        signal.signal(signal.SIGTERM, previous)
    if cancel.is_set() or not result["cleanup_verified"] or result["status"] != "completed":
        raise RuntimeError(f"Incomplete H3 execution; inspect {directory.name} before recovery")
    # Native execution.json only certifies its own group. Never promote it after a hard stop.
    proof = {"execution": digest(directory / "execution.json")}
    if environment.get("BENCHMARK_TASK") == TASK:
        artifacts = Path(environment["H3_RUN_DIR"]) / "artifacts"
        proof["accounting"] = accounting(load(metrics_file(artifacts)), rates)
    atomic_write_json(directory / "settled.json", proof)


def settled(path, *, outer=False):
    receipt = load(path)
    if outer:
        proof = load(path.with_name("settled.json"))
        if proof["execution"] != digest(path):
            raise ValueError("Unverified H3 controller cleanup")
        receipt["accounting"] = proof.get("accounting") or {}
    if (
        receipt["cleanup_verified"] is not True
        or receipt["status"] != "completed"
        or receipt["returncode"] != 0
        or receipt.get("termination_requested")
    ):
        raise ValueError("Execution did not settle")
    return receipt


def bind(root, spec):
    if task_files() != spec["task_files"]:
        raise ValueError("Packaged task changed")
    ref = root / "reference"
    files = reference_files(ref)
    document = load(ref / "reference.json")
    if (
        document["build"]["commit"] != spec["revision"]
        or set(document["e2e"]) != {"8step", "50step"}
        or any(document["reference_videos"][k] not in files for k in document["e2e"])
    ):
        raise ValueError("Incomplete reference")
    cold = settled(root / "prepare/execution.json", outer=True)
    argv = cold["argv"]
    if TASK not in argv or Path(argv[argv.index("--output-dir") + 1]).name != "reference":
        raise ValueError("Invalid cold reference source")
    return {
        **spec,
        "reference_files": files,
        "reference_sha256": files["reference.json"],
        "reference_seconds": cold["elapsed_seconds"],
        "medians_s": document["e2e"],
        "source": {
            k: argv[argv.index("--" + flag) + 1]
            for k, flag in (("repo", "repo"), ("model", "model"), ("reference", "output-dir"))
        },
    }


def check_inputs(root, spec):
    frozen = load(root / "plan.json")
    if bind(root, frozen) != spec or load(root / "bound.json") != spec:
        raise ValueError("Frozen inputs changed")


def verify_scored_inventory(snapshot, scenarios, media, evidence):
    # The task may stop early on a terminal bad response, never on a scored attempt.
    policy = load(snapshot.path("frozen/task.json"))["measurement"]
    for scene in scenarios:
        for phase in ("warmup", "run"):
            for index in range(1, policy[phase + "s"] + 1):
                if not media.get(f"measure_{scene}_{phase}{index}.mp4"):
                    raise ValueError("Missing H3 measurement clip")
        for repeat in (1, 2):
            if not media.get(f"quality{repeat}_{scene}_run1.mp4") or not evidence.get(
                f"measurement/raw/{scene}_quality{repeat}.json"
            ):
                raise ValueError("Missing H3 quality repeat")


def check_record(snapshot, spec, record, session, number=None):
    # Delivery checks the bytes. Require the H3 inventory and the original execution binding,
    # including for a rejected round whose assessment has no usable speedup.
    path = record["path"]
    prefix = f"rounds/round-{number:02d}" if number else "final"
    source = session / path
    assessment = record["assessment"]
    evidence = assessment["evidence_files"]
    execution = record["execution"]
    rejected = assessment["status"] == "candidate_failure"
    argv = execution["argv"]
    expected = {
        **spec["source"],
        "candidate": str(source / "candidate.py"),
        "output-dir": str(source / "measurement"),
        "tier": "strict",
        "target-speedup": str(spec["target_speedup"]),
    }
    if (
        record["kind"] != ("round" if number else "final")
        or not re.fullmatch(prefix + r"/attempt-[0-9a-f]{32}", path)
        or not record["observation_sha256"]
        or not record["execution_sha256"]
        or execution["cwd"] != str(session)
        or load(snapshot.path(path + "/execution/execution.json")) != execution
        or any(argv[argv.index("--" + k) + 1] != v for k, v in expected.items())
        or (execution["status"], execution["returncode"])
        != (("failed", 2) if rejected else ("completed", 0))
        or assessment["candidate_sha256"] != record["candidate_sha256"]
        or not evidence["measurement/result.json"]
        or not all(evidence.values())
    ):
        raise ValueError("Unbound attempt")
    result = load(snapshot.path(path + "/measurement/result.json"))
    # The native static-patch rejection precedes media generation.
    static = rejected and number and "scenarios" not in result
    if static:
        result["quality_passed"] = None
    if {**result, "evidence_files": evidence} != assessment:
        raise ValueError("Task result differs from the assessed observation")
    if static:
        return
    expected = {**spec["task_files"], "candidate.py": record["candidate_sha256"]}
    required = {"measurement/snapshot/" + k: v for k, v in expected.items()}
    required.update({"measurement/mp4/" + k: v for k, v in result["media_sha256"].items()})
    required["measurement/engine.patch"] = result["patch_sha256"]
    if (
        not result["media_sha256"]
        or not required.items() <= evidence.items()
        or not evidence["measurement/identity.json"]
        or load(snapshot.path(path + "/measurement/identity.json")) != expected
        or result["revision"] != spec["revision"]
        or result["reference_sha256"] != spec["reference_sha256"]
        or result["target_speedup"] != spec["target_speedup"]
        or result["scenarios"].keys() != spec["medians_s"].keys()
        or any(not evidence[f"measurement/raw/{k}_measure.json"] for k in spec["medians_s"])
        or (not rejected and result["quality_passed"] is not True)
        or (
            result["quality_passed"] is not None
            and (not evidence["measurement/quality.json"] or result["quality"]["tier"] != "strict")
        )
    ):
        raise ValueError("Incomplete H3 evidence")
    if not rejected:
        verify_scored_inventory(snapshot, spec["medians_s"], result["media_sha256"], evidence)


def profile_id(directory, spec, number, retained, recorded, measurement):
    # Diagnostic loss is not a loss of independently measured performance.
    work = directory / "workspace" / f"profile-{number}"
    receipt = work / "capture/execution.json"
    if not receipt.exists():
        return None
    settled(receipt)  # Known timeout or uncertain cleanup must still stop the comparison.
    try:
        (path,) = (directory / "artifacts").glob(f"*_round-profile-{number}.json")
        data = load(path)
        if not recorded or data["evidence_id"] != recorded:
            return None
        consumed = decode(measurement)["profile"]
        if consumed == data == benchmark_profile.h3_profile(
            work, number, retained, spec["reference_sha256"]
        ):
            return recorded
    except INVALID + (RuntimeError,):
        pass
    return None


def knowledge(snapshot, record, number):
    """Verify deliveries and explicit selection against the cumulative session contexts."""
    from inferrsi.apps.views.retrieval_projection import knowledge_selection, managed_knowledge

    contexts = record["contexts"]
    reads = {}
    for ref in contexts:
        if ref["kind"] != "delivered_context":
            continue
        capture, _ = verify_capture(snapshot.path(ref["path"]).read_bytes())
        if (
            not capture
            or not ref["sha256"]
            or not any(delivered_contexts(capture))
            or capture["campaign_id"] != snapshot.root.name
        ):
            raise ValueError("Unverified read")
        reads[ref["path"]] = capture
    # A context is citable only once its round occurred; undated legacy captures are audit-only.
    eligible = [ref for ref in contexts
                if type(ref.get("round")) is int and ref["round"] <= number]
    refs = verify_knowledge_refs(
        eligible, record.get("knowledge_refs") or [], read_retained=lambda ref: reads[ref["path"]]
    )
    # An external citation is verified through its registered search binding, not by path.
    _, citations = managed_knowledge(snapshot.root, eligible, [record])
    kinds = {ref["path"]: ref["kind"] for ref in eligible}
    for ref in refs:
        if kinds[ref.partition("#")[0]] == "external_read" and ref not in citations:
            raise ValueError("Unverified external citation")
    new = [ref for ref in contexts if ref.get("round") == number]
    state = knowledge_selection(record)
    selected = None if state == "unknown" else len(refs) if state == "selected" else 0
    return {
        "local": sum(ref["kind"] == "delivered_context" for ref in new),
        "external": sum(ref["kind"] == "external_read" and ref["path"] in citations
                        for ref in new),
    }, {"selected": selected, "references": len(refs), "state": state}


def collect_rounds(directory, session, snapshot, state, result, spec, cached):
    rounds = state["rounds"]
    diagnoses = {d["id"]: d["measurement_summary"] for d in state.get("diagnoses", [])}
    profiles, reads, citations, attempts = [], [], [], []
    retained = spec["baseline_sha256"]
    first = None
    for number, (record, attempt) in enumerate(zip(rounds, cached["attempts"], strict=True), 1):
        check_record(snapshot, spec, record, session, number)
        if (
            record["candidate_id"] != f"candidate-{number:03d}"
            or attempt != packaged_attempt(record, number, attempt.get("profile_id"))
            or record["contexts"] != [r for r in state["contexts"] if r["round"] <= number]
        ):
            raise ValueError("Round source disagrees with session")
        read, cited = knowledge(snapshot, record, number)
        reads.append(read)
        citations.append(cited)
        pid = profile_id(directory, spec, number, retained, attempt.get("profile_id"),
                         diagnoses.get(record.get("diagnosis_id")))
        profiles.append(pid)
        attempts.append({**attempt, "profile_id": pid})
        if attempt["selected"]:
            retained = record["candidate_sha256"]
            if first is None:
                first = record["started_at"] - state["started_at"] + record["elapsed_seconds"]
        if record["best_after"]["sha256"] != retained or attempt["selected"] is not (
            result["rounds"][number - 1]["selection_decision"] == "retained"
        ):
            raise ValueError("Unexpected retained candidate")
    return {
        "attempts": attempts,
        "profiles": profiles,
        "profile_coverage": "complete" if all(profiles) else "unknown",
        "knowledge_reads_by_round": reads,
        "knowledge_refs_by_round": citations,
        "first_accepted_round": next((q["round"] for q in attempts if q["selected"]), None),
        "first_adopted_eval_end_s_approx": first,
    }


def collect(root, spec, arm):
    directory = root / arm["id"]
    file = metrics_file(directory / "artifacts")
    cached = load(file)
    receipt = settled(root / (arm["id"] + "-execution/execution.json"), outer=True)
    original = Path(spec["source"]["reference"]).parent
    session = original / arm["id"] / "workspace/session"
    snapshot, result, _ = project(directory / "workspace/session", export_id="h3-matrix")
    native = decode(snapshot.documents["plan.json"])
    state = decode(snapshot.documents["state.json"])
    metrics = result["benchmark_metrics"]
    rounds = state["rounds"]
    final = state["final"]
    expected = dict(
        task=TASK,
        task_source="benchmark",
        condition=arm["mode"],
        selection=dict(metric="speedup", direction="maximize", initial_score=1.0),
        round_mode="up_to",
        round_limit=spec["rounds"],
        max_seconds=spec["arm_minutes"] * 60,
        final_reserve_seconds=spec["evaluation_timeout_s"],
        evaluation_timeout_seconds=spec["evaluation_timeout_s"],
        baseline_path="frozen/baseline.py",
        baseline_sha256=spec["baseline_sha256"],
        candidate_name="candidate.py",
        frozen_files=spec["task_files"],
    )
    settings = {
        **spec["source"],
        **{k: spec[k] for k in ("tier", "target_speedup", "reference_files")},
    }
    arm_metadata = {
        "task": TASK, "mode": arm["mode"], "requested_model": arm["requested_model"],
        "requested_effort": spec["requested_effort"], "reference_sha256": spec["reference_sha256"],
        "baseline_revision": spec["revision"], "tier": "strict", "session_state": state["state"],
        "stop_reason": state["stop_reason"],
    }
    if (
        not expected.items() <= native.items()
        or not settings.items() <= native["evaluation_settings"].items()
        or native["knowledge_allowed"] is not (arm["mode"] == "rsi")
        or receipt["result_path"] != str(original / (arm["id"] + "-execution/result.json"))
        or not arm_metadata.items() <= cached.items()
        or state["pending"] is not None
        or state.get("cleanup_unconfirmed")
        or state.get("integrity_error")
        or state.get("final_attempts")
        or cached.get("pending")
        or cached.get("cleanup_unconfirmed")
        or any(g["code"] == "FROZEN_INPUTS_CHANGED" for g in result["gaps"])
        or result["completion"]["status"] != "completed"
        or not snapshot.verified(snapshot.entries)
        or not result["baseline"]["verified"]
        or not result["final"]["binding"]["verified"]
        or result["final"]["assessment_provenance"]["verification"] != "verified"
        or not all(r["record_verified"] for r in result["rounds"])
        or not len(rounds) == cached["rounds"] == metrics["assessed_steps"]
        or state["best"] != rounds[-1]["best_after"]
        or final["contexts"] != state["contexts"]
        or not re.fullmatch(r"[a-zA-Z0-9_:]{1,80}", state["stop_reason"])
    ):
        raise ValueError("Inconsistent or incomplete native session")
    if arm["mode"] == "direct" and (state["contexts"] or final.get("knowledge_refs")):
        raise ValueError("Direct session used knowledge")
    search = collect_rounds(directory, session, snapshot, state, result, spec, cached)
    check_record(snapshot, spec, final, session)
    assessment = final["assessment"]
    measured = packaged_metrics(assessment)
    if reason := packaged_reason(assessment):
        measured["reason"] = reason
    if measured != cached["final"] or final["candidate_id"] != state["best"].get(
        "candidate_id", "baseline"
    ):
        raise ValueError("Final assessment disagrees with original")
    status = h3_final_status(
        state["state"], state["best"]["kind"], result["outcome"]["kind"], assessment
    )
    if (
        status in ("FAIL", "INCONCLUSIVE")
        or cached["status"] != status
        or assessment["target_met"] is not (status == "improved")
        or metrics["final_speedup"] != assessment["score"]
        or assessment.get("speedup") != assessment["score"]
        or (
            status != "final_rejected"
            and (
                (metrics["final_kind"] == "candidate") != bool(metrics["accepted_steps"])
                or (status == "baseline_retained") != (metrics["final_kind"] == "baseline_fallback")
                or result["acceptance"]["delivery_accepted"] is not (status == "improved")
            )
        )
    ):
        raise ValueError("Unverified outcome")
    rates = spec.get("rates", {}).get(arm["requested_model"])
    observed = accounting(cached, rates)
    proof = receipt["accounting"]
    timing, usage = {}, {"coverage": "unknown"}
    if proof.get("timing") == observed["timing"] and cached.get("timing"):
        wall = cached["timing"].get("total_seconds")
        if type(wall) in (float, int) and 0 <= wall < math.inf:
            timing = cached["timing"]
    if proof.get("usage") == observed["usage"] and cached.get("codex_usage"):
        usage = cached["codex_usage"]
    return {
        **arm,
        "status": status,
        "complete": len(rounds) == spec["rounds"],
        "timing": timing,
        "usage": usage,
        "metrics_sha256": digest(file),
        "requested_effort": spec["requested_effort"],
        "measured_route": None,
        "allocated_device_seconds": None,
        "billed_cost": None,
        "estimate": estimate(usage, rates),
        **search,
        "completed_rounds": len(rounds),
        "stop_reason": state["stop_reason"],
        "accepted_steps": metrics["accepted_steps"],
        "final": measured,
        "campaign_wall_s": result["usage"]["wall_seconds"]["value"],
    }


def report(root, spec, rows):
    md = root / "matrix.md"
    for path in (md, root / "matrix.json"):
        if path.is_symlink() or (
            path.exists() and (not path.is_file() or path.stat().st_nlink != 1)
        ):
            raise ValueError("Refusing a linked report destination")
    summary = {
        "arms": rows,
        "planned": len(spec["arms"]) or None,
        "observed": len(rows),
        "reference_seconds": spec["reference_seconds"],
        "baseline_medians_s": spec["medians_s"],
        "all_complete": bool(rows)
        and len(rows) == len(spec["arms"])
        and all(r["complete"] for r in rows),
        "requested_effort": spec["requested_effort"],
        "target_speedup": spec["target_speedup"],
        "lease_wait_seconds": None,
        "controller_tokens": None,
        "isolation": "unverified",
        "preparation_seconds": spec.get("preparation_seconds"),
        "shared_allocation_hours": None,
        "scope": "Serial manual runs; requested routes and blinding unverified. "
        "Turn-only token estimates are not billing.",
    }
    summary["pairs"] = {}
    for direct, managed in zip(rows[::2], rows[1::2]):
        if (
            direct["complete"]
            and managed["complete"]
            and all(x["status"] in ("improved", "target_not_reached") for x in (direct, managed))
        ):
            summary["pairs"][direct["id"].split("-")[0]] = {
                "final_ratio_rsi_over_direct": managed["final"]["score"] / direct["final"]["score"],
                "wall_delta_s": (
                    managed["timing"]["total_seconds"] - direct["timing"]["total_seconds"]
                    if managed["timing"] and direct["timing"]
                    else None
                ),
                "scope": "descriptive, one ordered pair; actual provider route unverified",
            }
    atomic_write_json(root / "matrix.json", summary)
    md.write_text(markdown(summary, spec.get("rounds")), encoding="utf-8")


def markdown(summary, rounds):
    def cell(value):
        if value is None:
            return "unknown"
        return f"{value:.5g}" if isinstance(value, float) else str(value)

    def table(headers, data):
        yield " | ".join(headers)
        yield " | ".join("---" for _ in headers)
        for row in data:
            yield " | ".join(map(cell, row))

    outcomes, usage = [], []
    for arm in summary["arms"]:
        final = arm["final"] or {}
        scenarios = final.get("scenarios", {})
        completed = arm.get("completed_rounds", "unknown")
        progress = f"{completed}/{rounds}" + ("" if arm["complete"] else " (incomplete)")
        outcomes.append((
            arm["id"], arm["status"], progress, arm["stop_reason"], final.get("score"),
            scenarios.get("8step", {}).get("median_s"), scenarios.get("50step", {}).get("median_s"),
            final.get("target_met"), final.get("quality_passed"),
        ))
        estimate = arm.get("estimate")
        usage.append((
            arm["id"], arm.get("accepted_steps"), arm.get("profile_coverage"),
            arm["timing"].get("total_seconds"), arm["usage"].get("observed_tokens"),
            f"{estimate['amount']:.6g} {estimate['currency']}" if estimate else None,
        ))
    lines = ["# Manual H3 results", "", summary["scope"], "",
             "## Independent finals", ""]
    lines.extend(table(("Arm", "Status", "Rounds", "Stop reason", "Score", "8 step (s)",
                        "50 step (s)", "Target met", "Quality"), outcomes))
    lines.extend(["", "## Resource use", ""])
    lines.extend(table(("Arm", "Adopted", "Profile coverage", "Wall (s)", "Observed tokens",
                        "Est. turn-only cost"), usage))
    lines.extend(["", "See matrix.json for per-round evidence, knowledge reads, phase timings "
                  "and cost coverage. Missing data is not zero.", ""])
    return "\n".join(lines)


def incomplete(arm, reason):
    return {
        **arm,
        "status": "incomplete",
        "complete": False,
        "stop_reason": reason,
        "final": None,
        "attempts": [],
        "timing": {},
        "usage": {"coverage": "unknown"},
    }


def collect_result(root, spec, arm):
    try:
        return collect(root, spec, arm)
    except INVALID as exc:
        row = incomplete(arm, "evidence_unverified")
        row["error"] = type(exc).__name__
        try:
            cached = load(metrics_file(root / arm["id"] / "artifacts"))
            count = cached.get("rounds")
            if type(count) is int and 0 <= count <= spec["rounds"]:
                row["completed_rounds"] = count
            reason = cached.get("stop_reason")
            if isinstance(reason, str) and re.fullmatch(r"[a-zA-Z0-9_:]{1,80}", reason):
                row["stop_reason"] = reason
        except INVALID:
            pass
        return row


def reread(root, *, bound=None, attempted=None):
    """Rebuild every attempted row, including on a failed launch. Never rerun a trial."""
    root = output_path(root)
    if bound is None and not any((root / name).is_file() for name in ("plan.json", "bound.json")):
        raise ValueError("Expected an existing H3 matrix directory")
    expected = None
    try:
        frozen = load(root / "plan.json")
        spec = load(root / "bound.json")
        if bound is not None and spec != bound:
            raise ValueError("Matrix binding changed during execution")
        arms = frozen["arms"]
        expected = plan(
            argparse.Namespace(
                strong_model=arms[0]["requested_model"],
                weak_model=arms[2]["requested_model"] if len(arms) == 4 else None,
                effort=frozen["requested_effort"],
                target_speedup=frozen["target_speedup"],
                rounds=frozen["rounds"],
                arm_minutes=frozen["arm_minutes"],
                profile_timeout=frozen["profile_timeout_s"],
                evaluation_timeout=frozen["evaluation_timeout_s"],
            )
        )
        if not expected.items() <= frozen.items():
            raise ValueError("Invalid matrix layout or plan")
        check_inputs(root, spec)
        rows = [collect_result(root, spec, a) for a in arms[:attempted]]
        # Reading all earlier sessions can be slow. Never publish against a changed reference.
        check_inputs(root, spec)
    except INVALID:
        # Never copy arm IDs or success flags from damaged documents into a new report.
        spec = {
            "arms": [],
            "requested_effort": None,
            "target_speedup": None,
            **(bound or expected or {}),
            "reference_seconds": None,
            "medians_s": None,
        }
        rows = [incomplete(a, "frozen_inputs_unverified") for a in spec["arms"][:attempted]]
    report(root, spec, rows)
    return bool(rows) and all(r["complete"] for r in rows)


def run(args, spec):
    root = output_path(args.output)
    if root.exists():
        raise FileExistsError("Use a new output directory. Never replay an uncertain submission.")
    if sys.platform != "linux" or any(
        not shutil.which(k) for k in ("codex", "msprof", "ffmpeg", "ffprobe", "ruff", "git", "curl")
    ):
        raise ValueError("Linux worker needs Codex, msprof, ffmpeg, ffprobe, ruff, git and curl")
    from test_benchmark_optimization import (
        _check_sandbox,
        _h3_directory,
        _h3_environment,
        h3_inputs,
        h3_provider,
    )

    preparing = time.monotonic()
    providers = {
        arm["id"]: h3_provider(dict(os.environ, INFERRSI_CODEX_MODEL=arm["requested_model"]))
        for arm in spec["arms"]
    }
    if not args.deadline:
        raise ValueError("Execution requires --deadline")
    engine = _h3_directory(os.environ, "H3_REPO")
    with (
        _h3_environment(),
        tempfile.TemporaryDirectory(dir=Path.home(), prefix=".h3-preflight-") as home,
    ):
        model = h3_inputs(engine, os.environ, spec["revision"])
        if root.is_relative_to(engine) or root.is_relative_to(model):
            raise ValueError("Choose a private output outside the source and weights")
        _check_sandbox(engine, Path(home), Path(home) / "preflight.log")
        clean = dict(os.environ)
    if args.deadline - time.time() < spec["max_execution_s"]:
        raise TimeoutError("Preparation left insufficient time for the complete matrix")
    root.mkdir(mode=0o700, parents=True)
    spec = {**spec, "preparation_seconds": time.monotonic() - preparing}
    atomic_write_json(root / "plan.json", spec)
    ref = root / "reference"
    env = dict(
        clean,
        H3_REPO=str(engine),
        H3_MODEL=str(model),
        H3_REFERENCE=str(ref),
        H3_TARGET_SPEEDUP=str(args.target_speedup),
        H3_ROUNDS=str(args.rounds),
        H3_MAX_MINUTES=str(args.arm_minutes),
        H3_EVALUATION_TIMEOUT_SECONDS=str(args.evaluation_timeout),
        H3_PROFILE_TIMEOUT_SECONDS=str(args.profile_timeout),
        H3_EFFORT=args.effort,
        H3_TIER="strict",
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    for name in ("PYTEST_ADDOPTS", "BUILDKITE_STEP_KEY", "BENCHMARK_TASK",
                 "BENCHMARK_MODE", "H3_RUN_DIR"):
        env.pop(name, None)
    # Do not forward the agent's provider keys to the cold reference.
    bypass = env.get("no_proxy") or env.get("NO_PROXY", "")
    env["no_proxy"] = env["NO_PROXY"] = ",".join(filter(None, (bypass, "localhost", "127.0.0.1")))
    if task_files() != spec["task_files"]:
        raise ValueError("Packaged task changed")
    cmd = (sys.executable, "-B", "-m", "inferrsi", "benchmarks", "run", TASK,
           "--repo", str(engine), "--model", str(model), "--output-dir", str(ref))
    run_trial(cmd, root / "prepare", args.evaluation_timeout, env)
    spec = bind(root, spec)
    atomic_write_json(root / "bound.json", spec)
    seconds = args.arm_minutes * 60 + ARM_CLEANUP_S
    command = (sys.executable, "-B", "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider",
               "-qs", str(HERE / "test_benchmark_optimization.py"))
    attempted = 0
    for arm in spec["arms"]:
        try:
            check_inputs(root, spec)
            if args.deadline - time.time() < seconds * (len(spec["arms"]) - attempted):
                raise TimeoutError("Insufficient time for complete remaining arms")
            step = arm["id"]
            arm_env = dict(env, BENCHMARK_TASK=TASK, BENCHMARK_MODE=arm["mode"],
                           H3_RUN_DIR=str(root / step), **providers[step])
            attempted += 1
            run_trial(command, root / (step + "-execution"), seconds, arm_env,
                      rates=spec.get("rates", {}).get(arm["requested_model"]))
        finally:
            complete = reread(root, bound=spec, attempted=attempted)
        if not complete:
            raise RuntimeError("Arm stopped; check retained evidence before any recovery")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--report-only", type=Path, help="Re-read an existing output; never launches a job"
    )
    cli.add_argument("--strong-model")
    cli.add_argument("--weak-model", help="Also run this tier with Direct and InferRSI")
    cli.add_argument("--effort", choices=("low", "medium", "high", "xhigh"))
    cli.add_argument("--target-speedup", type=float)
    cli.add_argument("--rounds", type=int, default=2)
    cli.add_argument("--arm-minutes", type=int, default=420)
    cli.add_argument("--evaluation-timeout", type=int, default=4800, metavar="SECONDS")
    cli.add_argument("--profile-timeout", type=int, default=2400, metavar="SECONDS")
    cli.add_argument(
        "--rate-card", type=Path, help="Optional local JSON keyed by model; estimates only"
    )
    cli.add_argument("--output", type=Path)
    cli.add_argument(
        "--deadline", type=int, help="Absolute Unix cutoff before the allocation expires"
    )
    cli.add_argument(
        "--run",
        action="store_true",
        help="Execute on an allocated worker; default prints plan only",
    )
    args = cli.parse_args()
    if args.report_only:
        if args.run or args.output:
            cli.error("--report-only cannot launch a measurement or redirect its output")
        if not reread(args.report_only):
            raise SystemExit(2)
        return
    if not args.strong_model or not args.effort or args.target_speedup is None:
        cli.error("provide --strong-model, --effort and --target-speedup")
    spec = plan(args)
    if args.rate_card:
        rates = load(args.rate_card)
        spec["rates"] = {r["requested_model"]: rates[r["requested_model"]] for r in spec["arms"]}
        for terms in spec["rates"].values():
            validate_rates(terms)
    if args.run:
        if not args.output:
            cli.error("--run requires --output")
        run(args, spec)
    else:
        print(json.dumps(spec, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
