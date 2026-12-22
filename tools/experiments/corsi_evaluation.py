"""Caller-owned example: one CO-RSI snapshot -> CPU evaluation -> independent p1/C.

Run as a module in a trusted checkout. Only answer bytes cross from the snapshot.
The private workspace is the retry key: never discard it after an unknown outcome.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from inferrsi.apps.handoff.bridge import bind_execution
from inferrsi.apps.storage.archive import read_assessment, read_prepared, read_result
from inferrsi.benchmark import cpu_smoke
from inferrsi.contracts.json_v1 import CanonicalError, decode, encode
from inferrsi.harness.api import PublicError
from inferrsi.harness.executor import request_digest
from inferrsi.harness.records import RunStoreReader, allocate_attempt

NAMESPACE = "cpu"


class Unconfirmed(RuntimeError):
    """Keep the original attempt. It is unsafe to submit a fresh one."""


def save(path, value):
    with path.open("xb") as file:
        file.write(encode(value))
        file.flush()
        os.fsync(file.fileno())


def invoke(root, operation, deadline):
    output = f"{operation}-{uuid4().hex}"
    command = [
        sys.executable, "-m", "inferrsi", "evaluate", operation,
        "--workspace", str(root), "--output-id", output,
        "--request", "@" + str(root / f"{operation}.json"),
        "--storage-config", str(root / "storage.json"),
    ]
    if operation != "assess":
        command.extend(["--runtime-config", str(root / "runtime.json")])
    if operation == "execute":
        command.append("--capture-evidence")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(operation)
    process = subprocess.run(command, capture_output=True, timeout=remaining)
    if process.returncode == 2:
        raise Unconfirmed(f"{operation} exit 2: request rejected, check arguments, config and refs")
    if process.returncode in (4, 5, 6):
        raise Unconfirmed(f"{operation} exit {process.returncode}, see {root}")
    # read_result checks the canonical publication, including artifact hashes.
    result = read_result(root, output).result
    if (result["operation"] != operation or result["exit_code"] != process.returncode
            or process.stdout.rstrip(b"\r\n") != encode(result)):
        raise ValueError("CLI receipt disagrees with publication")
    return result


def storage(root):
    return {
        "schema_version": 1, "archive_namespace": "apps", "harness_namespace": NAMESPACE,
        "mounts": [
            {"kind": "directory", "namespace": "apps", "prefix": "archives/local",
             "root": str(root / "archive")},
            {"kind": "harness_sqlite", "namespace": NAMESPACE, "prefix": f"stores/{NAMESPACE}",
             "root": str(root / "store")},
        ],
    }


def prepare(root, identity, answer, deadline):
    for name in ("archive", "controller", "modules"):
        (root / name).mkdir()
    code = root / "modules/fixture_worker.py"
    code.write_bytes(cpu_smoke.worker_source())
    (root / "controller/answer.txt").write_bytes(answer)
    domain = "windows-job" if os.name == "nt" else "posix-process-group"
    save(root / "protocol.json", cpu_smoke.protocol(code.read_bytes(), control_domain=domain))
    save(root / "storage.json", storage(root))
    save(root / "runtime.json", {
        "schema_version": 1,
        "benchmark": {"protocol": str(root / "protocol.json"), "worker_role": "worker-code",
                      "resources": {"worker-code": str(code), "baseline-code": str(code)}},
        "target": {"target_id": "fixture-cpu", "config_revision": "1",
                   "work_root": str(root / "work"), "module_root": str(root / "modules"),
                   "controller_root": str(root / "controller")},
    })
    save(root / "prepare.json", {"schema_version": 1, "request": cpu_smoke.default_request()})
    prepared = invoke(root, "prepare", deadline)["prepared_ref"]
    due = datetime.now(timezone.utc) + timedelta(seconds=deadline - time.monotonic())
    attempt = allocate_attempt(
        run_id="cpu-smoke", owner="example", deadline_utc=due.strftime("%Y-%m-%dT%H:%M:%SZ"),
        target_request={"config_revision": "1", "executor_kind": "local_cpu",
                        "target_id": "fixture-cpu"},
        resources={"cpu_count": 1, "memory_bytes": None,
                   "required_capabilities": ["local-process-tree"]},
        budget={"declared_by": "example", "dimensions": [], "policy_ref": None,
                "required_enforcement": [], "scope_id": "cpu-smoke"},
    )
    return {
        "schema_version": 1, "prepared_ref": prepared, "attempt": attempt,
        "output_root": "evaluation/" + attempt["attempt_id"],
        "proposal": {
            "candidate": {"candidate_id": sha256(encode(identity)).hexdigest(),
                          "kind": "text", "input_role": "candidate",
                          "context_refs": [], "parent_id": None, "parent_digest": None},
            "inputs": [{"expected_sha256": sha256(answer).hexdigest(),
                        "materialized_path": "inputs/candidate.txt", "role": "candidate",
                        "snapshot_format": "file-v1", "source": "answer.txt",
                        "source_namespace": "controller", "source_ref": None}],
            "generation_record_ref": None,
        },
    }


def committed(root, binding):
    """A running attempt can already have committed versions. Never replay those."""
    reader = RunStoreReader(root / "store", NAMESPACE)
    record = reader.committed(binding["attempt_id"])
    if record.payload["phase"] != "finished" or record.payload["side_effect_unknown"]:
        raise Unconfirmed(binding["attempt_id"])
    if (record.payload["attempt_id"] != binding["attempt_id"]
            or record.payload["request_digest"] != binding["request_digest"]
            or record.payload["prepared_ref"] != binding["prepared_ref"]):
        raise ValueError("original execution does not match the saved request")
    return record.record_ref


def receipt(binding, executed, assessed):
    record = executed["execution"]
    assessment = assessed["assessment"]
    claim, = [c for c in assessment["claims"]
              if c["claim_id"] == "C" and c["validation_scope"] == "p1"]
    if (assessed["primary_scope"] != "p1" or assessed["primary_claim_id"] != "C"
            or executed["record_ref"] != assessed["record_ref"]
            or assessed["prepared_ref"] != binding["prepared_ref"]
            or assessed["attempt_id"] != binding["attempt_id"]):
        raise ValueError("wrong assessment")
    complete = executed["exit_code"] == 0
    candidate, = [i for i in record["bound_inputs"] if i["role"] == "candidate"]
    if (candidate["expected_sha256"] != binding["candidate_sha256"]
            or candidate["actual_sha256"] not in (None, binding["candidate_sha256"])
            or (complete and candidate["identity_status"] != "matched")):
        raise ValueError("wrong candidate bytes")
    return {
        "status": "completed" if complete else "failed",
        "output": {
            **binding, "record_ref": executed["record_ref"],
            "execute_exit": executed["exit_code"], "execute_outcome": executed["outcome"],
            "process_outcome": record["process_outcome"],
            "primary_scope": "p1", "primary_claim_id": "C", "claims": {"C": claim},
            "eligibility": assessment["eligibility"], "assessment_ref": assessed["assessment_ref"],
            "assess_exit": assessed["exit_code"], "assess_outcome": assessed["outcome"],
        },
    }


def workspace(directory, identity):
    # Keep nested worker paths short. The full identity is checked before reuse.
    return Path(directory).resolve() / ("c-" + sha256(encode(identity)).hexdigest()[:24])


def evaluate(directory, identity, answer, *, timeout=120):
    """Create once per identity. Every subsequent call must first prove a terminal commit."""
    deadline = time.monotonic() + timeout
    root = workspace(directory, identity)
    try:
        root.mkdir(parents=True)
    except FileExistsError:
        resume = True
    else:
        resume = False
    try:
        if resume:
            request = decode((root / "execute.json").read_bytes())
        else:
            request = prepare(root, identity, answer, deadline)
        proposal = request["proposal"]
        if (proposal["candidate"]["candidate_id"] != sha256(encode(identity)).hexdigest()
                or proposal["inputs"][0]["expected_sha256"] != sha256(answer).hexdigest()):
            raise ValueError("changed candidate")
        prepared = read_prepared(storage(root), request["prepared_ref"])
        binding = {
            **identity, "candidate_sha256": sha256(answer).hexdigest(), "namespace": NAMESPACE,
            "prepared_ref": request["prepared_ref"], "attempt_id": request["attempt"]["attempt_id"],
            "request_digest": request_digest(bind_execution(request, prepared)),
        }
        if resume:
            if ((root / "binding.json").read_bytes() != encode(binding)
                    or (root / "storage.json").read_bytes() != encode(storage(root))
                    or (root / "execute.json").read_bytes() != encode(request)):
                raise Unconfirmed("changed identity, bytes, store or request")
            prior = committed(root, binding)
        else:
            save(root / "execute.json", request)
            save(root / "binding.json", binding)
        executed = invoke(root, "execute", deadline)
        ref = prior if resume else committed(root, binding)
        if (executed["record_ref"] != ref
                or executed["execution"]["request_digest"] != binding["request_digest"]):
            raise ValueError("wrong execution receipt")
        selection = {"schema_version": 1, "record_ref": ref,
                     "primary_scope": "p1", "primary_claim_id": "C"}
        if not (root / "assess.json").exists():
            save(root / "assess.json", selection)
        elif (root / "assess.json").read_bytes() != encode(selection):
            raise ValueError("changed assessment request")
        result = receipt(binding, executed, invoke(root, "assess", deadline))
        verify(directory, identity, binding["candidate_sha256"], result["output"])
        return result
    except (PublicError, OSError, LookupError, TypeError, CanonicalError,
            subprocess.TimeoutExpired, Unconfirmed) as exc:
        raise Unconfirmed(f"inspect original request in {root}: {exc}") from exc


def verify(directory, identity, digest, out):
    """Bind the received payload to the caller's job and both independent archives."""
    root = workspace(directory, identity)
    binding = decode((root / "binding.json").read_bytes())
    if (encode({k: binding[k] for k in identity}) != encode(identity)
            or binding["candidate_sha256"] != digest
            or encode({k: out.get(k) for k in binding}) != encode(binding)
            or out["record_ref"] != committed(root, binding)):
        raise ValueError("receipt does not belong to this snapshot")
    assessment = read_assessment(storage(root), out["assessment_ref"])
    if (assessment["record_ref"] != out["record_ref"]
            or assessment["prepared_ref"] != binding["prepared_ref"]
            or assessment["attempt_id"] != binding["attempt_id"]
            or assessment["candidate"]["candidate_id"] != sha256(encode(identity)).hexdigest()
            or assessment["eligibility"] != out["eligibility"]
            or out["claims"]["C"] not in assessment["claims"]):
        raise ValueError("assessment disagrees with this execution")


def score(out):
    """Only a completed, conclusive p1/C can enter the example's local metric."""
    claim = out["claims"]["C"]
    verdict = claim["verdict"]
    if (out["execute_exit"] != 0 or out["execute_outcome"] != "success"
            or (out["primary_scope"], out["primary_claim_id"]) != ("p1", "C")
            or (claim["validation_scope"], claim["claim_id"]) != ("p1", "C")
            or (verdict, out["assess_exit"], out["assess_outcome"])
            not in (("PASS", 0, "success"), ("FAIL", 8, "fail"))):
        raise ValueError("no conclusive correctness decision")
    return int(verdict == "PASS")


def run(directory, answer, *, context="first"):
    """One local CO-RSI evaluation. No optimizer, model client or production grading."""
    from corsi.adapters.targets.base import SnapshotTarget
    from corsi.contracts.benchmark import Task, prepared_benchmark
    from corsi.kernel.execution.preflight import scope_self_check
    from corsi.substrate.evaluation.evaluator import Evaluator, ExecutionUncertain
    from corsi.substrate.storage.snapshot_store import FileRules, SnapshotStore

    preflight = scope_self_check()
    directory = Path(directory).resolve()
    store = SnapshotStore(directory, FileRules(lambda path: True, "example"))
    with TemporaryDirectory() as source:
        path = Path(source) / "answer.txt"
        path.write_bytes(answer)
        (Path(source) / "note.txt").write_text(context, encoding="utf-8")
        snapshot = store.capture(Path(source), ["answer.txt", "note.txt"])
        path.write_bytes(b"source changed after capture\n")

    job = Task("cpu", "p1-cpu-smoke@1", "train", {})
    expected = {"snapshot_id": snapshot.snapshot_id, "task_id": job.task_id,
                "content_id": job.content_id, "repetition": job.repetition}
    digest = sha256(answer).hexdigest()

    class Target(SnapshotTarget):
        def include_resource(self, path):
            return path == "answer.txt"

        def run_candidate(self, candidate, snapshot_id, task, *, timeout):
            actual = {"snapshot_id": snapshot_id, "task_id": task.task_id,
                      "content_id": task.content_id, "repetition": task.repetition}
            data = (candidate / "answer.txt").read_bytes()
            if encode(actual) != encode(expected) or sha256(data).hexdigest() != digest:
                raise ValueError("unexpected snapshot selection")
            try:
                return evaluate(directory / "host", actual, data, timeout=timeout)
            except Unconfirmed as exc:
                raise ExecutionUncertain(str(exc)) from exc

    class Benchmark:
        grader_id = "p1-C"
        runtime_id = "cpu-smoke-v1"
        grading_timeout = 5
        metrics = {"score": {"unit": "fraction", "direction": "maximize",
                             "aggregation": "mean", "zero_is_failure": True}}
        failure_scores = None
        consumed = None

        def grade(self, task, output, *, timeout):
            payload = output["payload"]
            if (output["status"] != "completed"
                    or encode({k: output[k] for k in expected}) != encode(expected)):
                raise ValueError("unexpected scoring input")
            verify(directory / "host", expected, digest, payload)
            value = score(payload)
            self.consumed = payload
            return {"scores": {"score": value}, "artifacts": []}

    tasks = (job,)
    benchmark = Benchmark()
    prepared = prepared_benchmark(
        tasks=tasks, public_artifacts=[], private_artifacts=[],
        grader_id=benchmark.grader_id, runtime_id=benchmark.runtime_id,
        metrics=benchmark.metrics, failure_scores=None, execution={}, grading={},
    )
    prepared["conditions"]["grading_metering"] = {"mode": "none", "no_model": True}
    facts = []
    evaluator = Evaluator(tasks, Target(directory), benchmark, facts.append, prepared=prepared)
    report = evaluator.evaluate(run_id="example", evaluation_id=uuid4().hex,
                                snapshot_id=snapshot.snapshot_id, split="train")
    stages = [f["call"]["stage"] for f in facts if f["kind"] == "call" and not f["call"]["error"]]
    if benchmark.consumed is None or stages != ["execute", "grade"]:
        raise ValueError("CO-RSI did not consume a conclusive result")
    return {"preflight": preflight, "stages": stages, "status": "completed",
            "output": benchmark.consumed,
            "score": report["metrics"]["score"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--answer", required=True, type=Path)
    parser.add_argument("--context", default="first")
    args = parser.parse_args()
    result = run(args.directory, args.answer.read_bytes(), context=args.context)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
