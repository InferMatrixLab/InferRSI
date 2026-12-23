"""A single pinned CO-RSI evaluation. Verification works without the optional package."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from inferrsi.contracts.json_v1 import decode, encode

from . import cpu, installation

TASK = {"task_id": "cpu", "content_id": "p1-cpu-smoke@1", "repetition": 0}


def _identity(snapshot_id, context):
    if not all(isinstance(s, str) and s.strip() for s in (snapshot_id, context)):
        raise ValueError("snapshot and context must be nonempty")
    return {**TASK, "snapshot_id": snapshot_id, "context": context}


def _expected(state, expected):
    identity = _identity(expected["snapshot_id"], expected["context"])
    digest = expected["candidate_sha256"]
    frozen = encode({"schema_version": 1, **identity, "candidate_sha256": digest})
    if encode(expected) != frozen or (state / "expected.json").read_bytes() != frozen:
        raise ValueError("expected a matching frozen v1 identity and candidate digest")
    return identity, digest


def verify(state, expected, receipt):
    identity, digest = _expected(state, expected)
    cpu.verify(state / "host", identity, digest, receipt)
    return {"schema_version": 1, "status": "verified", "output": receipt}


def _resume(state, context, digest):
    identity, saved = _expected(state, decode((state / "expected.json").read_bytes()))
    if context != identity["context"] or digest != saved:
        raise ValueError("candidate or context changed, keep original state for recovery")
    root = state / "host"
    receipt = state / "receipt.json"
    if receipt.exists():
        published = decode(receipt.read_bytes())
        cpu.verify(root, identity, digest, published)
        return identity, published
    cpu.original(root, identity, digest)
    return identity, None


def _capture(store, state, answer, context):
    with TemporaryDirectory() as directory:
        source = Path(directory)
        (source / "answer.txt").write_bytes(answer)
        (source / "note.txt").write_bytes(context.encode())
        snapshot = store.capture(source, ["answer.txt", "note.txt"])
    identity = _identity(snapshot.snapshot_id, context)
    cpu.save(state / "expected.json", {
        "schema_version": 1, **identity, "candidate_sha256": sha256(answer).hexdigest(),
    })
    return identity


def _publish(state, receipt):
    path = state / "receipt.json"
    if not path.exists():
        cpu.save(path, receipt)
    elif path.read_bytes() != encode(receipt):
        raise cpu.Unconfirmed("recovery produced a different receipt")


def run(state, answer, *, context):
    if not context.strip():
        raise ValueError("context must be nonempty")
    digest = sha256(answer).hexdigest()
    resume = state.exists()
    published = None
    if resume:
        identity, published = _resume(state, context, digest)

    installation.check()
    from corsi.adapters.targets.base import SnapshotTarget
    from corsi.contracts.benchmark import Task, prepared_benchmark
    from corsi.kernel.execution.preflight import scope_self_check
    from corsi.substrate.evaluation.evaluator import Evaluator, ExecutionUncertain
    from corsi.substrate.storage.snapshot_store import FileRules, SnapshotStore

    scope_self_check()
    if not resume:
        state.mkdir()
        store = SnapshotStore(state, FileRules(lambda path: True, "example"))
        identity = _capture(store, state, answer, context)

    job = Task(TASK["task_id"], TASK["content_id"], "train", {})
    expected = {"snapshot_id": identity["snapshot_id"], **TASK}
    root = state / "host"

    class Target(SnapshotTarget):
        result = None

        def include_resource(self, path):
            return path == "answer.txt"

        def run_candidate(self, candidate, snapshot_id, task, *, timeout):
            actual = {"snapshot_id": snapshot_id, "task_id": task.task_id,
                      "content_id": task.content_id, "repetition": task.repetition}
            data = (candidate / "answer.txt").read_bytes()
            if encode(actual) != encode(expected) or sha256(data).hexdigest() != digest:
                raise ValueError("unexpected snapshot selection")
            try:
                self.result = cpu.evaluate(
                    root, identity, data, timeout=timeout, resume=resume, published=published,
                )
            except cpu.Unconfirmed as exc:
                raise ExecutionUncertain(str(exc)) from exc
            # The Evaluator checks the selection. grade independently checks the host receipt.
            return {"status": self.result["status"],
                    "output": {**actual, "receipt": self.result["output"]}}

    class Benchmark:
        grader_id = "p1-C"
        runtime_id = "cpu-smoke-v1"
        grading_timeout = 5
        metrics = {"score": {"unit": "fraction", "direction": "maximize",
                             "aggregation": "mean", "zero_is_failure": True}}
        failure_scores = None
        consumed = None

        def grade(self, task, output, *, timeout):
            self.runtime = installation.check()
            if (output["status"] != "completed"
                    or encode({k: output[k] for k in expected}) != encode(expected)):
                raise ValueError("unexpected scoring input")
            payload = output["payload"]["receipt"]
            cpu.verify(root, identity, digest, payload)
            value = cpu.score(payload)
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
    target = Target(state)
    evaluator = Evaluator(tasks, target, benchmark, facts.append, prepared=prepared)
    report = evaluator.evaluate(run_id="example", evaluation_id=uuid4().hex,
                                snapshot_id=identity["snapshot_id"], split="train")
    calls = [f["call"] for f in facts if f["kind"] == "call"]
    stages = [c["stage"] for c in calls if not c["error"]]
    if target.result and target.result["status"] == "failed":
        receipt = target.result["output"]
        cpu.verify(root, identity, digest, receipt)
        _publish(state, receipt)
        return {"schema_version": 1, "stages": stages, **target.result}
    if benchmark.consumed is None or len(calls) != 2 or stages != ["execute", "grade"]:
        raise ValueError("CO-RSI did not consume a conclusive result")
    _publish(state, benchmark.consumed)
    return {"schema_version": 1, "stages": stages, "status": "completed",
            "output": benchmark.consumed, "runtime": benchmark.runtime,
            "score": report["metrics"]["score"]}
