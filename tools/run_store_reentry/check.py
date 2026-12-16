"""Check the bounded H01 model and compare real process re-entry observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sqlite3
import subprocess
import sys
import uuid
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from inferrsi.contracts import json_v1
from inferrsi.harness.api import PublicError
from inferrsi.harness.records import RunStore, _run_store
from inferrsi.harness.records._run_store import Claim, CommittedRecord
from inferrsi.harness.records.artifact_primitives import file_lock, sha256
from inferrsi.harness.records.atomic_json import atomic_write_json
from tests.harness.run_store_child import (
    CHILD,
    CRASH,
    FIXTURES,
    REPO,
    _wait_for,
    make_attempt,
    make_digest,
    make_payload,
    run_child,
    start_child,
)
from tools.run_store_reentry import model

NAMESPACE = "runstore-reentry"
SCHEMA = "inferrsi-runstore-reentry-receipt-v2"
CRASH_CASES = (
    ("crash-claim", "crash-before-registration", None),
    ("crash-after-registration", "crash-after-registration", None),
    ("side-effect", "owner-exit", None),
    ("crash-record", "crash-before-append", None),
    ("crash-after-append", "crash-after-append", "finished"),
    ("lost-response", "lost-response", "finished"),
    ("running-then-crash", "lost-response", "running"),
)


@dataclass(frozen=True)
class Snapshot:
    owner: str | None
    records: tuple[tuple[int, bytes], ...]

    @property
    def version(self) -> int:
        return self.records[-1][0] if self.records else 0

    @property
    def kind(self) -> str:
        if not self.records:
            return "none"
        payload = json_v1.decode(self.records[-1][1])
        if payload.get("side_effect_unknown") is True:
            return "unknown"
        phase = payload["phase"]
        return "recovery" if phase == "recovery_required" else phase


def snapshot(store: RunStore) -> Snapshot:
    index = store.root / _run_store.INDEX_NAME
    with closing(sqlite3.connect(f"{index.as_uri()}?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        owners = conn.execute("SELECT owner_session FROM attempts").fetchall()
        records = conn.execute(
            "SELECT record_version, payload FROM records ORDER BY record_version",
        ).fetchall()
    if len(owners) > 1:
        raise ValueError("an isolated trace registered more than one attempt")
    return Snapshot(owners[0][0] if owners else None, tuple(records))


def observe(
    store: RunStore, attempt: dict, checkpoint: str, *,
    different_digest: bool = False, unknown_lock: bool = False,
) -> dict:
    before = snapshot(store)
    attempt_id = attempt["attempt_id"]
    latest = store.committed(attempt_id) if before.records else None
    lock_file = store.root / "locks" / f"{_run_store.attempt_hash(attempt_id)}.lock"
    lock = _run_store._lock_held(lock_file)
    if lock is None or (unknown_lock and not lock):
        raise ValueError(f"{checkpoint}: the fixture lock state could not be observed")
    probe = (
        patch.object(_run_store, "_lock_held", return_value=None)
        if unknown_lock else nullcontext()
    )
    digest = make_digest(attempt, "other-output" if different_digest else "out")
    ref = None
    with probe:
        try:
            result = store.claim(attempt, digest)
        except PublicError as exc:
            outcome, ref = exc.code, exc.latest_record_ref
        else:
            if isinstance(result, Claim):
                outcome = "Claim"
                result.release()
            elif isinstance(result, CommittedRecord):
                outcome, ref = "RecordRef", result.record_ref
                if latest is None or result.payload_bytes != before.records[-1][1]:
                    raise ValueError(f"{checkpoint}: replay returned different record bytes")
            else:
                raise TypeError(f"{checkpoint}: unexpected claim result {type(result).__name__}")
    after = snapshot(store)
    if before.records != after.records:
        raise ValueError(f"{checkpoint}: a re-entry modified committed records")
    record_hash = hashlib.sha256(before.records[-1][1]).hexdigest() if before.records else None
    reply_hash = ref["artifact"]["sha256"] if ref is not None else None
    if ref is not None and (
        latest is None or ref != latest.record_ref or reply_hash != record_hash
    ):
        raise ValueError(f"{checkpoint}: a re-entry returned a different RecordRef")
    return {
        "checkpoint": checkpoint,
        "latest_kind": before.kind,
        "lock": "unknown" if unknown_lock else ("held" if lock else "free"),
        "digest": "different" if different_digest else "same",
        "outcome": outcome,
        "before_version": before.version,
        "ref_version": ref["record_version"] if ref else 0,
        "after_version": after.version,
        "before_registrations": int(before.owner is not None),
        "after_registrations": int(after.owner is not None),
        "owner": "same" if before.owner == after.owner else "new",
        "record_sha256": record_hash,
        "reply_ref_sha256": reply_hash,
    }


def setup(
    work: Path, kind: str = "none", *, advance_to_finished: bool = False,
) -> tuple[RunStore, dict, Path]:
    work.mkdir()
    store = RunStore(work / "store", NAMESPACE)
    attempt = make_attempt()
    params = work / "child.json"
    params.write_text(json.dumps({
        "root": str(store.root), "namespace": NAMESPACE, "work": str(work),
        "attempt": attempt, "digest": make_digest(attempt), "kind": kind,
        "advance_to_finished": advance_to_finished,
    }), encoding="utf-8")
    return store, attempt, params


def observe_held(
    store: RunStore, attempt: dict, work: Path, kind: str, version: int, marker: str,
) -> dict:
    _wait_for(work / marker)
    current = snapshot(store)
    if (current.kind, current.version) != (kind, version):
        raise ValueError(f"{marker}: live fixture did not reach {kind} version {version}")
    receipt = json.loads((work / "owner-result.json").read_text(encoding="utf-8"))
    if version:
        original = store.committed(attempt["attempt_id"], version)
        digest = hashlib.sha256(original.payload_bytes).hexdigest()
        if (receipt["record_ref"], receipt["payload_sha256"]) != (original.record_ref, digest):
            raise ValueError(f"{kind}: child response differs from the stored record")
    return observe(store, attempt, "ref-issued" if version else "claimed")


def capture(root: Path) -> dict[str, dict[str, dict]]:
    traces = {}
    for scenario, checkpoint, phase in CRASH_CASES:
        store, attempt, params = setup(root / scenario)
        result = run_child(scenario, params)
        if (result.returncode, result.stdout) != (CRASH, ""):
            raise RuntimeError(f"{scenario}: expected a process exit without a response")
        retained = snapshot(store)
        expected = ()
        if phase is not None:
            payload = make_payload(attempt, make_digest(attempt), 1, phase)
            expected = ((1, json_v1.encode(payload)),)
        if retained.records != expected:
            raise ValueError(f"{scenario}: interrupted append retained unexpected bytes")
        traces[scenario] = {scenario: observe(store, attempt, checkpoint)}

    for case in ("none", "running", "unknown", "recovery", "finished", "running-to-finished"):
        advance = case == "running-to-finished"
        kind = "running" if advance else case
        work = root / f"hold-{case}"
        store, attempt, params = setup(work, kind, advance_to_finished=advance)
        observations = {}
        child = start_child("hold", params)
        try:
            version = int(kind != "none")
            observations[f"held-{case}"] = observe_held(
                store, attempt, work, kind, version, "ready",
            )
            checkpoint = "claimed" if kind == "none" else "ref-issued"
            if case == "running":
                observations["unconfirmed-lock"] = observe(
                    store, attempt, checkpoint, unknown_lock=True,
                )
            if kind == "finished":
                observations["conflicting-digest"] = observe(
                    store, attempt, checkpoint, different_digest=True,
                )
            if advance:
                prior = snapshot(store)
                (work / "advance").touch()
                observations["held-finished-v2"] = observe_held(
                    store, attempt, work, "finished", 2, "finished",
                )
                current = snapshot(store)
                if current.owner != prior.owner or current.records[:-1] != prior.records:
                    raise ValueError("version 2 changed the owner or its earlier record")
        finally:
            if advance:
                (work / "advance").touch()
            (work / "release").touch()
            try:
                _, stderr = child.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.communicate()
                raise
        if child.returncode != 0:
            raise RuntimeError(f"owner fixture exited {child.returncode}: {stderr}")
        observations[f"released-{case}"] = observe(store, attempt, "released")
        traces[f"hold-{case}"] = observations
    return traces


def input_identity(jar: Path) -> dict:
    runtime = Path(_run_store.__file__).resolve()
    expected = REPO / "src/inferrsi/harness/records/_run_store.py"
    if runtime != expected.resolve():
        raise ValueError("load RunStore from the fixture checkout using an editable install")
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=REPO,
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {
        "checkout_revision": revision,
        "observer_sha256": sha256(__file__),
        "model_driver_sha256": sha256(model.__file__),
        "fixture_sha256": sha256(CHILD),
        "record_fixture_sha256": sha256(FIXTURES / "record-payload.json"),
        "run_store_sha256": sha256(runtime),
        "spec_sha256": sha256(model.MODEL / model.SPEC),
        "config_sha256": sha256(model.MODEL / model.CONFIG),
        "trace_spec_sha256": sha256(model.MODEL / f"{model.TRACE_MODULE}.tla"),
        "tlc_jar_sha256": sha256(jar),
        "tlc_args": model.SEARCH_ARGS,
    }


def evaluate(root: Path, jar: Path) -> dict:
    reference = model.run_model(root, jar, "Reference")
    mutation = model.run_model(root, jar, "MutReclaimFreeLock", "OneRegistration")
    historical = model.run_model(root, jar, "BugLockBeforeUnknown", "UnknownBeforeLock")
    traces = capture(root)
    sequences = [list(trace.values()) for trace in traces.values()]
    reversed_control = list(reversed(traces["hold-finished"].values()))
    conformance, matches = model.check_traces(root, jar, sequences + [reversed_control])
    if len(sequences) + 1 in matches:
        raise ValueError("ordered trace checker accepted the reversed release control")
    return {
        "reference_model": reference,
        "model_mutation": mutation,
        "historical_model": historical,
        "trace_conformance": {**conformance, "reversed_release_control": "rejected"},
        "traces": {name: list(trace) for name, trace in traces.items()},
        "observations": {
            name: result for trace in traces.values() for name, result in trace.items()
        },
        "unmatched_traces": [name for i, name in enumerate(traces, start=1) if i not in matches],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tlc-jar", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    jar, output = args.tlc_jar.resolve(), args.output.resolve()
    lock = output.with_name(f"{output.name}.lock")
    if jar in {output, lock}:
        parser.error("the TLC jar, receipt, and receipt lock require distinct paths")
    receipt = {
        "schema": SCHEMA,
        "run_id": uuid.uuid4().hex,
        "status": "running",
        "receipt_valid": False,
        "property_result": "INCONCLUSIVE",
        "scope": {"store_roots": 1, "attempts": 1, "callers": 2, "max_record_versions": 2},
        "observer": {
            "python": platform.python_version(), "os": platform.system(),
            "sqlite": sqlite3.sqlite_version,
        },
        "uncovered": [
            "H02 lifecycle", "external side effects", "network filesystems", "power loss",
        ],
    }
    try:
        with file_lock(lock):
            atomic_write_json(output, receipt)
            print(f"RunStore receipt run {receipt['run_id']}", flush=True)
            stage = "input_identity"
            try:
                receipt["inputs"] = input_identity(jar)
                stage = "evaluation"
                with TemporaryDirectory(prefix="runstore-reentry-") as directory:
                    receipt.update(evaluate(Path(directory), jar))
            except Exception as exc:
                receipt.update(status="error", error={"stage": stage, "type": type(exc).__name__})
                atomic_write_json(output, receipt)
                print(str(exc), file=sys.stderr)
                return 2
            unmatched = receipt["unmatched_traces"]
            receipt.update(
                status="complete", receipt_valid=True,
                property_result="FAIL" if unmatched else "PASS",
            )
            atomic_write_json(output, receipt)
    except OSError as exc:
        print(f"Could not publish the RunStore receipt: {exc}", file=sys.stderr)
        return 2
    count = len(receipt["traces"])
    print(f"{count - len(unmatched)}/{count} ordered RunStore traces matched")
    if unmatched:
        print("Unmatched: " + ", ".join(unmatched))
    return int(bool(unmatched))


if __name__ == "__main__":
    raise SystemExit(main())
