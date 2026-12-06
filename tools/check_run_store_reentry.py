"""Check the bounded H01 model and compare real process re-entry observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from inferrsi.contracts import json_v1
from inferrsi.harness.api import PublicError
from inferrsi.harness.records import RunStore, _run_store
from inferrsi.harness.records._run_store import Claim, CommittedRecord
from tests.harness.run_store_child import (
    CRASH,
    _wait_for,
    make_attempt,
    make_digest,
    make_payload,
    run_child,
    start_child,
)

MODEL = Path(__file__).with_name("run_store_reentry")
MODULE = "RunStoreReentry"
CONFIG = f"{MODULE}.cfg"
SPEC = f"{MODULE}.tla"
NAMESPACE = "runstore-reentry"
SEARCH_ARGS = ("-workers", "1", "-seed", "1", "-fp", "0")
PROJECTION_FIELDS = (
    "checkpoint", "latest_kind", "lock", "digest", "outcome",
    "before_version", "ref_version", "after_version",
    "before_registrations", "after_registrations", "owner",
)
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


def setup(work: Path, kind: str = "none") -> tuple[RunStore, dict, Path]:
    work.mkdir()
    store = RunStore(work / "store", NAMESPACE)
    attempt = make_attempt()
    params = work / "child.json"
    params.write_text(json.dumps({
        "root": str(store.root), "namespace": NAMESPACE, "work": str(work),
        "attempt": attempt, "digest": make_digest(attempt), "kind": kind,
    }), encoding="utf-8")
    return store, attempt, params


def capture(root: Path) -> dict[str, dict]:
    observations = {}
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
        observations[scenario] = observe(store, attempt, checkpoint)

    for kind in ("none", "running", "unknown", "recovery", "finished"):
        work = root / f"hold-{kind}"
        store, attempt, params = setup(work, kind)
        child = start_child("hold", params)
        try:
            _wait_for(work / "ready")
            if snapshot(store).kind != kind:
                raise ValueError(f"{kind}: live fixture did not reach its requested phase")
            receipt = json.loads((work / "owner-result.json").read_text(encoding="utf-8"))
            if kind != "none":
                original = store.committed(attempt["attempt_id"])
                digest = hashlib.sha256(original.payload_bytes).hexdigest()
                returned = (receipt["record_ref"], receipt["payload_sha256"])
                if returned != (original.record_ref, digest):
                    raise ValueError(f"{kind}: child response differs from the stored record")
            checkpoint = "claimed" if kind == "none" else "ref-issued"
            observations[f"held-{kind}"] = observe(store, attempt, checkpoint)
            if kind == "running":
                observations["unconfirmed-lock"] = observe(
                    store, attempt, checkpoint, unknown_lock=True,
                )
            if kind == "finished":
                observations["conflicting-digest"] = observe(
                    store, attempt, checkpoint, different_digest=True,
                )
        finally:
            (work / "release").touch()
            try:
                _, stderr = child.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.communicate()
                raise
        if child.returncode != 0:
            raise RuntimeError(f"owner fixture exited {child.returncode}: {stderr}")
        observations[f"released-{kind}"] = observe(store, attempt, "released")
    return observations


def run_model(root: Path, jar: Path, mode: str, violation: str | None = None) -> tuple[dict, set]:
    run_dir = root / mode
    run_dir.mkdir()
    shutil.copyfile(MODEL / SPEC, run_dir / SPEC)
    config = (MODEL / CONFIG).read_text(encoding="utf-8")
    (run_dir / CONFIG).write_text(
        config.replace('Mode = "Reference"', f'Mode = "{mode}"'), encoding="utf-8",
    )
    result = subprocess.run(
        ["java", f"-Djava.io.tmpdir={run_dir}", "-XX:+UseParallelGC", "-cp", str(jar),
         "tlc2.TLC", *SEARCH_ARGS, MODULE],
        cwd=run_dir, capture_output=True, text=True, timeout=90,
    )
    output = result.stdout + result.stderr
    invariant = re.search(r"^Error: Invariant (\w+) is violated\.", output, re.MULTILINE)
    counts = re.search(r"(\d+) states generated, (\d+) distinct states found", output)
    depth = re.search(r"The depth of the complete state graph search is (\d+)", output)
    if violation is None:
        finished = result.returncode == 0 and "Model checking completed." in output
    else:
        finished = result.returncode != 0
    detected = invariant[1] if invariant else None
    if not finished or detected != violation or not counts:
        raise RuntimeError(f"TLC did not produce the expected {mode} result:\n{output[-4000:]}")
    projections = {
        tuple(json.loads(f"[{row}]"))
        for row in re.findall(r'^<<\s*"D021",([^>]+)>>\s*$', output, re.MULTILINE)
    }
    return {
        "tool": output.splitlines()[0],
        "generated_states": int(counts[1]),
        "distinct_states": int(counts[2]),
        "depth": int(depth[1]) if depth else None,
        "violated_invariant": detected,
        "counterexample_actions": re.findall(r"^State \d+: <([^>]+)>", output, re.MULTILINE),
    }, projections


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tlc-jar", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    jar = args.tlc_jar.resolve(strict=True)
    with TemporaryDirectory(prefix="runstore-reentry-") as directory:
        root = Path(directory)
        reference, allowed = run_model(root, jar, "Reference")
        mutation, _ = run_model(root, jar, "MutReclaimFreeLock", "OneRegistration")
        historical, _ = run_model(root, jar, "BugLockBeforeUnknown", "UnknownBeforeLock")
        traces = capture(root)
    unmatched = sorted(
        scenario for scenario, actual in traces.items()
        if tuple(actual[field] for field in PROJECTION_FIELDS) not in allowed
    )
    receipt = {
        "schema": "inferrsi-runstore-reentry-receipt-v1",
        "scope": {"store_roots": 1, "attempts": 1, "callers": 2, "max_record_versions": 2},
        "observer": {"python": platform.python_version(), "os": platform.system()},
        "inputs": {
            "spec_sha256": hashlib.sha256((MODEL / SPEC).read_bytes()).hexdigest(),
            "config_sha256": hashlib.sha256((MODEL / CONFIG).read_bytes()).hexdigest(),
            "tlc_jar_sha256": hashlib.sha256(jar.read_bytes()).hexdigest(),
            "tlc_args": SEARCH_ARGS,
        },
        "reference_model": reference,
        "model_mutation": mutation,
        "historical_model": historical,
        "observations": traces,
        "unmatched_observations": unmatched,
        "uncovered": [
            "H02 lifecycle", "external side effects", "network filesystems", "power loss",
        ],
        "receipt_valid": not unmatched,
    }
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(traces) - len(unmatched)}/{len(traces)} RunStore observations matched")
    if unmatched:
        print("Unmatched: " + ", ".join(unmatched))
    return int(bool(unmatched))


if __name__ == "__main__":
    raise SystemExit(main())
