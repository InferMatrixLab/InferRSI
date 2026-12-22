"""Run one isolated CPU search and rehearse its Final without publishing anything."""

import argparse
import json
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inferrsi.harness.manager import FinalizeSession, SessionStatus, run_session
from inferrsi.harness.manager.stream_pool.final import rehearse
from inferrsi.harness.manager.stream_pool.final_evidence import NOTICE
from inferrsi.harness.records.atomic_json import durable_write_json
from inferrsi.harness.records.service_io import read, safe_path
from inferrsi.harness.records.stream_pool.candidates import root_chains
from inferrsi.knowledge.atomic.ranking_policy import managed_ranking_policy

if __package__:
    from . import settle
else:
    import settle

CASES = ("normal", "lost-reply", "blocked", "no-candidate", "no-holder", "l3-fail",
         "l4-missing", "unconfirmed-return", "wrong-generation")


def _write(path, value):
    durable_write_json(path, value)


def freeze(holdout):
    """Separate the two synthetic workloads from every search and service input."""
    manifests = {
        "L3": {"role": "L3", "samples": ["holdout-1", "holdout-2"],
               "reference": [1, 5], "scorer": "exact", "unit": "integer"},
        "L4": {"role": "L4", "samples": ["hidden-1", "hidden-2"],
               "mask": [True, True], "topology": "synthetic-single", "cache": "empty",
               "aggregation": "paired", "comparisons": ["baseline", "parent", "candidate"]},
    }
    for role, manifest in manifests.items():
        manifest.update(notice=NOTICE, manifest_id=uuid.uuid4().hex)
        _write(holdout / f"{role}.json", manifest)
    return manifests


def receipts(holdout, case, target):
    """Construct labeled contract fixtures only after the native attempt is known."""
    if case == "wrong-generation":
        target["slot_generation"] += 1
    evidence = {"actual": target}
    for role in ("L3", "L4"):
        if role == "L4" and case == "l4-missing":
            continue
        try:
            manifest = read(safe_path(holdout, f"{role}.json"))
        except (OSError, ValueError):
            # Losing one role cannot invalidate independent receipts for the others.
            continue
        evidence[role] = {
            "role": role, "notice": NOTICE, "target": target, "manifest": manifest,
            "samples": manifest.get("samples"),
            "verdict": "FAIL" if case == "l3-fail" and role == "L3" else "PASS",
        }
        if role == "L4":
            evidence[role]["revisions"] = {"baseline": target["baseline_revision"],
                                           "parent": target["parent_revision"],
                                           "candidate": target["revision"]}
    evidence["return"] = {"role": "return", "notice": NOTICE, "target": target,
                          "returned": case != "unconfirmed-return"}
    return evidence


def _native(request):
    return run_session(request, ranking_policy_for=managed_ranking_policy, assess_packaged=None)


def _deliver(root, plan, other_roots, run, *, recovery=False, read_only=False):
    work, holdout = root / "settlement", root / "holdout"
    source = safe_path(work, "evidence/input.json")

    def current_holder():
        if plan["case"] == "no-holder":
            return None
        try:
            return read(source)
        except (OSError, ValueError):
            return None

    def observe(target):
        path = safe_path(holdout, "receipts.json")
        if read_only or path.exists():
            return read(path)
        # The native binding supplies the revision and run. Only the pool adapter
        # can attest the slot generation and the logical protocol identifier.
        identity = read(source)
        target.update(slot_id=identity["slot_id"], slot_generation=identity["slot_generation"],
                      final_protocol=identity["protocol_id"], search_id=identity["pool_id"],
                      source_operation_id=identity["operation_id"])
        evidence = receipts(holdout, plan["case"], target)
        durable_write_json(path, evidence, exclusive=True)
        return evidence

    return rehearse(
        root / "final-pool", plan["search_id"], round_pool=work / "pool",
        session=work / "cpu/session", candidate=work / "cpu/project", host=work / "host-input",
        idle=root / "idle", holdout=holdout, other_roots=other_roots,
        selection_id=uuid.uuid4().hex, current_holder=current_holder,
        manifests=plan["manifests"], run=run, observe=observe, reconcile_only=recovery,
    )


def reconcile(root, *, other_roots=()):
    """Read an existing operation without starting a session or granting dispatch."""
    root = Path(root).absolute()
    root_chains(root, other_roots)
    plan = read(safe_path(root, "plan.json"))
    return _deliver(root, plan, other_roots, _native, recovery=True, read_only=True)


def _verify_case(report):
    """A negative control must reach its intended failure and retain the expected charge."""
    case, result, calls = report["case"], report["result"], report["calls"]
    no_target = case in ("no-candidate", "no-holder")
    executed = not no_target and case != "blocked"
    outcome = {"wrong-generation": "reselect", "blocked": "selected"}.get(
        case, "no_candidate" if no_target else "matched")
    verdict = {"normal": "PASS", "lost-reply": "PASS", "l3-fail": "FAIL"}
    isolated = case in ("no-holder", "wrong-generation", "unconfirmed-return")
    reason = {"no-holder": "no_holder", "no-candidate": "no_current_candidate",
              "blocked": "deadline_exhausted", "wrong-generation": "identity_mismatch"}
    checks = dict.fromkeys(("native", "cleanup", "L3", "L4", "return"), "PASS") if executed else {}
    checks.update({
        "wrong-generation": dict.fromkeys(("L3", "L4", "return"), "INCONCLUSIVE"),
        "l3-fail": {"L3": "FAIL"}, "l4-missing": {"L4": "INCONCLUSIVE"},
        "unconfirmed-return": {"return": "INCONCLUSIVE"},
    }.get(case, {}))
    if not (result["status"] == ("settled" if executed else "not_performed")
            and result["request_count"] == calls["requests"] == int(not no_target)
            and result["execution_count"] == calls["forwarded"] == int(executed)
            and result["slot"] == ("isolated" if isolated else "released")
            and result["verdict"] == verdict.get(case, "INCONCLUSIVE")
            and result["reason"] == reason.get(case, "checks_complete")
            and result["checks"] == checks and report["projection"]["outcomes"][-1] == outcome
            and not result["charge_pending"] and result["publications"] == 0):
        raise RuntimeError("Unexpected Final evidence. Inspect report.json and the journal.")


def execute(root, *, case="normal", other_roots=(), calibrate=None):
    if case not in CASES:
        raise ValueError("Unknown Final case")
    root = Path(root).absolute()
    planned = root_chains(root, other_roots, planned=True)
    root.mkdir(parents=True, mode=0o700)
    created = root_chains(root, other_roots)
    if planned[1:] != created[1:] or created[0][-len(planned[0]):] != planned[0]:
        raise ValueError("Case ancestry changed during creation")
    pool, idle, holdout = root / "final-pool", root / "idle", root / "holdout"
    for directory in (pool, idle, holdout):
        directory.mkdir()
    search_id = uuid.uuid4().hex
    manifests = freeze(holdout)
    plan = {"notice": NOTICE, "case": case, "search_id": search_id,
            "manifests": manifests, "publications": 0}
    _write(root / "plan.json", plan)
    work = root / "settlement"
    settle.execute(work, pool_id=search_id, case="rejected" if case == "no-candidate" else "normal",
                   other_roots=(pool, idle, holdout, *other_roots), calibrate=calibrate)
    journal = pool / "control/final" / search_id / "operation.json"
    counts = Counter(requests=0, forwarded=0, readbacks=0)
    future = None
    blocked = None

    def run(request):
        nonlocal future, blocked
        if isinstance(request, FinalizeSession):
            counts["requests"] += 1
            if case == "blocked":
                # Exercise the direct-return contract without altering any native files.
                blocked = _native(SessionStatus(session=request.session))
                blocked.update(state="completed", can_finalize=False,
                               stop_reason="deadline_exhausted",
                               final_block_reason="deadline_exhausted", remaining_seconds=0,
                               remaining_search_seconds=0)
                return blocked
            counts["forwarded"] += 1
            if case == "lost-reply":
                future = executor.submit(_native, request)
                raise ConnectionError("Injected transport loss during Final")
            return _native(request)
        if not isinstance(request, SessionStatus):
            raise ValueError("Unexpected Manager request")
        while True:
            counts["readbacks"] += 1
            state = blocked or _native(request)
            if future is None or future.done() or state["pending"] is not None:
                return state
            time.sleep(0.01)

    with ThreadPoolExecutor(max_workers=1) as executor:
        result = _deliver(root, plan, other_roots, run)
        if future is not None:
            _write(root / "in-flight.json", json.loads(journal.read_bytes()))
            future.result(timeout=60)
            if result["status"] != "pending":
                raise RuntimeError("Missing native pending transition")
            result = _deliver(root, plan, other_roots, run, recovery=True)
        first = counts.copy()
        if _deliver(root, plan, other_roots, run) != result or counts != first:
            raise RuntimeError("A duplicate notification changed the completed search")
    record = json.loads(journal.read_bytes())
    report = {
        "case": case, "notice": NOTICE, "search_id": search_id, "publications": 0,
        "injected_direct_return": case == "blocked", "calls": dict(counts),
        "result": result, "transitions": record["transitions"], "projection": record["projection"],
    }
    _write(root / "report.json", report)
    _verify_case(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Private case directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case", choices=CASES, default="normal")
    mode.add_argument("--reconcile", action="store_true", help="Read back an existing case")
    parser.add_argument("--exclude-root", type=Path, action="append", default=[],
                        help="Repeat for each existing fixture, admission, round, work or session")
    args = parser.parse_args()
    excluded = tuple(args.exclude_root)
    if args.reconcile:
        print(json.dumps(reconcile(args.root, other_roots=excluded)))
    else:
        print(json.dumps(execute(args.root, case=args.case, other_roots=excluded)))
