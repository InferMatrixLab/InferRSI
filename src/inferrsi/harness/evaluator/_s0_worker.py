"""Run the extended S0 rules within the existing isolated scan and its deadline."""

import json
import os
import sys
import time
from pathlib import Path

from ..executor import _git_worker, candidates
from . import _s0_precision, _s0_settings, _static_check
from ._act_base import l0_snapshot


def _findings(repo: Path, policy: dict, changes):
    contents = dict(l0_snapshot.blobs(repo, (
        oid for change in changes for path, oid in (
            (change.old_path, change.old_oid), (change.new_path, change.new_oid)
        ) if path and _s0_settings.supported(path)
    )))
    for change in changes:
        path = change.new_path or change.old_path
        old = change.old_path and _s0_settings.supported(change.old_path)
        new = change.new_path and _s0_settings.supported(change.new_path)
        if not old and not new:
            continue
        try:
            before = (_s0_settings.extract(change.old_path, contents[change.old_oid])
                      if old else [])
            after = _s0_settings.extract(path, contents[change.new_oid]) if new else []
            yield from _s0_precision.compare(path, before, after, policy)
        except (ValueError, RecursionError, SyntaxError, OverflowError, LookupError):
            yield {
                "file": path, "line": 0, "lang": "s0", "rule_id": "S0_PRECISION",
                "severity": "UNRESOLVED", "message": "Incomplete static coverage",
                "critic_hint": "",
            }


def _extend(repo: Path, handoff: dict, policy: dict) -> None:
    """Preserve confirmed blocks and attach private precision evidence to the same receipt."""
    if handoff.get("raw_status") not in {"PASS", "INCOMPLETE"} or handoff["block_count"]:
        return
    changes = l0_snapshot.changes_between(repo, "refs/heads/baseline", "refs/heads/candidate")
    handoff["changed_files"] = sorted({
        path for change in changes for path in (change.old_path, change.new_path) if path
    })
    findings = list(_findings(repo, policy, changes))
    if findings:
        blocks = sum(item["severity"] == "BLOCK" for item in findings)
        handoff["findings"].extend(findings)
        if blocks < len(findings):
            handoff["coverage_errors"].append("s0_precision_unresolved")
        handoff.update(raw_status="BLOCK" if blocks else "INCOMPLETE",
                       block_count=blocks, passed=False)
        handoff["summary"].update(
            status="rejected" if blocks else "waiting", blocks=blocks,
            coverage_gaps=len(handoff["coverage_errors"]),
            feedback=(_static_check.GENERIC_REJECTION if blocks
                      else _static_check.FEEDBACK["waiting"]),
        )
    handoff["completed_at"] = time.time()


def main():
    environment = candidates.private_git_environment()
    os.environ.clear()
    os.environ.update(environment)
    base, candidate, baseline_id, snapshot_id, version, deadline, scratch, raw = sys.argv[1:]
    repo, cutoff, options = Path(scratch), float(deadline), json.loads(raw)
    if not _git_worker.await_launch(repo.parent, cutoff):
        return
    if version != _s0_precision.rules_version():
        print(json.dumps({"status": "version_changed"}))
        return
    policy = options["precision_policy"]
    _s0_precision.validate_policy(policy)
    result = _static_check.inspect_snapshot(
        Path(base), Path(candidate), baseline_id, snapshot_id, repo=repo,
        single_file_name=options["single_file_name"], workload_id=options["workload_id"],
        handoff=True, attempt_id=options["attempt_id"], version=version, deadline=cutoff,
    )
    _extend(repo, result, policy)
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
