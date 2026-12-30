"""Run the extended S0 rules within the existing isolated scan and its deadline."""

import ast
import json
import os
import sys
import time
from pathlib import Path

from ..executor import _git_worker, candidates
from . import _s0_precision, _s0_settings, _static_check
from ._act_base import l0_gatekeeper as gate
from ._act_base import l0_snapshot


def _triton_roles(source):
    tree = ast.parse(source)
    roles = set()
    host = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decorators = (d.func if isinstance(d, ast.Call) else d for d in node.decorator_list)
            if any(_s0_settings._name(d) == "jit" for d in decorators):
                roles.add("R1_kernel")
            else:
                host = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            roles.add("R3_model_graph")
    exports = all(isinstance(n, (ast.Import, ast.ImportFrom))
                  or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
                  for n in tree.body)
    if exports or (host and "R1_kernel" in roles):
        roles.add("R3_model_graph")
    return roles


def _route(route, changes, contents):
    """Keep inherited obligations, including those from deleted kernel definitions."""
    policy = gate.DEFAULT_ROUTER_POLICY
    files = route["file_buckets"]
    direct = {p: gate.match_file_buckets(p, policy) for p in files}
    for change in changes:
        for path, oid in ((change.old_path, change.old_oid), (change.new_path, change.new_oid)):
            if not (path in files and path.startswith("vllm_ascend/ops/triton/")
                    and path.endswith(".py")):
                continue
            try:
                roles = _triton_roles(contents[oid])
            except (ValueError, RecursionError, SyntaxError, OverflowError, LookupError):
                continue  # The precision scan records incomplete coverage.
            direct[path] = sorted(set(direct[path]) | roles, key=gate.BUCKET_PRIORITY.get)
            files[path] = sorted(set(files[path]) | roles, key=gate.BUCKET_PRIORITY.get)
    route["direct_buckets"] = direct
    route["fallback_files"] = route["unclassified_files"]
    route["unclassified_files"] = sorted(p for p in files if not direct[p])
    buckets = sorted({b for roles in files.values() for b in roles}, key=gate.BUCKET_PRIORITY.get)
    if buckets != route["matched_buckets"]:
        rules = [policy["routing_rules"][b] for b in buckets]
        invalid = set().union(*(gate.CACHE_INVALIDATES[r["cache_mode"]] for r in rules))
        route.update(matched_buckets=buckets,
                     suggested_stages=list(dict.fromkeys(s for r in rules for s in r["stages"])),
                     suggested_cache_mode=next(k for k, v in gate.CACHE_INVALIDATES.items()
                                               if v == invalid),
                     suggested_invalidate_artifacts=sorted(invalid))


def _findings(contents, policy: dict, changes):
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
    contents = dict(l0_snapshot.blobs(repo, (
        oid for change in changes for path, oid in (
            (change.old_path, change.old_oid), (change.new_path, change.new_oid)
        ) if path and _s0_settings.supported(path)
    )))
    if handoff["rules_version"].endswith(_s0_precision.ROUTE_VERSION):
        _route(handoff["route"], changes, contents)
    findings = list(_findings(contents, policy, changes))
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
    if not _s0_precision.supports_version(version):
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
