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


def _export_list(node):
    return (isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "__all__"
            and isinstance(node.value, (ast.List, ast.Tuple))
            and all(isinstance(v, ast.Constant) and isinstance(v.value, str)
                    for v in node.value.elts))


def _triton_roles(tree: ast.Module, *, package=False):
    body = tree.body[1:] if ast.get_docstring(tree, clean=False) is not None else tree.body
    if not body:
        return {"R3_model_graph"} if package and tree.body else set()
    modules, jit = {"triton"}, set()
    imports = (ast.Import, ast.ImportFrom)
    if any(isinstance(n, imports) for n in body) and all(
        isinstance(n, imports) or _export_list(n) for n in body
    ):
        return {"R3_model_graph"}
    for node in body:
        if not isinstance(node, imports):
            continue
        owner = getattr(node, "module", None)
        for name in node.names:
            alias = name.asname or name.name
            modules.discard(alias)
            jit.discard(alias)
            if name.name == "triton" and owner in (None, "vllm.triton_utils"):
                modules.add(alias)
            if owner == "triton" and name.name == "jit":
                jit.add(alias)

    def is_jit(decorator):
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        return ((isinstance(target, ast.Name) and target.id in jit)
                or (isinstance(target, ast.Attribute) and target.attr == "jit"
                    and isinstance(target.value, ast.Name) and target.value.id in modules))

    roles = set()
    kernels, calls = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(map(is_jit, node.decorator_list)):
                kernels.add(node.name)
                roles.add("R1_kernel")
        elif isinstance(node, ast.Call):
            target = node.func.value if isinstance(node.func, ast.Subscript) else node.func
            if isinstance(target, ast.Name):
                calls.add(target.id)
    if kernels & calls:
        roles.add("R3_model_graph")
    return roles


def _operator_roles(tree: ast.Module, *, triton=False, package=False):
    """Infer operator/model roles from source evidence, independent of model names.

    Directory names provide useful hints but are not an identity proof.  Generic
    operator packages therefore stay unresolved unless the source contains a
    callable forward path, a typed tensor contract, a tensor/custom-op call, or
    the existing Triton evidence.  Plain imports alone deliberately do not pass.
    """
    # Keep the established Triton classifier's reverse-check semantics stable.
    # The source-evidence extension is for generic operator packages that have
    # no vendor/model-specific classifier yet.
    if triton:
        return _triton_roles(tree, package=package)
    roles = set()
    tensor_aliases = {"torch", "torch_npu", "npu"}
    tensor_evidence = False
    forward_evidence = False
    registration_evidence = False

    def root_name(node):
        while isinstance(node, ast.Attribute):
            node = node.value
        return node.id if isinstance(node, ast.Name) else None

    def annotation_has_tensor(node):
        if node is None:
            return False
        for item in ast.walk(node):
            if isinstance(item, ast.Name) and item.id == "Tensor":
                return True
            if isinstance(item, ast.Attribute) and item.attr == "Tensor":
                return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in {"forward", "dispatch", "apply", "launch", "run"}:
                forward_evidence = True
            if any(annotation_has_tensor(arg.annotation) for arg in node.args.args
                   if arg.annotation is not None) or annotation_has_tensor(node.returns):
                tensor_evidence = True
        elif isinstance(node, ast.Call):
            root = root_name(node.func)
            if root in tensor_aliases:
                tensor_evidence = True
            if isinstance(node.func, ast.Attribute) and node.func.attr in {
                "custom_op", "register_fake", "register_autograd", "register_impl",
            }:
                registration_evidence = True
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(annotation_has_tensor(base) for base in node.bases):
                tensor_evidence = True

    if tensor_evidence or forward_evidence:
        roles.add("R3_model_graph")
    if registration_evidence:
        roles.add("R1_kernel")
    return roles


def _route(route, changes, revisions):
    policy = gate.DEFAULT_ROUTER_POLICY
    files = route["file_buckets"]
    direct = {p: gate.match_file_buckets(p, policy) for p in files}
    unknown = set(route["unclassified_files"])
    for change in changes:
        for path, oid in ((change.old_path, change.old_oid), (change.new_path, change.new_oid)):
            roles = revisions.get((path, oid))
            if not roles or path not in files:
                continue
            if path != change.new_path or oid == change.new_oid:
                unknown.discard(path)
            direct[path] = sorted(set(direct[path]) | roles, key=gate.BUCKET_PRIORITY.get)
            files[path] = sorted(set(files[path]) | roles, key=gate.BUCKET_PRIORITY.get)
    route["direct_buckets"] = direct
    route["fallback_files"] = route["unclassified_files"]
    route["unclassified_files"] = sorted(unknown)
    buckets = sorted({b for roles in files.values() for b in roles}, key=gate.BUCKET_PRIORITY.get)
    if buckets != route["matched_buckets"]:
        rules = [policy["routing_rules"][b] for b in buckets]
        invalid = set().union(*(gate.CACHE_INVALIDATES[r["cache_mode"]] for r in rules))
        route.update(matched_buckets=buckets,
                     suggested_stages=list(dict.fromkeys(s for r in rules for s in r["stages"])),
                     suggested_cache_mode=next(k for k, v in gate.CACHE_INVALIDATES.items()
                                               if v == invalid),
                     suggested_invalidate_artifacts=sorted(invalid))


def _findings(contents, policy: dict, changes, revisions):
    def settings(path, oid):
        source = contents[oid]
        parts = Path(path).parts if path else ()
        operator_path = path and path.endswith(".py") and "ops" in parts
        if revisions is not None and operator_path:
            tree = ast.parse(source)
            revisions[path, oid] = _operator_roles(
                tree,
                triton="triton" in parts,
                package=path.endswith("/__init__.py"),
            )
            return _s0_settings.python_settings(tree)
        return _s0_settings.extract(path, source)

    for change in changes:
        path = change.new_path or change.old_path
        old = change.old_path and _s0_settings.supported(change.old_path)
        new = change.new_path and _s0_settings.supported(change.new_path)
        if not old and not new:
            continue
        try:
            before = settings(change.old_path, change.old_oid) if old else []
            after = settings(path, change.new_oid) if new else []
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
    revisions = {} if handoff["rules_version"].endswith(_s0_precision.ROUTE_VERSION) else None
    findings = list(_findings(contents, policy, changes, revisions))
    if revisions is not None:
        _route(handoff["route"], changes, revisions)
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
