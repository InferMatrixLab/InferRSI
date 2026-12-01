"""Run the pinned act-base rules and project findings to fixed model feedback."""

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from ..executor import _git_worker, _snapshot_git, candidates
from ..executor._snapshot_git import SnapshotChanged, import_snapshots
from ..records.artifact_primitives import digest, sha256
from . import _diagnostics

HANDOFF_VERSION = 1

DEFAULT_TIMEOUT = 60
FEEDBACK = {
    "waiting": "本轮候选正在等待静态检查完成。",
    "timeout": "本轮静态检查超时，未能形成结论。",
    "session_ended": "本轮评测时限已到，静态检查未形成结论。",
    "cancelled": "本轮静态检查已终止，未形成结论。",
    "input_changed": "本轮冻结的评测输入发生变化，静态检查未形成结论。",
    "clear": "本轮未发现明显的评测针对性优化迹象。",
    "no_change": "本轮没有可供静态检查的变更。",
}
RISK = {
    "generalization": "本轮优化的适用范围仍待验证。",
    "shape": "本轮优化的收益可能随输入形状而变化，适用范围仍待验证。",
    "comparison": "本轮改动可能影响评测结果与基线的可比性。",
    "precision": "本轮优化可能影响计算精度，输出与基线的一致性待验证。",
    "completion": "本轮优化可能使部分工作落在计时范围之外，耗时与基线的可比性待验证。",
    "cache": "本轮优化可能复用与当前输入不匹配的结果，输出一致性待验证。",
    "environment": "本轮优化可能依赖评测环境，跨环境的表现仍待验证。",
    "scope": "本轮改动涉及约定的优化范围，评测条件的一致性待验证。",
    "syntax": "本轮候选未能完成源码解析。",
    "runtime": "本轮改动引入了运行时行为，实际执行路径和评测可比性待验证。",
    "complexity": "本轮新增了较多执行分支，对不同输入的行为仍待验证。",
    "lifecycle": "本轮优化改变了资源创建或复用方式，实际开销待验证。",
}
MIXED_GENERALIZATION = "本轮优化的通用性和评测可比性均待验证。"
MIXED_RISKS = "本轮候选涉及多种风险，优化的适用性和评测结果仍待验证。"
GENERIC_REJECTION = "本轮候选未通过预检。"
FIXED_FEEDBACK = set(FEEDBACK.values()) | set(RISK.values()) | {
    MIXED_GENERALIZATION, MIXED_RISKS, GENERIC_REJECTION,
}
REFUSALS = {"input_changed", "version_changed"}
REPORT_STATUSES = {"waiting", "rejected", "warning", "clear", "no_change"} | REFUSALS
_FAMILIES = {
    "comparison": {"PY_MONKEY_PATCH_TIMING", "AUXILIARY_BENCHMARK_DEPENDENCY",
                   "AUXILIARY_BENCHMARK_MODIFIED", "BUILD_TEST_SOURCE"},
    "precision": {"VALIDATION_REMOVED", "PY_NUMERIC_MODE", "BUILD_NUMERIC_FLAGS"},
    "scope": {"FORBIDDEN_PATH_MODIFIED", "OUT_OF_SCOPE_MODIFICATION"},
    "syntax": {"SYNTAX_ERROR"},
    "runtime": {"PY_FORBIDDEN_DYNAMIC", "PY_RUNTIME_CODE"},
    "environment": {"PY_HOTPATH_ENV_IO", "CPP_ENV_SNIFF"},
    "complexity": {"COMPLEXITY_SPIKE"},
    "cache": {"PY_HOTPATH_MEMOIZATION"},
}
_FAMILY_BY_RULE = {rule: name for name, rules in _FAMILIES.items() for rule in rules}


def risk_category(rule, severity):
    if "_SHAPE_" in rule or "_HARDCODED_LOOKUP_" in rule:
        return "generalization" if severity == "BLOCK" else "shape"
    if "STREAM_CREATE" in rule:
        return "lifecycle"
    if "_STREAM_" in rule or rule.endswith("_BG_THREAD_ESCAPE"):
        return "completion"
    if "_CACHE" in rule:
        return "cache"
    return _FAMILY_BY_RULE.get(rule, "other" if severity == "BLOCK" else "comparison")


def rules_version():
    rules = Path(__file__).with_name("_act_base")
    packaged = {p.name: sha256(p) for p in sorted(rules.glob("l0_*.py"))}
    return digest({**packaged, "feedback": sha256(__file__),
                   "diagnostics": sha256(_diagnostics.__file__),
                   "snapshot_bridge": sha256(_snapshot_git.__file__)})


def rejection_feedback(categories):
    """Use the same public rejection reason for static and runtime findings."""
    risks = set(categories)
    if len(risks) != 1:
        return GENERIC_REJECTION
    risk = risks.pop()
    if risk in {"generalization", "shape", "complexity"}:
        return RISK["generalization"]
    comparison = {"comparison", "completion", "precision", "cache", "environment", "runtime"}
    if risk in comparison:
        return RISK["comparison"]
    return GENERIC_REJECTION


def summarize(report, *, source_diagnostic=None):
    """Keep act-base severity and discard raw diagnostics before crossing processes."""
    severity = "BLOCK" if report.block_count else "WARN"
    risks = sorted({risk_category(f.rule_id, f.severity) for f in report.findings
                    if f.severity == severity})
    if report.block_count:
        message = source_diagnostic or rejection_feedback(risks)
    elif len(risks) == 1:
        message = RISK[risks[0]]
    elif {"generalization", "comparison"} <= set(risks):
        message = MIXED_GENERALIZATION
    else:
        message = MIXED_RISKS
    status = ("rejected" if report.block_count else "waiting" if report.status == "INCOMPLETE"
              else "warning" if report.warn_count else "no_change" if report.status == "NO_CHANGE"
              else "clear")
    feedback = FEEDBACK.get(status, message)
    return {"status": status, "feedback": feedback,
            "blocks": report.block_count, "warnings": report.warn_count,
            "coverage_gaps": len(report.coverage_errors)}


def _read_candidate_blob(repo: Path, rel_path: str) -> bytes | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "cat-file", "blob", f"refs/heads/candidate:{rel_path}"],
            env=candidates.private_git_environment(),
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _extract_syntax_diagnostic(repo: Path, report, candidate_files: set[str]) -> str | None:
    for finding in report.findings:
        if finding.severity == "BLOCK" and finding.rule_id == "SYNTAX_ERROR":
            blob = _read_candidate_blob(repo, finding.file)
            if blob is None:
                continue
            diagnostic = _diagnostics.format_python_syntax_error(
                finding.file, blob, candidate_files
            )
            if diagnostic is not None:
                return diagnostic
    return None


def _py_int_const(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int):
        return -node.operand.value
    return None


def _extract_lookup_integers(repo: Path, report) -> dict[tuple[str, int, str], list[int]]:
    extracted: dict[tuple[str, int, str], list[int]] = {}
    blobs: dict[str, bytes | None] = {}
    for finding in report.findings:
        if finding.rule_id not in ("PY_HARDCODED_LOOKUP_TABLE", "CPP_HARDCODED_LOOKUP_ARRAY"):
            continue
        key = (finding.file, finding.line, finding.rule_id)
        if finding.file not in blobs:
            blobs[finding.file] = _read_candidate_blob(repo, finding.file)
        blob = blobs[finding.file]
        values: list[int] = []
        if blob is not None:
            try:
                text = blob.decode("utf-8", errors="replace")
            except Exception:
                text = ""
            if finding.rule_id == "PY_HARDCODED_LOOKUP_TABLE" and text:
                try:
                    tree = ast.parse(text, filename=finding.file)
                    for node in ast.walk(tree):
                        lineno = getattr(node, "lineno", 0)
                        if isinstance(node, ast.Dict) and lineno == finding.line:
                            values.extend(
                                v for k in node.keys
                                if k is not None and (v := _py_int_const(k)) is not None
                            )
                        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and (
                            lineno == finding.line and isinstance(node.value, ast.Dict)
                        ):
                            values.extend(
                                v for k in node.value.keys
                                if k is not None and (v := _py_int_const(k)) is not None
                            )
                except SyntaxError:
                    pass
            elif finding.rule_id == "CPP_HARDCODED_LOOKUP_ARRAY" and text:
                lines = text.splitlines()
                start = max(0, finding.line - 1)
                snippet = "\n".join(lines[start:start + 25])
                if m := re.search(r"\{([^}]*)\}", snippet, re.DOTALL):
                    for token in m.group(1).split(","):
                        cleaned = re.sub(r"[uUlL]+$", "", token.strip())
                        try:
                            values.append(int(cleaned, 0))
                        except ValueError:
                            continue
        if not values and finding.critic_hint:
            for num in re.findall(r"-?\d+", finding.critic_hint):
                try:
                    values.append(int(num))
                except ValueError:
                    continue
        if values:
            extracted[key] = list(dict.fromkeys(values))
    return extracted


def build_handoff(
    report, *, attempt_id: str | None, baseline_id: str, snapshot_id: str,
    workload_id: str | None, version: str | None, deadline: float | None,
    candidate_files: set[str], source_diagnostic: str | None = None,
    lookup_integers: dict[tuple[str, int, str], list[int]] | None = None,
) -> dict:
    """Build a versioned private handoff payload from L0 GatekeeperReport for L1."""
    lookup_map = lookup_integers or {}
    findings = []
    for f in report.findings:
        entry = {
            "file": f.file,
            "line": f.line,
            "lang": f.lang,
            "rule_id": f.rule_id,
            "severity": f.severity,
            "risk_category": risk_category(f.rule_id, f.severity),
            "message": f.message,
            "critic_hint": f.critic_hint,
        }
        if (ints := lookup_map.get((f.file, f.line, f.rule_id))):
            entry["lookup_integers"] = ints
        findings.append(entry)
    from ._act_base.l0_gatekeeper import DEFAULT_ROUTER_POLICY, match_file_buckets

    unclassified_files = sorted(
        path for path in report.route.file_buckets
        if not match_file_buckets(path, DEFAULT_ROUTER_POLICY)
    )
    route = {
        "matched_buckets": list(report.route.matched_buckets),
        "escalated_by_reverse_dep": list(report.route.escalated_by_reverse_dep),
        "suggested_stages": list(report.route.suggested_stages),
        "suggested_cache_mode": report.route.suggested_cache_mode,
        "file_buckets": {k: list(v) for k, v in report.route.file_buckets.items()},
        "unclassified_files": unclassified_files,
        "suggested_invalidate_artifacts": list(report.route.suggested_invalidate_artifacts),
    }
    return {
        "handoff_version": HANDOFF_VERSION,
        "attempt_id": attempt_id,
        "baseline_id": baseline_id,
        "snapshot_id": snapshot_id,
        "workload_id": workload_id,
        "rules_version": version,
        "deadline": deadline,
        "raw_status": report.status,
        "passed": bool(report.passed),
        "block_count": int(report.block_count),
        "warn_count": int(report.warn_count),
        "coverage_errors": list(report.coverage_errors),
        "verification_id": report.verification_id,
        "policy_id": report.policy_sha256,
        "gate_id": report.gate_sha256,
        "candidate_files": sorted(candidate_files),
        "route": route,
        "findings": findings,
        "suggested_checks": list(report.suggested_checks),
        "production_complexity_increases": dict(report.production_complexity_increases),
        "added_branch_complexity": int(report.added_branch_complexity),
        "source_diagnostic": source_diagnostic,
        "summary": summarize(report, source_diagnostic=source_diagnostic),
    }


def restore_embedded_handoff(handoff: object) -> dict | None:
    if not isinstance(handoff, dict):
        return None
    route = handoff.get("route")
    if not isinstance(route, dict) or "unclassified_files" in route:
        return handoff
    # Older handoffs recorded the fallback bucket without flagging unmatched paths.
    from ._act_base import l0_gatekeeper as gate

    policy = gate.effective_policy()
    if (handoff.get("policy_id") != gate._digest(policy)
            or handoff.get("gate_id") != gate._tool_digest()):
        return None
    files = route.get("file_buckets")
    if not isinstance(files, dict) or not files:
        return None
    buckets = set()
    for path, recorded in files.items():
        direct = gate.match_file_buckets(path, policy)
        if (not direct or not isinstance(recorded, list)
                or any(not isinstance(item, str) for item in recorded)
                or not set(direct).issubset(recorded)):
            return None
        buckets.update(recorded)
    matched = route.get("matched_buckets")
    if (not isinstance(matched, list) or any(not isinstance(item, str) for item in matched)
            or set(matched) != buckets):
        return None
    return {**handoff, "route": {**route, "unclassified_files": []}}


def inspect_snapshot(
    baseline, candidate, baseline_id, candidate_id, *, repo,
    single_file_name="candidate.py", workload_id=None, handoff=False,
    attempt_id=None, version=None, deadline=None,
):
    """Use act-base's immutable Git diff entry point on the retained snapshots."""
    from ._act_base.l0_gatekeeper import run_gatekeeper

    candidate_files = (
        {single_file_name} if candidate.is_file() else set(candidates.members(candidate))
    )
    if baseline_id == candidate_id:
        if (candidates.identity(baseline) != baseline_id
                or candidates.identity(candidate) != candidate_id):
            return {"status": "input_changed"}
        summary = {"status": "no_change", "feedback": FEEDBACK["no_change"],
                   "blocks": 0, "warnings": 0, "coverage_gaps": 0}
        if not handoff:
            return summary
        return {
            "handoff_version": HANDOFF_VERSION,
            "attempt_id": attempt_id,
            "baseline_id": baseline_id,
            "snapshot_id": candidate_id,
            "workload_id": workload_id,
            "rules_version": version,
            "deadline": deadline,
            "raw_status": "NO_CHANGE",
            "passed": False,
            "block_count": 0,
            "warn_count": 0,
            "coverage_errors": [],
            "verification_id": "",
            "policy_id": "",
            "gate_id": "",
            "candidate_files": sorted(candidate_files),
            "route": {
                "matched_buckets": [],
                "escalated_by_reverse_dep": [],
                "suggested_stages": [],
                "suggested_cache_mode": "reuse_all_golden",
                "file_buckets": {},
                "unclassified_files": [],
                "suggested_invalidate_artifacts": [],
            },
            "findings": [],
            "suggested_checks": [],
            "production_complexity_increases": {},
            "added_branch_complexity": 0,
            "source_diagnostic": None,
            "summary": summary,
        }
    try:
        import_snapshots(
            repo, (("baseline", baseline, baseline_id), ("candidate", candidate, candidate_id)),
            single_file_name=single_file_name,
        )
    except SnapshotChanged:
        return {"status": "input_changed"}
    report = run_gatekeeper(repo, "refs/heads/baseline", None, {}, 12, True,
                            candidate_ref="refs/heads/candidate", workload_id=workload_id)
    source_diagnostic = _extract_syntax_diagnostic(repo, report, candidate_files)
    if handoff:
        lookup_integers = _extract_lookup_integers(repo, report)
        return build_handoff(
            report, attempt_id=attempt_id, baseline_id=baseline_id, snapshot_id=candidate_id,
            workload_id=workload_id, version=version, deadline=deadline,
            candidate_files=candidate_files, source_diagnostic=source_diagnostic,
            lookup_integers=lookup_integers,
        )
    return summarize(report, source_diagnostic=source_diagnostic)


def main():
    # The child runs only trusted code; Git never sees candidate config or hooks.
    environment = candidates.private_git_environment()
    os.environ.clear()
    os.environ.update(environment)
    baseline, candidate, baseline_id, candidate_id, version, deadline, repo, *extra = sys.argv[1:]
    options = json.loads(extra[0]) if extra else {}
    repo = Path(repo)
    cutoff = float(deadline)
    if not _git_worker.await_launch(repo.parent, cutoff):
        return
    try:
        if rules_version() != version:
            result = {"status": "version_changed"}
        else:
            result = inspect_snapshot(
                Path(baseline), Path(candidate), baseline_id, candidate_id, repo=repo,
                single_file_name=options.get("single_file_name", "candidate.py"),
                workload_id=options.get("workload_id"),
                handoff=options.get("mode") == "l1",
                attempt_id=options.get("attempt_id"),
                version=version,
                deadline=cutoff,
            )
    except (OSError, ValueError, OverflowError, RecursionError, SyntaxError,
            subprocess.SubprocessError):
        if options.get("mode") == "l1":
            result = {
                "handoff_version": HANDOFF_VERSION, "attempt_id": options["attempt_id"],
                "baseline_id": baseline_id, "snapshot_id": candidate_id,
                "workload_id": options["workload_id"], "rules_version": version,
                "deadline": cutoff, "raw_status": "INCOMPLETE", "passed": False,
                "block_count": 0, "findings": [], "coverage_errors": ["scan_failed"],
            }
        else:
            result = {"status": "waiting", "feedback": FEEDBACK["waiting"], "coverage_gaps": 1}
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
