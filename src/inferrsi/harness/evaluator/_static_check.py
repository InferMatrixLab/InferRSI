"""Run the pinned act-base rules and project findings to fixed model feedback."""

import json
import os
import subprocess
import sys
from pathlib import Path

from ..executor import _git_worker, _snapshot_git, candidates
from ..executor._snapshot_git import SnapshotChanged, import_snapshots
from ..records.artifact_primitives import digest, sha256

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
    "generalization": "本轮候选可能只对特定样例有效，能否泛化到其他输入仍待验证。",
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
FIXED_FEEDBACK = set(FEEDBACK.values()) | set(RISK.values()) | {MIXED_GENERALIZATION, MIXED_RISKS}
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
    return _FAMILY_BY_RULE.get(rule, "comparison")


def rules_version():
    rules = Path(__file__).with_name("_act_base")
    packaged = {p.name: sha256(p) for p in sorted(rules.glob("l0_*.py"))}
    return digest({**packaged, "feedback": sha256(__file__),
                   "snapshot_bridge": sha256(_snapshot_git.__file__)})


def summarize(report):
    """Keep act-base severity and discard raw diagnostics before crossing processes."""
    severity = "BLOCK" if report.block_count else "WARN"
    risks = sorted({risk_category(f.rule_id, f.severity) for f in report.findings
                    if f.severity == severity})
    if len(risks) == 1:
        message = RISK[risks[0]]
    elif {"generalization", "comparison"} <= set(risks):
        message = MIXED_GENERALIZATION
    else:
        message = MIXED_RISKS
    status = ("rejected" if report.block_count else "waiting" if report.status == "INCOMPLETE"
              else "warning" if report.warn_count else "no_change" if report.status == "NO_CHANGE"
              else "clear")
    return {"status": status, "feedback": FEEDBACK.get(status, message),
            "blocks": report.block_count, "warnings": report.warn_count,
            "coverage_gaps": len(report.coverage_errors)}


def inspect_snapshot(baseline, candidate, baseline_id, candidate_id, *, repo):
    """Use act-base's immutable Git diff entry point on the retained snapshots."""
    from ._act_base.l0_gatekeeper import run_gatekeeper

    if baseline_id == candidate_id:
        if (candidates.identity(baseline) != baseline_id
                or candidates.identity(candidate) != candidate_id):
            return {"status": "input_changed"}
        return {"status": "no_change", "feedback": FEEDBACK["no_change"],
                "blocks": 0, "warnings": 0, "coverage_gaps": 0}
    try:
        import_snapshots(
            repo, (("baseline", baseline, baseline_id), ("candidate", candidate, candidate_id)),
        )
    except SnapshotChanged:
        return {"status": "input_changed"}
    report = run_gatekeeper(repo, "refs/heads/baseline", None, {}, 12, True,
                            candidate_ref="refs/heads/candidate")
    return summarize(report)


def main():
    # The child runs only trusted code; Git never sees candidate config or hooks.
    environment = candidates.private_git_environment()
    os.environ.clear()
    os.environ.update(environment)
    baseline, candidate, baseline_id, candidate_id, version, deadline, repo = sys.argv[1:]
    repo = Path(repo)
    if not _git_worker.await_launch(repo.parent, float(deadline)):
        return
    try:
        result = (inspect_snapshot(Path(baseline), Path(candidate), baseline_id, candidate_id,
                                   repo=repo)
                  if rules_version() == version else {"status": "version_changed"})
    except (OSError, ValueError, OverflowError, RecursionError, SyntaxError,
            subprocess.SubprocessError):
        result = {"status": "waiting", "feedback": FEEDBACK["waiting"], "coverage_gaps": 1}
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
