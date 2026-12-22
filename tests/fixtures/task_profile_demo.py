"""Generate a deterministic timing fixture for the offline task profile viewer."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path


def simulated_profile():
    """Return invented intervals only. No server, inference or network calls."""
    spans, stack = [], []
    clock = 0
    rid = 0

    @contextmanager
    def event(group, component, label, kind="other", **extra):
        s = dict(
            group=group,
            component=component,
            id=f"demo-{len(spans) + 1:03d}",
            label=label,
            parent=stack[-1] if stack else None,
            kind=kind,
            start_ms=clock,
            round=section,
            **extra,
        )
        spans.append(s)
        stack.append(s["id"])
        try:
            yield
        finally:
            stack.pop()
            s["end_ms"] = clock

    def run(group, component, label, ms, kind="other", **extra):
        nonlocal clock
        with event(group, component, label, kind, **extra):
            clock += ms

    def harness(component, label, ms):
        run("Harness", component, label, ms)

    def request(arm, ms):
        nonlocal rid
        rid += 1
        run(
            "Experiment",
            "Request",
            f"请求 {rid:03d} · {arm}",
            ms,
            "request",
            request_id=f"demo-req-{rid:03d}",
            arm=arm,
        )

    def experiment(i, arm, service_start, base):
        nonlocal clock
        with event("Harness", "Executor", f"启动与评测 · {arm}"):
            clock += 1250
            run("Experiment", "Startup", "服务启动至就绪", service_start, "startup")
            for phase, label, num in (
                ("warmup", "预热", 2),
                ("quality", "精度 Benchmark", 6),
                ("performance", "性能 Benchmark", 12),
            ):
                with event("Experiment", label, label + " · " + arm, phase):
                    clock += 370
                    for n in range(num):
                        lag = (i * 67 + n * 73) % 343
                        # Deliberate tail in the second candidate.
                        if phase == "performance" and n == 6 and i == 2:
                            lag += 2020
                        if phase == "warmup":
                            lag += 550
                        request(arm, base + lag)
                        clock += 70
                    if phase == "quality":
                        harness("Evaluator", "校验输出与参考质量", 3650)
                    else:
                        clock += 260
            run("Experiment", "Shutdown", "停止并释放服务", 2900, "shutdown")
        harness("Evaluator", "核对指标与质量回执", 2150 + i * 46)
        harness("Records", "保存本次评测记录", 1030)

    for i, section in enumerate(["准备与基线", "R1", "R2", "R3", "独立终验"]):
        harness("Manager", "准备任务和预算" if i == 0 else "冻结本轮输入", 4600 if not i else 1790)
        if i == 0:
            run("Knowledge", "Catalog", "加载知识目录", 7600)
            run("Agent", "Model", "澄清目标与约束", 14200)
        elif i < 4:
            harness("Profiler", "解析性能记录", 5100 + i * 500)
            harness("Analyzer", "定位回归和主要瓶颈", 9350 - i * 535)
            with event("Harness", "Indexer", "校验策略与知识交付"):
                clock += 1380
                run("Knowledge", "Find", "搜索相关证据", 3310 - i * 170)
                run("Knowledge", "Ranking", "候选排序", 2440 - i * 95)
                # Two reads overlap so the wall-time tests exercise sibling concurrency.
                at = clock
                run("Knowledge", "Read", "读取关联材料 A", 5240 - i * 300)
                clock = at + 1180
                run("Knowledge", "Read", "并行读取关联材料 B", 5520 - i * 430)
                run("Knowledge", "Delivery", "组装已交付上下文", 1840)
                clock += 625
            run("Agent", "Model", "诊断与候选方案", [0, 33630, 29640, 23220][i])
            run("Agent", "Edit", "修改候选并自检", [0, 18820, 26160, 14340][i])
        else:
            harness("Executor", "从补丁重建累计版本", 6260)
        if i == 4:
            experiment(i, "baseline", 24820, 1870)
            experiment(i, "candidate", 25400, 1310)
        else:
            experiment(
                i,
                "baseline" if i == 0 else "candidate",
                [33920, 28930, 38340, 27540][i],
                [1840, 1650, 1490, 1320][i],
            )
        harness("Manager", "结算预算与决策", 1840)
        if i < 4:
            clock += 1200
    harness("Records", "写入最终报告", 2050)

    return {
        "task_id": "three-round-simulation",
        "label": "三轮优化 · HTTP 模拟",
        "source": "simulated",
        "formal_evidence": False,
        "eligible_for_evolver": False,
        "allowed_use": "review_only",
        "duration_ms": clock,
        "spans": spans,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(simulated_profile(), output, indent=2, ensure_ascii=False)
        output.write("\n")
