"""Offline InferRSI Find microservice demo. Run with Python 3.11+ and PyYAML.

    python -B capture_cpu.py --repo <local-checkout> --out cpu.json

Compare rebuilding a title/description Corpus per request with reusing it on one
loopback worker. Six queries check ordered top-three IDs against an in-process
reference using the same ranking algorithm. This checks equivalence only.
The performance sample is 12 AB/BA pairs after separate warmup and quality calls.
post_json_median_ms is the statistics.median of timed post_json calls per arm,
including encoding, loopback, server work and response receipt. For 12 calls it
averages the two middle durations. The dashboard uses nearest-rank p50 over
whole request spans, which also include the response check.

The common monotonic clock covers InferRSI imports through temporary-store cleanup.
It excludes interpreter startup, argument parsing, and exporting the trace itself.
Span durations are inclusive wall times. Server intervals are inside the client
requests and must not be added again. The Profiler reads measured intervals from
the script as Chrome events. No device activity or external model is measured.
Only the compact trace persists. The local-only deadline governs WorkControl,
separately from span timing. Device-specific measurements and service gains are out of scope.
"""

import argparse
import hashlib
import json
import math
import sys
import tempfile
import threading
import time
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import TCPServer
from statistics import median


def main():
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New local profile file")
    args = parser.parse_args()
    src = (args.repo / "src").resolve(strict=True)
    sys.path.insert(0, str(src))
    # Disable proxy handlers for this standalone process. Use numeric loopback only.
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    # Fixed queries used only in process. The profile retains no text or responses.
    topics = (
        "profiling CPU performance",
        "benchmark measurement",
        "attention",
        "serving throughput",
        "regression audit",
        "optimization",
    )
    arms = ("baseline", "candidate")
    task = "cpu-demo"
    spans = []
    clock = time.perf_counter_ns

    @contextmanager
    def observe(parent, group, component, label, kind="other", *, api=None, **fields):
        row = dict(
            id=f"s{len(spans) + 1:03d}",
            parent=parent["id"] if parent else None,
            group=group,
            component=component,
            label=label,
            kind=kind,
            attribution="library_call" if api else "script",
            lane="server"
            if threading.current_thread() is not threading.main_thread()
            else "client",
            **fields,
        )
        if api:
            row["api"] = api
        for key in ("round", "bench_id", "request_id", "arm", "phase", "pair"):
            if parent and key in parent:
                row.setdefault(key, parent[key])
        row.setdefault("round", "R1")
        spans.append(row)
        row["start_ms"] = (clock() - t0) / 1e6 if parent else 0.0
        try:
            yield row
        finally:
            row["end_ms"] = (clock() - t0) / 1e6

    def elapsed(row):
        return row["end_ms"] - row["start_ms"]

    class LocalHTTP(HTTPServer):
        # HTTPServer's default server_bind does a reverse DNS lookup.
        server_bind = TCPServer.server_bind

        def work(self):
            while not self.done:
                self.handle_request()

    class FindHandler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if msg.get("stop"):
                self.server.done = True
                body = b"{}"
            else:
                parent = self.server.active
                assert msg["request_id"] == parent["request_id"]
                if msg["arm"] == "baseline":
                    with observe(
                        parent, "Knowledge", "Corpus", "重建语料索引", api="knowledge_find.Corpus"
                    ) as idx:
                        index = kf.Corpus(docs)
                else:
                    with observe(parent, "Experiment", "Serving", "复用预建索引") as idx:
                        index = self.server.cached
                with observe(
                    parent, "Knowledge", "Find", "检索并排序 Top 3", api="knowledge_find.find"
                ) as rank:
                    hits = kf.find(topics[msg["query"]], index, limit=3, ranking_policy=policy)[
                        "items"
                    ]
                self.server.regions = {"index": elapsed(idx), "find": elapsed(rank)}
                body = json.dumps([h["id"] for h in hits]).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def request(bench, arm, query, pair):
        number = len(timings) + 1
        req_id = f"req-{number:02d}"
        payload = {"arm": arm, "query": query, "request_id": req_id}
        with observe(
            bench,
            "Experiment",
            "Serving",
            f"{arm} · {req_id}",
            "request",
            request_id=req_id,
            arm=arm,
            pair=pair,
        ) as req:
            with observe(
                req, "Harness", "Executor", "提交 HTTP 请求并接收响应", api="executor.post_json"
            ) as call:
                server.active = call
                transport_ms, body = post_json(url, payload, timeout=10)
            actual = json.loads(body)
            if actual != oracle[query]:
                raise ValueError("Top-3 IDs differ from the reference ordering")
        req.update(transport_ms=transport_ms, exact_match=True)
        timings.append(req)
        if bench["kind"] == "performance":
            latencies[arm].append(elapsed(call))
            profiles[arm].append({"breakdown": server.regions})

    t0 = clock()
    with observe(None, "Other", "Task", "本地 CPU 检索服务实验") as root:
        with observe(root, "Other", "Runtime", "加载 InferRSI 模块"):
            import inferrsi
            from inferrsi.harness.analyzer.profile_diagnostics import rank_paired_regions
            from inferrsi.harness.evaluator import paired_statistics, profile_evidence
            from inferrsi.harness.executor import post_json
            from inferrsi.harness.indexer import resolve_frozen_ranking
            from inferrsi.harness.manager.search.work_control import WorkControl
            from inferrsi.harness.profiler import summarize
            from inferrsi.harness.records import RunStore
            from inferrsi.harness.records.atomic_json import atomic_write_json
            from inferrsi.knowledge.atomic import knowledge_find as kf
            from inferrsi.knowledge.atomic import skill_catalog as catalog
            from inferrsi.knowledge.atomic.delivery import assemble_context_text
            from inferrsi.knowledge.atomic.ranking_policy import managed_ranking_policy

            assert Path(inferrsi.__file__).resolve().is_relative_to(src)
        with tempfile.TemporaryDirectory() as tmp:
            with observe(root, "Harness", "Records", "初始化临时 RunStore", api="records.RunStore"):
                store = RunStore(Path(tmp) / "store", "demo")
            with observe(
                root,
                "Knowledge",
                "Ranking",
                "读取默认排序策略",
                api="ranking_policy.managed_ranking_policy",
            ):
                receipt = managed_ranking_policy("default").receipt()
            with observe(
                root, "Harness", "Manager", "冻结任务与工作预算", api="WorkControl.create"
            ):
                manager = WorkControl(store)
                contract = {
                    "ranking_policy": receipt,
                    "top_k": 3,
                    "quality_cases": len(topics),
                    "pairs": 12,
                    "order": "AB/BA",
                    "match": "exact ordered IDs",
                }
                plan = manager.create(
                    task,
                    contract,
                    {},
                    cap_ms=60000,
                    final_reserve_ms=5000,
                    deadline=time.time() + 90,
                )
            with observe(
                root,
                "Harness",
                "Indexer",
                "校验并恢复冻结排序策略",
                api="indexer.resolve_frozen_ranking",
            ) as frozen:
                policy = resolve_frozen_ranking(plan["contract"], managed_ranking_policy)
                frozen["policy_id"] = policy.policy_id
                frozen["policy_sha256"] = receipt["config_sha256"]
            with observe(
                root,
                "Knowledge",
                "Catalog",
                "读取本地技能元数据",
                api="skill_catalog.skill_records",
            ) as catalog_span:
                directory = kf.installed_skill_root()
                entries = catalog.skill_records(directory)
                catalog_span["documents"] = len(entries)
            with observe(root, "Knowledge", "Corpus", "构建标题与摘要语料") as prep:
                docs = [
                    kf.Document(
                        i["name"],
                        "skill",
                        "unspecified",
                        None,
                        i["name"],
                        i["description"],
                        {"title": i["name"], "summary": i["description"]},
                    )
                    for i in entries
                ]
                with observe(
                    prep, "Knowledge", "Corpus", "构建参考索引", api="knowledge_find.Corpus"
                ):
                    reference = kf.Corpus(docs)
            with observe(
                root, "Knowledge", "Ranking", "建立六组参考排序", api="knowledge_find.rank"
            ):
                oracle = []
                for topic in topics:
                    _, _, matches = kf.rank(topic, reference, ranking_policy=policy)
                    oracle.append([docs[i].identity for _, _, i, _ in matches[:3]])
                assert all(len(row) == 3 for row in oracle)
            with observe(
                root, "Knowledge", "Find", "核对排序与冻结配置", api="knowledge_find.find"
            ):
                found = kf.find(topics[0], reference, limit=3, ranking_policy=policy)
                assert found["ranking_policy"] == receipt
                assert [hit["id"] for hit in found["items"]] == oracle[0]
            with observe(
                root,
                "Knowledge",
                "Read",
                "读取首个命中技能正文",
                api="skill_catalog.skill_instructions",
            ) as read:
                name = found["items"][0]["id"]
                text = catalog.skill_instructions(directory, name)
                read["content_bytes"] = len(text.encode())
            with observe(
                root,
                "Knowledge",
                "Delivery",
                "组装技能上下文并统计字节数",
                api="delivery.assemble_context_text",
            ) as delivery:
                context = assemble_context_text(
                    [
                        {
                            "ref": "demo:" + name,
                            "revision": hashlib.sha256(text.encode()).hexdigest(),
                            "resources": [{"path": "SKILL.md", "content": text}],
                            "omissions": [],
                        }
                    ]
                )
                assert text in context
                delivery["context_bytes"] = len(context.encode())
                del context, text
            with observe(
                root, "Harness", "Manager", "登记测量与启动意图", api="WorkControl.claim + launch"
            ):
                manager.claim(
                    task,
                    plan["revision"],
                    "compare",
                    category="measure",
                    cap_ms=45000,
                    domains=("cpu-loopback",),
                    binding=contract,
                )
                manager.launch(task, "compare")
            timings = []
            latencies = {a: [] for a in arms}
            profiles = {a: [] for a in arms}
            with observe(root, "Experiment", "Benchmark", "单并发回环服务对照实验") as exp:
                with observe(exp, "Experiment", "Serving", "启动 HTTP 服务", "startup") as launch:
                    server = LocalHTTP(("127.0.0.1", 0), FindHandler)
                    server.done = False
                    url = f"http://127.0.0.1:{server.server_address[1]}/"
                    with observe(
                        launch, "Knowledge", "Corpus", "预建候选索引", api="knowledge_find.Corpus"
                    ):
                        server.cached = kf.Corpus(docs)
                    worker = threading.Thread(target=server.work, daemon=True)
                    worker.start()
                try:
                    for phase, label, count in (
                        ("warmup", "请求热身", 2),
                        ("quality", "有序 Top 3 一致性检查", len(topics)),
                        ("performance", "交替 AB/BA 性能测量", contract["pairs"]),
                    ):
                        with observe(
                            exp, "Experiment", "Benchmark", label, phase, phase=phase
                        ) as bench:
                            bench["bench_id"] = bench["id"]
                            for i in range(count):
                                for arm in arms if i % 2 == 0 else arms[::-1]:
                                    request(bench, arm, i % len(topics), i + 1)
                finally:
                    with observe(
                        exp, "Experiment", "Serving", "停止服务并释放监听端口", "shutdown"
                    ) as stop:
                        with observe(
                            stop,
                            "Harness",
                            "Executor",
                            "发送本地停止指令",
                            api="executor.post_json",
                        ):
                            post_json(url, {"stop": True}, timeout=10)
                        worker.join(timeout=10)
                        server.server_close()
                        if worker.is_alive():
                            raise RuntimeError("Shutdown not confirmed")
            with observe(
                root,
                "Harness",
                "Evaluator",
                "计算配对统计和区域耗时",
                api="evaluator.paired_statistics + profile_evidence",
            ):
                a, b = (latencies[k] for k in arms)
                stats = paired_statistics(
                    a,
                    b,
                    direction="minimize",
                    min_improvement_pct=0,
                    point_gate_passed=median(b) < median(a),
                    decides=False,
                )
                evidence = profile_evidence(*(profiles[k] for k in arms))
            with observe(root, "Other", "Trace", "转换服务端区间为 Chrome 事件"):
                events = [
                    {
                        "name": s["label"],
                        "cat": "cpu_op",
                        "ph": "X",
                        "pid": 1,
                        "tid": 1,
                        "ts": s["start_ms"] * 1000,
                        "dur": elapsed(s) * 1000,
                    }
                    for s in spans
                    if s["lane"] == "server"
                ]
                raw = json.dumps({"traceEvents": events}).encode()
            with observe(
                root, "Harness", "Profiler", "解析实测服务端事件", api="profiler.summarize"
            ):
                summary = summarize(raw)
            with observe(
                root,
                "Harness",
                "Analyzer",
                "排序候选耗时热点",
                api="profile_diagnostics.rank_paired_regions",
            ):
                order, _ = rank_paired_regions(evidence["regions"])
            with observe(
                root,
                "Harness",
                "Records",
                "写入并回读本地统计报告",
                api="records.atomic_write_json",
            ):
                report = {
                    "requests": len(timings),
                    "quality_exact": 2 * len(topics),
                    "pairs": stats["pairs"],
                    "server_event_count": len(events),
                    "profile_groups": len(summary["operators"]),
                    "region_order": order,
                    "post_json_median_ms": {
                        arm: median(values) for arm, values in latencies.items()
                    },
                }
                output = Path(tmp) / "report.json"
                atomic_write_json(output, report)
                retained = json.loads(output.read_bytes())
                assert retained == report and stats["status"] == "available"
            with observe(
                root, "Harness", "Manager", "结算测量与核验回执", api="WorkControl.settle + read"
            ):
                manager.settle(
                    task,
                    "compare",
                    retained,
                    actual_ms=math.ceil(elapsed(exp)),
                    cleanup_verified=not worker.is_alive() and server.fileno() < 0,
                )
                op = manager.read(task)["operations"]["compare"]
                assert op["status"] == "settled" and op["receipt"] == report

    result = dict(
        task_id=task,
        label="CPU 演示 · 本地技能检索",
        source="measured",
        duration_ms=root["end_ms"],
        spans=spans,
        summary=report,
        clock="perf_counter_ns",
        scope="local_demo",
        allowed_use="review_only",
        eligible_for_evolver=False,
        formal_evidence=False,
        note="脚本实测 API 边界及本地服务。服务端区间嵌套在请求内，非硬件采样。",
    )
    lookup = {s["id"]: s for s in spans}
    assert len(lookup) == len(spans)
    for s in spans:
        parent = lookup[s["parent"]] if s["parent"] else root
        assert parent["start_ms"] <= s["start_ms"] < s["end_ms"] <= parent["end_ms"]
    assert len(timings) == len({s["request_id"] for s in timings}) == 40
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, allow_nan=False, indent=2)
        output.write("\n")
    print(len(spans), root["end_ms"], report)


if __name__ == "__main__":
    main()
