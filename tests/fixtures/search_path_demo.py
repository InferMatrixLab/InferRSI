"""Generate a synthetic search path with no runs, measurements or model calls.

    python -m tests.fixtures.search_path_demo --out runs/search-demo
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from inferrsi.apps.workflows.campaign import create_campaign
from inferrsi.harness.records.knowledge_capture import prepare_capture, store_capture
from inferrsi.harness.records.optimization_log import record_log
from inferrsi.knowledge.atomic.delivery import assemble_context_text

CAMPAIGN = "mixed-prefill-demo"

# The names identify public skill topics. All text and revisions below are synthetic.
ADMIT = "synthetic:diagnose-vllm-admission-pressure"
PREEMPT = "synthetic:assess-serving-preemption"
BLOCKS = "synthetic:audit-vllm-kv-lifetimes"
TIER = "synthetic:kv-tier-management"
PROFILE = "synthetic:host-overhead-profiling"
HOST = "synthetic:host-overhead-optimization"
SKILLS = {
    ADMIT: ("vLLM 请求接纳", "检查长提示是否占满调度预算，单独记录等待中的解码请求。"),
    PREEMPT: ("抢占与恢复", "比较分块和抢占两种策略，核对恢复后的 token 顺序。"),
    BLOCKS: ("KV 块生命周期", "按租户、模型和完整 token 块匹配前缀，最后一个引用释放后才能回收。"),
    TIER: ("KV 分层存储", None),  # A Find hit only. No Read and no option attribution.
    PROFILE: ("主机开销分析", "区分主机提交、设备执行和日志同步，分别检查调用边界。"),
    HOST: ("主机提交优化", "合并小拷贝前先固定请求顺序，异步提交时保留缓冲区所有权。"),
}
QUERIES = [
    ("q1", "长提示如何避免挤占 Decode？", (ADMIT, PREEMPT)),
    ("q2", "重复前缀的 KV 块怎样复用？", (BLOCKS, TIER)),
    ("q3", "主机提交在哪一步等待设备？", (PROFILE, HOST)),
]


def _capture(root, cid, refs, *, query=None, parent=None):
    op = "find" if query else "read"
    items, contexts = [], []
    for ref in refs:
        title, body = SKILLS[ref]
        digest = hashlib.sha256((body or title).encode()).hexdigest()
        revision = f"sha256:{digest}"
        items.append(dict(ref=ref, revision=revision, title=title, kind="skill"))
        if op == "read":
            resource = dict(path="SKILL.md", role="core", content=body, sha256=digest)
            contexts.append(dict(ref=ref, revision=revision, resources=[resource],
                                 content_bytes=len(body.encode()), omissions=[], sources=[]))
    if query:
        request = {"query": query}
        purpose = "查找相关 Skill，仅返回标题与版本。"
    else:
        request = {"search_ref": f"knowledge/{parent}.json", "ref": refs[0],
                   "revision": items[0]["revision"]}
        purpose = "读取" + items[0]["title"] + "的示例说明。"
    document = prepare_capture(
        campaign_id=CAMPAIGN, context_id=cid, request=request, selection=None,
        items=items, contexts=contexts, omissions=[], context_omissions=[],
        context_budget={"max_bytes": 4096},
        context_bytes_used=sum(c["content_bytes"] for c in contexts),
        assembled_text=assemble_context_text(contexts), captured_by="synthetic " + op,
        retrieval={"schema_version": 1, "entrypoint": op, "display": {}},
    )
    # Keep synthetic bodies and their pinned digests stable across generations.
    document.pop("captured_at")
    _, digest = store_capture(root, document)
    return dict(context_id=cid, sha256=digest, stage="knowledge", purpose=purpose,
                used_refs=list(refs) if contexts else [],
                takeaways=[SKILLS[ref][1] for ref in refs] if contexts else [])


def _option(key, description, reason, *refs, status="tried"):
    return dict(id=key, description=description, reason=reason,
                source_refs=list(refs), status=status)


def _dimensions():
    return [
        dict(id="sched", name="请求调度", options=[
            _option("cap", "限制并发长请求数", "给短请求保留调度名额。", ADMIT),
            _option("chunk", "分块预填充穿插解码", "每个分块结束后重新检查解码队列。",
                    ADMIT, PREEMPT),
            _option("evict", "抢占正在解码的请求", "违反连续解码约束。", PREEMPT, status="pruned"),
        ]),
        dict(id="kv", name="KV 缓存", options=[
            _option("idle", "延迟回收空闲缓存块", "检查空闲块是否挤占新请求空间。", BLOCKS),
            _option("prefix", "同租户复用完整前缀块", "限定复用范围，明确块的归属。", BLOCKS),
            _option("tail", "共享未填满的尾块", "写时复制规则待验证。", BLOCKS, status="untried"),
        ]),
        dict(id="host", name="主机提交", options=[
            _option("batch", "合并元数据小拷贝", "检查合并之后的请求顺序。", PROFILE, HOST),
            _option("async", "异步提交输入缓冲区", "检查缓冲区能否安全复用。", HOST),
        ]),
    ]


def _candidate(name, why, *options):
    return dict(candidate_id=name, why=why, option_ids=list(options))


def _iterations(dimensions, bindings):
    sources = {d["id"] + "." + o["id"]: o["source_refs"]
               for d in dimensions for o in d["options"]}

    def step(n, hypothesis, rationale, candidates, chosen, outcome, reason, follow):
        refs = list(dict.fromkeys(ref for c in candidates for option in c["option_ids"]
                                  for ref in sources[option]))
        ids = list(dict.fromkeys(cid for ref in refs for cid in bindings[ref]))
        return dict(round=n, hypothesis=hypothesis, rationale=rationale, candidates=candidates,
                    context_ids=ids, knowledge_refs=refs, next_step=follow,
                    decision=dict(candidate_id=chosen, outcome=outcome, reason=reason))

    return [
        step(1, "长提示可能挤占解码预算", "对照接纳上限与分块两种策略。", [
            _candidate("S1", "限制进入队列的长请求。", "sched.cap"),
            _candidate("S2", "允许解码在预填充分块之间推进。", "sched.chunk"),
        ], "S2", "adopted", "模拟队列中，只有分块方案保留了每轮解码机会。", "检查 KV 块回收。"),
        step(2, "延迟回收能否保留可用前缀？", "模拟新旧请求争用有限缓存块。", [
            _candidate("K1", "释放引用后暂存空闲块。", "kv.idle"),
        ], "K1", "rejected", "新请求到来时没有可分配块。", "只复用已核对的完整前缀。"),
        step(3, "完整块可以按租户隔离", "相同提示可能来自不同租户。", [
            _candidate("K2", "在缓存键中加入租户和模型标识。", "kv.prefix"),
        ], "K2", "adopted", "模拟跨租户请求未命中，符合隔离规则。", "检查主机提交顺序。"),
        step(4, "小拷贝可能触发多次同步", "逐项核对合并前后的同步点。", [
            _candidate("H1", "把同批请求的元数据一起提交。", "host.batch"),
        ], "H1", "no_gain", "模拟调用链中的同步点没有变化。", "检查异步提交的缓冲区归属。"),
        step(5, "异步提交需要延长缓冲区生命周期", "模拟下一批提前写入。", [
            _candidate("H2", "让设备读取和下一批准备重叠。", "host.async"),
        ], "H2", "rolled_back", "旧请求仍在读取时缓冲区已被覆写，恢复同步提交。",
             "组合 S2 和 K2。"),
        step(6, "分块与前缀复用可以同时启用", "检查跨分块边界的请求顺序和租户隔离。", [
            _candidate("M1", "保留 S2 调度和 K2 缓存键。", "sched.chunk", "kv.prefix"),
        ], "M1", "adopted", "模拟检查保留了解码顺序和租户边界。", "留待独立实验验证。"),
    ]


def build_demo(path):
    """Build one new local manual campaign. Reusing an output directory is an error."""
    root = Path(path)
    root.mkdir(parents=True, exist_ok=False)
    create_campaign(root, CAMPAIGN, synthetic=True)
    knowledge, bindings = [], {}
    for cid, query, hits in QUERIES:
        knowledge.append(_capture(root, cid, hits, query=query))
        for ref in hits:
            if SKILLS[ref][1] is not None:
                read_id = f"read-{len(bindings) + 1}"
                knowledge.append(_capture(root, read_id, [ref], parent=cid))
                bindings[ref] = (cid, read_id)
    dimensions = _dimensions()
    complete = {"state": "complete", "missing_reason": ""}
    log = {
        "schema_version": 2, "reviewed_by_caller": True, "campaign_id": CAMPAIGN,
        "goal": {"statement": "长短请求混跑时保持解码连续，隔离不同租户的 KV 缓存",
                 "metric": "解码顺序和缓存隔离检查"},
        "knowledge": knowledge, "search_space": {**complete, "dimensions": dimensions},
        "iterations": _iterations(dimensions, bindings),
        "summary": {
            **complete, "successes": [], "failures": [],
            "lessons": ["KV 分层存储仅命中标题，未交付正文，也未用于候选。"],
            "limitations": ["合成案例，仅演示决策路径。未运行推理或测量性能。"],
        },
    }
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "log.json"
        source.write_bytes(json.dumps(log, ensure_ascii=False, indent=2).encode())
        record_log(root, source)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New campaign directory")
    print(build_demo(parser.parse_args().out))
