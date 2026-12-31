"""Map parent-relative call sites to frozen MindIE occurrences, without importing a model."""

from collections import defaultdict
from time import monotonic

from ...records import service_io as io
from . import _mindie_sources
from ._mindie_ops import ROLES, STEP_LIMIT, step_key

_CALLS = {
    "npu_mm_all_reduce_base": "attention_projection",
    "_overlap_replicated_mlp": "shared_expert",
    "ascend_qsa_shared_dynamic_quant": "qsa_quant",
    "_qsa_shared_dynamic_quant_with_output": "qsa_quant",
    "split_qkv_rmsnorm_mrope": "qsa_norm_rope",
    "split_qkv_rmsnorm_mrope_npu": "qsa_norm_rope",
    "_textgr_decomposed_mix": "textgr_nz",
}
_NEEDS = {
    "attention_projection": ["projection_dispatch", "contiguous_copy", "communication_overlap"],
    "shared_expert": ["local_mlp_work", "removed_gather", "multistream_overlap"],
    "qsa_quant": ["quant_dispatch", "quant_parameters", "consumer_compatibility"],
    "qsa_norm_rope": ["layout", "fusion_dispatch"],
    "textgr_nz": ["graph_dispatch", "nz_prepack", "nz_residency"],
}


def _sites(files):
    sites = defaultdict(list)
    for file in files:
        for symbol in file.get("symbols", []):
            leaf = symbol["symbol"].rsplit(".", 1)[-1]
            for side in ("parent", "candidate"):
                for call in symbol[side]:
                    name = call.get("call", "").rsplit(".", 1)[-1]
                    kind = _CALLS.get(name)
                    if leaf == "_can_mix_textgr_nz" and "predicate" in call:
                        kind = "textgr_nz"
                    if leaf == "_main_fused_norm_rope_eligible" and name == "is_contiguous":
                        kind = "qsa_norm_rope"
                    if leaf == "_prepare_local_dp_input" and name == "prepare_shard":
                        kind = "shared_expert"
                    if kind:
                        sites[kind].append((side, call))
    return sites


def _guard(call, inputs):
    tests = list(call.get("when", ()))
    if "predicate" in call:
        tests.append(call["predicate"])
    return _mindie_sources._condition(["And", *tests], inputs)


def _rows(group):
    shape = group["shape"]
    if len(shape) >= 2:
        return shape[-2] if group["op"].endswith(".hc_gate_mix") else shape[0]


def _inputs(identity, group):
    # A physical input can be sharded or padded, even for a single global request.
    shape = group["shape"]
    values = {"proj.tp_size": identity["tp"]}
    if (rows := _rows(group)) is not None:
        for name in ("x", "hidden_states", "qkv", "residual"):
            values[name + ".shape[0]"] = rows
            values[name + ".ndim"] = len(shape)
    if dtype := group["dtype"]:
        values.update({"x.dtype": dtype, "qkv.dtype": dtype, "hidden_states.dtype": dtype,
                       "torch.bfloat16": "bf16"})
    return values


def _scope(kind, sites, identity, groups, index, *, allow_bound):
    if kind == "attention_projection" and identity["tp"] != 2:
        return {"status": "excluded", "reason": "requires_tp2"}
    if not groups:
        return {"status": "unknown", "reason": "no_matching_operator"}
    communications = []
    if kind == "attention_projection":
        projections = ("o_proj", "gdn_o")
        communications = [g for g in groups if g["op"] not in projections]
        groups = [g for g in groups if g["op"] in projections]
        if not groups:
            return {"status": "unknown", "reason": "missing_projection"}
    active, candidate = [], []
    fallback = None
    for side, call in sites:
        if (side == "candidate" and call.get("call") == "prepare_shard"
                and "step_guards" in call):
            fallback = call["step_guards"][index]
    for group in groups:
        inputs = _inputs(identity, group)
        if any(side == "candidate" and _guard(call, inputs) is not False for side, call in sites):
            candidate.append(group)
            active.append(group)
        elif any(side == "parent" and _guard(call, inputs) is not False for side, call in sites):
            active.append(group)
    if not active:
        return dict(status="excluded", reason="step_guard",
                    rows=sorted({r for g in groups if (r := _rows(g)) is not None}))
    if communications:
        layers = {uid.removesuffix(g["op"]) for g in active for uid in g["instances"]}
        for g in communications:
            matched = {uid: c for uid, c in g["instances"].items()
                       if uid.removesuffix(g["op"]) in layers}
            if matched:
                active.append(dict(g, instances=matched))
    names = sorted({g["op"] for g in active})
    effect = dict(status="scope", operations=names,
                  instances=sum(len(g["instances"]) for g in active),
                  rows=sorted({r for g in active if (r := _rows(g)) is not None}),
                  ranks=sorted({g["rank"] for g in active}),
                  streams=sorted({g["stream"] for g in active}),
                  needs=_NEEDS[kind])
    if kind == "attention_projection" and not any(n.startswith("attn_allreduce") for n in names):
        effect["reason"] = "missing_allreduce"
    if kind in ("attention_projection", "shared_expert"):
        traffic = [c.get("link_bytes") for g in active for c in g["instances"].values()]
        if None not in traffic and io.positive_number(total := sum(traffic)):
            effect["reference_link_bytes"] = total
    if kind == "shared_expert":
        if fallback:
            effect["shard_fallback"] = fallback
        if "shared_allgather" not in names:
            effect["reason"] = "missing_shared_gather"
    if kind == "qsa_norm_rope" and any(
        g["kernel"] == "split_qkv_rmsnorm_mrope_kernel" for g in active
    ):
        effect["reason"] = "already_fused"
    if kind == "qsa_quant" and candidate:
        if not allow_bound:
            effect["reason"] = "unconfirmed_parent_work"
        elif bounds := _quant_bounds(candidate):
            effect.update(bounds=bounds, assumption="remove_duplicate_index_quant")
        else:
            effect["reason"] = "unconfirmed_duplicate_quant"
    return effect


def _quant_bounds(groups):
    """Only the second quantization of the same input could disappear."""
    inputs = {}
    for group in groups:
        if group["op"] != "qkv_quant":
            continue
        for uid in group["instances"]:
            inputs[uid.removesuffix(".qkv_quant")] = group
    bounds = defaultdict(float)
    for group in groups:
        if group["op"] != "index_wq_quant" or not group.get("producer"):
            continue
        for uid, cost in group["instances"].items():
            first = inputs.get(uid.removesuffix(".index_wq_quant"))
            if (not first or not cost.get("exposed_us") or not group["kernel"]
                    or not group["shape"] or not group["dtype"]
                    or not group.get("outputs") or not group.get("consumer_ports")
                    or any(first.get(k) != group[k] for k in (
                        "kernel", "producer", "dtype", "shape", "outputs", "consumer_ports"
                    ))):
                continue
            bounds[group["rank"], group["stream"]] += cost["exposed_us"]
    return [dict(rank=rank, stream=stream, upper_bound_us=value)
            for (rank, stream), value in sorted(bounds.items()) if io.positive_number(value)]


def _replacement(pair, symbols):
    """A reviewed one-for-one substitution must apply to both sides of this very site."""
    symbol = symbols.get((pair["file"], pair["symbol"]))
    if not symbol:
        return
    names = []
    for side in ("parent", "candidate"):
        calls = [c for c in symbol[side] if c.get("call") in pair["costs_us"]]
        if len(calls) != 1 or calls[0].get("truncated"):
            return
        names.append(calls[0])
    before, after = names
    args = [*before.get("args", ()), *(value for _, value in before.get("kwargs", ()))]
    if (before["call"] == after["call"] or before.get("args") != after.get("args")
            or before.get("kwargs") != after.get("kwargs")
            or any(not isinstance(v, (int, str)) or isinstance(v, str) and "?" in v
                   for v in args)):
        return
    return before, after


def _prices(pairs, symbols, groups, identity, baseline):
    instances = {uid: (g, c) for g in groups for uid, c in g["instances"].items()}
    priced, gaps = {}, set()
    for pair in pairs:
        calls = _replacement(pair, symbols)
        if not calls:
            if (pair["file"], pair["symbol"]) in symbols:
                gaps.add("unconfirmed_replacement")
            continue
        for uid in pair["occurrences"]:
            if uid not in instances:
                gaps.add("no_matching_operator")
                continue
            group, cost = instances[uid]
            if not all(_guard(c, _inputs(identity, group)) is True for c in calls):
                gaps.add("unconfirmed_dispatch")
                continue
            old, new = (pair["costs_us"][c["call"]] for c in calls)
            if new == "sdk":
                gaps.add("missing_candidate_cost")
                continue
            if old == "sdk" and not baseline:
                gaps.add("missing_parent_cost")
                continue
            if old == "sdk":
                old = cost.get("duration_us")
            if not old:
                gaps.add("missing_operator_cost")
                continue
            price = (group["rank"], group["stream"], group["role"], old, new, pair["serial"])
            if uid in priced and priced[uid] != price:
                gaps.add("conflicting_operator_cost")
                priced[uid] = None
            else:
                priced[uid] = price
    totals = defaultdict(list)
    for uid, price in priced.items():
        if price is None:
            continue
        rank, stream, role, old, new, serial = price
        totals[rank, stream, role, "" if serial else uid].append((uid, old, new))
    changes = []
    for (rank, stream, role, occurrence), values in totals.items():
        old = sum(v[1] for v in values)
        new = sum(v[2] for v in values)
        if not (io.positive_number(old) and io.positive_number(new)
                and io.finite_number(new / old)):
            gaps.add("invalid_operator_cost")
            continue
        changes.append(dict(rank=rank, stream=stream, role=role, serial=not occurrence,
                            count=len(values), occurrences=[v[0] for v in values],
                            parent_us=old, candidate_us=new, saved_us=old - new,
                            relative_change=new / old - 1))
    return changes, sorted(gaps)


def describe(policy, result, parent, deadline):
    files = result["source_diff"]
    sites = _sites(files)
    symbols = {(f["file"], s["symbol"]): s for f in files for s in f.get("symbols", [])}
    table = {step_key(s): s for s in policy["operator_table"]}
    identity = policy["identity"]
    baseline = parent["kind"] == "baseline"
    steps = []
    complete = "partial_source" not in result["gaps"]
    for index, row in enumerate(policy["table"][:STEP_LIMIT]):
        if monotonic() >= deadline:
            raise TimeoutError
        key = step_key(row)
        summary = table.get(key, {"groups": [], "reason": policy.get("operator_gap")
                                  or "missing_operator_summary"})
        groups = summary["groups"]
        data = dict(step=index, phase=row["phase"], lengths=row["lengths"],
                    prefix=row.get("prefix", 0), effects=[])
        if "calibration" in row:
            data["calibration"] = row["calibration"]
        if "reason" in summary:
            data["reason"] = summary["reason"]
        for kind, matches in sites.items():
            by_role = defaultdict(list)
            for group in groups:
                if group["op"] in ROLES[kind]:
                    by_role[group["role"]].append(group)
            for role, selected in (by_role or {"main": []}).items():
                effect = _scope(kind, matches, identity, selected, index,
                                allow_bound=baseline and complete)
                data["effects"].append(dict(effect, change=kind, role=role))
        pairs = [p for p in policy.get("operator_pairs", []) if step_key(p) == key]
        if pairs and complete:
            data["local_changes"], data["gaps"] = _prices(
                pairs, symbols, groups, identity, baseline
            )
        if not data["effects"] and not data.get("local_changes"):
            data.setdefault("reason", "unmapped_change")
        steps.append(data)
    metrics = {}
    for metric, phase in (("ttft", "prefill"), ("tpot", "decode")):
        rows = [s for s in steps if s["phase"] == phase]
        missing = sum(s["phase"] == phase for s in policy.get("gaps", []))
        missing += sum(s["phase"] == phase for s in policy["table"][STEP_LIMIT:])
        metrics[metric] = dict(steps=len(rows), missing_steps=missing,
                               scoped_steps=sum(any(e["status"] == "scope" for e in s["effects"])
                                                for s in rows),
                               upper_bound_steps=sum(any("bounds" in e for e in s["effects"])
                                                     for s in rows),
                               priced_steps=sum(bool(s.get("local_changes")) for s in rows),
                               advice="unknown", reason="missing_request_timeline" if rows
                               else "missing_" + phase)
    result["operator_steps"] = steps
    result["metric_coverage"] = metrics
