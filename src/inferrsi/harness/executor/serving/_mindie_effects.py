from collections import defaultdict
from time import monotonic

from ...records import service_io as io
from . import _mindie_sources
from ._mindie_ops import (
    ROLES,
    STEP_LIMIT,
    analysis_rows,
    completed,
    request_fields,
    step_key,
    unpack,
    validate_summary,
)
from .s1_common._call_sites import operator_name

_CALLS = {
    "_overlap_replicated_mlp": "shared_expert",
    **dict.fromkeys(_mindie_sources.QUANTIZERS, "qsa_quant"),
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


def _site(path, symbol, call):
    owner, _, leaf = symbol.rpartition(".")
    name = call.get("call", "").removesuffix(".default")
    if name in ("torch_npu.npu_mm_all_reduce_base", "npu_mm_all_reduce_base"):
        if leaf == "_attention_mm_ar":
            return "attention_projection", "x"
        attention = owner.endswith("Attention") or path.rsplit("/", 1)[-1] == "attention.py"
        if attention and leaf in ("projection", "o_proj", "out_proj"):
            return "attention_projection", None
    if leaf == "_can_mix_textgr_nz" and "predicate" in call:
        return "textgr_nz", "hidden_states"
    if leaf == "_combine_textgr" and name == "_textgr_decomposed_mix":
        return "textgr_nz", "residual"
    if leaf == "_main_fused_norm_rope_eligible" and name == "qkv.is_contiguous":
        return "qsa_norm_rope", "qkv"
    if leaf == "_prepare_local_dp_input" and (
        name == "prepare_shard" or name.endswith("._prepare_local_dp_input")
    ):
        return "shared_expert", "hidden_states"
    return _CALLS.get(operator_name(call, _mindie_sources._REGISTRATION)), None


def _sites(files):
    sites = defaultdict(lambda: defaultdict(list))
    for file in files:
        for symbol in file.get("symbols", []):
            key = file["file"], symbol["symbol"]
            for side in ("parent", "candidate"):
                for call in symbol[side]:
                    kind, operand = _site(*key, call)
                    if not kind:
                        continue
                    if kind == "qsa_quant":
                        if call.get("definition") or call.get("operand_match") is False:
                            continue
                        if call.get("operand_match", True) is None:
                            call = dict(call, when=[*call.get("when", ()), "?"])
                    entries = sites[kind][key]
                    entries.append((side, call, operand))
                    if kind == "qsa_quant":
                        for when in call.get("unchanged_when", ()):
                            kept = dict(call, when=when)
                            entries.extend((s, kept, operand) for s in ("parent", "candidate"))
                        for when in call.get("external_when", ()):
                            entries.append(("parent", dict(call, when=[*when, "?"]), operand))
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


def _inputs(identity, group, call, operand=None, *, layer):
    values = {"proj.tp_size": identity["tp"], "torch.bfloat16": "bf16",
              "self.is_mtp": group["role"] != "main", "self.layer_id": layer}
    args = [operand] if operand else call.get("args", ())
    for name, port in zip(args, (group, *group.get("other_inputs", ()))):
        if not isinstance(name, str) or "?" in name:
            continue
        if shape := port["shape"]:
            values[name + ".shape[0]"] = _rows(group) if port is group else shape[0]
            values[name + ".ndim"] = len(shape)
        if port["dtype"]:
            values[name + ".dtype"] = port["dtype"]
    return values


def _projection_comms(active, communications):
    layers = {uid.removesuffix(g["op"]) for g in active for uid in g["instances"]}
    for group in communications:
        matched = {uid: c for uid, c in group["instances"].items()
                   if uid.removesuffix(group["op"]) in layers}
        if matched:
            yield dict(group, instances=matched)


def _dispatch(calls, group, identity, layer):
    states = {"parent": False, "candidate": False}
    for side, call, operand in calls:
        if states[side] is True:
            continue
        value = _guard(call, _inputs(identity, group, call, operand, layer=layer))
        if value is not False:
            states[side] = value
    return states["parent"], states["candidate"]


def _layer(uid, group):
    return int(uid.removesuffix("." + group["op"]).rsplit(".l", 1)[1])


def _instance_paths(sites, groups, identity, deadline):
    for group in groups:
        for uid, cost in group["instances"].items():
            if monotonic() >= deadline:
                raise TimeoutError
            layer = _layer(uid, group)
            paths = [_dispatch(calls, group, identity, layer) for calls in sites.values()]
            yield dict(group, instances={uid: cost}), paths


def _quant_scope(instances, allow_bound, graph):
    active, added, uncertain = [], [], []
    for one, paths in instances:
        if all(a is b and a is not None for a, b in paths):
            continue
        active.append(one)
        if any(a is True for a, _ in paths) or all(b is False for _, b in paths):
            continue
        if allow_bound and graph and one.get("producer"):
            # The cached group names the consumer input. Resolve the validated edge per instance.
            uid, = one["instances"]
            node = graph["nodes"][uid]
            port = node["inputs"][0]
            producer = uid.rsplit(":", 1)[0] + ":" + port["producer"]
            one["producer"] = (producer, port["output"]) if producer in node["data"] else None
        if all(a is False for a, _ in paths) and any(b is True for _, b in paths):
            added.append(one)
        else:
            uncertain.append(one)
    if not allow_bound:
        return active, {"reason": "unconfirmed_parent_work"}
    evidence = {}
    if bounds := _quant_costs(added, "upper_bound_us"):
        evidence.update(bounds=bounds, assumption="remove_duplicate_index_quant")
    if reference := _quant_costs(uncertain, "exposed_us"):
        evidence.update(reference=reference, reason="unconfirmed_dispatch")
    return active, evidence or {"reason": "unconfirmed_duplicate_quant"}


def _scope(kind, sites, identity, groups, index, deadline, *, graph, allow_bound):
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
    evidence = {}
    instances = _instance_paths(sites, groups, identity, deadline)
    if kind == "qsa_quant":
        active, evidence = _quant_scope(instances, allow_bound, graph)
    else:
        active = [one for one, paths in instances
                  if any(state is not False for pair in paths for state in pair)]
    if not active:
        return dict(status="excluded",
                    reason="no_dispatch_change" if kind == "qsa_quant" else "step_guard",
                    rows=sorted({r for g in groups if (r := _rows(g)) is not None}))
    if communications:
        active.extend(_projection_comms(active, communications))
    names = sorted({g["op"] for g in active})
    effect = dict(evidence, status="scope", operations=names,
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
        for (_, symbol), calls in sites.items():
            if symbol.endswith("._prepare_local_dp_input"):
                for side, call, _ in calls:
                    if side == "candidate" and "step_guards" in call:
                        effect["shard_fallback"] = call["step_guards"][index]
        if "shared_allgather" not in names:
            effect["reason"] = "missing_shared_gather"
    if kind == "qsa_norm_rope" and any(
        g["kernel"] == "split_qkv_rmsnorm_mrope_kernel" for g in active
    ):
        effect["reason"] = "already_fused"
    return effect


def _quant_costs(groups, field):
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
                    or any(first.get(k) != group.get(k) for k in (
                        "kernel", "producer", "dtype", "shape", "other_inputs",
                        "outputs", "consumer_ports"
                    ))):
                continue
            bounds[group["rank"], group["stream"]] += cost["exposed_us"]
    return [{"rank": rank, "stream": stream, field: value}
            for (rank, stream), value in sorted(bounds.items()) if io.positive_number(value)]


def _replacement(pair, symbols):
    symbol = symbols.get((pair["file"], pair["symbol"]))
    if not symbol:
        return
    names = []
    for side in ("parent", "candidate"):
        calls = [c for c in symbol[side] if c.get("call") in pair["costs_us"]]
        if len(calls) != 1 or calls[0].get("truncated") or calls[0].get("argument_rebound"):
            return
        names.append(calls[0])
    before, after = names
    args = [*before.get("args", ()), *(value for _, value in before.get("kwargs", ()))]
    if (before["call"] == after["call"]
            or not all(io.same_json(before.get(k), after.get(k))
                       for k in ("args", "kwargs", "default_group"))
            or any(not isinstance(v, (int, str)) or isinstance(v, str) and "?" in v
                   for v in args)):
        return
    return before, after


def _prices(pairs, symbols, groups, identity, baseline, deadline):
    instances = {uid: (g, c) for g in groups for uid, c in g["instances"].items()}
    priced, gaps = {}, set()
    for pair in pairs:
        calls = _replacement(pair, symbols)
        if not calls:
            if (pair["file"], pair["symbol"]) in symbols:
                gaps.add("unconfirmed_replacement")
            continue
        for uid in pair["occurrences"]:
            if monotonic() >= deadline:
                raise TimeoutError
            if uid not in instances:
                gaps.add("no_matching_operator")
                continue
            group, cost = instances[uid]
            layer = _layer(uid, group)
            if not all(_guard(c, _inputs(identity, group, c, layer=layer)) is True for c in calls):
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
    identity = policy["identity"]
    baseline = parent["kind"] == "baseline"
    steps = []
    complete = "partial_source" not in result["gaps"]
    available = analysis_rows(policy)
    timings = {step_key(r): r for r in completed(policy)}
    for index, row in enumerate(available[:STEP_LIMIT]):
        if monotonic() >= deadline:
            raise TimeoutError
        key = step_key(row)
        try:
            summary = unpack(row)
            if "groups" in summary:
                validate_summary(summary, identity, timings.get(key))
        except (KeyError, TypeError, ValueError, AttributeError, IndexError, ArithmeticError):
            summary = dict(timings.get(key, {}), groups=[], reason="invalid_operator_summary")
        groups = summary.get("groups", [])
        data = dict(request_fields(row), step=index, effects=[])
        for field in ("shape", "shape_gap", "span_ns", "ranks", "logical", "calibration", "reason"):
            if field in summary:
                data[field] = summary[field]
        if "groups" not in summary:
            data["reason"] = policy.get("operator_gap") or "missing_operator_summary"
        if summary.get("logical"):
            data["isolated_samples"] = [g["sample"] for g in groups if "sample" in g]
            data["price_gaps"] = sorted({g["gap"] for g in groups if "gap" in g})
        for kind, matches in sites.items():
            by_role = defaultdict(list)
            for group in groups:
                if group["op"] in ROLES[kind]:
                    by_role[group["role"]].append(group)
            for role, selected in (by_role or {"main": []}).items():
                effect = _scope(kind, matches, identity, selected, index, deadline,
                                graph=summary.get("graph"),
                                allow_bound=baseline and complete and not summary.get("logical"))
                data["effects"].append(dict(effect, change=kind, role=role))
        pairs = [p for p in policy.get("operator_pairs", []) if step_key(p) == key]
        if pairs and complete and not summary.get("logical"):
            data["local_changes"], data["gaps"] = _prices(
                pairs, symbols, groups, identity, baseline, deadline
            )
        if not data["effects"] and not data.get("local_changes"):
            data.setdefault("reason", "unmapped_change")
        steps.append(data)
    metrics = {}
    for metric, phase in (("ttft", "prefill"), ("tpot", "decode")):
        phases = {"decode", "verify"} if phase == "decode" else {"prefill"}
        rows = [s for s in steps if s["phase"] in phases]
        missing = len({step_key(s) for s in [*policy.get("gaps", []), *available[STEP_LIMIT:]]
                       if s["phase"] in phases})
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
