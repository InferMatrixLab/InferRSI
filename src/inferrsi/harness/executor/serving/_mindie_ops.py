import base64
import json
import re
import zlib
from graphlib import TopologicalSorter

from ...records import service_io as io

ROLES = {
    "attention_projection": {"o_proj", "gdn_o", "attn_allreduce", "attn_allreduce.max",
                             "attn_allreduce.sum", "sp_post_attn_reduce_scatter"},
    "shared_expert": {"shared.gate_up", "shared.swiglu", "shared.down", "shared_allgather"},
    "qsa_quant": {"qkv_quant", "index_wq_quant"},
    "qsa_norm_rope": {"q_norm", "k_norm", "rope"},
    "textgr_nz": {f"{part}.{op}" for part in ("attention", "ffn")
                  for op in ("hc_down_inject", "hc_up", "hc_gate_mix")},
}
_OPERATIONS = set.union(*ROLES.values())
_LAYER = re.compile(r"((?:draft\w*|mtp)\.)?s\d+\.l\d+\.(.+)")
_RESOURCES = ("compute_ops", "vector_ops", "hbm_read_bytes", "hbm_write_bytes",
              "link_bytes", "host_dma_bytes")
_MAX_BYTES = io.JSON_SIZE_LIMIT // 4
STEP_LIMIT = 32
STEP_ERRORS = {
    "vector_native_abi_unavailable", "affine_device_abi_unavailable",
    "logical_obligation_bijection_mismatch", "unmodeled_operator_mechanism",
    "speculative_tokens_exceed_companion_limit", "request_prompt_exceeds_max_model_len",
}
# Availability errors from the SDK's optional draft lookup.
DRAFT_GAPS = {
    "catalog_draft_missing", "catalog_draft_mode_missing", "catalog_draft_mode_unavailable",
}


def step_key(row):
    key = row["phase"], tuple(row["lengths"]), row.get("prefix", 0)
    if key[0] == "verify":
        return (*key, row["proposal_tokens"], row.get("accepted_tokens"))
    return key


def request_fields(row):
    phase, lengths, prefix, *verify = step_key(row)
    if (phase not in ("prefill", "decode", "verify") or not lengths
            or any(type(n) is not int or n <= 0 for n in lengths)
            or type(prefix) is not int or prefix < 0
            or phase == "prefill" and prefix >= max(lengths)):
        raise ValueError("Invalid MindIE step shape")
    result = dict(phase=phase, lengths=list(lengths), prefix=prefix)
    if verify:
        proposal, accepted = verify
        if (prefix or type(proposal) is not int or proposal < 1
                or "accepted_tokens" in row and (
                    type(accepted) is not int or not 0 <= accepted <= proposal)):
            raise ValueError("Invalid MindIE verification")
        result["proposal_tokens"] = proposal
        if accepted is not None:
            result["accepted_tokens"] = accepted
    elif "proposal_tokens" in row or "accepted_tokens" in row:
        raise ValueError("Expected a verification step")
    return result


def representatives(steps):
    """Spend a limited preparation budget on distinct requested contexts first."""
    unique = {step_key(request_fields(s)): s for s in steps}
    chunks = sorted((k for k in unique if k[0] == "prefill" and len(k[1]) == 1),
                    key=lambda k: k[2])
    priority = [k for k in unique if k[0] == "verify"][:1]
    if chunks:
        widest = max(k[1][0] - k[2] for k in chunks)
        full = [k for k in chunks if k[1][0] - k[2] == widest]
        tails = [k for k in chunks if k[1][0] - k[2] < widest and k[2]]
        if tails:
            priority.insert(0, min(tails, key=lambda k: k[1][0] - k[2]))
        if len(full) > 1:
            priority.extend([full[0], full[(len(full) - 1) // 2], full[-1]])
    return {k: unique[k] for k in [*priority, *unique]}


def completed(policy):
    return [*policy.get("table", ()), *policy.get("verification", ())]


def analysis_rows(policy):
    rows = {step_key(r): r for r in completed(policy)}
    summaries = {step_key(s): s for s in policy.get("operator_table", [])}
    for key, summary in summaries.items():
        rows[key] = {**rows.get(key, {}), **summary}
    if len(rows) > STEP_LIMIT:
        return [rows[k] for k in summaries] + [r for k, r in rows.items() if k not in summaries]
    return list(rows.values())


def resolved_shape(step):
    # SDK per_rank arrays index DP replicas, not TP peers.
    result = {k: getattr(step, k) for k in (
        "active_tokens", "padded_tokens", "capture_mode", "capture_bucket", "verify_width",
    )}
    for key in ("per_rank_valid_tokens", "per_rank_allocated_tokens", "per_rank_capture_buckets"):
        result[key] = list(getattr(step, key))
    result["requests"] = [
        dict(context=v.context, q_len=v.q_len, prefix_tokens=v.prefix_tokens,
             semantic_phase=v.semantic_phase, execution_mode=v.execution_mode, samples=v.samples,
             draft_prepare=v.draft_prepare, draft_verify=v.draft_verify,
             proposal_tokens=v.draft_proposal_tokens,
             accepted_tokens=v.draft_accepted_tokens if v.draft_acceptance_resolved else None,
             advanced_tokens=v.draft_advanced_tokens if v.draft_acceptance_resolved else None)
        for v in step.request_views
    ]
    return result


def _uid(key):
    replica, stage, die, name = key
    return f"r{replica}:s{stage}:i{die}:{name}"


def _port(port):
    return dict(name=port.port_name, dtype=port.dtype, format=port.storage_format,
                shape=list(port.physical_shape), logical_shape=list(port.logical_shape),
                producer=port.producer_op_id, output=port.producer_port_name,
                producer_rank=port.producer_rank, scale=port.scale_plane,
                scale_shape=list(port.scale_shape), scale_dtype=port.scale_dtype)


def _check_interval(node, span, duration_us, exposed_us):
    # The SDK rounds the two endpoints independently to nanoseconds.
    start, end = node["start_ns"], node["end_ns"]
    duration, exposed = node["duration_ns"], node["exposed_ns"]
    if (any(type(t) is not int for t in (start, end, duration, exposed, span))
            or not 0 <= start <= end <= span or duration != end - start
            or not 0 <= exposed <= duration
            or not io.finite_number(duration_us) or not io.finite_number(exposed_us)
            or duration_us < 0 or not 0 <= exposed_us <= duration_us + 1e-6
            or abs(duration_us * 1000 - duration) > 1 or abs(exposed_us * 1000 - exposed) > 1):
        raise ValueError("Inconsistent MindIE kernel interval")


def _physical(kernel, receipt, span):
    key = kernel.occurrence_key
    node = dict(stream=kernel.stream_id, capture=kernel.capture_mode,
                symbol=kernel.abi_binding.aclnn_symbol,
                kernel=receipt.implementation_id or receipt.aclnn_symbol,
                origins=list(kernel.source_logical_ids),
                inputs=[_port(p) for p in kernel.input_ports],
                outputs=[_port(p) for p in kernel.output_ports],
                data=[_uid((*key[:3], d)) for d in kernel.data_deps],
                control=[_uid((*key[:3], d)) for d in kernel.control_deps])
    if kernel.hccl_group.present:
        group = kernel.hccl_group.value
        node["comm_group"] = dict(id=group.group_id, ranks=list(group.ranks),
                                  transport=group.transport)
    if kernel.stream_overlap.present:
        overlap = kernel.stream_overlap.value
        node["overlap"] = dict(domain=overlap.stream_domain, group=overlap.overlap_group_id,
                               aic=list(overlap.aic_core_partition),
                               aiv=list(overlap.aiv_core_partition))
    for field in ("start_ns", "end_ns", "duration_ns", "host_submit_ns", "descriptor_issue_ns",
                  "exposed_ns", *_RESOURCES):
        node[field] = getattr(receipt, field)
    _check_interval(node, span, receipt.duration_us, receipt.exposed_us)
    if hasattr(receipt, "start_us") and (
            not io.finite_number(receipt.start_us) or receipt.start_us < 0
            or abs(receipt.start_us * 1000 - receipt.start_ns) > 1):
        raise ValueError("Inconsistent MindIE kernel start")
    if receipt.issued_work.present:
        node["cube_flops"] = receipt.issued_work.value.total_aic_flops
    else:
        node["gap"] = "missing_issued_work"
    return node


def _timeline(step, ranks, receipts):
    nodes = {_uid(k.occurrence_key): _physical(k, receipts[k.occurrence_key], step.span_ns)
             for rank, kernels in ranks for k in kernels}
    sync = []
    for edge in step.evaluated_origin.stream_sync_edges:
        sync.append(dict(kind=edge.sync_kind, src=_uid(edge.src_occurrence_key),
                         dst=_uid(edge.dst_occurrence_key), src_ns=edge.src_ts_ns,
                         dst_ns=edge.dst_ts_ns))
    buffers = {}
    for buffer in getattr(step.physical_plan, "persistent_buffers", ()):
        buffers.setdefault(str(buffer.rank), {})[buffer.buffer_id] = buffer.layout.dtype
    graph = dict(nodes=nodes, sync=sync, buffers=buffers)
    if replay_parent(graph, record_waits=True) != step.span_ns:
        raise ValueError("MindIE parent span mismatch")
    return graph


def replay_parent(graph, *, record_waits=False):
    """Replay arrivals using the residual waits observed on this parent only."""
    ends, streams, arrivals = {}, {}, {}
    nodes = graph["nodes"]
    for edge in graph["sync"]:
        src, dst = edge["src"], edge["dst"]
        if (type(edge["src_ns"]) is not int or type(edge["dst_ns"]) is not int
                or not 0 <= edge["src_ns"] <= edge["dst_ns"] <= nodes[dst]["start_ns"]
                or src == dst
                or not nodes[src]["start_ns"] <= edge["src_ns"] <= nodes[src]["end_ns"]):
            raise ValueError("Invalid MindIE synchronization")
        arrivals[dst] = max(arrivals.get(dst, 0), edge["dst_ns"])
    for uid, node in sorted(nodes.items(), key=lambda item: item[1]["start_ns"]):
        stream = uid.split(":", 3)[2], node["stream"]
        ready = max(streams.get(stream, 0), arrivals.get(uid, 0),
                    *(ends[d] for d in node["data"] + node["control"]))
        if record_waits:
            node["wait_ns"] = node["start_ns"] - ready
        start = ready + node["wait_ns"]
        end = start + node["duration_ns"]
        if node["wait_ns"] < 0 or start != node["start_ns"] or end != node["end_ns"]:
            raise ValueError("Invalid MindIE kernel timing")
        streams[stream] = ends[uid] = end
    return max(ends.values())


def _cost(receipt, node):
    if receipt is not None:
        data = {k: v for k in ("duration_us", "exposed_us", "hbm_total_bytes", *_RESOURCES)
                if io.finite_number(v := getattr(receipt, k, None)) and v >= 0}
        if "duration_us" in data:
            return dict(data, source="evaluated_origin")
    if node is not None and io.positive_number(node.duration_ns):
        return dict(duration_us=node.duration_ns / 1000, source="explain_map")
    return {"source": "physical_plan"}


def _layout(tensor):
    return tuple(tensor.physical_shape), getattr(tensor.dtype, "value", tensor.dtype)


def summarize(step, row):
    result = request_fields(row)
    groups = {}
    ranks = getattr(getattr(step, "physical_plan", None), "kernels_by_rank", ())
    if type(getattr(step, "span_ns", None)) is int:
        result.update(span_ns=step.span_ns, ranks=[rank for rank, _ in ranks])
    if not ranks:
        return dict(result, groups=[], reason="missing_physical_plan")
    measured = getattr(getattr(step, "evaluated_origin", None), "kernels", ())
    receipts = {r.occurrence_key: r for r in measured}
    if len(receipts) != len(measured):
        return dict(result, groups=[], reason="inconsistent_parent_graph")
    if "span_ns" in result:
        try:
            result["graph"] = _timeline(step, ranks, receipts)
        except (AttributeError, KeyError):
            return dict(result, groups=[], reason="incomplete_parent_graph")
        except (TypeError, ValueError):
            return dict(result, groups=[], reason="inconsistent_parent_graph")
    elif any(hasattr(r, field) for r in measured
             for field in ("start_ns", "end_ns", "duration_ns", "exposed_ns")):
        return dict(result, groups=[], reason="incomplete_parent_graph")
    nodes = {n.node_id: n for n in getattr(getattr(step, "explain_map", None), "nodes", ())
             if n.stage == "physical_kernel"}
    seen = set()
    for rank, kernels in ranks:
        consumers = {k.occurrence_key: k for k in kernels
                     if k.occurrence_key[-1].endswith((".qkv", ".index_wq"))}
        for kernel in kernels:
            key = kernel.occurrence_key
            _, _, die, name = key
            match = _LAYER.fullmatch(name)
            if not match or match[2] not in _OPERATIONS or key in seen or rank != die:
                continue
            seen.add(key)
            role, op = (match[1] or "main.").rstrip("."), match[2]
            uid = _uid(key)
            node = nodes.get(uid)
            symbol = getattr(node, "kernel_symbol", "") or kernel.abi_binding.aclnn_symbol
            shape, dtype = _layout(kernel.inputs[0]) if kernel.inputs else ((), "")
            extra = tuple(map(_layout, kernel.inputs[1:]))
            prefix = name[:-len(op)]
            origin = [s.removeprefix(prefix) for s in kernel.source_logical_ids]
            fields = dict(role=role, rank=rank, op=op, kernel=symbol, stream=kernel.stream_id,
                          shape=list(shape), dtype=dtype, origins=origin)
            if op in ROLES["qsa_quant"]:
                port = next(iter(kernel.input_ports), None)
                if port and port.producer_op_id.startswith(prefix):
                    fields["producer"] = [port.producer_op_id.removeprefix(prefix), port.port_name]
                fields["outputs"] = [t.dtype.value for t in kernel.outputs]
                consumer = consumers.get((*key[:3], name.removesuffix("_quant")))
                if consumer:
                    fields["consumer_ports"] = [p.port_name for p in consumer.input_ports
                                                if p.producer_op_id == name]
            layout_key = tuple((k, tuple(v) if isinstance(v, list) else v)
                               for k, v in fields.items())
            group = groups.setdefault((layout_key, extra), dict(fields, instances={}))
            if extra and not group["instances"]:
                group["other_inputs"] = [dict(shape=list(s), dtype=d) for s, d in extra]
            group["instances"][uid] = _cost(receipts.get(key), node)
    return dict(result, groups=list(groups.values()))


def logical_summary(sim, graph, row):
    """Keep SSA dependencies and one isolated sample per local role and layout."""
    case = graph.deployment.as_case()
    groups, nodes = {}, {}
    for rank, operators in graph.nodes_by_rank:
        for op in operators:
            prefix = f"r{rank}:s{op.stage}:logical:"
            uid = prefix + op.op_id
            inputs = [dict(name=t.name, shape=list(t.shape), dtype=t.dtype)
                      for t in op.logical_inputs]
            outputs = [dict(name=t.name, shape=list(t.shape), dtype=t.dtype)
                       for t in op.logical_outputs]
            nodes[uid] = dict(family=op.semantic_kind, role=op.role, stream=op.stream,
                              inputs=inputs, outputs=outputs, producers=list(op.input_producers),
                              data=[prefix + d for d in op.data_deps],
                              control=[prefix + d for d in op.control_deps])
            match = _LAYER.fullmatch(op.op_id)
            if not match or match[2] not in _OPERATIONS:
                continue
            role, name = (match[1] or "main.").rstrip("."), match[2]
            key = (rank, role, name, op.stream, op.semantic_kind, op.quant_role,
                   op.logical_inputs, op.logical_outputs)
            if key not in groups:
                first = inputs[0] if inputs else dict(shape=[], dtype="")
                group = dict(rank=rank, role=role, op=name, kernel="", stream=op.stream,
                             shape=first["shape"], dtype=first["dtype"], other_inputs=inputs[1:],
                             instances={})
                groups[key] = group
                try:
                    price = sim.operator_costs(case, (op,), replica=rank)
                    ms = price["operator_sum_ms"]
                    if io.positive_number(ms):
                        group["sample"] = dict(uid=uid, source="operator_costs",
                                               isolated_us=1000 * ms)
                    else:
                        group["gap"] = "invalid_isolated_price"
                except sim.ModelingError as exc:
                    group["gap"] = ("unmodeled_operator_mechanism" if str(exc).startswith(
                        "unmodeled_operator_mechanism:") else "isolated_price_unavailable")
                except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError):
                    group["gap"] = "isolated_price_unavailable"
            groups[key]["instances"][uid] = {"source": "logical_graph"}
    return dict(row, groups=list(groups.values()), graph=dict(nodes=nodes), logical=True,
                ranks=[rank for rank, _ in graph.nodes_by_rank])


# Compress repeated layer layouts and occurrence names as one complete graph per step.
def pack(summary):
    payload = json.dumps([request_fields(summary), summary["groups"], summary["graph"]],
                         allow_nan=False, separators=(",", ":")).encode()
    if len(payload) > io.JSON_SIZE_LIMIT:
        return _trim(summary)
    result = dict(summary, evidence=base64.b64encode(zlib.compress(payload)).decode())
    del result["graph"], result["groups"]
    return result


def unpack(summary):
    if "evidence" not in summary:
        return summary
    reader = zlib.decompressobj()
    try:
        data = reader.decompress(base64.b64decode(summary["evidence"], validate=True),
                                 io.JSON_SIZE_LIMIT)
        if not reader.eof or reader.unused_data or "groups" in summary or "graph" in summary:
            raise ValueError("Invalid MindIE operator payload")
        request, groups, graph = json.loads(data)
        if not io.same_json(request, request_fields(summary)):
            raise ValueError("Mismatched MindIE graph step")
        io.no_fingerprints([groups, graph])
    except (zlib.error, RecursionError) as exc:
        raise ValueError("Invalid MindIE operator payload") from exc
    return dict(summary, groups=groups, graph=graph)


def _trim(summary):
    return {**{k: v for k, v in summary.items() if k not in ("graph", "groups", "evidence")},
            "groups": [], "reason": "operator_summary_limit"}


def retain(table, summary, used):
    if len(table) >= STEP_LIMIT:
        return used
    size = io.receipt_bytes([summary])
    if used + size > _MAX_BYTES:
        summary = _trim(summary)
        size = io.receipt_bytes([summary])
        if used + size > _MAX_BYTES:
            return used
    table.append(summary)
    return used + size


def retain_steps(summaries):
    table, used = [], 0
    for summary in summaries:
        used = retain(table, summary, used)
    return table


def trim_receipt(record, *policies):
    """Drop whole steps in reverse priority order and report whether the record fits."""
    for policy in policies:
        if not policy.get("operator_table"):
            continue
        if io.receipt_bytes(record) <= io.JSON_SIZE_LIMIT:
            return True
        policy["operator_gap"] = "operator_summary_limit"
        excess = io.receipt_bytes(record) - io.JSON_SIZE_LIMIT
        while excess > 0 and policy["operator_table"]:
            excess -= io.receipt_bytes(policy["operator_table"].pop())
    return io.receipt_bytes(record) <= io.JSON_SIZE_LIMIT


def _valid_layout(layout):
    return (isinstance(layout["dtype"], str) and isinstance(layout["shape"], list)
            and all(type(n) is int and n >= 0 for n in layout["shape"]))


def _valid_cost(cost, row, *, legacy):
    source = cost.get("source")
    if source == "physical_plan":
        return len(cost) == 1
    span_us = row["span_ns"] / 1000 if row["phase"] == "verify" else row["ms"] * 1000
    if not io.finite_number(cost.get("duration_us")) or cost["duration_us"] > span_us + 0.001:
        return False
    if source == "explain_map":
        return len(cost) == 2 and cost["duration_us"] > 0
    if legacy and cost.keys() - {"source", "duration_us", "exposed_us", "compute_ops",
                                "hbm_total_bytes", "link_bytes"}:
        return False
    return (source == "evaluated_origin"
            and all(io.finite_number(v) and v >= 0 for k, v in cost.items() if k != "source")
            and cost.get("exposed_us", 0) <= cost["duration_us"] + 1e-6)


def validate_shape(summary, identity):
    shape = summary["shape"]
    phase, lengths, prefix, *verify = step_key(summary)
    dp = identity.get("dp", 1)
    width = shape["verify_width"]
    if (type(width) is not int or width < 1 or phase == "prefill" and width != 1
            or verify and width != verify[0] + 1
            or not isinstance(shape["capture_mode"], str)
            or len(shape["requests"]) != len(lengths)):
        raise ValueError("Invalid MindIE resolved shape")
    rows = []
    for n, view in zip(lengths, shape["requests"]):
        hit = min(n - 1 if phase == "prefill" else n, prefix)
        rows.append(n - hit if phase == "prefill" else width)
        expected = dict(context=hit if phase == "prefill" else n,
                        q_len=1 if phase == "decode" else rows[-1],
                        semantic_phase=phase, execution_mode=phase, samples=True,
                        prefix_tokens=hit, proposal_tokens=width - 1,
                        accepted_tokens=verify[1] if verify else None)
        accepted = expected["accepted_tokens"]
        expected["advanced_tokens"] = accepted + 1 if accepted is not None else None
        if (not io.same_json({k: view[k] for k in expected}, expected)
                or type(view["draft_prepare"]) is not bool
                or view["draft_verify"] is not (width > 1)):
            raise ValueError("Inconsistent MindIE request semantics")
    valid = shape["per_rank_valid_tokens"]
    allocated = shape["per_rank_allocated_tokens"]
    buckets = shape["per_rank_capture_buckets"]
    if (len(valid) != dp or len(allocated) != dp or len(buckets) != dp
            or not io.same_json(valid, [sum(rows[i::dp]) for i in range(dp)])
            or any(type(n) is not int or n < 0 for n in (
                *allocated, *buckets, shape["active_tokens"], shape["padded_tokens"],
                shape["capture_bucket"]))
            or any(a < v for a, v in zip(allocated, valid))
            or shape["active_tokens"] != sum(valid) or shape["padded_tokens"] < sum(allocated)):
        raise ValueError("Invalid MindIE rank rows")


def _validate_ports(graph, uid, node, rank, logical):
    prefix = uid.rsplit(":", 1)[0] + ":"
    if logical:
        used = set()
        for index, producer, output in node["producers"]:
            if (type(index) is not int or not 0 <= index < len(node["inputs"])
                    or index in used or node["inputs"][index]["name"] != output):
                raise ValueError("Invalid MindIE logical input binding")
            used.add(index)
            _check_output(graph, node, prefix + producer, output, node["inputs"][index])
        return
    for port in node["inputs"] + node["outputs"]:
        if type(port["producer_rank"]) is not int or port["producer_rank"] not in (-1, rank):
            raise ValueError("Invalid MindIE producer rank")
    for port in node["inputs"]:
        producer = port["producer"]
        if producer == "" and port["producer_rank"] == -1:  # Implicit ABI operand
            continue
        if prefix + producer in graph["nodes"]:
            _check_output(graph, node, prefix + producer, port["output"], port)
        elif "buffers" in graph:
            if graph["buffers"].get(str(rank), {}).get(producer) != port["dtype"]:
                raise ValueError("Invalid MindIE buffer")
        elif not producer.startswith(f"r{rank}:"):  # Older receipts omit the buffer catalog.
            raise ValueError("Missing MindIE producer")


def _check_output(graph, node, producer, output, port):
    # A view can change the shape. The SDK binds by output name and dtype.
    if producer not in node["data"] or not output:
        raise ValueError("Missing MindIE producer dependency")
    matches = [p["dtype"] for p in graph["nodes"][producer]["outputs"] if p["name"] == output]
    if matches != [port["dtype"]]:
        raise ValueError("Invalid MindIE producer port")


def _location(rank, tp, logical):
    if logical:
        return f"r{rank}", "logical"
    return f"r{rank // tp}", f"i{rank}"


def _validate_graph(summary, identity):
    graph = summary["graph"]
    logical = summary.get("logical", False)
    nodes = graph["nodes"]
    ranks = summary["ranks"]
    tp = 1 if logical else identity["tp"]
    world_size = tp * identity.get("dp", 1)
    if (not nodes or not isinstance(ranks, list) or len(ranks) != len(set(ranks))
            or any(type(r) is not int or not 0 <= r < world_size for r in ranks)):
        raise ValueError("Invalid MindIE graph ranks")
    ids = {_location(r, tp, logical): r for r in ranks}
    represented = set()
    for uid, node in nodes.items():
        replica, stage, die, name = uid.split(":", 3)
        rank = ids.get((replica, die))
        deps = node["data"] + node["control"]
        if (rank is None or not re.fullmatch(r"s\d+", stage) or not name
                or type(node["stream"]) is not (str if logical else int)
                or not all(_valid_layout(p) for p in node["inputs"] + node["outputs"])
                or not all(d in nodes and d.startswith(f"{replica}:{stage}:{die}:") for d in deps)):
            raise ValueError("Invalid MindIE graph node")
        represented.add(rank)
        _validate_ports(graph, uid, node, rank, logical)
        if logical:
            if any(k in node for k in ("duration_us", "duration_ns", "ms")):
                raise ValueError("Unexpected logical duration")
            continue
        times = ("start_ns", "duration_ns", "end_ns", "exposed_ns", "host_submit_ns",
                 "descriptor_issue_ns", "wait_ns")
        resources = (*_RESOURCES, "cube_flops") if "cube_flops" in node else _RESOURCES
        if (any(type(node[k]) is not int or node[k] < 0 for k in times)
                or any(not io.finite_number(node[k]) or node[k] < 0 for k in resources)):
            raise ValueError("Invalid MindIE graph resources")
    if represented != set(ranks):
        raise ValueError("Unrepresented MindIE graph rank")
    if logical:
        TopologicalSorter({uid: n["data"] + n["control"] for uid, n in nodes.items()}).prepare()
    elif replay_parent(graph) != summary["span_ns"]:
        raise ValueError("MindIE parent span mismatch")


def _matches_node(group, uid, cost, summary):
    graph = summary["graph"]
    node = graph["nodes"][uid]
    inputs = [group, *group.get("other_inputs", [])] if group["shape"] or group["dtype"] else []
    if (node["stream"] != group["stream"] or len(inputs) != len(node["inputs"])
            or any(g["shape"] != p["shape"] or g["dtype"] != p["dtype"]
                   for g, p in zip(inputs, node["inputs"]))):
        return False
    if summary.get("logical"):
        return True
    if (cost["source"] != "evaluated_origin"
            or node.get("symbol", group["kernel"]) != group["kernel"]):
        return False
    _check_interval(node, summary["span_ns"], cost["duration_us"], cost["exposed_us"])
    if any(cost[field] != node[field] for field in _RESOURCES):
        return False
    if cost["hbm_total_bytes"] != node["hbm_read_bytes"] + node["hbm_write_bytes"]:
        return False
    name = uid.split(":", 3)[-1]
    prefix = name.removesuffix(group["op"])
    if group["origins"] != [o.removeprefix(prefix) for o in node["origins"]]:
        return False
    if group["op"] in ROLES["qsa_quant"]:
        if not node["inputs"]:
            return False
        port = node["inputs"][0]
        producer = port["producer"]
        if group.get("producer") != ([producer.removeprefix(prefix), port["name"]]
                                     if producer.startswith(prefix) else None):
            return False
        if group["outputs"] != [p["dtype"] for p in node["outputs"]]:
            return False
        consumer = graph["nodes"].get(uid.removesuffix("_quant"))
        if consumer or "consumer_ports" in group:
            return bool(consumer) and group["consumer_ports"] == [
                p["name"] for p in consumer["inputs"] if p["producer"] == name]
    return True


def validate_rows(policy, requested=None):
    if not all(isinstance(policy.get(k, []), list) for k in ("table", "verification", "gaps")):
        raise ValueError("Invalid MindIE step records")
    timings = completed(policy)
    if any({"logical", "graph", "groups", "evidence", "shape"} & r.keys() for r in timings):
        raise ValueError("Unexpected operator evidence in MindIE timing row")
    for row in policy.get("table", []):
        if (row["phase"] not in ("prefill", "decode") or not io.positive_number(row["ms"])
                or {"proposal_tokens", "accepted_tokens"} & row.keys()
                or not row["lengths"] or any(type(n) is not int or n < 1 for n in row["lengths"])
                or type(row["prefix"]) is not int or row["prefix"] < 0):
            raise ValueError("Invalid MindIE cost table")
    for row in policy.get("verification", []):
        if (request_fields(row)["phase"] != "verify" or "ms" in row
                or type(row["span_ns"]) is not int or row["span_ns"] <= 0):
            raise ValueError("Invalid MindIE verification span")
    gaps = policy.get("gaps", [])
    keys = {step_key(row) for row in timings}
    deferred = policy.get("deferred", {}).get("steps", [])
    if len(keys) != len(timings) or any(step_key(step) in keys for step in deferred):
        raise ValueError("Duplicate MindIE timing")
    for gap in gaps:
        key = step_key(request_fields(gap))
        if key in keys or "ms" in gap or "span_ns" in gap or not gap.get("reason"):
            raise ValueError("Conflicting MindIE step gap")
        keys.add(key)
    if requested is not None and not keys.issubset(step_key(r) for r in requested):
        raise ValueError("Unrequested MindIE step")


def validate_summary(summary, identity, row):
    """Check one unpacked summary against its independent timing, including on history reads."""
    logical = summary.get("logical", False)
    if type(logical) is not bool or logical != (row is None):
        raise ValueError("Unbound MindIE operator step")
    world_size = identity["tp"] * identity.get("dp", 1)
    if "shape" in summary:
        validate_shape(summary, identity)
    legacy = "graph" not in summary
    if not legacy:
        _validate_graph(summary, identity)
    elif summary["groups"] and (
            logical or "span_ns" in summary or "ranks" in summary
            or summary.get("reason") not in (None, "operator_summary_limit")):
        raise ValueError("Missing MindIE parent graph")
    if "span_ns" in summary:
        span = summary["span_ns"]
        if (type(span) is not int or span <= 0 or (span != row["span_ns"]
                if row["phase"] == "verify" else span / 1e6 != row["ms"])):
            raise ValueError("Inconsistent MindIE parent span")
    ids = set()
    for group in summary["groups"]:
        if (type(group["rank"]) is not int or not 0 <= group["rank"] < world_size
                or type(group["stream"]) is not (str if logical else int)
                or not isinstance(group["kernel"], str) or not _valid_layout(group)
                or not isinstance(group.get("other_inputs", []), list)
                or not all(map(_valid_layout, group.get("other_inputs", [])))
                or not group["instances"]):
            raise ValueError("Invalid MindIE kernel layout")
        if "sample" in group:
            sample = group["sample"]
            if (not logical or sample["uid"] not in group["instances"]
                    or sample["source"] != "operator_costs"
                    or not io.positive_number(sample["isolated_us"])):
                raise ValueError("Invalid MindIE isolated price")
        for field in ("producer", "outputs", "consumer_ports"):
            if field not in group:
                continue
            values = group[field]
            if (not isinstance(values, list) or field == "producer" and len(values) != 2
                    or not all(isinstance(v, str) and v for v in values)):
                raise ValueError("Invalid MindIE operator port")
        locations = {_location(group["rank"], identity["tp"], logical)}
        if legacy:
            # Legacy groups used the leading component as the rank.
            locations.add((f"r{group['rank']}", "i0"))
        for uid, cost in group["instances"].items():
            replica, stage, die, name = uid.split(":", 3)
            match = _LAYER.fullmatch(name)
            if (uid in ids or (replica, die) not in locations
                    or not re.fullmatch(r"s\d+", stage) or not match
                    or (match[1] or "main.").rstrip(".") != group["role"]
                    or match[2] != group["op"] or group["op"] not in _OPERATIONS
                    or (cost != {"source": "logical_graph"} if logical
                        else not _valid_cost(cost, row, legacy=legacy))
                    or not legacy and not _matches_node(group, uid, cost, summary)):
                raise ValueError("Invalid MindIE operator occurrence")
            ids.add(uid)


def validate(policy, requested=None):
    validate_rows(policy, requested)
    if "operator_table" not in policy and "operator_pairs" not in policy:
        return
    operators = policy.get("operator_table")
    if (not isinstance(operators, list) or len(operators) > STEP_LIMIT
            or io.receipt_bytes(operators) > _MAX_BYTES):
        raise ValueError("Invalid MindIE operator evidence")
    steps = {step_key(row): row for row in completed(policy)}
    gaps = {step_key(request_fields(row)): row for row in policy.get("gaps", [])}
    identity = policy["identity"]
    seen = set()
    for entry in operators:
        summary = unpack(entry)
        key = step_key(request_fields(summary))
        logical = summary.get("logical", False)
        if (key in seen or not isinstance(summary["groups"], list)
                or "ms" in summary or key not in (gaps if logical else steps)):
            raise ValueError("Unbound or duplicate MindIE operator step")
        if logical:
            reason = gaps[key]["reason"]
            draft_gap = key[0] == "verify" and reason in DRAFT_GAPS
            if ("span_ns" in summary or not (reason in STEP_ERRORS or draft_gap)
                    or summary.get("reason") not in (
                        reason, "unsupported_plan", "operator_summary_limit")):
                raise ValueError("Invalid MindIE logical step gap")
        validate_summary(summary, identity, steps.get(key))
        seen.add(key)

    deferred = {step_key(s) for s in policy.get("deferred", {}).get("steps", [])}
    validate_pairs(policy.get("operator_pairs", []), steps.keys() | gaps.keys() | deferred)


def validate_pairs(pairs, steps):
    if not isinstance(pairs, list):
        raise ValueError("Invalid MindIE operator evidence")
    for pair in pairs:
        key = step_key(request_fields(pair))
        prices = pair["costs_us"]
        if (key not in steps or type(key[2]) is not int or any(type(n) is not int for n in key[1])
                or type(pair["serial"]) is not bool
                or not all(isinstance(pair[k], str) and pair[k]
                           for k in ("file", "symbol", "source"))
                or not isinstance(prices, dict) or len(prices) != 2
                or not all(isinstance(name, str) and name and name != "?"
                           and (price == "sdk" or io.positive_number(price))
                           for name, price in prices.items())
                or all(v == "sdk" for v in prices.values())
                or not isinstance(pair["occurrences"], list) or not pair["occurrences"]
                or not all(isinstance(uid, str) and uid for uid in pair["occurrences"])):
            raise ValueError("Invalid MindIE operator comparison")
