"""Compact per-step MindIE evidence. Only the preparation worker sees SDK objects."""

import re

from ...records import service_io as io
from .s1_common import sources

# Match the operation within a layer, never an arbitrary substring of a kernel name.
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
_MAX_BYTES = io.JSON_SIZE_LIMIT // 4
STEP_LIMIT = 32


def step_key(row):
    return row["phase"], tuple(row["lengths"]), row.get("prefix", 0)


def _cost(receipt, node):
    if receipt is not None:
        data = {k: v for k in ("duration_us", "exposed_us", "compute_ops", "hbm_total_bytes",
                               "link_bytes")
                if io.finite_number(v := getattr(receipt, k, None)) and v >= 0}
        if "duration_us" in data:
            return dict(data, source="evaluated_origin")
    if node is not None and io.positive_number(node.duration_ns):
        return dict(duration_us=node.duration_ns / 1000, source="explain_map")
    return {"source": "physical_plan"}


def summarize(step, row):
    """Group equal layouts, keeping each physical occurrence and its own charge."""
    result = {k: row[k] for k in ("phase", "lengths", "prefix")}
    groups = {}
    ranks = getattr(getattr(step, "physical_plan", None), "kernels_by_rank", ())
    if not ranks:
        return dict(result, groups=[], reason="missing_physical_plan")
    receipts = {r.occurrence_key: r for r in getattr(
        getattr(step, "evaluated_origin", None), "kernels", ())}
    nodes = {n.node_id: n for n in getattr(getattr(step, "explain_map", None), "nodes", ())
             if n.stage == "physical_kernel"}
    seen = set()
    for rank, kernels in ranks:
        consumers = {k.occurrence_key: k for k in kernels
                     if k.occurrence_key[-1].endswith((".qkv", ".index_wq"))}
        for kernel in kernels:
            key = kernel.occurrence_key
            device, stage, index, name = key
            match = _LAYER.fullmatch(name)
            if not match or match[2] not in _OPERATIONS or key in seen or rank != device:
                continue
            seen.add(key)
            role, op = (match[1] or "main.").rstrip("."), match[2]
            uid = f"r{rank}:s{stage}:i{index}:{name}"
            node = nodes.get(uid)
            symbol = getattr(node, "kernel_symbol", "") or kernel.abi_binding.aclnn_symbol
            layout = kernel.inputs[0] if kernel.inputs else None
            shape = tuple(layout.physical_shape) if layout else ()
            dtype = getattr(layout.dtype, "value", layout.dtype) if layout else ""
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
            group = groups.setdefault(layout_key, dict(fields, instances={}))
            group["instances"][uid] = _cost(receipts.get(key), node)
    return dict(result, groups=list(groups.values()))


def retain(table, summary):
    """Reserve room for the original step table and the surrounding service record."""
    if len(table) >= STEP_LIMIT:
        return
    if sources.receipt_bytes([*table, summary]) > _MAX_BYTES:
        summary = dict(summary, groups=summary["groups"].copy(), reason="operator_summary_limit")
        while sources.receipt_bytes([*table, summary]) > _MAX_BYTES:
            if not summary["groups"]:
                return
            del summary["groups"][len(summary["groups"]) // 2:]
    table.append(summary)


def validate(policy):
    """Validate optional operator evidence independently of the six-field cost rows."""
    if "operator_table" not in policy and "operator_pairs" not in policy:
        return
    if (not isinstance(policy.get("operator_table"), list)
            or not isinstance(policy.get("operator_pairs", []), list)):
        raise ValueError("Invalid MindIE operator evidence")
    steps = {step_key(row) for row in policy["table"]}
    seen = set()
    for summary in policy.get("operator_table", []):
        key = step_key(summary)
        if (key in seen or key not in steps or type(key[2]) is not int
                or any(type(n) is not int for n in key[1])
                or not isinstance(summary["groups"], list)):
            raise ValueError("Unbound or duplicate MindIE operator step")
        seen.add(key)
        ids = set()
        for group in summary["groups"]:
            if (type(group["rank"]) is not int or group["rank"] < 0
                    or type(group["stream"]) is not int
                    or not isinstance(group["kernel"], str) or not isinstance(group["shape"], list)
                    or not isinstance(group["dtype"], str)
                    or not all(type(n) is int and n >= 0 for n in group["shape"])
                    or not group["instances"]):
                raise ValueError("Invalid MindIE kernel layout")
            for uid, cost in group["instances"].items():
                rank, stage, index, name = uid.split(":", 3)
                match = _LAYER.fullmatch(name)
                if (uid in ids or rank != f"r{group['rank']}" or not re.fullmatch(r"s\d+", stage)
                        or not re.fullmatch(r"i\d+", index) or not match
                        or (match[1] or "main.").rstrip(".") != group["role"]
                        or match[2] != group["op"] or group["op"] not in _OPERATIONS
                        or cost.get("source") not in ("physical_plan", "evaluated_origin",
                                                      "explain_map")
                        or any(not io.finite_number(v) or v < 0
                               for k, v in cost.items() if k != "source")
                        or cost.get("exposed_us", 0) > cost.get("duration_us", 0) + 1e-6):
                    raise ValueError("Invalid MindIE operator occurrence")
                ids.add(uid)

    steps.update(step_key(s) for s in policy.get("deferred", {}).get("steps", []))
    steps.update(step_key(s) for s in policy.get("gaps", []))
    for pair in policy.get("operator_pairs", []):
        prices = pair["costs_us"]
        if (step_key(pair) not in steps or type(pair["serial"]) is not bool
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
