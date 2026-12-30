import operator
from time import monotonic

from .s1_common import analysis, sources

_TESTS = {
    "Eq": operator.eq, "NotEq": operator.ne, "Gt": operator.gt,
    "GtE": operator.ge, "Lt": operator.lt, "LtE": operator.le,
}


def _condition(expr, inputs):
    if isinstance(expr, int):
        return expr
    if isinstance(expr, str):
        return inputs.get(expr)
    op, *parts = expr
    values = [_condition(term, inputs) for term in parts]
    if op == "And":
        if False in values:
            return False
        return None if None in values else True
    if op == "Or":
        if any(values):
            return True
        return None if None in values else False
    if None not in values:
        if op == "Not":
            return not values[0]
        if op in _TESTS:
            return _TESTS[op](*values)
    return None


def _inputs(identity, step):
    tp, dp = identity["tp"], identity.get("dp", 1)
    values = {"tp_size": tp, "proj.tp_size": tp, "dp_size": dp}
    for name in ("parallel", "vllm_config.parallel_config"):
        values[name + ".tensor_parallel_size"] = tp
        values[name + ".data_parallel_size"] = dp
    if dp == 1:
        lengths = step["lengths"]
        rows = (sum(lengths) - len(lengths) * step.get("prefix", 0)
                if step["phase"] == "prefill" else len(lengths))
        if rows > 0:
            values.update({"rows": rows, "num_tokens": rows, "x.shape[0]": rows,
                           "hidden_states.shape[0]": rows})
    return values


def _annotate(symbols, inputs):
    for side in ("parent", "candidate"):
        calls = [call for row in symbols for call in row[side]]
        bindings = {}
        for call in calls:
            if call.get("call", "").split(".")[-1] != "direct_register_custom_op":
                continue
            kw = dict(call.get("kwargs", ()))
            args = call.get("args", []) + [None, None]
            name, target = kw.get("op_name", args[0]), kw.get("op_func", args[1])
            if (isinstance(name, dict) and isinstance(target, str) and target.isidentifier()
                    and not call.get("when")):
                key = name["literal"]
                bindings[key] = target if key not in bindings else None
        for call in calls:
            name = call.get("call", "")
            if name.startswith("torch.ops.vllm.") and (impl := bindings.get(name.split(".")[3])):
                call["implementation"] = impl
            guards = list(call.get("when", ()))
            if "predicate" in call:
                guards.append(call["predicate"])
            if guards:
                states = {False: "excluded", True: "possible", None: "unknown"}
                call["step_guards"] = [
                    states[_condition(["And", *guards], values)] for values in inputs
                ]


def describe(pair, policy, result, deadline):
    entry = (policy.get("window") or {}).get("entry")
    files = result["source_diff"] = []
    result["comparison"] = pair.binding
    paths = pair.files
    if pair.scan:
        paths = sources.scan(pair.parent, pair.candidate, deadline)
        pair.binding["path_source"] = "scan"
    inputs = [_inputs(policy["identity"], s) for s in policy["table"][:32]]
    touched = False
    if entry:
        before, after = sources.pair(pair.parent, pair.candidate, entry, deadline)
        touched = before != after
    for rel, before, after in sources.changes(pair.parent, pair.candidate, paths, deadline,
                                              exclude=(entry,)):
        if len(files) == 16:
            raise sources.Mismatch("source_limit")
        changes = analysis.diff(before or "", after or "", deadline=deadline)
        kind = "added" if before is None else "deleted" if after is None else "modified"
        row = {"file": rel, "change": kind}
        files.append(row)
        if "error" in changes:
            row["reason"] = changes["error"]
            result["gaps"].append(changes["error"])
            continue
        _annotate(changes["symbols"], inputs)
        row["symbols"] = changes["symbols"]
        if changes["truncated"]:
            row["truncated"] = True
            if "partial_source" not in result["gaps"]:
                result["gaps"].append("partial_source")
        if monotonic() >= deadline:
            raise TimeoutError
    if files and len(inputs) < len(policy["table"]):
        result["gaps"].append("step_limit")
    return touched
