import operator
from time import monotonic

from ._mindie_ops import STEP_LIMIT, analysis_rows
from .s1_common import analysis, sources

_REGISTRATION = ("direct_register_custom_op", "op_name", "op_func", "torch.ops.vllm.")
QUANTIZERS = ("ascend_qsa_shared_dynamic_quant", "_qsa_shared_dynamic_quant_with_output")
_TESTS = {
    "Eq": operator.eq, "NotEq": operator.ne, "Gt": operator.gt,
    "GtE": operator.ge, "Lt": operator.lt, "LtE": operator.le,
}


def _condition(expr, inputs):
    if isinstance(expr, list) and expr[0] in ("And", "Or"):
        stop = expr[0] == "Or"
        result = not stop
        for term in expr[1:]:
            state = _condition(term, inputs)
            if state is stop:
                return stop
            if state is None:
                result = None
        return result
    value = _operand(expr, inputs)
    return None if value is None else bool(value)


def _operand(expr, inputs):
    if isinstance(expr, int):
        return expr
    if isinstance(expr, str):
        return inputs.get(expr)
    op, *parts = expr
    if op in ("And", "Or"):
        for term in parts[:-1]:
            value = _operand(term, inputs)
            if value is None or bool(value) == (op == "Or"):
                return value
        return _operand(parts[-1], inputs)
    if op == "Not":
        state = _condition(parts[0], inputs)
        return None if state is None else not state
    if op in _TESTS:
        left, right = (_operand(term, inputs) for term in parts)
        if left is not None and right is not None:
            try:
                return _TESTS[op](left, right)
            except TypeError:
                return None
    return None


def _inputs(identity, step):
    tp, dp = identity["tp"], identity.get("dp", 1)
    values = {"proj.tp_size": tp}
    for name in ("parallel", "vllm_config.parallel_config"):
        values[name + ".tensor_parallel_size"] = tp
        values[name + ".data_parallel_size"] = dp
    if dp == 1:
        lengths = step["lengths"]
        if "shape" in step:
            rows = step["shape"]["active_tokens"]
        elif step["phase"] == "prefill":
            rows = sum(lengths) - len(lengths) * step.get("prefix", 0)
        else:
            rows = len(lengths) * (1 + step.get("proposal_tokens", 0))
        if rows > 0:
            values.update({"x.shape[0]": rows, "hidden_states.shape[0]": rows})
    return values


def _annotate(symbols, inputs):
    states = {False: "excluded", True: "possible", None: "unknown"}
    for row in symbols:
        for call in row["parent"] + row["candidate"]:
            guards = list(call.get("when", ()))
            if "predicate" in call:
                guards.append(call["predicate"])
            if guards:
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
    result["step_guard_basis"] = "global_step_hypothesis"
    steps = analysis_rows(policy)
    inputs = [_inputs(policy["identity"], s) for s in steps[:STEP_LIMIT]]
    touched = False
    if entry:
        before, after = sources.pair(pair.parent, pair.candidate, entry, deadline)
        touched = before != after
    for rel, before, after in sources.changes(pair.parent, pair.candidate, paths, deadline,
                                              exclude=(entry,)):
        if len(files) == 16:
            raise sources.Mismatch("source_limit")
        callbacks = ("_prepare_local_dp_input", "_finalize_local_dp_output")
        changes = analysis.diff(before or "", after or "", deadline=deadline,
                                registration=_REGISTRATION,
                                retained_ops=QUANTIZERS if "operator_table" in policy else (),
                                callbacks=callbacks if "operator_table" in policy else ())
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
    if files and len(inputs) < len(steps):
        result["gaps"].append("step_limit")
    return touched
