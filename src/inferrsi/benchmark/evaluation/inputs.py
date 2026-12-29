"""Validate the frozen comparison design and index deliveries by planned position."""

from ..summary import _number


def _fields(record, required, optional=()):
    if (not isinstance(record, dict) or not set(required) <= record.keys()
            or record.keys() - set(required) - set(optional)):
        raise ValueError(f"Expected fields {required} with optional {optional}")


def _name(value):
    return isinstance(value, str) and value and value == value.strip()


def _positive_int(value):
    return type(value) is int and value > 0


def _check_keys(task, arms, method):
    if method == "independent":
        if "pair_keys" in task:
            raise ValueError("Independent repeats cannot declare pair keys")
        return
    keys = task.get("pair_keys")
    if not isinstance(keys, dict) or keys.keys() != set(arms):
        raise ValueError("Paired comparisons require keys for both arms")
    for labels in keys.values():
        if (not isinstance(labels, list) or len(labels) != task["repeats"]
                or not all(map(_name, labels)) or len(set(labels)) != len(labels)):
            raise ValueError("Expected one unique pair key per planned repeat")
    if set(keys[arms[0]]) != set(keys[arms[1]]):
        raise ValueError("Both arms must declare the same pair keys within a task")


def validate_plan(plan):
    _fields(plan, ("schema", "plan_id", "arms", "tasks", "minimum_samples", "tolerance"),
            ("method",))
    if plan["schema"] != "evaluation-plan-v1" or not _name(plan["plan_id"]):
        raise ValueError("Expected a versioned evaluation plan with a fixed identity")
    arms = plan["arms"]
    if (not isinstance(arms, list) or len(arms) != 2 or not all(map(_name, arms))
            or arms[0] == arms[1]):
        raise ValueError("Expected distinct treatment and reference arms")
    method = plan.get("method", "independent")
    if method not in ("independent", "paired"):
        raise ValueError("Unknown comparison method")
    if not _positive_int(plan["minimum_samples"]) or not _number(plan["tolerance"], zero=True):
        raise ValueError("Expected a positive sample minimum and nonnegative tolerance")
    if not isinstance(plan["tasks"], list) or not plan["tasks"]:
        raise ValueError("Expected at least one task")
    repeats = {}
    for task in plan["tasks"]:
        _fields(task, ("task_ref", "repeats"), ("target", "protected_tolerance", "pair_keys"))
        ref = task["task_ref"]
        if not _name(ref) or ref in repeats or not _positive_int(task["repeats"]):
            raise ValueError("Expected unique task references and positive repeats")
        if "target" in task and not _number(task["target"]):
            raise ValueError("Target must be a positive finite benefit")
        if "protected_tolerance" in task and not _number(task["protected_tolerance"], zero=True):
            raise ValueError("Invalid protected tolerance")
        _check_keys(task, arms, method)
        repeats[ref] = task["repeats"]
    return method, repeats


def index_results(plan, results, method, repeats):
    if not isinstance(results, list):
        raise ValueError("Expected a list of assessed rounds")
    indexed, executions = {}, set()
    for row in results:
        _fields(row, ("schema", "plan_id", "task_ref", "arm", "repeat", "selection",
                      "quality", "budget", "disqualified"),
                ("execution_id", "benefit", "conditions_verified", "pair_key"))
        if row["schema"] != "evaluation-round-v1" or row["plan_id"] != plan["plan_id"]:
            raise ValueError("Expected round assessments from this plan")
        ref, arm, repeat = row["task_ref"], row["arm"], row["repeat"]
        if (not _name(ref) or ref not in repeats or arm not in plan["arms"]
                or not _positive_int(repeat) or repeat > repeats[ref]):
            raise ValueError("Round is outside the plan")
        if (row["selection"] not in ("sealed", "no_final", "unknown")
                or row["quality"] not in ("passed", "failed", "unknown")
                or row["budget"] not in ("within", "over", "unknown")
                or type(row["disqualified"]) is not bool
                or type(row.get("conditions_verified", False)) is not bool):
            raise ValueError("Invalid round assessment status")
        if row.get("benefit") is not None and not _number(row["benefit"]):
            raise ValueError("Benefit must be positive and finite or null")
        if row.get("pair_key") is not None and (method != "paired" or not _name(row["pair_key"])):
            raise ValueError("Unexpected pair key")
        execution = row.get("execution_id")
        if execution is not None and not _name(execution):
            raise ValueError("Invalid execution identity")
        key = ref, arm, repeat
        if key in indexed:
            if indexed[key] != row:
                raise ValueError("Conflicting assessments for the same position")
            continue
        if execution is not None:
            if execution in executions:
                raise ValueError("Execution reused across positions")
            executions.add(execution)
        indexed[key] = row
    return indexed
