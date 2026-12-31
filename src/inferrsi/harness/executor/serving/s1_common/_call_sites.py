import ast
from collections import Counter, defaultdict, namedtuple

Choices = namedtuple("Choices", "branches")


def _nested(value, functions):
    return isinstance(value, Choices) or isinstance(value, str) and value in functions


def merge_bindings(entry, continuing, nested):
    for name in set().union(*(local for local, _ in continuing)):
        options = tuple((guards, local.get(name, entry.get(name))) for local, guards in continuing)
        values = tuple(v for _, v in options)
        if all(v == values[0] for v in values):
            entry[name] = values[0]
        elif any(_nested(v, nested) for v in values):
            entry[name] = Choices(options)
        else:
            entry[name] = values


def callees(value, guards=()):
    if isinstance(value, Choices):
        for when, target in value.branches:
            yield from callees(target, (*guards, *when))
    else:
        yield value, guards


def operator_name(call, registration):
    name = call.get("call", "").removesuffix(".default")
    if registration and name.startswith(registration[-1]):
        return call.get("implementation") or name.removeprefix(registration[-1])
    return name


def _same_operands(left, right):
    if left.get("truncated") or right.get("truncated"):
        return None
    args, other = left.get("args", ()), right.get("args", ())
    kwargs, named = dict(left.get("kwargs", ())), dict(right.get("kwargs", ()))
    if len(args) != len(other) or kwargs.keys() != named.keys() or "**" in kwargs:
        return None
    equal = True
    values = [*args, *kwargs.values()]
    compared = [*other, *(named[k] for k in kwargs)]
    for v, w in zip(map(repr, values), map(repr, compared)):
        if "?" in v or "?" in w:
            equal = None
        elif v != w:
            return False
    return equal


def _distinct(rows, other, registration, retained_ops):
    def event_key(row):
        return tuple((k, repr(v)) for k, v in row.items() if k != "line")

    def match_key(row):
        name = operator_name(row, registration)
        if name in retained_ops:
            return name
        return name, repr((row.get("args"), row.get("kwargs")))

    left = Counter(map(event_key, other))
    kept = []
    changes = []
    for row in rows:
        token = event_key(row)
        if left[token]:
            left[token] -= 1
            if "call" in row:
                kept.append(row)
        else:
            changes.append({k: v for k, v in row.items() if not k.startswith("_")})
    unchanged = defaultdict(list)
    for call in kept:
        unchanged[match_key(call)].append(call)
    for row in changes:
        key = match_key(row)
        for call in unchanged.get(key, ()):
            match = _same_operands(row, call) if key in retained_ops else True
            if match is not False:
                guards = call.get("when", [])
                row.setdefault("unchanged_when", []).append(guards if match else [*guards, "?"])
    return changes


def _arguments(call):
    return [*call.get("args", ()), *(v for _, v in call.get("kwargs", ()))]


def uses_closure(call, nested):
    if call["call"] in nested:
        return True
    return any(_nested(v, nested) for v in _arguments(call)) or any(
        isinstance(v, Choices) for v in call.get("_bindings", {}).values()
    )


def _may_forward(call, target):
    if call.get("truncated") or "**" in dict(call.get("kwargs", ())):
        return True
    supplied, inputs = _arguments(call), _arguments(target)
    if not supplied or len(supplied) < len(inputs) or _same_operands(target, call) is False:
        return False
    if any(isinstance(v, str) and "?" in v for v in supplied):
        return True
    return all(v in supplied for v in inputs if isinstance(v, str) and "?" not in v)


def _operand_root(name):
    return name.partition(".")[0].partition("[")[0]


def _align_positions(before, after, calls, registration, retained_ops):
    def position(slot):
        return ("positional", slot[1]) if slot[0] == "posonly" else slot[:2]

    slots = {position(slot): k for k, slot in after.items()}
    renames = {k: slots.get(position(slot), "?") for k, slot in before.items()
               if k not in after or position(slot) != position(after[k])}
    if renames:
        for call in calls:
            if operator_name(call, registration) in retained_ops and any(
                isinstance(v, str) and _operand_root(v) in renames for v in _arguments(call)
            ):
                call["_syntax"] = (call["_syntax"], "rebound")
    return renames


def _aligned(call, renames):
    if not renames:
        return call

    def bind(value):
        if isinstance(value, list):
            return [value[0], *map(bind, value[1:])]
        if not isinstance(value, str):
            return value
        name = _operand_root(value)
        return renames.get(name, name) + value[len(name):]

    return dict(call, args=list(map(bind, call.get("args", ()))),
                kwargs=[(k, bind(v)) for k, v in call.get("kwargs", ())],
                when=list(map(bind, call.get("when", ()))))


def compare(before, after, params, registration, retained_ops, external):
    if external is not None:
        renames = _align_positions(*params, before, registration, retained_ops)
    changes = {"parent": _distinct(before, after, registration, retained_ops),
               "candidate": _distinct(after, before, registration, retained_ops)}
    if external is None:
        return changes
    external = [_aligned(call, renames) for call in external]
    targets = defaultdict(list)
    for row in changes["candidate"]:
        name = operator_name(row, registration)
        if name not in retained_ops:
            continue
        targets[name].append(row)
        if guards := [c["when"] for c in external if _may_forward(c, row)]:
            row["external_when"] = guards
    for row in changes["parent"]:
        matches = targets.get(operator_name(row, registration))
        if matches:
            parent = _aligned(row, renames)
            states = [_same_operands(parent, c) for c in matches]
            if True not in states:
                row["operand_match"] = None if None in states else False
    return changes


def local_call(call, owner, functions, parameters=()):
    name = call.get("call", "")
    if name in parameters:
        return None, {}
    bound = "." in owner and name.startswith(("self.", "cls."))
    if bound:
        name = owner.rpartition(".")[0] + "." + name.partition(".")[2]
    fn = functions.get(name)
    if fn is None:
        return None, {}
    bindings = call.get("_bindings", {})
    args = [bindings.get(i, arg) for i, arg in enumerate(call.get("args", ()))]
    decorators = {d.id for d in fn.decorator_list if isinstance(d, ast.Name)}
    if "classmethod" in decorators or (bound and "staticmethod" not in decorators):
        args = [call["call"].partition(".")[0], *args]
    supplied = {k: args[v[1]] for k, v in fn.parameters.items()
                if v[0] in ("posonly", "positional") and v[1] < len(args)}
    if not fn.args.vararg and len(args) > len(supplied):
        return fn, None
    for key, value in call.get("kwargs", ()):
        slot = fn.parameters.get(key)
        if not slot or slot[0] not in ("positional", "keyword"):
            if not fn.args.kwarg:
                return fn, None
        elif key in supplied:
            return fn, None
        else:
            supplied[key] = bindings.get(key, value)
    if any(k not in supplied and len(slot) == 2 and slot[0] != "args"
           for k, slot in fn.parameters.items()):
        return fn, None
    return fn, supplied


def bind_arguments(item, owner, params, functions, changed, groups):
    callee, supplied = local_call(item, owner, functions, params)
    if callee is not None and supplied is not None:
        defaults = tuple(sorted(v for k, v in callee.parameters.items()
                                if len(v) == 3 and k not in supplied))
        if any(slot[-1] is None for slot in defaults):
            item["argument_rebound"] = True
        else:
            item["default_group"] = groups.setdefault(defaults, len(groups))
    if supplied is None or changed and any(
        isinstance(v, str) and _operand_root(v) in changed for v in _arguments(item)
    ):
        item["argument_rebound"] = True
