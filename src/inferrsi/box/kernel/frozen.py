"""Prove direct local calls without relying on enumeration of a frozen heap."""

from __future__ import annotations

import ast
import dis
import gc
import inspect
import sys
from collections import ChainMap, Counter
from dataclasses import dataclass
from itertools import chain
from types import CodeType, ModuleType

from ..protocol import BoxError
from .journal import MISSING
from .syntax import _ordinary_imports, reject

# One reference in the identity index and one from getrefcount's argument.
_MEASUREMENT_REFS = {(3, 10): 2, (3, 11): 2, (3, 12): 2, (3, 13): 2, (3, 14): 2}


def _scope(body):
    pending = list(body)
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, ast.FunctionDef):
            pending.append(node.args)
            if node.returns:
                pending.append(node.returns)
        else:
            pending.extend(ast.iter_child_nodes(node))


def _imports(nodes):
    for node in nodes:
        for alias in _ordinary_imports(node):
            module = sys.modules.get(alias.source)
            if type(module) is ModuleType:
                yield alias.local, vars(module).get(alias.member) if alias.member else module


def _check_uses(nodes, names, namespace):
    calls = {node.func: node for node in nodes if isinstance(node, ast.Call)}
    for use in nodes:
        if isinstance(use, ast.Name):
            if use.id in names and use not in calls:
                reject("local helper may escape a direct call")
            value = namespace.get(use.id)
        elif isinstance(use, ast.Attribute) and isinstance(use.value, ast.Name):
            owner = namespace.get(use.value.id)
            value = vars(owner).get(use.attr) if type(owner) is ModuleType else None
        else:
            continue
        if any(value is fn for fn in (locals, eval, exec, inspect.currentframe, sys._getframe)):
            reject("local helper frame may escape")
        if value is vars and (
            use not in calls or not any(not isinstance(arg, ast.Starred) for arg in calls[use].args)
        ):
            reject("local helper frame may escape")


def _check_layout(node, canonical, live, namespace, enclosing=()):
    if (
        canonical.co_flags
        & (inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR)
        or live.co_cellvars != canonical.co_cellvars
        or live.co_freevars != canonical.co_freevars
    ):
        reject("unverified synchronous helper layout")
    nodes = list(_scope(node.body))
    helpers = [item for item in nodes if isinstance(item, ast.FunctionDef)]
    local = set(canonical.co_varnames + canonical.co_cellvars)
    names = {helper.name for helper in helpers}
    if (
        len(names) != len(helpers)
        or any(helper.decorator_list for helper in helpers)
        or not names <= local
    ):
        reject("local helper has no unique direct binding")
    visible = names | set(enclosing).intersection(canonical.co_freevars)
    if visible or enclosing:
        scope = ChainMap(dict(_imports(nodes)), dict.fromkeys(local), namespace)
        _check_uses(nodes, visible, scope)
    variants = []
    for root in (canonical, live):
        children = [item for item in root.co_consts if isinstance(item, CodeType)]
        # A previous edit can shift the source lines of an unchanged function.
        by_path = {item.co_name: item for item in children}
        if len(children) != len(helpers) or by_path.keys() != names:
            reject("cannot map local helper to compiled code")
        variants.append(by_path)
        if not children:
            continue
        instructions = [op for op in dis.get_instructions(root) if op.opname != "EXTENDED_ARG"]
        for i, op in enumerate(instructions):
            if op.opname != "LOAD_CONST" or not isinstance(op.argval, CodeType):
                continue
            free = op.argval.co_freevars
            if free:
                slots = instructions[i - len(free) - 1 : i - 1]
                if (
                    instructions[i - 1].opname != "BUILD_TUPLE"
                    or instructions[i - 1].arg != len(free)
                    or tuple(ins.argval for ins in slots) != free
                    or any(
                        ins.opname not in {"LOAD_CLOSURE", "LOAD_FAST", "LOAD_FAST_BORROW"}
                        for ins in slots
                    )
                    or not set(free) <= set(root.co_cellvars + root.co_freevars)
                ):
                    reject("local helper cell slots do not match its free variables")
    for helper in helpers:
        _check_layout(helper, variants[0][helper.name], variants[1][helper.name], scope, visible)


@dataclass(frozen=True)
class FrozenCapture:
    name: str
    binding: object
    compiled: object
    before: tuple
    after: tuple
    parent_live: bool
    prepared_live: bool

    @classmethod
    def prepare(cls, module, name, compiled, parent, candidate, imports):
        binding = module.bindings[name]
        before = binding.canonical_code, binding.live_code
        after = compiled.canonical, compiled.live
        namespace = ChainMap(binding.function.__globals__, binding.function.__builtins__)
        _check_layout(parent, *before, namespace)
        _check_layout(candidate, *after, namespace.new_child(imports))
        # A lazy registration activates its enrolled witnesses before applying the edit.
        prepared_live = binding.function.__code__ is binding.live_code
        parent_live = prepared_live or (
            not module.instrumented and name in module.registered_bindings
        )
        return cls(name, binding, compiled, before, after, parent_live, prepared_live)


def prepare(module, plan, edits, body):
    imports = dict(_imports(body))
    try:
        return tuple(
            FrozenCapture.prepare(module, name, plan.codes[name], before, after, imports)
            for name, (before, after) in edits.items()
        )
    except BoxError:
        # An enumerable heap can still migrate helpers outside the direct-call subset.
        if plan.enumerated_helpers:
            return ()
        raise


def plan_edges(plan):
    for rev in plan.reversals:
        yield id(rev), id(rev.code)
        if rev.before is not None:
            yield id(rev), id(rev.before)
    for capture in plan.captures.values():
        for codes in (capture.previous, capture.candidate):
            for code in codes:
                yield id(codes), id(code)
    for compiled in plan.additions.values():
        for pair in compiled.construction_nested:
            yield id(pair), id(pair[1])


def _add(code, objects, counts):
    key = id(code)
    counts[key] += 1
    if key in objects:
        return
    objects[key] = code
    constants = code.co_consts
    if any(isinstance(x, CodeType) for x in constants):
        counts[id(constants)] += 1
        if id(constants) not in objects:
            objects[id(constants)] = constants
            for child in constants:
                if isinstance(child, CodeType):
                    _add(child, objects, counts)


def _index(entries):
    return {(id(w.slot.owner), w.slot.name): w for w in entries if w.slot is not None}


def _write(writes, owner, attr, expected, fail):
    write = writes.get((id(owner), attr))
    if write is None:
        fail("frozen helper journal is incomplete")
    if (
        getattr(write.read, "__self__", None) is not write.slot
        or getattr(write.write, "__self__", None) is not write.slot
        or write.after is not expected
    ):
        fail("frozen helper journal slot changed")
    return write


def _journal_edges(proof, writes, inverse, objects, counts, fail):
    binding = proof.binding
    slots = (
        (binding.function, "__code__", int(proof.parent_live), 1),
        (binding, "canonical_code", 0, 0),
        (binding, "live_code", 1, 1),
    )
    reverted = 0
    for owner, name, old, new in slots:
        write = _write(writes, owner, name, proof.after[new], fail)
        if write.before is not proof.before[old]:
            fail("frozen helper journal slot changed")
        _add(write.before, objects, counts)
        _add(write.after, objects, counts)
        reverse = inverse.get(id(write.slot))
        if reverse is not None:
            if reverse.before is not write.after or reverse.after is not write.before:
                fail("frozen helper inverse slot changed")
            _add(reverse.before, objects, counts)
            _add(reverse.after, objects, counts)
            reverted += 1
    if reverted not in (0, 3):
        fail("frozen helper journal is incomplete")
    return reverted


def _history(stack, journal, changes, fail):
    pending = {id(change): change for change in changes}
    records = []
    removed = set()
    for entry in stack:
        writes = _index(entry.undo)
        for change in entry.changes:
            pending.pop(id(change), None)
            records.append((change, writes))
            for name in change.plan.removals:
                write = _write(writes, change.module.bindings, name, MISSING, fail)
                removed.add(id(write.before))
    # Inverse writes from an uninstall share their slot with the original entry.
    inverse = {id(w.slot): w for w in journal or ()} if not pending else {}
    current = _index(journal) if journal is not None and pending else None
    records.extend((change, current) for change in pending.values())
    return records, removed, inverse, current


def _prior_edges(change, writes, parents, objects, counts, fail):
    """Account for the active parent installed before the heap was frozen."""
    plan = change.plan
    for name, compiled in chain(plan.codes.items(), plan.additions.items()):
        proof = parents.get(id(compiled.live))
        if proof is None:
            continue
        binding = proof.binding
        if name != proof.name or compiled.canonical is not proof.before[0]:
            fail("parent plan slot changed")
        for code in proof.before:
            _add(code, objects, counts)
        slots = [(binding.function, "__code__", compiled.live)]
        if name in plan.codes:
            slots.extend(((binding, "canonical_code", compiled.canonical),
                          (binding, "live_code", compiled.live)))
        for owner, attr, code in slots:
            _write(writes, owner, attr, code, fail)
            _add(code, objects, counts)


def _ledger(changes, stack, journal, snapshots, fail):
    """Count physical edges once, even when canonical and witness share nested code."""
    objects = {}
    counts = Counter()
    bindings = {id(p.binding): p.binding for change in changes for p in change.frozen}
    active = {}
    restored = {}
    parents = {}
    records, removed, inverse, current = _history(stack, journal, changes, fail)
    for change, writes in records:
        if change.frozen is not change.plan.frozen:
            fail("frozen helper proof slot changed")
        for proof in change.frozen:
            binding = proof.binding
            key = id(binding)
            if key not in bindings:
                continue
            compiled = change.plan.codes.get(proof.name)
            if (
                key not in removed and change.module.bindings.get(proof.name) is not binding
                or compiled is not proof.compiled
                or compiled.canonical is not proof.after[0]
                or compiled.live is not proof.after[1]
            ):
                fail("frozen helper plan slot changed")
            for code in (*proof.before, *proof.after, compiled.canonical, compiled.live):
                _add(code, objects, counts)
            if key not in active:
                parents[id(proof.before[1])] = proof
            previous = active.setdefault(key, proof.before)
            if any(a is not b for a, b in zip(previous, proof.before)):
                fail("frozen helper activation changed")
            if writes is None:
                if binding.function.__code__ is not proof.before[proof.prepared_live]:
                    fail("frozen helper witness changed")
                continue
            if writes is current and (id(binding.function), "__code__") not in writes:
                continue  # An earlier edit failed before this target was written.
            if _journal_edges(proof, writes, inverse, objects, counts, fail):
                restored.setdefault(key, proof.before)
            active[key] = proof.after
    for change, writes in records:
        if writes and (change.plan.additions or not change.frozen):
            _prior_edges(change, writes, parents, objects, counts, fail)
        if change.helper_edges:
            if change.helper_edges != tuple(plan_edges(change.plan)):
                fail("enumerated helper plan slot changed")
            counts.update(key for _, key in change.helper_edges if key in objects)
    for owner, state, old in snapshots:
        if id(owner) in bindings:
            if state is not vars(owner):
                fail("binding snapshot changed")
            for attr, expected in zip(("canonical_code", "live_code"), active[id(owner)]):
                if old.get(attr) is not expected:
                    fail("binding snapshot slot changed")
                _add(expected, objects, counts)
    for key, binding in bindings.items():
        canonical, live = restored.get(key, active[key])
        if (
            binding.canonical_code is not canonical
            or binding.live_code is not live
            or binding.function.__code__ is not canonical
            and binding.function.__code__ is not live
        ):
            fail("frozen helper binding changed")
        for code in (canonical, live, binding.function.__code__):
            _add(code, objects, counts)
    return objects, counts


def active(change):
    return bool(change.frozen) and (not change.plan.enumerated_helpers or gc.get_freeze_count() > 0)


def verify(changes, stack, *, undo=False, journal=None, snapshots=()):
    """Return the code identities proved not to need closure migration."""
    def fail(reason):
        raise BoxError("in_doubt" if undo else "restart_required", reason)

    for change in changes:
        if change.frozen is not change.plan.frozen:
            fail("frozen helper proof slot changed")
        if change.plan.enumerated_helpers and not change.frozen and gc.get_freeze_count():
            fail("cannot use an enumerated helper plan after heap freeze")
    if not any(map(active, changes)):
        return ()

    temporary = _MEASUREMENT_REFS.get(sys.version_info[:2])
    if sys.implementation.name != "cpython" or temporary is None:
        fail("unverified frozen heap reference accounting")
    entries = journal.commit_slice(0) if journal is not None else None
    objects, counts = _ledger(changes, stack, entries, snapshots, fail)
    for frame in sys._current_frames().values():
        while frame is not None:
            if id(frame.f_code) in objects:
                fail("frozen helper has a live frame")
            frame = frame.f_back
    for key, expected in counts.items():
        if sys.getrefcount(objects[key]) - temporary != expected:
            fail("unaccounted frozen helper reference")
    return set(objects)
