"""Select existing bodies in a branch attested by the worker at startup."""

import ast
from collections import ChainMap, Counter
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from types import ModuleType

from ..protocol import BoxError
from . import syntax


@dataclass(frozen=True)
class ActiveBranch:
    predicate: str
    active: bool
    facts: tuple[tuple[str, bool], ...]
    verify: Callable[[ModuleType], None]

    def block(self, tree):
        matches = [
            (i, node)
            for i, node in enumerate(tree.body)
            if isinstance(node, ast.If) and syntax.shape(node.test) == self.predicate
        ]
        return matches[0] if len(matches) == 1 else (None, None)

    def statements(self, block):
        return block.body if self.active else block.orelse

    def definitions(self, tree):
        _, block = self.block(tree)
        return (
            [node for node in self.statements(block) if isinstance(node, ast.FunctionDef)]
            if block is not None
            else []
        )

    def differences(self, old, new, bindings, old_body, new_body):
        """Leave both branches protected except for bodies of enrolled active functions."""
        index, before = self.block(old)
        new_index, after = self.block(new)
        if before is not None and after is None:
            syntax.reject("candidate changes the enrolled guard predicate or its identity")
        if before is None or syntax.shape(before) == syntax.shape(after):
            return list(syntax.differences(old_body, new_body)), ()
        if index != new_index or before.lineno != after.lineno:
            syntax.reject("guarded definition moved from its source position")
        original, candidate = self.statements(before), self.statements(after)
        inactive = "orelse" if self.active else "body"
        if [syntax.shape(n) for n in getattr(before, inactive)] != [
            syntax.shape(n) for n in getattr(after, inactive)
        ]:
            syntax.reject("candidate changes the inactive branch")
        if len(original) != len(candidate):
            syntax.reject("guarded branch declarations are fixed")
        changes, masked = [], list(candidate)
        for i, (a, b) in enumerate(zip(original, candidate, strict=True)):
            if (
                isinstance(a, ast.FunctionDef)
                and isinstance(b, ast.FunctionDef)
                and a.name == b.name
                and a.name in bindings
                and syntax.shape(a) != syntax.shape(b)
            ):
                masked[i] = copy(b)
                masked[i].body = a.body
                if syntax.shape(a) != syntax.shape(masked[i]):
                    if bindings[a.name].kernel is not None:
                        syntax.reject("existing JIT signature and decorators are fixed")
                    syntax.reject("existing guarded function signature and decorators are fixed")
                changes.append((("function", a.name), a, b))
        shadow = copy(after)
        setattr(shadow, "body" if self.active else "orelse", masked)
        body = [shadow if node is after else node for node in new_body]
        return [*syntax.differences(old_body, body), *changes], tuple(c[0][1] for c in changes)



def _operand(node, namespace):
    if isinstance(node, ast.Name):
        return namespace.get(node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        module = namespace.get(node.value.id)
        return vars(module).get(node.attr) if type(module) is ModuleType else None
    return node.value if isinstance(node, ast.Constant) else None


def _guard(node, namespace, read_adapter):
    if isinstance(node, ast.BoolOp):
        short_circuit = isinstance(node.op, ast.Or)
        facts = []
        for term in node.values:
            decision = _guard(term, namespace, read_adapter)
            if decision is None:
                return None
            value, fact = decision
            facts.append(fact)
            if value is short_circuit:
                break
        return value, tuple(facts)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(
        node.ops[0], (ast.Eq, ast.NotEq)
    ):
        left, right = (_operand(part, namespace) for part in (node.left, node.comparators[0]))
        if type(left) is not str or type(right) is not str:
            return None
        return (left == right) == isinstance(node.ops[0], ast.Eq), (left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        decision = _guard(node.operand, namespace, read_adapter)
        return (not decision[0], decision[1]) if decision is not None else None
    if isinstance(node, ast.Call) and read_adapter is not None:
        return read_adapter(node, namespace)
    value = _operand(node, namespace)
    return (value, value) if type(value) is bool else None


@dataclass(frozen=True)
class ClassBranch:
    owner: type
    steps: tuple
    read: Callable

    def definition(self, owner_node, leaf):
        body = owner_node.body
        for predicate, (selected, _) in self.steps:
            expected = syntax.shape(predicate)
            body = [child for node in body if isinstance(node, ast.If)
                    and syntax.shape(node.test) == expected
                    for child in (node.body if selected else node.orelse)]
        definitions = [node for node in body if isinstance(node, ast.FunctionDef)
                       and node.name == leaf]
        return definitions[0] if len(definitions) == 1 else None

    def inputs(self, module, target):
        owner_name = target.split(".", 1)[0]
        local = syntax.raw_namespace(self.owner)
        namespace = ChainMap(local, vars(module))
        for predicate, _ in self.steps:
            for node in ast.walk(predicate):
                if isinstance(node, ast.Name):
                    yield module.__name__, node.id
                    if node.id in local:
                        yield module.__name__, f"{owner_name}.{node.id}"
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    provider = namespace.get(node.value.id)
                    if type(provider) is ModuleType:
                        yield provider.__name__, node.attr

    def verify(self, module, target):
        if vars(module).get(target.split(".", 1)[0]) is not self.owner or any(
            self.read(predicate) != decision for predicate, decision in self.steps
        ):
            raise BoxError("binding_mismatch", "class guard facts or owning class changed")

    def evidence(self):
        return [
            {"predicate_sha256": sha256(syntax.shape(predicate).encode()).hexdigest(),
             "selected": decision[0]}
            for predicate, decision in self.steps
        ]


def _class_guard(predicate, *, module, owner, read_adapter, active_branch):
    local = syntax.raw_namespace(owner)
    if (
        active_branch is not None
        and syntax.shape(predicate) == active_branch.predicate
        and not any(isinstance(node, ast.Name) and node.id in local for node in ast.walk(predicate))
    ):
        active_branch.verify(module)
        return active_branch.active, active_branch.facts
    return _guard(predicate, ChainMap(local, vars(module)), read_adapter)


def class_branches(tree, module, read_adapter, active_branch):
    """Record class-local branch paths using worker facts and direct class bindings."""
    def selected(body, read, steps=()):
        for node in body:
            if isinstance(node, ast.If):
                try:
                    decision = read(node.test)
                except BoxError:
                    continue
                if decision is not None:
                    yield from selected(
                        node.body if decision[0] else node.orelse,
                        read, (*steps, (node.test, decision)),
                    )
            elif steps and isinstance(node, ast.FunctionDef):
                yield node.name, steps

    result = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        owner = vars(module).get(node.name)
        if not isinstance(owner, type):
            continue
        read = partial(_class_guard, module=module, owner=owner, read_adapter=read_adapter,
                       active_branch=active_branch)
        paths = list(selected(node.body, read))
        counts = Counter(name for name, _ in paths)
        for name, steps in paths:
            if counts[name] == 1 and name in syntax.raw_namespace(owner):
                result[f"{node.name}.{name}"] = ClassBranch(owner, steps, read)
    return result


def class_branch_changes(before, after, branches, bindings):
    """Mask only proved active bodies before the ordinary class-structure check."""
    replacements, changes = {}, []
    for target, witness in branches.items():
        owner, _, leaf = target.partition(".")
        if owner != before.name or target not in bindings:
            continue
        original, candidate = witness.definition(before, leaf), witness.definition(after, leaf)
        if (original is None or candidate is None
                or syntax.shape(original) == syntax.shape(candidate)):
            continue
        shadow = copy(candidate)
        shadow.body = original.body
        if syntax.shape(shadow) != syntax.shape(original):
            syntax.reject("existing guarded method signature and decorators are fixed")
        replacements[candidate] = shadow
        changes.append((("function", leaf), original, candidate))

    def mask(body):
        for node in body:
            if isinstance(node, ast.If):
                shadow = copy(node)
                shadow.body, shadow.orelse = list(mask(node.body)), list(mask(node.orelse))
                yield shadow
            else:
                yield replacements.get(node, node)

    return (list(mask(after.body)) if replacements else after.body), changes
