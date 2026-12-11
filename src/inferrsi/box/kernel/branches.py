"""Select existing bodies in a branch attested by the worker at startup."""

import ast
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from types import ModuleType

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
