"""Recognize the two Task entry points without importing the CLI."""

from __future__ import annotations

import ast
import re

from .markdown import parse
from .snapshot import Unchecked

CLI = "src/inferrsi/apps/cli/arguments.py"
OPERATIONS = "docs/guides/operations.md"
SECTION = "browse-the-installed-knowledge-directory"


def surface(source: str) -> set[str]:
    """Follow direct parser registrations, scoped to parser() and its Read helper."""
    try:
        funcs = {f.name: f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)}
    except SyntaxError as error:
        raise Unchecked(f"{CLI}: {error}") from error
    if "parser" not in funcs:
        raise Unchecked(f"{CLI}: no parser()")

    symbols = set()
    roots = set()
    for node in funcs["parser"].body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        func, target = node.value.func, node.targets[0]
        if (isinstance(func, ast.Name) and func.id == "_parser_root"
                and isinstance(target, ast.Tuple) and len(target.elts) == 2
                and isinstance(target.elts[1], ast.Name)):
            roots.add(target.elts[1].id)
        if (isinstance(func, ast.Attribute) and func.attr == "add_subparsers"
                and isinstance(func.value, ast.Name) and func.value.id == "root"
                and isinstance(target, ast.Name)):
            roots.add(target.id)
    if len(roots) != 1:
        raise Unchecked(f"{CLI}: cannot identify the top-level command parser")

    def visit(function, root):
        objects = {root: "commands"}
        for node in function.body:
            if not isinstance(node, (ast.Assign, ast.Expr)) or not isinstance(node.value, ast.Call):
                continue
            call = node.value
            func = call.func
            if (isinstance(func, ast.Name) and func.id == "_read_arguments"
                    and call.args and isinstance(call.args[0], ast.Name)
                    and call.args[0].id == root and function.name == "parser"):
                helper = funcs.get(func.id)
                if not helper or not helper.args.args:
                    raise Unchecked(f"{CLI}: cannot resolve {func.id}")
                visit(helper, helper.args.args[0].arg)
            owner = None
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                owner = objects.get(func.value.id)
            target = node.targets[0] if isinstance(node, ast.Assign) else None
            if isinstance(target, ast.Name):
                objects.pop(target.id, None)
            if owner is None:
                continue
            first = call.args[0] if call.args else None
            name = first.value if isinstance(first, ast.Constant) else None
            if owner == "commands" and func.attr == "add_parser" and name in ("read", "skills"):
                if not isinstance(target, ast.Name):
                    raise Unchecked(f"{CLI}: cannot follow {name} parser")
                objects[target.id] = name
            elif (owner == "skills" and func.attr == "add_subparsers"
                  and isinstance(target, ast.Name)):
                objects[target.id] = "skills actions"
            elif owner == "skills actions" and func.attr == "add_parser" and name == "enter":
                symbols.add("skills enter")
            elif owner == "read" and func.attr == "add_argument":
                for arg in call.args:
                    if isinstance(arg, ast.Constant) and arg.value in ("--task", "--root"):
                        symbols.add("read " + arg.value)

    visit(funcs["parser"], roots.pop())
    return symbols


def section(text: str) -> list[str]:
    """Keep fenced examples, ignoring fake headings inside them and unrelated edits."""
    lines = text.splitlines()
    start = None
    for line in parse(OPERATIONS, text).lines:
        if start is None:
            if line.section == SECTION and re.match(r"^ {0,3}###\s+", line.text):
                start = line.number - 1
        elif re.match(r"^ {0,3}#{1,3}\s+", line.text):
            return lines[start:line.number - 1]
    if start is None:
        raise Unchecked(f"{OPERATIONS}: missing #{SECTION}")
    return lines[start:]


def hints(base, head) -> list[dict]:
    if not any(OPERATIONS in tree.blobs for tree in (base, head)):
        return []
    if any(CLI not in tree.blobs for tree in (base, head)):
        raise Unchecked(f"{CLI}: missing parser source for {OPERATIONS}")
    if base.blobs[CLI] == head.blobs[CLI]:
        return []
    before, after = (surface(tree.read({CLI})[CLI]) for tree in (base, head))
    if before == after:
        return []
    if any(OPERATIONS not in tree.blobs for tree in (base, head)):
        raise Unchecked(f"{OPERATIONS}: missing page for CLI comparison")
    old, new = (section(tree.read({OPERATIONS})[OPERATIONS]) for tree in (base, head))
    return [
        {"symbol": name, "change": "added" if name in after else "removed",
         "page": OPERATIONS, "section": SECTION,
         "status": "section touched" if old != new else "review needed",
         "compatibility": "skills enter" in after}
        for name in sorted(before ^ after)
    ]
