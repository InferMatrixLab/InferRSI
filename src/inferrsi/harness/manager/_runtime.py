"""Identify the installed session code, including its knowledge capture, Find and Read paths.

The identity pins previously retained contexts through their individual hashes.
New captures may use the currently installed Knowledge internals. Version metadata
is generated at build time and does not define the session execution contract.
"""

import ast
import functools
import hashlib
import json
import os
from importlib.resources import files
from importlib.util import resolve_name
from pathlib import Path

_KNOWLEDGE_ROOTS = (
    "inferrsi.knowledge.atomic",
    "inferrsi.knowledge.atomic.delivery",
    "inferrsi.knowledge.atomic.knowledge_find",
    "inferrsi.knowledge.atomic.ranking_policy",
)
_ROOTS = (
    "inferrsi.harness.manager._session",
    "inferrsi.apps.workflows.campaign",
    "inferrsi.apps.workflows.session_knowledge",
    "inferrsi.apps.workflows.knowledge",
    *_KNOWLEDGE_ROOTS,
)


def included_module(name):
    return (
        (name == "inferrsi" or name.startswith("inferrsi."))
        and name != "inferrsi._version"
        and (not name.startswith("inferrsi.knowledge.") or name in _KNOWLEDGE_ROOTS)
    )


def _imports(tree, package, path):
    nodes = list(ast.walk(tree))
    importlib_aliases = {"importlib"}
    import_function_aliases = {"__import__"}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
                if alias.name == "importlib":
                    importlib_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level:
                name = resolve_name("." * node.level + name, package)
            yield name
            for alias in node.names:
                yield f"{name}.{alias.name}"
                if (name, alias.name) in (("builtins", "__import__"),
                                          ("importlib", "import_module")):
                    import_function_aliases.add(alias.asname or alias.name)
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Name) and func.id in import_function_aliases
                or isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and ((func.value.id in importlib_aliases and func.attr == "import_module")
                     or (func.value.id == "builtins" and func.attr == "__import__"))):
            continue
        argument = node.args[0] if node.args else None
        if not isinstance(argument, ast.Constant) or not isinstance(argument.value, str):
            raise ValueError(
                f"Session runtime import must name a literal module in {path}:{node.lineno}"
            )
        yield resolve_name(argument.value, package)


@functools.cache
def _module_imports(source: bytes, package: str, relative: str):
    # Keep the existing cache key's bytes for exact comparison on the second read.
    imports = tuple(_imports(ast.parse(source, relative), package, relative))
    return imports, source, hashlib.sha256(source).hexdigest()


# Fit a complete scan, including both package and module candidates. A smaller
# LRU can evict every spelling before the next scan reaches it.
@functools.lru_cache(maxsize=4096)
def _candidate_parts(name: str, package: bool):
    # Cache only spelling, never existence, directory entries or package precedence.
    parts = name.split(".")[1:]
    if not all(part.isidentifier() for part in parts):
        return None
    if package:
        return (*parts, "__init__.py")
    if parts:
        return (*parts[:-1], parts[-1] + ".py")


def _source_name(root, name, directories, *, package):
    parts = _candidate_parts(name, package)
    if parts is None:
        # Keep pathlib's handling of unusual import literals and a non-package root.
        location = root.joinpath(*name.split(".")[1:])
        path = location / "__init__.py" if package else location.with_suffix(".py")
        if not path.is_file():
            return None
        parts = path.relative_to(root).parts
    for depth, part in enumerate(parts):
        parent = parts[:depth]
        if parent not in directories:
            with os.scandir(root.joinpath(*parent)) as entries:
                directories[parent] = {entry.name: entry for entry in entries}
        entry = directories[parent].get(part)
        if entry is None:
            return None
        if depth == len(parts) - 1:
            return "/".join(parts) if entry.is_file() else None
        if not entry.is_dir():
            return None


def _scan_sources(root):
    # Compare exact strings even on case-insensitive filesystems. Rescan on the next call.
    directories = {}
    pending = list(_ROOTS)
    visited, sources = set(), {}
    while pending:
        name = pending.pop()
        if name in visited or not included_module(name):
            continue
        visited.add(name)
        relative = _source_name(root, name, directories, package=True)
        if relative is not None:
            package = name
        else:
            relative = _source_name(root, name, directories, package=False)
            if relative is None:
                continue  # A from-import name can be an attribute instead of a module.
            package = name.rpartition(".")[0]
        if name != "inferrsi":
            pending.append(name.rpartition(".")[0])
        imports, source, digest = _module_imports((root / relative).read_bytes(), package, relative)
        pending.extend(imports)
        sources[relative] = source, digest
    return sources


def source_files(root):
    """Derive the internal import closure, including package initializers and lazy imports."""
    return sorted(_scan_sources(root))


def session_runtime_identity() -> dict[str, str]:
    """Hash the installed source files that define session execution."""
    root = Path(str(files("inferrsi")))
    identity = {}
    # Reopen every file after discovery so edits and removals remain visible.
    for name, (source, digest) in sorted(_scan_sources(root).items()):
        latest = (root / name).read_bytes()
        identity[name] = digest if latest == source else hashlib.sha256(latest).hexdigest()
    return identity


def session_runtime_digest() -> str:
    """Identify the runtime with one value independent of the workload and its evidence."""
    manifest = json.dumps(session_runtime_identity(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()
