"""The navigation check must also work before installing the project."""

import ast
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "tools.doc_navigation"
FILES = sorted((ROOT / "tools/doc_navigation").rglob("*.py"))
MODULES = {"tools.knowledge.git_read"}
PACKAGES = set()
for path in FILES:
    parts = path.relative_to(ROOT).with_suffix("").parts
    if parts[-1] == "__init__":
        PACKAGES.add(".".join(parts[:-1]))
    else:
        MODULES.add(".".join(parts))


def rejected(source, package):
    targets = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            if base in {"tools", "tools.knowledge"} or base in PACKAGES:
                targets.update(f"{base}.{alias.name}" for alias in node.names)
            else:
                targets.add(base)
    return {
        name for name in targets - MODULES - PACKAGES
        if name.split(".")[0] not in sys.stdlib_module_names
    }


def test_navigation_imports():
    assert PACKAGE in PACKAGES
    for path in FILES:
        package = ".".join(path.parent.relative_to(ROOT).parts)
        assert not rejected(path.read_text(encoding="utf-8"), package), path


@pytest.mark.parametrize("statement", [
    "import json, tools.doc_navigation",
    "from ..knowledge.git_read import GIT_READ",
    "from ..knowledge import git_read",
    "from tools.knowledge import git_read",
    "from . import snapshot, markdown",
    "from .snapshot import Snapshot",
])
def test_allowed(statement):
    assert not rejected(statement, PACKAGE)


@pytest.mark.parametrize("statement", [
    "import tools",
    "import os, inferrsi",
    "import src.inferrsi",
    "from tools.knowledge import git_read, check_labels",
    "from .. import check_labels, git_read",
    "from ..check_labels import labels",
    "from tools.doc_navigation_extra import scan",
    "import tools.doc_navigation.fake",
    "import tools.knowledge.git_read.extra",
    "from . import snapshot, unknown",
    "import yaml",
])
def test_denied_even_in_a_function(statement):
    assert rejected(f"def nested():\n    {statement}", PACKAGE)


def test_relative_imports_follow_the_package():
    assert rejected("from ..knowledge.git_read import GIT_READ", PACKAGE + ".nested")
    assert not rejected("from ...knowledge.git_read import GIT_READ", PACKAGE + ".nested")
