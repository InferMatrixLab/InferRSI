"""Guard component-internal layout after the accepted #1593 PR 1 extraction."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CLI_INIT = REPO / "src/inferrsi/apps/cli/__init__.py"
PROFILE_MODULE = REPO / "src/inferrsi/apps/cli/box_search_profile.py"


def _cli_init_tree() -> ast.AST:
    return ast.parse(CLI_INIT.read_text(encoding="utf-8"), filename=str(CLI_INIT))


def test_box_search_profile_lives_in_its_own_cli_module():
    assert PROFILE_MODULE.is_file()
    tree = ast.parse(PROFILE_MODULE.read_text(encoding="utf-8"), filename=str(PROFILE_MODULE))
    defined = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    assert "_box_search_profile" in defined


def test_cli_package_does_not_define_or_reexport_box_search_profile():
    tree = _cli_init_tree()
    defined = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    assert "_box_search_profile" not in defined

    imported_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {None, "box_search_profile"}:
            imported_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            imported_names.extend(alias.name for alias in node.names)
    assert "box_search_profile" in imported_names
    assert "_box_search_profile" not in imported_names


def test_old_cli_package_attribute_raises_import_error():
    with pytest.raises(ImportError):
        from inferrsi.apps.cli import _box_search_profile  # noqa: F401
