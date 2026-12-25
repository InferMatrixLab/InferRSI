"""Guard component-internal layout after the accepted #1593 PR 1, PR 2 and PR 3 extractions."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
CLI_INIT = REPO / "src/inferrsi/apps/cli/__init__.py"
PROFILE_MODULE = REPO / "src/inferrsi/apps/cli/box_search_profile.py"
APPS_ROOT = REPO / "src/inferrsi/apps"
MANAGER_INIT = REPO / "src/inferrsi/harness/manager/__init__.py"
STATIC_ROUND_MODULE = "inferrsi.harness.manager._static_round"
MANAGER_PACKAGE = "inferrsi.harness.manager"
PACKAGE_ROOT = REPO / "src/inferrsi"
BOX_ROOT = REPO / "src/inferrsi/box"
BOX_KERNEL = "inferrsi.box.kernel"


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


def _package_name(path: Path) -> str:
    relative = path.relative_to(SRC).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    else:
        parts = parts[:-1]
    return ".".join(parts)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = _package_name(path)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_parts = package.split(".") if package else []
                if node.level > 1:
                    base_parts = base_parts[: -(node.level - 1)]
                module = ".".join([*base_parts, *(node.module.split(".") if node.module else [])])
            else:
                module = node.module or ""
            if module:
                imported.add(module)
            imported.update(
                f"{module}.{alias.name}" if module else alias.name for alias in node.names
            )
    return imported


def test_apps_does_not_import_manager_static_round():
    offenders = []
    for path in sorted(APPS_ROOT.rglob("*.py")):
        imported = _imported_modules(path)
        if STATIC_ROUND_MODULE in imported or any(
            name == STATIC_ROUND_MODULE or name.startswith(STATIC_ROUND_MODULE + ".")
            for name in imported
        ):
            offenders.append(str(path.relative_to(REPO)))
        elif MANAGER_PACKAGE in imported and "_static_round" in imported:
            offenders.append(str(path.relative_to(REPO)))
    assert offenders == []


def test_manager_package_does_not_export_static_round_view():
    tree = ast.parse(MANAGER_INIT.read_text(encoding="utf-8"), filename=str(MANAGER_INIT))
    imported_names = []
    exported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported_names.extend(alias.name for alias in node.names)
            if node.module:
                imported_names.append(node.module)
        elif isinstance(node, ast.Import):
            imported_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    exported.extend(
                        elt.value for elt in node.value.elts if isinstance(elt, ast.Constant)
                    )
    assert "static_round_view" not in imported_names
    assert "static_round_view" not in exported
    assert "public_static_round_record" not in imported_names
    assert "public_static_round_record" not in exported


def test_production_code_outside_box_does_not_import_box_kernel():
    offenders = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        if path.is_relative_to(BOX_ROOT):
            continue
        imported = _imported_modules(path)
        if any(name == BOX_KERNEL or name.startswith(BOX_KERNEL + ".") for name in imported):
            offenders.append(str(path.relative_to(REPO)))
    assert offenders == []
