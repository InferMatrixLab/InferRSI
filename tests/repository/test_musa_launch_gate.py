"""The CLI run gate admits discovery, not qualification.

`docs/musa.md` states that `inferrsi run` reaches `inspect_environment()` and then
enters the experiment without calling `qualify_devices()`. That is a claim about a
safety boundary, so it is pinned here rather than left to prose: a correctly masked
card that is already running a compute job passes the gate, and the caller has to
reserve and preflight. If someone wires qualification into the launch path, this
test fails and the document has to change with it.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CLI = REPO / "src/inferrsi/apps/cli/__init__.py"
ROUND = REPO / "src/inferrsi/apps/workflows/parallel_round.py"
MUSA = REPO / "src/inferrsi/apps/host/platforms/musa.py"


def imported_names(tree) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            names.update(alias.name.split(".")[-1] for alias in node.names)
    return names


class MusaLanchGateTest(unittest.TestCase):
    def test_the_cli_does_not_run_device_qualification(self):
        tree = ast.parse(CLI.read_text(encoding="utf-8"))
        self.assertNotIn("qualify_devices", imported_names(tree))
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertNotIn("qualify_devices", called)

    def test_qualification_stays_on_the_campaign_path(self):
        # The round path imported a qualifier before this branch too (CUDA's),
        # so check the MUSA registration itself, not the module-level import.
        from inferrsi.apps.host.platforms import get_platform_qualifier
        from inferrsi.apps.host.platforms.musa import qualify_devices

        self.assertEqual(
            get_platform_qualifier("musa"), (qualify_devices, "MUSA_VISIBLE_DEVICES")
        )

    def test_the_gate_admits_discovery_only(self):
        # The gate is the pair of conditions, and neither of them consults a
        # process list; this is the wording docs/musa.md relies on.
        text = CLI.read_text(encoding="utf-8")
        self.assertIn('environment["device"]["status"] != "available"', text)
        self.assertIn('environment["device"].get("selection_verified", True)', text)
        self.assertNotIn("processes", text)

    def test_the_platform_can_qualify_when_asked(self):
        tree = ast.parse(MUSA.read_text(encoding="utf-8"))
        self.assertIn("qualify_devices", {node.name for node in ast.walk(tree)
                                          if isinstance(node, ast.FunctionDef)})


if __name__ == "__main__":
    unittest.main()
