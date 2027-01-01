"""Verify that staged route data does not alter the default source."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from inferrsi.apps.cli import main


def cli(*args):
    output = StringIO()
    with redirect_stdout(output):
        code = main(list(args))
    assert code == 0
    return json.loads(output.getvalue())


def test_default_route_remains_path_only():
    router = "inference-task-router"
    response = cli("skills", "resource", router, "references/routes/performance.json")
    assert set(response) == {"path"}

    root = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
    alternate = cli("skills", "--root", str(root), "resource", router,
                    "references/routes/performance.json")
    assert set(alternate) == {"path"}


def test_candidate_record_and_route_stay_outside_active_sources():
    root = Path(__file__).resolve().parents[2]
    active_record = root / "src/inferrsi/knowledge/data/skill_library/records" / (
        "ready.cuda.llm.recurrent_state_drafting.json"
    )
    candidate_record = root / "knowledge-candidates/records" / active_record.name
    active_route = root / "src/inferrsi/knowledge/data/skill_library/tasks" / (
        "inference-task-router/references/routes/performance.json"
    )
    candidate_route = root / "knowledge-candidates/tasks" / (
        "inference-task-router/references/routes/performance.json"
    )

    assert active_record.read_bytes() != candidate_record.read_bytes()
    assert "record_cells" not in json.loads(active_route.read_bytes())
    assert "record_cells" in json.loads(candidate_route.read_bytes())
