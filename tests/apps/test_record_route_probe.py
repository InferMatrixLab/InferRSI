"""Replay the accepted A route through an isolated source checkout."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

QUESTION = "How can I verify a recurrent state drafter before enabling speculative decoding?"
RECORD = "ready.cuda.llm.recurrent_state_drafting"
GATE = "run-only-on-the-verified-engine"


def _candidate_checkout(tmp_path):
    project = Path(__file__).resolve().parents[2]
    checkout = tmp_path / "candidate"
    checkout.mkdir()
    (checkout / "src").mkdir()
    shutil.copy2(project / "pyproject.toml", checkout / "pyproject.toml")
    shutil.copytree(
        project / "src" / "inferrsi",
        checkout / "src" / "inferrsi",
        copy_function=os.link,
    )
    for relative in (
        Path("records") / f"{RECORD}.json",
        Path("tasks") / "inference-task-router/references/routes/performance.json",
    ):
        source = project / "knowledge-candidates" / relative
        target = checkout / "src/inferrsi/knowledge/data/skill_library" / relative
        target.write_bytes(source.read_bytes())
    return checkout


def _cli(checkout, *args):
    script = "import sys; from inferrsi.apps.cli import main; raise SystemExit(main(sys.argv[1:]))"
    env = dict(os.environ, PYTHONPATH=str(checkout / "src"), PYTHONNOUSERSITE="1")
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, *args],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    ("facts", "verdict"),
    [
        (
            {
                "backend": "cuda",
                "hardware": "NVIDIA-B200",
                "model": "Qwen3.8-27B",
                "engine": "SGLang",
                "dtype": "BF16",
                "workload": "temperature-0-thinking-block-7",
            },
            "match",
        ),
        (
            {
                "backend": "cuda",
                "hardware": "NVIDIA-B200",
                "model": "Qwen3.8-27B",
                "engine": "vLLM",
                "dtype": "BF16",
                "workload": "temperature-0-thinking-block-7",
            },
            "conflict",
        ),
        (
            {
                "backend": "cuda",
                "hardware": "NVIDIA-B200",
                "model": "Qwen3.8-27B",
                "dtype": "BF16",
                "workload": "temperature-0-thinking-block-7",
            },
            "unknown",
        ),
    ],
)
def test_task_route_find_read_uses_candidate_checkout(tmp_path, facts, verdict):
    checkout = _candidate_checkout(tmp_path)
    task = _cli(checkout, "read", "--task", "task-performance")
    guide = _cli(checkout, "skills", "show", "inference-task-router")
    row, = (
        line for line in guide["instructions"].splitlines()
        if line.startswith(f"| `{task['name']}` |")
    )
    relative, = (name for name in guide["resources"] if f"({name})" in row)
    resource = _cli(checkout, "skills", "resource", "inference-task-router", relative)
    assert "record_navigation" in resource
    navigation = resource["record_navigation"]
    keys = {
        tuple(key)
        for cell in navigation["cells"]
        for key in cell["candidate_keys"]
    }
    assert ("package:" + RECORD, GATE) in keys

    conditions = tmp_path / "conditions.json"
    conditions.write_text(json.dumps(facts), encoding="utf-8")
    found = _cli(
        checkout,
        "find",
        "--no-external",
        "--limit",
        "3",
        "--json",
        "--purpose",
        "action",
        "--conditions",
        str(conditions),
        "--checkout",
        str(checkout),
        "--",
        QUESTION,
    )
    hit, = (item for item in found["items"] if item["id"] == RECORD)
    read = _cli(checkout, *hit["read_args"])
    assert read["decision_view"]["binding"] == hit["decision_view"]["binding"]
    assert read["decision_view"]["items"] == hit["decision_view"]["items"]
    warnings = {
        warning["id"]: warning
        for warning in read["decision_view"]["warnings"]
        if warning["ref"] == "package:" + RECORD
    }
    delivered = {item["id"] for item in read["decision_view"]["items"]}
    if verdict == "match":
        assert GATE in delivered
        assert GATE not in warnings
    else:
        assert GATE not in delivered
        assert warnings[GATE]["verdict"] == verdict
