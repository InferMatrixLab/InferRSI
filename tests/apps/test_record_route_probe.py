"""Replay the accepted A route through an isolated source checkout."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - the standalone wheel probe has no pytest
    pytest = None

QUESTION = "How can I verify a recurrent state drafter before enabling speculative decoding?"
RECORD = "ready.cuda.llm.recurrent_state_drafting"
GATE = "run-only-on-the-verified-engine"
PURPOSE = "action"
CASES = (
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
)


def _route_probe_checkout(tmp_path):
    project = Path(__file__).resolve().parents[2]
    checkout = tmp_path / "route-probe"
    checkout.mkdir()
    (checkout / "src").mkdir()
    shutil.copy2(project / "pyproject.toml", checkout / "pyproject.toml")
    shutil.copytree(
        project / "src" / "inferrsi",
        checkout / "src" / "inferrsi",
    )
    records = checkout / "src/inferrsi/knowledge/data/skill_library/records"
    for path in records.glob("*.json"):
        if path.name != f"{RECORD}.json":
            path.unlink()
    # The candidate JSON is staged in the separate candidate PR.  This test
    # keeps a small synthetic applicability fixture in the isolated checkout
    # so the implementation PR validates the public task → route → Find → Read
    # path without duplicating delivery data.
    record = (
        checkout
        / "src/inferrsi/knowledge/data/skill_library/records"
        / f"{RECORD}.json"
    )
    record_document = json.loads(record.read_text(encoding="utf-8"))
    fixture_when = {
        "model": "Qwen3.8-27B",
        "engine": "SGLang",
        "dtype": "BF16",
    }
    for claim in record_document["claims"]:
        if claim["id"] in {
            "reported-speedup-is-paper-attributed",
            "no-state-control-absent-in-repo",
        }:
            claim["when"] = {"model": fixture_when["model"]}
            claim["unrestricted"] = {
                "engine": "Synthetic route-probe fixture is engine-agnostic."
            }
        else:
            claim["when"] = dict(fixture_when)
    if not any(
        recommendation["id"] == GATE
        for recommendation in record_document["recommendations"]
    ):
        raise AssertionError(f"missing fixture recommendation: {GATE}")
    for recommendation in record_document["recommendations"]:
        if recommendation["id"] in {
            "attribute-speedup-to-the-paper",
            "separate-adaptation-from-state-access",
        }:
            recommendation["when"] = {"model": fixture_when["model"]}
            recommendation["unrestricted"] = {
                "engine": "Synthetic route-probe fixture is engine-agnostic."
            }
        else:
            recommendation["when"] = dict(fixture_when)
        recommendation["anchor"] = "Synthetic route-probe fixture"
        recommendation["acceptance"] = "The route probe can read this item."
    record_document["searchspace"] = [["Accelerator", "Verify"]]
    record_document["scope_review"] = {
        "decision": "confirmed",
        "rechecked_at": "2026-12-31T00:00:00Z",
        "reason": "Synthetic route-probe applicability fixture.",
    }
    for source in record_document["sources"]:
        source["rechecked_at"] = "2026-12-31"
    record.write_text(
        json.dumps(record_document, indent=2) + "\n", encoding="utf-8"
    )
    route = (
        checkout
        / "src/inferrsi/knowledge/data/skill_library/tasks/inference-task-router"
        / "references/routes/performance.json"
    )
    document = json.loads(route.read_text(encoding="utf-8"))
    document["record_cells"] = [["Accelerator", "Verify"]]
    route.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return checkout


def _cli(checkout, *args):
    script = "import sys; from inferrsi.apps.cli import main; raise SystemExit(main(sys.argv[1:]))"
    package_mode = os.environ.get("INFERRSI_ROUTE_PROBE_PACKAGE") == "1"
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    if not package_mode:
        env["PYTHONPATH"] = str(checkout / "src")
    else:
        env.pop("PYTHONPATH", None)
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


def _run_probe(tmp_path, facts, verdict):
    checkout = _route_probe_checkout(tmp_path)
    task = _cli(checkout, "read", "--task", "task-performance")
    guide = _cli(checkout, "skills", "show", "inference-task-router")
    row, = (
        line for line in guide["instructions"].splitlines()
        if line.startswith(f"| `{task['name']}` |")
    )
    relative, = (name for name in guide["resources"] if f"({name})" in row)
    resource = _cli(checkout, "skills", "resource", "inference-task-router", relative)
    package_mode = os.environ.get("INFERRSI_ROUTE_PROBE_PACKAGE") == "1"
    if package_mode:
        # A wheel built before the staged Record lands is the negative control.
        # It must expose only the resource path and still support external reads.
        assert "record_navigation" not in resource
    else:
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
        PURPOSE,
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


if pytest is not None:

    @pytest.mark.parametrize(("facts", "verdict"), CASES)
    def test_task_route_find_read_uses_isolated_checkout(tmp_path, facts, verdict):
        _run_probe(tmp_path, facts, verdict)


def main():
    with TemporaryDirectory(prefix="inferrsi-route-probe-") as root:
        root = Path(root).resolve()
        for index, (facts, verdict) in enumerate(CASES):
            case = root / f"case-{index}"
            case.mkdir()
            _run_probe(case, facts, verdict)
    print(f"route probe passed {len(CASES)} cases")


if __name__ == "__main__":
    main()
