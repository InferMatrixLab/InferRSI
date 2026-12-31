"""Replay the same task through a checkout or an installed, resealed wheel."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from inferrsi.apps.cli import main

QUESTION = "How can I verify a recurrent state drafter before enabling speculative decoding?"
TARGET = dict(backend="cuda", hardware="NVIDIA-B200", model="Qwen3.8-27B", engine="SGLang",
              dtype="BF16", workload="temperature-0-thinking-block-7")
GATE = "run-only-on-the-verified-engine"


def cli(*args):
    output = StringIO()
    with redirect_stdout(output):
        code = main(list(args))
    assert code == 0
    return json.loads(output.getvalue())


def route():
    task = cli("read", "--task", "task-performance")["name"]
    guide = cli("skills", "show", "inference-task-router")
    row, = (line for line in guide["instructions"].splitlines()
            if line.startswith(f"| `{task}` |"))
    relative, = (name for name in guide["resources"] if f"({name})" in row)
    resource = cli("skills", "resource", guide["name"], relative)
    card = json.loads(Path(resource["path"]).read_bytes())
    route = resource["record_navigation"]
    assert route["task"] == task
    cell, = route["cells"]
    assert cell["cell"] == ["Accelerator", "Verify"]
    keys = [tuple(k) for k in cell["candidate_keys"]]
    ref, = (ref for ref, key in keys if key == GATE)
    assert ref.removeprefix("package:") not in QUESTION + json.dumps(card)
    return route["knowledge_generation"], ref, set(keys)


def targets():
    yield TARGET, "match", None
    for field, other in (("engine", "vLLM"), ("backend", "ascend"), ("model", "other-model")):
        yield {**TARGET, field: other}, "conflict", field
        yield {k: v for k, v in TARGET.items() if k != field}, "unknown", field
    yield dict(TARGET, engine="any"), "unknown", "engine"


def probe(directory):
    generation, ref, keys = route()
    path = directory / "conditions.json"
    for target, verdict, field in targets():
        path.write_text(json.dumps(target), encoding="utf-8")
        found = cli("find", "--no-external", "--limit", "3", "--json", "--purpose", "action",
                    "--conditions", str(path), "--", QUESTION)
        assert found["knowledge_generation"] == generation
        hits = [hit for hit in found["items"] if "package:" + hit["id"] == ref]
        warnings = {w["id"]: w for w in found.get("warnings", []) if w["ref"] == ref}
        items = {}
        if field != "backend":
            hit, = hits
            read = cli(*hit["read_args"])
            view = read["decision_view"]
            assert read["status"] == "delivered"
            for name in ("items", "warnings", "binding"):
                assert hit["decision_view"][name] == view[name]
            assert view["warnings"] == list(warnings.values())
            items = {item["id"]: item for item in view["items"]}
            assert {(ref, name) for name in items} <= keys
            assert {item["id"] for item in read["decision_receipt"]["delivered"]} == items.keys()
        else:
            assert not hits
        if verdict == "match":
            assert items[GATE]["verdict"] == verdict and GATE not in warnings
        else:
            assert GATE not in items and warnings[GATE]["verdict"] == verdict
            assert warnings[GATE]["reasons"] == [f"{verdict}.{field}"]
        if field == "model" and verdict == "conflict":
            assert warnings["trust-only-committed-state"]["verdict"] == "analogue"
        yield {"target": target, "ref": ref, "generation": generation,
               "delivered": sorted(items), "warnings": warnings}


def test_other_task_and_explicit_skill_root_remain_path_only():
    router = "inference-task-router"
    response = cli("skills", "resource", router, "references/routes/debug.json")
    assert set(response) == {"path"}
    root = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
    alternate = cli("skills", "--root", str(root), "resource", router,
                    "references/routes/performance.json")
    assert set(alternate) == {"path"}


def test_record_route(tmp_path):
    assert len(list(probe(tmp_path))) == 8


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(json.dumps(list(probe(Path(directory))), indent=2))
