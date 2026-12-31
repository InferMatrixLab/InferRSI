"""Replay the same task through a checkout or an installed, resealed wheel."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from inferrsi.apps.cli import main
from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI
from inferrsi.knowledge.atomic.checkout import CheckoutRecords, source_root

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
    relative = f"references/routes/{task.removeprefix('task-')}.json"
    path = cli("skills", "resource", "inference-task-router", relative)["path"]
    card = json.loads(Path(path).read_bytes())
    root = source_root()
    records = CheckoutRecords(root) if root else AtomicKnowledgeCLI.for_request(None).records
    index = records.decision_reader().route_items(task, card)
    keys = index[("Accelerator", "Verify")]
    ref, = (ref for ref, key in keys if key == GATE)
    assert ref.removeprefix("package:") not in QUESTION + json.dumps(card)
    return records.generation, ref, set(keys)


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


def test_record_route(tmp_path):
    assert len(list(probe(tmp_path))) == 8


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(json.dumps(list(probe(Path(directory))), indent=2))
