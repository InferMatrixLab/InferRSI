"""Delivery through the public parser, with a sealed Record fixture and real grants."""

import asyncio
import json
import runpy
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI
from inferrsi.knowledge.atomic import knowledge_operations, records
from inferrsi.knowledge.atomic.json import stable_json
from inferrsi.knowledge.atomic.library import InstalledKnowledge
from inferrsi.knowledge.atomic.read_contract import DECISION_PURPOSES
from tests.knowledge.test_eligibility import END, NOW, TARGET
from tests.knowledge.test_installed_decisions import prepare


@pytest.fixture
def installed(monkeypatch, tmp_path):
    library, request, _ = prepare(monkeypatch)
    cli = AtomicKnowledgeCLI(library.source)
    monkeypatch.setattr(AtomicKnowledgeCLI, "for_request", lambda *a, **kw: cli)
    monkeypatch.setattr(InstalledKnowledge, "for_request", lambda *a, **kw: library)
    monkeypatch.setattr(knowledge_operations, "_now", lambda: END)
    path = tmp_path / "conditions.json"
    path.write_bytes(stable_json(TARGET))
    return request, ["--purpose", "action", "--conditions", str(path)]


def test_find_uses_only_scoped_hits_and_read_rechecks_at_the_deadline(
    installed, capsys, monkeypatch, tmp_path,
):
    request, options = installed
    clock = [NOW]
    monkeypatch.setattr(records, "_now", lambda: clock[0])
    find = ["find", "cache", "--no-external", "--limit", "1", "--decision-cards", *options]
    assert main(find) == 0
    hit, = json.loads(capsys.readouterr().out)["items"]
    assert [i["id"] for i in hit["decision_view"]["items"]] == ["a", "b", "c"]
    assert not {"material_read_args", "decision_card"} & hit.keys()
    args = hit["read_args"]
    assert args[:4] == ["read", request.ref, "--revision", request.revision]
    clock[0] = END
    (tmp_path / "conditions.json").unlink()
    assert main(args) == 0
    text = capsys.readouterr().out
    read = json.loads(text)
    assert stable_json(read["decision_view"]) in text.encode()
    assert read["decision_receipt"]["binding"] == hit["decision_receipt"]["binding"]
    assert [i["id"] for i in read["decision_view"]["items"]] == ["a", "c"]
    assert "15.80%" not in text
    for changed in (
        [*args, "--purpose", "mechanism"],
        [*args, "--history", "--layer", "L3"],
        [*args, "--material"],
        [*args[:-1], args[-1].replace("910B1", "910B")],
        [*args[:-1], args[-1].replace("fixture-generation", "other-generation")],
        [*args[:-1], "{}"],
    ):
        with pytest.raises(SystemExit):
            main(changed)
        assert not capsys.readouterr().out


@pytest.mark.parametrize("modes", ["0", "1"])
def test_workswarm_native_round_trip_uses_the_shared_parser_and_preserves_visible_bytes(
    installed, capsys, monkeypatch, modes,
):
    monkeypatch.setenv("INFERRSI_WORKSWARM_OPERATION_MODES", modes)
    request, _ = installed
    clock = [NOW]
    monkeypatch.setattr(records, "_now", lambda: clock[0])

    class Tool:
        def __init__(self, card):
            self.card = card

    api = SimpleNamespace(Tool=Tool, ToolCard=SimpleNamespace,
                          ToolExposure=SimpleNamespace(DIRECT="direct"))
    monkeypatch.setitem(sys.modules, "openjiuwen.core.foundation.tool", api)
    path = Path(__file__).parents[2] / "plugins/workswarm/inferrsi/tools/knowledge_tool.py"
    module = runpy.run_path(str(path))
    paths = []

    def launcher(args):
        assert (args[:3] == ["plugin", "invoke", "standalone_local"]) == (modes == "1")
        if "--conditions" in args:
            paths.append(Path(args[args.index("--conditions") + 1]))
        assert main(args) == 0
        return json.loads(capsys.readouterr().out)

    monkeypatch.setitem(module["_find"].__globals__, "_run", launcher)
    find, read = module["InferRSIFindTool"](), module["InferRSIReadTool"]()
    properties = find.card.input_params["properties"]
    assert {"purpose", "conditions"} <= properties.keys()
    assert properties["purpose"]["enum"] == list(DECISION_PURPOSES)
    assert "purpose" in properties["conditions"]["description"]
    options = {"query": "cache", "purpose": "action", "conditions": TARGET}
    found = asyncio.run(find.invoke(options))
    assert len(paths) == 1 and not paths[0].exists()
    hit, = found["matches"]
    assert "15.80%" not in find.render_for_llm(found)

    # The facts fit the input budget, but percent-encoding them can overflow a Read target.
    facts = dict(TARGET, workload="语音视频对话摘要" * 120)
    assert len(stable_json(facts)) < module["TARGET_LIMIT"]
    oversized = asyncio.run(find.invoke({**options, "conditions": facts}))
    assert oversized["matches"] == [] and oversized["no_match"] is True
    omitted, = oversized["omissions"]
    assert omitted["reason"] == "read_target_too_long"
    assert omitted["limit_chars"] == read.card.input_params["properties"]["target"]["maxLength"]
    assert "conditions" in oversized["next_step"] and not paths[-1].exists()

    clock[0] = END
    result = asyncio.run(read.invoke(hit["read"]))
    visible = read.render_for_llm(result).encode()
    assert result["ref"] == request.ref and b"15.80%" not in visible
    raw = stable_json(result["decision_view"])
    assert raw in visible and sha256(raw).hexdigest() == result["decision_receipt"]["sha256"]
    target = hit["read"]["target"]
    for suffix in ("&material=1", "&history=1", "&layer=L3", "&conditions=path"):
        assert "error" in asyncio.run(read.invoke({"target": target + suffix}))
    for changes in ({"conditions": "file"}, {"purpose": None}, {"as_of": "yesterday"}):
        assert "error" in asyncio.run(find.invoke({**options, **changes}))


def test_collect_and_catalog_use_sealed_contexts_only(installed, capsys, tmp_path, monkeypatch):
    request, options = installed
    monkeypatch.setattr(knowledge_operations, "knowledge_records",
                        lambda: pytest.fail("opened unsealed catalog"))
    assert main(["read", request.ref, "--revision", request.revision,
                 "--max-bytes", "65536", *options]) == 0
    direct = json.loads(capsys.readouterr().out)
    collect = ["collect", "--id", request.ref, "--backend", "ascend", *options]
    catalog = ["catalog-select", "cache", *options]
    assert main(catalog) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert "15.80%" not in repr(prepared)
    selection = tmp_path / "selection.json"
    selection.write_bytes(stable_json({
        "snapshot_id": prepared["snapshot_id"],
        "selections": [{"ref": request.ref, "questions": [], "reason": "layout", "layer": "L1"}],
    }))
    for command in (collect, [*catalog, "--selection", str(selection)]):
        assert main(command) == 0
        text = capsys.readouterr().out
        assert "15.80%" not in text and "Unselected raw source" not in text
        context, = json.loads(text)["contexts"]
        assert context["content"].encode() == stable_json(direct["decision_view"])
        assert context["decision_receipt"] == direct["decision_receipt"]
        assert main([*command, "--context-bytes", "1"]) == 0
        text = capsys.readouterr().out
        assert not json.loads(text)["contexts"]
        assert "context_limit" in text and "Check cache" not in text


@pytest.mark.parametrize("projection", ["full", "short"])
def test_catalog_assessments_cite_only_delivered_decision_bytes(
    installed, capsys, tmp_path, projection, monkeypatch,
):
    from inferrsi.apps.workflows.catalog_selection import confirm_catalog_evidence

    request, options = installed
    monkeypatch.setattr(records, "_now", lambda: NOW)
    command = ["catalog-select", "cache", "--projection", projection, *options]
    assert main(command) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["prompt_version"] == "catalog-select-decision-v1"
    assert "Omit purpose" in prepared["prompt"]["instructions"]
    selection = tmp_path / "selection.json"
    command.extend(["--selection", str(selection)])
    answer = {
        "snapshot_id": prepared["snapshot_id"],
        "selections": [{"ref": request.ref, "questions": [], "reason": "layout"}],
    }
    selection.write_bytes(stable_json(answer))
    assert main(command) == 0
    delivered, = json.loads(capsys.readouterr().out)["contexts"]
    assessment = {
        "ref": delivered["ref"], "revision": delivered["revision"], "path": "decision_view",
        "quote": "检视分片", "claim": "review layout", "verdict": "analogue",
        "reason": "method only", "missing": ["measurement"], "validation_step": "compare",
    }
    assert assessment["quote"] in delivered["content"] and "Stale 15.80%" in delivered["content"]
    monkeypatch.setattr(records, "_now", lambda: END)
    selection.write_bytes(stable_json({**answer, "assessments": [assessment]}))
    assert main(command) == 0
    result = json.loads(capsys.readouterr().out)
    context, = result["contexts"]
    assert "15.80%" not in context["content"]
    confirmed, = result["assessments"]
    assert confirmed["resource_sha256"] == sha256(context["content"].encode()).hexdigest()
    assert confirmed["resource_sha256"] == context["decision_receipt"]["sha256"]
    assert confirmed["source_verification_upgraded"] is False
    assert result["retrieval"]["assessments"] == [confirmed]
    for changes, extra in (
        ({"quote": "Stale 15.80%"}, []), ({"quote": "Unselected raw source text"}, []),
        ({"path": "record.json"}, []), ({"revision": "another revision"}, []),
        ({"ref": "package:other"}, []), ({}, ["--context-bytes", "1"]),
    ):
        selection.write_bytes(stable_json({**answer, "assessments": [{**assessment, **changes}]}))
        with pytest.raises(SystemExit) as error:
            main([*command, *extra])
        assert error.value.code == 2
        streams = capsys.readouterr()
        assert not streams.out and "Assessment quote" in streams.err

    receipt = context["decision_receipt"]
    for changes in (
        {"content": context["content"].replace("Check cache.", "Check other.")},
        {"decision_receipt": {**receipt, "sha256": "0" * 64}},
        {"decision_receipt": {**receipt, "binding": {"ref": "package:other"}}},
        {"resources": [{"path": "record.json", "content": "检视分片", "sha256": "0" * 64}]},
    ):
        tampered = {**result, "contexts": [{**context, **changes}]}
        with pytest.raises(ValueError, match="Assessment quote"):
            confirm_catalog_evidence(tampered, [assessment])
        if "resources" in changes:
            with pytest.raises(ValueError, match="Assessment quote"):
                confirm_catalog_evidence(tampered, [{**assessment, "path": "record.json"}])


def test_explicit_decision_never_falls_through_to_legacy_or_external_sources(installed, capsys):
    request, options = installed
    for command in (
        ["find", "cache", "--skill-root", "."], ["find", "cache", "--kinds", "case"],
        ["find", "cache", "--external-source", "mindie-agent", "--backend", "ascend"],
        ["collect", "--kind", "skill"], ["collect", "--id", request.ref, "--material"],
        ["collect", "--store", "."], ["catalog-select", "cache", "--store", "."],
    ):
        with pytest.raises(SystemExit) as error:
            main([*command, *options])
        assert error.value.code == 2
        streams = capsys.readouterr()
        assert not streams.out and "unrecognized arguments" not in streams.err


def test_read_show_list_and_context_deliver_the_same_scoped_bytes(installed, capsys, tmp_path):
    request, options = installed
    name = request.ref.removeprefix("package:")
    read = ["read", request.ref, "--revision", request.revision]
    assert main([*read, *options]) == 0
    output = capsys.readouterr().out
    result = json.loads(output)
    view = result["decision_view"]
    body = stable_json(view)
    assert body in output.encode() and "15.80%" not in output
    assert [i["id"] for i in view["items"]] == ["a", "c"]
    assert result["decision_receipt"]["sha256"] == sha256(body).hexdigest()
    receipt = stable_json(result["decision_receipt"])
    for args in (
        ["knowledge", "show", name],
        ["knowledge", "list", "--json"],
        ["knowledge", "list", "--explain"],
        ["context", "--id", request.ref],
        ["context", "--repo-type", "vllm_omni", "--backend", "ascend"],
    ):
        assert main([*args, *options]) == 0
        text = capsys.readouterr().out
        assert "15.80%" not in text and "Unselected raw source" not in text
        assert body in text.encode() and receipt in text.encode()
    path = tmp_path / "context.md"
    assert main(["context", "--id", name, *options, "--output", str(path)]) == 0
    assert path.read_bytes() == text.encode()


def test_inventory_is_not_a_decision_or_an_original(installed, capsys):
    request, _ = installed
    for args in (["knowledge", "list", "--explain"], ["context", "--id", request.ref]):
        assert main(args) == 0
        output = capsys.readouterr().out
        assert "requires_decision" in output
        assert "15.80%" not in output and "Check cache" not in output
    read = ["read", request.ref, "--layer", "L3", "--revision", request.revision]
    with pytest.raises(SystemExit):
        main(read)
    assert not capsys.readouterr().out
    assert main([*read, "--history"]) == 0
    assert "15.80%" in json.loads(capsys.readouterr().out)["bodies"][0]["text"]


@pytest.mark.parametrize("body", [
    '{"hardware":"910B","hardware":"910B1"}', '[]', '{"as_of":"2025-01-01"}',
    '{"backend":"cuda"}', '{"backend":true}',
])
def test_no_ambiguous_conditions_or_caller_supplied_clock(installed, tmp_path, capsys, body):
    _, options = installed
    (tmp_path / "conditions.json").write_text(body, encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["knowledge", "list", "--backend", "ascend", "--json", *options])
    assert error.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out and "unrecognized arguments" not in streams.err


def test_conditions_and_history_cannot_fall_through_to_another_reader(installed, capsys):
    request, options = installed
    read = ["read", request.ref, "--revision", request.revision]
    for args in (
        ["knowledge", "list", "--json", *options[2:]],
        ["read", request.ref, *options],
        [*read, "--history"],
        [*read, "--history", "--layer", "L3", *options],
        [*read, "--layer", "L3", *options],
        [*read, "--store", ".", *options],
    ):
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2
        streams = capsys.readouterr()
        assert not streams.out and "unrecognized arguments" not in streams.err
