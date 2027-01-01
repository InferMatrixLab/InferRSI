"""Run both readers through the isolated project worker without installing either dependency."""

import hashlib
import json
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.integrations import external_channels
from inferrsi.apps.integrations.mindie import mcp, project
from inferrsi.apps.integrations.mindie.context import export_context
from tests.apps.test_mindie_runtime import reader as reader

_REF = "mindie://operators/units/unit-tail@3"
_BASE = "mindie://operators/units/unit-base@1"
_FOREIGN = "mindie://operators/units/unit-foreign@1"


@pytest.fixture
def adapter(reader, tmp_path, monkeypatch):
    grant, metadata = reader
    # Keep a working legacy library in the same interpreter to catch implicit fallback.
    site = metadata.parent.parent
    dist = site / "mindie_agent-1.2.3.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: mindie-agent\nVersion: 1.2.3\n")
    package = site / "mindie_agent"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "knowledge.py").write_text('''
import os
from types import SimpleNamespace as Row

KbQueryRequest = KbExplainRequest = Row


def unit(name, revision=1, domain="operators", closure=(), layer="feed"):
    path = domain + "/vector"
    uid = "unit-" + name
    return Row(unit_id=uid, revision=revision, closure=closure, node_path=path,
               source_layer=layer, ref=f"mindie://{path}/{uid}@{revision}")


base = unit("base")
tail = unit("tail", 3, closure=("unit-base",))
foreign = unit("foreign", domain="operators-extra")
unknown = unit("unknown")
blocked = unit("blocked", closure=("unit-foreign",))
private = unit("private", layer="local")


def view(u, state="matched", **fields):
    return Row(**vars(u), applicability_state=state, ready_to_apply=state == "matched",
               missing_conditions=() if state == "matched" else ("soc",),
               title="Vector", summary="Alignment", **fields)


class SnapshotManager:
    def __init__(self, *, kb_root):
        assert "MINDIE_KB_FEEDS_ROOT" not in os.environ
        self.root = kb_root

    def current(self, *, read_only):
        assert read_only
        return Row(snapshot_digest="sha256:" + (self.root / "generation").read_text(),
                   feeds_root=self.root / "feeds/r/test",
                   units=(tail, base, foreign, unknown, blocked, private))


class Engine:
    def kb_query(self, req):
        assert req.node_prefix == "operators" and req.navigation_only is True
        if req.query == "broken":
            raise ValueError("PRIVATE_SOURCE")
        if req.query == "mixed":
            assert req.conditions == {"soc": "A"}
            cards = [view(unknown, "unknown"), view(foreign), view(blocked), view(private),
                     view(tail), view(base)]
        else:
            cards = [view(tail)]
        return Row(cards=cards, foundation_cards=(), omitted_count=0, navigation_only=True,
                   budget_met=True, usage=Row(estimated_tokens=42))

    def kb_explain(self, req):
        # A native lookup by id alone could follow a relocation to a different domain.
        assert req.refs == (tail.ref,)
        assert req.known_refs in ((), (base.ref,), (tail.ref,))
        if req.conditions.get("unexpected"):
            return Row(units=(view(foreign, body="PRIVATE_SOURCE"),), requires=(),
                       unresolved=(), budget_met=True)
        if req.conditions.get("fail") or req.token_budget == 512 or tail.ref in req.known_refs:
            excluded = (tail.ref,) if req.token_budget == 512 else ()
            return Row(units=(), requires=(), known_ref_hits=req.known_refs,
                       budget_excluded=excluded, budget_met=not excluded, ready_to_apply=False)
        dependencies = () if req.known_refs else (view(base, body="Base"),)
        return Row(units=(view(tail, body="Vector body"),), requires=dependencies,
                   known_ref_hits=req.known_refs, budget_excluded=(),
                   budget_met=True, ready_to_apply=True)


def create_read_engine(*, snapshot):
    assert snapshot.units[0] is tail
    return Engine()
''', encoding="utf-8")
    kb = tmp_path / "kb"
    (kb / "feeds/r/test").mkdir(parents=True)
    (kb / "generation").write_text("a" * 64)
    adapter = tmp_path / "adapter.json"
    adapter.write_text(json.dumps({"python": grant["python"], "kb_root": str(kb),
                                   "engine_config": grant["engine"]}))
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("MINDIE_KB_FEEDS_ROOT", str(tmp_path / "unapproved"))
    return adapter


def test_unified_find_read_and_evidence(adapter, tmp_path, capsys):
    def cli(*args):
        assert main(list(args)) == 0
        return json.loads(capsys.readouterr().out)

    enabled = cli("mindie", "enable", "--adapter-config", str(adapter),
                  "--reader-backend", "unified", "--domain", "operators")
    assert enabled["reader_backend"] == "unified"
    assert enabled["component_version"] == "1.2.3"
    assert cli("mindie", "describe")["snapshot_digest"] == "sha256:" + "a" * 64
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"query": "mixed", "conditions": {"soc": "A"}, "limit": 1}))
    response = cli("find", "--input", str(request))
    hit, = response["items"]
    assert hit["locator"] == _REF
    assert "Vector body" not in json.dumps(response)
    assert response["result"]["cards"][0]["native_ref"] == "mindie://operators/vector/unit-tail@3"
    assert response["result"]["excluded_conditions"]["unknown"] == 1
    read = cli(*hit["read_args"])
    assert read["delivered_refs"] == [_BASE, _REF]
    assert read["result"]["units"][0]["content"] == "Vector body"
    query_dir = Path(response["receipt_directory"])
    read_dir = Path(read["receipt_directory"])
    for folder in (query_dir, read_dir):
        receipt = json.loads((folder / "receipt.json").read_bytes())
        assert receipt["reader_backend"] == "unified"
        assert receipt["snapshot_digest"] == enabled["snapshot_digest"]
        for name in ("input.json", "result.json"):
            digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
            assert receipt["sha256"][name] == digest
    (tmp_path / "campaign.json").write_text('{"campaign_id": "test"}')
    target = export_context(
        tmp_path, context_id="read", query_input=query_dir / "input.json",
        query_result=query_dir / "result.json", explain_input=read_dir / "input.json",
        explain_result=read_dir / "result.json", query_exit_code=0, explain_exit_code=0,
    )
    imported = json.loads((target / "receipt.json").read_bytes())
    assert imported["delivered_refs"] == [_BASE, _REF]
    assert imported["snapshot_digest"] == enabled["snapshot_digest"]
    assert "Vector body" in (target / "reviewed-context.txt").read_text()


def test_unified_mcp_requires_exact_domain_and_dependency_closure(adapter):
    project.enable(adapter, "operators", reader_backend="unified")

    def explain(**args):
        return mcp._reply("tools/call", {"name": "knowledge_explain", "arguments": args})

    response = explain(refs=[_REF], known_refs=[_BASE])
    assert not response["isError"]
    assert response["structuredContent"]["result"]["requires"] == []
    known = explain(refs=[_REF], known_refs=[_REF])["structuredContent"]["result"]
    assert known["known_ref_hits"] == [_REF] and not known["units"] and not known["unresolved"]
    short = explain(refs=[_REF], token_budget=512)["structuredContent"]["result"]
    assert not short["budget_met"] and short["budget_excluded"] == short["unresolved"] == [_REF]
    for args in (
        {"refs": [_FOREIGN]}, {"refs": [_REF], "known_refs": [_FOREIGN]},
        {"refs": [_REF.replace("@3", "@2")]}, {"refs": [_REF.replace("unit-tail", "tail")]},
        {"refs": [_REF.replace("tail@3", "blocked@1")]},
        {"refs": [_REF.replace("tail@3", "private@1")]},
    ):
        refused = explain(**args)
        assert refused["isError"] and "exact reference" in refused["content"][0]["text"]
    refused = explain(refs=[_REF], conditions={"unexpected": True})
    assert refused["isError"] and "PRIVATE_SOURCE" not in json.dumps(refused)
    missing = explain(refs=[_REF], conditions={"fail": True})["structuredContent"]["result"]
    assert not missing["units"] and missing["unresolved"]
    with pytest.raises(ValueError, match="receipt") as failure:
        project.call("query", {"query": "broken"})
    receipt = Path(str(failure.value).split("receipt is in ")[1])
    assert "PRIVATE_SOURCE" not in (receipt / "result.json").read_text()
    assert json.loads((receipt / "receipt.json").read_bytes())["exit_code"] == 1


def test_navigation_withholds_unknown_and_excludes_unapproved_units(adapter):
    project.enable(adapter, "operators", reader_backend="unified")
    request = {"query": "mixed", "conditions": {"soc": "A"}}
    result = project.call("query", request)["result"]
    assert [card["ref"] for card in result["cards"]] == [_REF, _BASE]
    assert not result["unverified_cards"]
    result = project.call("query", {**request, "include_unknown": True})["result"]
    unknown, = result["unverified_cards"]
    assert unknown["match_status"] == "condition_unknown"
    assert unknown["missing_conditions"] == ["soc"] and not unknown["ready_to_apply"]


def test_grants_do_not_fall_back_or_follow_snapshot_replacement(adapter, tmp_path):
    assert project.enable(adapter, "operators")["component_version"] == "0.13.13"
    path = project._grant_path(Path.cwd())
    legacy = json.loads(path.read_bytes())
    legacy.pop("reader_backend", None)
    path.write_bytes(project._json(legacy))
    assert project.describe()["component_version"] == "0.13.13"
    assert project.describe()["reader_backend"] == "legacy"
    with pytest.raises(ValueError):
        project.enable(adapter, "missing", reader_backend="unified")
    assert json.loads(path.read_bytes()) == legacy
    project.enable(adapter, "operators", reader_backend="unified", default_find=True,
                   backend="ascend")
    assert project.describe()["default_find_backend"] == "ascend"
    binding = external_channels.freeze_project(source="mindie-agent")
    channel = external_channels.external_channels(source="mindie-agent").named("mindie-agent")
    assert channel.read(_REF, expected_revision="3") == "Vector body"
    (tmp_path / "kb/generation").write_text("b" * 64)
    assert not project.describe()["available"]
    with pytest.raises(ValueError, match="snapshot changed"):
        channel.read(_REF)
    project.enable(adapter, "operators", reader_backend="unified")
    assert external_channels.freeze_project(source="mindie-agent") != binding
    with pytest.raises(ValueError):
        channel.read(_REF)
    grant = json.loads(path.read_bytes())
    path.write_bytes(project._json({**grant, "reader_backend": "unknown"}))
    assert not project.describe()["available"]
    assert project.enable(adapter, "operators", reader_backend="legacy")["available"]
    project.disable()
    assert not project.describe()["available"]
