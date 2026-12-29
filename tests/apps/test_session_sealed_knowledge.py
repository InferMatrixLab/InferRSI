"""Follow a sealed Find hit through the public managed-session CLI."""

import hashlib
import json

import pytest

from inferrsi.apps import cli
from inferrsi.apps.delivery.snapshot import Snapshot
from inferrsi.apps.workflows import benchmark_compare
from inferrsi.harness.records import atomic_capture, knowledge_capture
from inferrsi.knowledge import atomic_generation
from tests.apps.test_optimization_session import round_arguments
from tests.apps.test_optimization_session import session as session
from tests.apps.test_optimization_session import task as task
from tests.fixtures.diagnosis import diagnosis_args
from tests.knowledge.test_atomic_generation import build_release, make_author_root, write_json
from tests.knowledge.test_atomic_reader import allow, excerpt


def test_round_cites_sealed_read_and_delivered_atom(session, tmp_path, monkeypatch, capsys):
    generation = build_release(make_author_root(tmp_path), tmp_path / "_atomic", permits=allow)
    module = tmp_path / "knowledge/atomic/generation.py"
    monkeypatch.setattr(atomic_generation, "__file__", str(module))
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", generation)
    assert cli.main(["find", "analysis-example", "--session", str(session),
                     "--kinds", "skill", "--limit", "1", "--no-external"]) == 0
    hit, = json.loads(capsys.readouterr().out)["items"]
    assert cli.main(hit["read_args"]) == 0
    read = json.loads(capsys.readouterr().out)
    path = read["reference"]["path"]
    atom = read["receipt"]["delivered"][0]["ref"]
    assert atom != hit["material_ref"]
    args = round_arguments(session, 2)
    state = session / "state.json"
    before = state.read_bytes()
    with pytest.raises(SystemExit):
        cli.main([*args, "--knowledge-ref", f"{path}#{hit['material_ref']}"])
    assert "delivered resources" in capsys.readouterr().err
    assert state.read_bytes() == before

    read_retained = knowledge_capture.read_retained

    def mismatched_find(root, reference):
        capture = read_retained(root, reference)
        if reference["kind"] == "knowledge_search":
            capture["items"][0]["revision"] = "different-revision"
        return capture

    with monkeypatch.context() as patched:
        patched.setattr(knowledge_capture, "read_retained", mismatched_find)
        with pytest.raises(SystemExit):
            cli.main([*args, "--knowledge-ref", path])
        assert "registered Find" in capsys.readouterr().err
        assert state.read_bytes() == before

    for i, citation in enumerate((path, f"{path}#{atom}"), start=2):
        assert cli.main([*round_arguments(session, i), "--knowledge-ref", citation]) == 0
        capsys.readouterr()
        assert json.loads(state.read_bytes())["rounds"][-1]["knowledge_refs"] == [citation]

    inputs = json.loads(state.read_bytes())["rounds"][0]["contexts"]
    snapshot = Snapshot(session, "comparison")
    campaign = read["context"]["campaign_id"]
    assert benchmark_compare._linked_read(snapshot, campaign, inputs) == inputs[1]
    assert benchmark_compare._linked_read(snapshot, campaign, inputs[::-1]) is None
    other_scope = [{**inputs[0], "diagnosis_id": "other"}, inputs[1]]
    assert benchmark_compare._linked_read(snapshot, campaign, other_scope) is None


def test_scoped_sealed_find_and_read(session, tmp_path, monkeypatch, capsys):
    author = make_author_root(tmp_path)
    original_atom = excerpt("L3")
    original_bytes = original_atom.content["roofline-example.json"]
    original_name = "references/roofline-example.json"
    descriptor_path = author / "compositions/analysis-example.json"
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    fields = descriptor["metadata"]
    fields["sources"].extend(original_atom.metadata["sources"])
    composition = fields["composition"]
    composition["skill"]["resources"][original_name] = "ceiling-l3"
    composition["routes"]["original"] = {"layer": "L3", "required": ["ceiling-l3"]}
    composition["routes"]["steps"].pop("when")
    descriptor["host_original_resources"] = {original_name: "ceiling-l3"}
    write_json(descriptor_path, descriptor)
    generation = build_release(author, tmp_path / "_atomic", permits=allow)
    monkeypatch.setattr(atomic_generation, "__file__", str(
        tmp_path / "knowledge" / "atomic" / "generation.py",
    ))
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", generation)

    def run(arguments):
        assert cli.main(arguments) == 0
        return json.loads(capsys.readouterr().out)

    def reject(arguments, message):
        before = (session / "state.json").read_bytes()
        with pytest.raises(SystemExit) as failure:
            cli.main(arguments)
        assert failure.value.code == 2
        assert message in capsys.readouterr().err
        assert (session / "state.json").read_bytes() == before

    found = run(["find", "analysis-example", "--kinds", "skill", "--limit", "1",
                 "--session", str(session), "--no-external"])
    search_ref = found["reference"]["path"]
    search = knowledge_capture.read_retained(session, found["reference"])
    assert found["knowledge_generation"] == search["request"]["knowledge_generation"] == generation
    hit, = found["items"]
    assert hit["material_ref"] == "package:entry-analysis-example"
    navigation = run(hit["read_args"])
    assert navigation["receipt"]["selection"]["layer"] == "L0"
    assert navigation["search_ref"] == search_ref

    decision = run([*hit["read_args"], "--layer", "L1"])
    assert decision["receipt"]["status"] == "delivered"
    instructions = run([*hit["read_args"], "--layer", "L2", "--max-bytes", "2383"])
    assert instructions["receipt"]["status"] == "delivered"
    assert {row["layer"] for row in instructions["receipt"]["delivered"]} == {"L1", "L2"}
    short = run([*hit["read_args"], "--layer", "L2", "--max-bytes", "2382"])
    assert short["receipt"]["status"] == "over_budget"
    assert not short["receipt"]["delivered"] and not short["context"]["contexts"]

    original = [*hit["read_args"], "--resource", original_name]
    delivered = run([*original, "--max-bytes", str(len(original_bytes))])
    assert delivered["receipt"]["status"] == "delivered"
    assert delivered["knowledge_generation"] == generation
    assert delivered["receipt"]["selection"]["resource"] == original_name
    assert delivered["receipt"]["selection"]["layer"] == "L3"
    saved = knowledge_capture.read_retained(session, delivered["reference"])
    resource, = saved["contexts"][0]["resources"]
    assert knowledge_capture.resource_bytes(resource) == original_bytes
    assert resource["sha256"] == hashlib.sha256(original_bytes).hexdigest()
    atomic_capture.verify_stored(saved)
    assert knowledge_capture.verify_capture(
        (session / delivered["reference"]["path"]).read_bytes(),
    )[0] == saved
    refused = run([*original, "--max-bytes", str(len(original_bytes) - 1)])
    assert refused["receipt"]["status"] == "over_budget"
    assert refused["context"]["contexts"] == []
    absent = run([*hit["read_args"], "--resource", "assets/missing.bin"])
    assert absent["receipt"]["status"] == "resource_unavailable"
    assert absent["context"]["contexts"] == []
    contexts = json.loads((session / "state.json").read_text())["contexts"]
    assert [context["search_ref"] for context in contexts[1:]] == [search_ref] * 7

    altered = list(hit["read_args"])
    altered[altered.index("--revision") + 1] = "wrong-revision"
    reject(altered, "hit and revision")
    with monkeypatch.context() as environment:
        environment.delenv("INFERRSI_KNOWLEDGE_GENERATION")
        reject(hit["read_args"], "original Find generation")
    run(diagnosis_args(session, "benchmarks", "session"))
    reject(hit["read_args"], "current diagnosis and condition")

    manual = tmp_path / "manual"
    manual.mkdir()
    write_json(manual / "campaign.json", {"campaign_id": "manual"})
    found = run(["find", "analysis-example", "--kinds", "skill", "--limit", "1",
                 "--session", str(manual), "--no-external"])
    assert found["knowledge_generation"] == generation
    hit, = found["items"]
    opened = run(hit["read_args"])
    assert opened["knowledge_generation"] == generation
    atomic_capture.verify_stored(knowledge_capture.read_retained(manual, opened["reference"]))

    custom = tmp_path / "custom"
    owner = custom / "manual-example"
    owner.mkdir(parents=True)
    (owner / "SKILL.md").write_text(
        "---\nname: manual-example\ndescription: local example\n---\nManual example.\n",
        encoding="utf-8",
    )
    local = run(["find", "manual-example", "--skill-root", str(custom),
                 "--session", str(manual), "--no-external"])
    assert local["sources"] == ["checkout"]
    assert "knowledge_generation" not in local
    content = run(local["items"][0]["read_args"])["content"]
    assert content.encode() == (owner / "SKILL.md").read_bytes()
