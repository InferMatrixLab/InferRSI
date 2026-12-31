import hashlib
import json
import re
import shutil
from pathlib import Path
from zipfile import ZipFile

import pytest

from inferrsi.apps.cli import main, task_intake
from inferrsi.apps.cli.intake_contract import IntakeError
from inferrsi.knowledge import atomic_generation
from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import PUBLIC_TASKS, InstalledGeneration
from inferrsi.knowledge.atomic_reader import AtomicReader
from inferrsi.knowledge.knowledge_operations import UnavailableRevision
from inferrsi.knowledge.skill_catalog import primary_task_instructions, skill_resource
from tests.knowledge import pinned_library_fixtures as fixtures

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/atomic-reader"
OLD = json.loads((FIXTURES / "task-domain-v0.3.4.json").read_bytes())
ROUTER = "inference-task-router"
LIBRARY = Path("src/inferrsi/knowledge/data/skill_library")
INTAKE_SOURCES = {
    "task-day-0": "7626c58f8158986770f0515888572ebb550d1751",
    "task-performance": "3b39dba9a02b14f5959a1be9740f9884226f8cca",
}
CURRENT_SOURCES = {
    "task-day-0": "7626c58f8158986770f0515888572ebb550d1751",
    "task-independent-engine": "a55f2764d884439585b33de0d29b9388b63713c0",
    "task-performance": "2696436b07765009545c976872e019515cd2d25f",
    "inference-task-router": "37369503270dac3ca1b0bd053b4d43621be5e5c6",
}
PERFORMANCE_ATOM_SOURCES = {
    f"package:task-performance-{suffix}": CURRENT_SOURCES["task-performance"]
    for suffix in (
        "navigation", "intake-prelude", "release-procedure", "support", "acceptance",
    )
}
TASK_ATOM_SOURCES = {
    **PERFORMANCE_ATOM_SOURCES,
    **{
        f"package:task-day-0-{suffix}": CURRENT_SOURCES["task-day-0"]
        for suffix in (
            "acceptance", "intake-prelude", "intake-schema", "navigation",
            "procedure", "support",
        )
    },
    **{
        f"package:task-independent-engine-{suffix}": CURRENT_SOURCES["task-independent-engine"]
        for suffix in (
            "acceptance", "condition", "navigation", "procedure", "route-card", "support",
        )
    },
    "package:task-performance-intake-schema": INTAKE_SOURCES["task-performance"],
    **{
        f"package:task-router-{suffix}": CURRENT_SOURCES["inference-task-router"]
        for suffix in ("conditions", "handoff", "navigation")
    },
}
INTAKE_RESOURCE = "references/intake.json"
CURRENT_ROUTE_CARDS = {
    "task-independent-engine": {
        "bytes": 926,
        "sha256": "122c1bde4276b4838adff2a032183ba9b73820a9c797a5436b6eebf093c02967",
        "seed_owners": {
            "audit-llama-runtime-state": "systems/engines/llama-cpp/audit-llama-runtime-state",
            "inference-benchmark-design": "playbooks/measurement/inference-benchmark-design",
            "os-process-placement": "systems/platforms/host/os-process-placement",
        },
    },
}


def route_card(name):
    return {**OLD["entries"][name]["route_card"], **CURRENT_ROUTE_CARDS.get(name, {})}


@pytest.mark.parametrize("name", [
    "task-performance-navigation", "task-performance-intake-prelude",
    "task-performance-release-procedure", "task-performance-support",
    "task-performance-acceptance", "optimization-search-policy.original",
])
def test_performance_instructions_replay_after_author_edits(tmp_path, monkeypatch, name):
    # Replay these historical spans even after the live descriptors move to a newer source.
    with ZipFile(FIXTURES / "performance-instruction-descriptors.zip") as archive:
        snapshot = archive.read("descriptors.json")
    # The whole mapping is pinned so a different valid span cannot replace a named one.
    assert hashlib.sha256(snapshot).hexdigest() == (
        "e15918d678fa2822728cba55666cb160784a6ee03d734dfb3f5baff21f237ab5"
    )
    spec = json.loads(snapshot)[name]
    descriptor = tmp_path / f"{name}.json"
    descriptor.write_text(json.dumps(spec), encoding="utf-8")
    metadata = spec["metadata"]
    span = metadata["atom"]["source_span"]
    source = metadata["sources"][span["source_index"]]
    checkout = tmp_path / "checkout"
    edited = checkout / source["path"]
    edited.parent.mkdir(parents=True)
    edited.write_bytes(b"Updated instructions.\n")
    monkeypatch.setattr(fixtures, "REPO", checkout)

    author, pinned = tmp_path / "author", tmp_path / "pinned"
    (author / "atoms").mkdir(parents=True)
    body = fixtures.stage_library_atom(descriptor, author, pinned)
    raw = (pinned / source["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source["sha256"].removeprefix("sha256:")
    assert body == raw[slice(*span["byte_range"])]
    assert hashlib.sha256(body).hexdigest() == span["sha256"].removeprefix("sha256:")


@pytest.fixture(scope="module")
def generation(tmp_path_factory):
    stage = tmp_path_factory.mktemp("task-domain").resolve()
    root, original, source = stage / "_atomic", stage / "release", stage / "authored"
    published = {}
    for item in OLD["entries"].values():
        published[item["source"]] = item["original_sha256"]
        if card := item.get("route_card"):
            published[card["source"]] = card["sha256"]
    with ZipFile(FIXTURES / "task-sources-v0.3.4.zip") as archive:
        assert set(archive.namelist()) == published.keys()
        for path, expected in published.items():
            data = archive.read(path)
            assert hashlib.sha256(data).hexdigest() == expected
            target = original / LIBRARY / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    library = ROOT / "src/inferrsi/knowledge"
    def copy_descriptor(family, name):
        directory = library / family
        dest = source / family
        dest.mkdir(exist_ok=True, parents=True)
        descriptor = directory / f"{name}.json"
        shutil.copyfile(descriptor, dest / descriptor.name)
        spec = json.loads(descriptor.read_bytes())
        for item in spec.get("content", {}).values():
            if path := item.get("path"):
                shutil.copyfile(directory / path, dest / path)
        return spec["metadata"]

    atoms = set()
    for task in OLD["entries"]:
        spec = copy_descriptor("compositions", task)
        atoms.update(node["ref"].split(":", 1)[1] for node in spec["composition"]["nodes"].values())
    source_roots = {
        OLD["commit"]: original,
        CURRENT_SOURCES["task-day-0"]: ROOT,
        CURRENT_SOURCES["task-independent-engine"]: ROOT,
        CURRENT_SOURCES["inference-task-router"]: ROOT,
    }
    for atom in sorted(atoms):
        if commit := PERFORMANCE_ATOM_SOURCES.get(f"package:{atom}"):
            pinned = source_roots.setdefault(commit, stage / commit)
            fixtures.stage_library_atom(library / "atoms" / f"{atom}.json", source, pinned)
        else:
            copy_descriptor("atoms", atom)
    performance_commit = INTAKE_SOURCES["task-performance"]
    source_roots[performance_commit] = stage / performance_commit
    snapshot = source_roots[performance_commit] / LIBRARY / "tasks/task-performance"
    snapshot.mkdir(parents=True)
    with ZipFile(FIXTURES / "task-performance-sources.zip") as archive:
        for filename in ("SKILL.md", "intake.json"):
            (snapshot / filename).write_bytes(archive.read(f"{performance_commit}/{filename}"))
    generation_id = build_generation(source, root, permits=lambda pin, op: True,
                                     source_roots=source_roots)
    return root / "skills", InstalledGeneration(root, expected=generation_id), source_roots


@pytest.mark.parametrize("name", sorted(OLD["entries"]))
def test_all_published_task_owners_and_host_instructions(generation, name):
    skills, installed, source_roots = generation
    before = OLD["entries"][name]
    ref = installed.skills[name]
    assert ref == before["target"]
    revision = installed.catalog[ref]["revision"]
    _, bundle = installed.read_resolved(ref, revision=revision)
    assert bundle.metadata["state"] == "candidate"
    assert bundle.metadata["empirical_validation"] == "not_run"
    source = bundle.metadata["sources"][0]
    assert source["commit"] == OLD["commit"] and source["sha256"] == before["original_sha256"]
    original = (source_roots[OLD["commit"]] / LIBRARY / before["source"]).read_bytes()
    assert len(original) == before["original_bytes"]
    assert hashlib.sha256(original).hexdigest() == before["original_sha256"]
    header = bundle.content["host-header.yaml"]
    assert hashlib.sha256(header).hexdigest() == before["header_sha256"]
    assert original.startswith(header)
    assert hashlib.sha256(original[len(header):]).hexdigest() == before["body_sha256"]
    host_guide = (skills / name / "SKILL.md").read_bytes()
    guide_commit = CURRENT_SOURCES.get(name, OLD["commit"])
    guide_root = source_roots[guide_commit] / LIBRARY
    expected_guide = (guide_root / before["source"]).read_bytes()
    # The installed guide follows its sealed source revision even after authoring advances.
    assert host_guide == expected_guide
    for old_ref, old_revision in before["original_refs"].items():
        with pytest.raises(UnavailableRevision):
            installed.read_resolved(old_ref, revision=old_revision)
    assert set(installed.tasks) == PUBLIC_TASKS == OLD["entries"].keys() - {ROUTER}
    if name == ROUTER:
        with pytest.raises(ValueError, match="Not a primary inference task skill"):
            primary_task_instructions(skills, name)
        return
    instructions = primary_task_instructions(skills, name).encode()
    if name in CURRENT_SOURCES:
        assert instructions == primary_task_instructions(guide_root / "tasks", name).encode()
    else:
        assert len(instructions) == before["enter_instruction_bytes"]
        assert hashlib.sha256(instructions).hexdigest() == before["enter_instruction_sha256"]
    card = route_card(name)
    data = skill_resource(skills, ROUTER, card["public_relative_path"]).read_bytes()
    assert len(data) == card["bytes"] and hashlib.sha256(data).hexdigest() == card["sha256"]
    assert set(json.loads(data)["candidate_skill_ids"]) == card["seed_owners"].keys()


@pytest.mark.parametrize("name", sorted(PUBLIC_TASKS))
def test_read_task_delivers_primary_program(generation, monkeypatch, capsys, name):
    skills, installed, _ = generation
    monkeypatch.setattr(atomic_generation, "__file__",
                        str(skills.parents[1] / "knowledge/atomic/generation.py"))
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", installed.generation)

    checkout = ROOT / LIBRARY
    for root, options in ((skills, []), (checkout, ["--root", str(checkout)])):
        assert main(["read", "--task", name, *options]) == 0
        assert json.loads(capsys.readouterr().out) == {
            "name": name, "instructions": primary_task_instructions(root, name),
        }


@pytest.mark.parametrize("name", [ROUTER, "nonexistent-task"])
def test_read_task_rejects_non_primary(capsys, name):
    root = str(ROOT / LIBRARY)
    with pytest.raises(SystemExit) as rejection:
        main(["read", "--task", name, "--root", root])
    assert rejection.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert name in output.err


@pytest.mark.parametrize("argv", [
    ["skills", "enter", "task-debug"],
    ["skills", "--root", "missing", "enter", "task-debug"],
    ["skills", "--root=missing", "enter", "task-debug"],
    ["skills", "enter", "task-performance", "--native"],
    ["skills", "--root", "missing", "enter", "task-performance", "--native", "cann"],
    [
        "skills", "enter", "task-performance", "--native", "vllm-ascend",
        "--target-revision", "v1.0", "--target-checkout", "checkout", "--target-context", "test",
    ],
])
def test_retired_entry_only_reports_migration(argv, capsys):
    with pytest.raises(SystemExit) as rejection:
        main(argv)
    assert rejection.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "skills enter has retired. Use inferrsi read --task NAME" in output.err
    for arg in argv:
        if arg.startswith("--"):
            assert arg.partition("=")[0] in output.err


def test_live_task_guidance_does_not_recommend_retired_entry():
    # Frozen revisions and past rollout reports intentionally retain their original commands.
    docs = ROOT / "docs"
    library = ROOT / LIBRARY
    guidance = [
        ROOT / "README.md",
        library / "README.md",
        *(ROOT / "plugins").rglob("SKILL.md"),
        *(library / "tasks").rglob("*.md"),
        *(path for path in docs.rglob("*.md") if docs / "field-notes" not in path.parents),
    ]
    retired = re.compile(r"\bskills\s+(?:--root(?:=|\s+)\S+\s+)?enter\b")
    stale = [
        path.relative_to(ROOT).as_posix()
        for path in sorted(guidance)
        if retired.search(path.read_text(encoding="utf-8"))
    ]
    assert not stale, "Retired Task command in current guidance: " + ", ".join(stale)


@pytest.mark.parametrize("name", sorted(PUBLIC_TASKS))
def test_task_layers_preserve_source_ranges_and_refuse_partial_or_foreign_routes(generation, name):
    skills, installed, source_roots = generation
    reader = AtomicReader(installed, permits=lambda pin, op: True)

    def read(owner, layer, task, budget):
        ref = installed.skills[owner]
        return reader.read_selection(ref, revision=installed.catalog[ref]["revision"],
                                     layer=layer, context={"task": task}, max_bytes=budget)

    card = route_card(name)
    other = next(task for task in sorted(PUBLIC_TASKS) if task != name)
    for layer in ("L0", "L1", "L2", "L3"):
        full = read(name, layer, name, 100_000)
        assert full.receipt["status"] == "delivered"
        size = sum(map(len, full.bodies))
        assert full.receipt["body_bytes"] == size
        assert read(name, layer, name, size).bodies == full.bodies
        short = read(name, layer, name, size - 1)
        assert not short.bodies and short.receipt["status"] == "over_budget"
        assert short.receipt["body_bytes"] == 0 and short.receipt["required_bytes"] == size
        for data, record in zip(full.bodies, full.receipt["delivered"], strict=True):
            path = record["source_path"].split("/data/skill_library/", 1)[1]
            expected_commit = TASK_ATOM_SOURCES.get(record["ref"], OLD["commit"])
            if record["ref"] in PERFORMANCE_ATOM_SOURCES:
                assert name == "task-performance" and layer in {"L0", "L1", "L2"}
                if record["ref"].endswith("intake-prelude"):
                    assert layer == "L2"
                    assert data.index(b"## Start with the frozen knowledge condition") < data.index(
                        b"### Run the native operator preflight"
                    )
                    assert b"knowledge_allowed: false" in data
                    assert data.index(b"### Run the native operator preflight") < data.index(
                        b"## Collect the measured task inputs"
                    )
            if record["ref"] == "package:task-performance-release-procedure":
                assert name == "task-performance" and layer == "L2"
                assert b"If the user chose profiling" in data
                assert b"If they declined, use existing traces and benchmark evidence" in data
                assert b"constraint pitfall" in data and b"post-stagnation retrieval" in data
            if path.endswith("/SKILL.md"):
                raw = (source_roots[expected_commit] / LIBRARY / path).read_bytes()
            else:
                assert path == card["source"]
                raw = skill_resource(skills, ROUTER, card["public_relative_path"]).read_bytes()
            assert record["source"]["commit"] == expected_commit
            assert record["source_range_verification"] == "verified_at_build"
            assert hashlib.sha256(raw).hexdigest() == record["source"]["sha256"]
            start, end = record["source_byte_range"]
            assert raw[start:end] == data
        if layer == "L0":
            assert read(name, layer, "", size).bodies == full.bodies
            assert len(full.bodies) == 1
            continue
        wrong = read(name, layer, other, size)
        assert not wrong.bodies and wrong.receipt["status"] == "not_applicable"
        if layer == "L1":
            assert card["choose_when"].encode() in full.bodies
        if layer == "L2":
            procedure = "release-procedure" if name == "task-performance" else "procedure"
            roles = (procedure, "condition", "support", "acceptance")
            expected = {f"package:{name}-{role}" for role in roles} | {"package:task-capture-run"}
            if name == "task-performance":
                expected.add("package:task-performance-intake-prelude")
            assert {r["ref"] for r in full.receipt["delivered"]} == expected
        if layer == "L3":
            via_router = read(ROUTER, layer, name, size)
            assert via_router.bodies == full.bodies
            assert len(full.bodies) == 1
            assert hashlib.sha256(full.bodies[0]).hexdigest() == card["sha256"]
            direct, shared = (reply.receipt["delivered"][0] for reply in (full, via_router))
            assert (direct["ref"], direct["revision"]) == (shared["ref"], shared["revision"])


def test_router_keeps_general_decision_guidance_and_requires_a_target_for_card(generation):
    _, installed, _ = generation
    router = installed.skills[ROUTER]
    reader = AtomicReader(installed, permits=lambda pin, op: True)
    read_args = {"revision": installed.catalog[router]["revision"],
                 "context": {}, "max_bytes": 20_000}
    for layer, expected in (("L0", b"# Choose an inference task"), ("L1", b"## Target conditions"),
                            ("L2", b"## Use and handoff")):
        result = reader.read_selection(router, layer=layer, **read_args)
        assert any(body.startswith(expected) for body in result.bodies)
    result = reader.read_selection(router, layer="L3", **read_args)
    assert result.receipt["status"] == "not_applicable" and not result.bodies


@pytest.mark.parametrize("name", sorted(INTAKE_SOURCES))
def test_explicit_intake_resource_preserves_source_and_budget(generation, name):
    skills, installed, _ = generation
    original = task_intake.spec_path(name).read_bytes()
    assert skill_resource(skills, name, INTAKE_RESOURCE).read_bytes() == original
    ref = installed.tasks[name]
    revision = installed.catalog[ref]["revision"]
    options = {"revision": revision, "layer": "L3", "context": {}}
    reader = AtomicReader(installed, permits=lambda _pin, operation: operation == "read")
    unconditional = reader.read_selection(ref, max_bytes=len(original), **options)
    assert unconditional.receipt["status"] == "not_applicable" and not unconditional.bodies
    result = reader.read_selection(ref, resource=INTAKE_RESOURCE, max_bytes=len(original),
                                   **options)
    assert result.receipt["status"] == "delivered"
    assert result.bodies == (original,)
    (receipt,) = result.receipt["delivered"]
    assert result.receipt["selection"]["routes"] == ["intake-schema"]
    assert receipt["source"]["commit"] == INTAKE_SOURCES[name]
    assert receipt["source_path"] == (LIBRARY / "tasks" / name / "intake.json").as_posix()
    assert receipt["source_byte_range"] == [0, len(original)]
    assert receipt["source_range_verification"] == "verified_at_build"

    short = reader.read_selection(ref, resource=INTAKE_RESOURCE, max_bytes=len(original) - 1,
                                  **options)
    assert short.receipt["status"] == "over_budget" and not short.bodies
    assert short.receipt["required_bytes"] == len(original)

    guarded = AtomicReader(installed, permits=lambda pin, _operation: pin.ref != receipt["ref"])
    denial = guarded.read_selection(ref, resource=INTAKE_RESOURCE, max_bytes=len(original),
                                    **options)
    assert denial.receipt["status"] == "permission_denied" and not denial.bodies


@pytest.mark.parametrize("name", sorted(INTAKE_SOURCES))
def test_public_intake_uses_the_selected_schema(generation, monkeypatch, tmp_path, capsys, name):
    skills, installed, _ = generation
    monkeypatch.delenv("INFERRSI_KNOWLEDGE_GENERATION", raising=False)
    legacy = task_intake.load_spec(name)
    # Bind the real installed selector to this test's sealed artifact and reject legacy access.
    monkeypatch.setattr(atomic_generation, "__file__",
                        str(skills.parents[1] / "knowledge/atomic/generation.py"))

    def legacy_lookup(task):
        pytest.fail(f"Pinned intake tried the legacy schema for {task}")

    monkeypatch.setattr(task_intake, "spec_path", legacy_lookup)
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", installed.generation)
    assert task_intake.load_spec(name) == legacy
    record = tmp_path / "intake.json"
    argv = ["task", "intake", "evaluate", "--task", name, "--record", str(record), "--json"]
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out)["task"] == name
    before = record.read_bytes()
    assert json.loads(before)["task"] == name

    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", "sha256:" + "0" * 64)
    assert main(argv) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "unavailable_generation"
    assert record.read_bytes() == before

    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", installed.generation)
    with pytest.raises(IntakeError) as refusal:
        task_intake.load_spec("task-debug")
    assert refusal.value.code == "unavailable_spec"


@pytest.mark.parametrize("argv", [
    ["read", "--native", "cann"],
    ["read", "--target-revision", "v1"],
    ["read", "--task", "task-debug", "--revision", "v1"],
])
def test_read_task_and_knowledge_options_are_exclusive(argv, capsys):
    with pytest.raises(SystemExit) as rejection:
        main(argv)
    assert rejection.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "--task" in output.err
