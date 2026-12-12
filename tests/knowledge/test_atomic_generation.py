import hashlib
import io
import json
import py_compile
import subprocess
import sys
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.util import cache_from_source
from pathlib import Path

import pytest

from inferrsi.apps.cli import atomic_knowledge, task_intake
from inferrsi.apps.cli.intake_contract import IntakeError
from inferrsi.knowledge import atomic_generation
from inferrsi.knowledge.atomic.library import InstalledKnowledge
from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import (
    PUBLIC_TASKS,
    RELEASE_INTAKE_PIN,
    SEAL,
    InstalledGeneration,
    digest,
)
from inferrsi.knowledge.atomic_reader import AtomicReader, AtomPin, AtomUse
from inferrsi.knowledge.knowledge_operations import Bundle, UnavailableRevision, _json
from tests.fixtures.atomic_composition import composition, metadata, node
from tests.knowledge.test_atomic_reader import RELEASE, UPSTREAM, allow, excerpt
from tools.plugins.plugin_bundle import bundle_runtime
from tools.release.check_release import check_generation, check_installed_generation

RELEASE_ROOT = Path(__file__).resolve().parents[1] / "fixtures/atomic-reader/release-v0.3.4"
build_release = partial(build_generation, source_roots={RELEASE: RELEASE_ROOT})


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def local_atom(name, layer, body):
    sha = hashlib.sha256(body).hexdigest()
    fields = metadata(name, "knowledge", "body", {"type": "fixture", "sha256": sha})
    fields["atom"] = {
        "layer": layer, "when": {}, "license": "Apache-2.0",
        "permissions": {"read": True, "retain": True, "redistribute": True},
        "source_span": {"source_index": 0, "byte_range": [0, len(body)],
                        "path": "sample", "sha256": sha},
    }
    return Bundle(fields, {"body": body}, {})


def make_author_root(tmp_path, *, with_script=False):
    root = tmp_path / "source"
    atoms, compositions = root / "atoms", root / "compositions"
    (atoms / "inputs").mkdir(parents=True)
    compositions.mkdir()
    nav = local_atom("navigation", "L0", b"See [criteria](references/criteria.md).\n")
    binary = local_atom("attachment", "L3", bytes([0xff, 0x00, 0x22]))
    bundles = [nav, binary, *(excerpt(level) for level in ("L1", "L2", "L3"))]
    if with_script:
        bundles.append(local_atom("probe", "L3", b"VALUE = 42\n"))
    nodes = {}
    for bundle in bundles:
        identity = bundle.metadata["id"]
        name, data = next(iter(bundle.content.items()))
        if identity == "navigation":
            source = {"text": data.decode()}
        else:
            relative = "inputs/" + identity
            (atoms / relative).write_bytes(data)
            source = {"path": relative}
        write_json(atoms / (identity + ".json"),
                   {"metadata": bundle.metadata, "content": {name: source}})
        nodes[identity] = node(AtomPin("package:" + identity, bundle.revision))
    nodes["ceiling-l2"]["requires"] = ["ceiling-l1"]
    routes = {
        "navigate": {"layer": "L0", "required": ["navigation"]},
        "rules": {"layer": "L1", "required": ["ceiling-l1"]},
        "steps": {"layer": "L2", "required": ["ceiling-l1", "ceiling-l2"],
                  "optional": ["ceiling-l3"], "when": {"query": ["acceptance criteria"]}},
        "attachment": {"layer": "L3", "required": ["attachment"]},
    }
    for skill_name in sorted(PUBLIC_TASKS | {"analysis-example"}):
        fields = composition(nodes, routes).metadata
        fields["id"] = "entry-" + skill_name
        del fields["entrypoint"]
        fields["composition"]["skill"] = {
            "name": skill_name, "description": "Inspect the fixture.",
            "body": "navigation", "resources": {"references/criteria.md": "ceiling-l2",
                                               "assets/example.bin": "attachment"},
        }
        if with_script and skill_name == "analysis-example":
            fields["composition"]["skill"]["resources"]["scripts/probe.py"] = "probe"
        write_json(compositions / (skill_name + ".json"), {"metadata": fields})
    return root


@pytest.fixture
def author_root(tmp_path):
    return make_author_root(tmp_path)


def file_bytes(root: Path):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def use_pinned_source(root: Path, atom: str) -> Path:
    path = root / "atoms" / f"{atom}.json"
    author = json.loads(path.read_bytes())
    resource, local = next(iter(author["content"].items()))
    (path.parent / local["path"]).unlink()
    author["content"][resource] = {"source_span": True}
    write_json(path, author)
    return path


def test_pinned_source_bindings_preserve_complete_file_and_fragment(author_root, tmp_path):
    baseline = tmp_path / "baseline"
    expected = build_release(author_root, baseline, permits=allow)

    use_pinned_source(author_root, "ceiling-l1")
    use_pinned_source(author_root, "ceiling-l3")
    derived = tmp_path / "derived"
    assert build_release(author_root, derived, permits=allow) == expected
    assert file_bytes(derived) == file_bytes(baseline)


@pytest.mark.parametrize("failure", ["missing-root", "range", "digest"])
def test_pinned_source_binding_rejects_bad_inputs(author_root, tmp_path, failure):
    path = use_pinned_source(author_root, "ceiling-l1")
    author = json.loads(path.read_bytes())
    span = author["metadata"]["atom"]["source_span"]
    roots = {RELEASE: RELEASE_ROOT}
    if failure == "missing-root":
        roots.clear()
        message = "Missing pinned source root"
    elif failure == "range":
        span["byte_range"][1] = (RELEASE_ROOT / span["path"]).stat().st_size + 1
        message = "Atom source range exceeds the pinned file"
    else:
        span["sha256"] = "0" * 64
        message = "Atom does not match the declared source digest"
    write_json(path, author)

    target = tmp_path / "installed"
    with pytest.raises(ValueError, match=message):
        build_generation(author_root, target, source_roots=roots, permits=allow)
    assert not target.exists()


@pytest.mark.parametrize(("failure", "message"), [
    ("missing-root", "Skill registry requires a public verified original"),
    ("invalid-marker", "Invalid Skill registry marker: skill-library.index.json"),
    ("duplicate", "Multiple pinned Skill registry originals"),
    ("unapproved", "Publication denied for package:skill-library.index"),
])
def test_selected_skill_registry_requires_its_exact_original(
    author_root, tmp_path, failure, message,
):
    name = "skill-library.index"
    source = "src/inferrsi/knowledge/data/skill_library/skill-index.json"
    raw = b'{"schema_version":1,"skills":{}}\n'
    fields = local_atom(name, "L3", raw).metadata
    fields["atom"]["source_span"]["path"] = source
    descriptor = {"metadata": fields, "content": {"body": {"text": raw.decode()}},
                  "register_skills": 1 if failure == "invalid-marker" else True}
    atoms = author_root / "atoms"
    write_json(atoms / f"{name}.json", descriptor)

    roots = {RELEASE: RELEASE_ROOT}
    if failure != "missing-root":
        pinned = tmp_path / "pinned"
        original = pinned / source
        original.parent.mkdir(parents=True)
        original.write_bytes(raw)
        roots[digest(raw)] = pinned
    if failure == "duplicate":
        fields["id"] = name + ".second"
        write_json(atoms / f"{fields['id']}.json", descriptor)

    def permits(pin, operation):
        return failure != "unapproved" or pin.ref != f"package:{name}"

    target = tmp_path / "installed"
    error = PermissionError if failure == "unapproved" else ValueError
    with pytest.raises(error, match=message):
        build_generation(author_root, target, permits=permits, source_roots=roots)
    assert not (target / SEAL).exists()


def test_store_reserves_the_installed_generation_and_explicit_checkout(
    author_root, tmp_path, monkeypatch,
):
    from inferrsi.knowledge import knowledge_store
    from inferrsi.knowledge.knowledge_operations import IdentityError

    path = author_root / "compositions/analysis-example.json"
    descriptor = json.loads(path.read_bytes())
    write_json(path, {**descriptor, "authority": "checkout"})
    package = tmp_path / "inferrsi"
    generation = build_release(author_root, package / "_atomic", permits=allow)
    marker = package / RELEASE_INTAKE_PIN
    marker.write_bytes((generation + "\n").encode("ascii"))
    monkeypatch.delenv(atomic_generation.GENERATION_SELECTOR, raising=False)
    module = package / "knowledge/atomic/generation.py"
    monkeypatch.setattr(atomic_generation, "__file__", str(module))
    monkeypatch.setattr(knowledge_store, "files", lambda name: package)

    skills = tmp_path / "checkout/skills"
    (skills / "local-helper").mkdir(parents=True)
    (skills / "local-helper/SKILL.md").write_text(
        "---\nname: local-helper\ndescription: Local\n---\n", encoding="utf-8",
    )
    workspace = tmp_path / "store"
    workspace.mkdir()
    store = knowledge_store.KnowledgeStore(workspace, skill_root=skills)

    def candidate(identity):
        fields = metadata(identity, "knowledge", "body.md", {"type": "unknown"})
        return Bundle(fields, {"body.md": b"Local result"}, {})

    revision = store.create(candidate("local-result"))
    assert store.read("local-result").revision == revision
    for identity, owner in (("navigation", "package"), ("entry-analysis-example", "checkout"),
                            ("local-helper", "checkout")):
        with pytest.raises(IdentityError, match=f"read-only {owner}") as failure:
            store.create(candidate(identity))
        assert failure.value.code == "collision"
    marker.write_bytes(b"incomplete\n")
    with pytest.raises(ValueError, match="Invalid release Knowledge generation pin"):
        knowledge_store.KnowledgeStore(workspace, skill_root=skills).create(candidate("another"))
    assert store.identities() == ["local-result"]


@pytest.mark.parametrize("release_default", [False, True], ids=["explicit", "release"])
def test_public_cli_follows_pinned_routes_without_a_legacy_source(
    author_root, tmp_path, monkeypatch, capsys, release_default,
):
    from inferrsi.apps import cli as commands

    optional_text = "Evidence – checked.\n"
    optional = local_atom("optional-card", "L1", optional_text.encode("utf-8"))
    write_json(author_root / "atoms/optional-card.json", {
        "metadata": optional.metadata, "content": {"body": {"text": optional_text}},
    })
    path = author_root / "compositions/analysis-example.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    composition_spec = spec["metadata"]["composition"]
    composition_spec["nodes"]["optional-card"] = node(
        AtomPin("package:optional-card", optional.revision),
    )
    composition_spec["routes"]["rules"]["optional"] = ["optional-card"]
    write_json(path, spec)
    generation = build_release(author_root, tmp_path / "_atomic", permits=allow)
    monkeypatch.setattr(atomic_generation, "__file__", str(
        tmp_path / "knowledge" / "atomic" / "generation.py",
    ))
    selector = atomic_generation.GENERATION_SELECTOR
    if release_default:
        monkeypatch.delenv(selector, raising=False)
        (tmp_path / RELEASE_INTAKE_PIN).write_bytes((generation + "\n").encode("ascii"))
    else:
        monkeypatch.setenv(selector, generation)

    channel_requests = []

    def channels(**kwargs):
        assert release_default, "Explicitly pinned Find initialized external channels"
        channel_requests.append(kwargs)
        return None

    monkeypatch.setattr(commands, "_channels", channels)

    def cli(arguments, *, compact=True):
        assert commands.main(arguments) == 0
        output = capsys.readouterr().out
        result = json.loads(output)
        if compact:
            assert output == json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
        return result

    def reject(arguments, message):
        with pytest.raises(SystemExit) as rejected:
            commands.main(arguments)
        assert rejected.value.code == 2
        failure = capsys.readouterr()
        assert failure.out == ""
        assert message in failure.err

    directory_args = ["knowledge", "navigation"]
    directory = cli(directory_args, compact=False)
    assert directory == InstalledKnowledge(InstalledGeneration(
        tmp_path / "_atomic", expected=generation,
    )).navigation()
    assert directory["knowledge_generation"] == generation
    assert directory["layer"] == "L0"
    assert [task["name"] for task in directory["tasks"]] == sorted(PUBLIC_TASKS)
    for task in directory["tasks"]:
        name = task["name"]
        assert task["task_read_args"] == ["read", "--task", name]
        assert task["enter_args"] == ["skills", "enter", name]
        assert task["skill_path"] == f"skills/{name}/SKILL.md"
        assert (tmp_path / "_atomic" / task["skill_path"]).is_file()
    [group] = directory["materials"]
    assert group["path"] == ["other"]
    [material] = group["items"]
    assert set(material) == {"kind", "ref", "revision", "title", "summary", "read_args"}
    assert material["ref"] == "package:entry-analysis-example"
    assert cli(material["read_args"])["receipt"]["status"] == "delivered"

    find_args = ["find", "analysis-example", "--kinds", "skill,record", "--limit", "1"]
    assert commands.main([*find_args, "--decision-cards", "--json"]) == 0
    output = capsys.readouterr().out
    result = json.loads(output)
    assert output == json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
    assert result["knowledge_generation"] == generation
    assert result.get("external", []) == []
    [match] = result["items"]
    assert match["id"] == "entry-analysis-example"
    assert match["authority"] == "package"
    assert match["knowledge_generation"] == generation
    navigation = cli(match["read_args"])
    assert navigation["bodies"] == [{"text": "See [criteria](references/criteria.md).\n"}]
    assert navigation["receipt"]["selection"]["layer"] == "L0"
    nav_bytes = navigation["receipt"]["body_bytes"]
    assert match["next_read_content_bytes"] == nav_bytes

    assert commands.main(find_args) == 0
    plain = capsys.readouterr().out
    assert f"read content: {nav_bytes} UTF-8 bytes" in plain
    assert "L1 (available" not in plain

    follow = match["decision_card"]["read_args"]
    assert follow[:2] == ["read", "package:entry-analysis-example"]
    complete = cli(follow)
    card_bytes = complete["receipt"]["body_bytes"]
    assert card_bytes == 845 + len(optional_text.encode("utf-8"))
    assert complete["bodies"][-1] == {"text": optional_text}
    assert match["decision_card"]["card_bytes"] == card_bytes
    assert commands.main([*find_args, "--decision-cards"]) == 0
    cards = capsys.readouterr().out
    assert f"L1 (available, {card_bytes} UTF-8 bytes)" in cards
    assert optional_text.strip() not in cards

    delivered = cli([*follow, "--max-bytes", "845"])
    assert delivered["receipt"]["status"] == "delivered"
    assert delivered["receipt"]["body_bytes"] == 845
    assert delivered["bodies"] == [{"text": next(iter(excerpt("L1").content.values())).decode()}]
    assert delivered["receipt"]["selection"] == {
        "ref": follow[1], "revision": follow[3], "layer": "L1", "finding": None,
        "canonical_finding": None, "routes": ["rules"],
    }
    [source] = delivered["receipt"]["delivered"]
    assert source["ref"] == "package:ceiling-l1"
    assert source["revision"] == excerpt("L1").revision
    refused = cli([*follow, "--max-bytes", "844"])
    assert refused["receipt"]["status"] == "over_budget"
    assert refused["bodies"] == []
    inapplicable = cli([*follow[:-1], "L2"])
    receipt = inapplicable["receipt"]
    assert receipt["status"] == "not_applicable"
    assert receipt["body_bytes"] == 0
    assert receipt["delivered"] == []
    assert receipt["selection"] == {
        "ref": follow[1], "revision": follow[3], "layer": "L2", "finding": None,
    }
    assert inapplicable["bodies"] == []
    attachment = cli([*follow[:-1], "L3"])
    assert attachment["bodies"] == [{"base64": "/wAi"}]

    stale = cli([*follow[:3], "sha256:" + "0" * 64, "--layer", "L1"])
    assert stale["receipt"]["status"] == "unavailable_revision"
    assert stale["bodies"] == []
    reject(["read", "package:ceiling-l1", "--revision", excerpt("L1").revision, "--layer", "L1"],
           "Read requires a public composition reference from find")
    reject(
        [*follow, "--resource", "references/criteria.md"],
        "Pinned resources require --layer L3 or an unlayered read",
    )
    external_args = [*find_args, "--external-source", "mindie-agent", "--backend", "ascend"]
    if release_default:
        assert commands.main([*external_args, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["knowledge_generation"] == generation
        assert channel_requests[-1] == {"source": "mindie-agent", "standalone_find": True}
        assert commands.main(["skills", "list", "--json"]) == 0
        assert {entry["name"] for entry in json.loads(capsys.readouterr().out)} == (
            PUBLIC_TASKS | {"analysis-example"}
        )
    else:
        reject(external_args, "Pinned generation find only supports the installed catalog")
    monkeypatch.setenv(selector, "sha256:" + "0" * 64)
    reject(directory_args, "Requested generation is unavailable")
    reject(follow, "Requested generation is unavailable")


def test_same_source_builds_byte_identical_catalog_skills_and_pinned_reader(author_root, tmp_path):
    first, second = tmp_path / "install-a", tmp_path / "install-b"
    generation = build_release(author_root, first, permits=allow)
    assert build_release(author_root, second, permits=allow) == generation
    assert file_bytes(first) == file_bytes(second)
    assert build_release(author_root, first, permits=allow) == generation
    assert not list(author_root.rglob("SKILL.md"))
    assert not list(first.rglob("skill-index.json"))
    installed = InstalledGeneration(first, expected=generation)
    reader = AtomicReader(installed, permits=allow)
    assert set(installed.tasks) == PUBLIC_TASKS
    assert set(installed.skills) == PUBLIC_TASKS | {"analysis-example"}
    for name, ref in installed.skills.items():
        host = first / "skills" / name
        header = (host / "SKILL.md").read_text(encoding="utf-8")
        assert header == (f'---\nname: "{name}"\ndescription: "Inspect the fixture."\n---\n\n'
                          "See [criteria](references/criteria.md).\n")
        assert (host / "references/criteria.md").read_bytes() == next(
            iter(excerpt("L2").content.values()))
        assert (host / "assets/example.bin").read_bytes() == bytes([0xff, 0, 0x22])
        entry = installed.catalog[ref]
        request = dict(revision=entry["revision"], layer="L2", max_bytes=2383,
                       context={"query": "acceptance criteria"})
        chosen = reader.read_selection(ref, **request)
        assert [len(body) for body in chosen.bodies] == [845, 1538]
        assert chosen.receipt["body_bytes"] == 2383
        assert all(item["source_range_verification"] == "verified_at_build"
                   for item in chosen.receipt["delivered"])
        short = reader.read_selection(ref, **{**request, "max_bytes": 2382})
        assert short.receipt["status"] == "over_budget" and not short.bodies
        with pytest.raises(UnavailableRevision):
            installed.read_resolved(ref.replace("package:", "checkout:"),
                                    revision=entry["revision"])


@pytest.mark.parametrize("codex_compact", [False, True], ids=["expanded", "compact"])
def test_release_artifacts_include_every_file_from_the_sealed_generation(
    author_root, tmp_path, codex_compact,
):
    source = tmp_path / "src" / "inferrsi"
    source.mkdir(parents=True)
    staged = source / "_atomic"
    expected = build_release(author_root, staged, permits=allow)
    runtime = tmp_path / "runtime"
    bundle_runtime(
        source, runtime, plugin_version="test", runtime_version="test", include_generation=True,
    )
    files = file_bytes(staged)
    assert file_bytes(runtime / "inferrsi/_atomic") == files

    sdist, wheel, codex, workswarm = [
        tmp_path / name for name in ("sdist.tar.gz", "wheel.zip", "codex.zip", "ws.zip")
    ]
    with tarfile.open(sdist, "w:gz") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(f"inferrsi-test/src/inferrsi/_atomic/{name}")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))

    def write_zip(archive, prefix, payload):
        with zipfile.ZipFile(archive, "w") as output:
            for name, data in payload.items():
                output.writestr(prefix + name, data)

    def write_plugin_zip(archive, payload, *, compact=True):
        if compact:
            inner = io.BytesIO()
            write_zip(inner, "inferrsi/", payload)
            write_zip(archive, "inferrsi/runtime/", {"payload.zip": inner.getvalue()})
        else:
            write_zip(archive, "inferrsi/runtime/inferrsi/", payload)

    payload = {"_atomic/" + name: data for name, data in files.items()}
    write_zip(wheel, "inferrsi/", payload)
    write_plugin_zip(codex, payload, compact=codex_compact)
    write_plugin_zip(workswarm, payload)
    artifacts = (sdist, wheel, codex, workswarm)
    assert check_generation(staged, *artifacts) == expected
    with pytest.raises(ValueError, match="Release Intake pin differs"):
        check_generation(staged, *artifacts, expected_generation=expected)

    pin = (expected + "\n").encode("ascii")
    (source / RELEASE_INTAKE_PIN).write_bytes(pin)
    bundle_runtime(
        source, runtime, plugin_version="test", runtime_version="test", include_generation=True,
    )
    assert (runtime / "inferrsi" / RELEASE_INTAKE_PIN).read_bytes() == pin
    stock_runtime = tmp_path / "stock-runtime"
    bundle_runtime(source, stock_runtime, plugin_version="test", runtime_version="test")
    assert not (stock_runtime / "inferrsi" / RELEASE_INTAKE_PIN).exists()
    with pytest.raises(ValueError, match="Unexpected release Intake generation pin"):
        check_generation(staged, *artifacts)
    payload[RELEASE_INTAKE_PIN] = pin
    with tarfile.open(sdist, "w:gz") as archive:
        for name, data in payload.items():
            member = tarfile.TarInfo(f"inferrsi-test/src/inferrsi/{name}")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    with pytest.raises(ValueError, match="Wheel differs"):
        check_generation(staged, *artifacts, expected_generation=expected)
    misplaced = payload.copy()
    misplaced.pop(RELEASE_INTAKE_PIN)
    misplaced[f"_atomic/{RELEASE_INTAKE_PIN}"] = pin
    write_zip(wheel, "inferrsi/", misplaced)
    with pytest.raises(ValueError, match="Wheel differs"):
        check_generation(staged, *artifacts, expected_generation=expected)
    write_zip(wheel, "inferrsi/", payload)
    with pytest.raises(ValueError, match="Codex ZIP differs"):
        check_generation(staged, *artifacts, expected_generation=expected)
    write_plugin_zip(codex, payload, compact=codex_compact)
    write_plugin_zip(workswarm, payload | {RELEASE_INTAKE_PIN: b"incorrect\n"})
    with pytest.raises(ValueError, match="WorkSwarm ZIP differs"):
        check_generation(staged, *artifacts, expected_generation=expected)
    write_plugin_zip(workswarm, payload)
    assert check_generation(staged, *artifacts, expected_generation=expected) == expected
    check_installed_generation(staged, expected)
    (source / RELEASE_INTAKE_PIN).unlink()
    with pytest.raises(ValueError, match="Release Intake pin differs"):
        check_installed_generation(staged, expected)
    check_installed_generation(source / "absent", None)
    with pytest.raises(ValueError, match="missing the planned Knowledge generation"):
        check_generation(source / "absent", *artifacts, expected_generation=expected)

    (source / RELEASE_INTAKE_PIN).write_bytes(pin)
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("inferrsi/knowledge/data/skill_library/surplus.json", b"{}")
    with pytest.raises(ValueError, match="contains legacy Knowledge"):
        check_generation(staged, *artifacts, expected_generation=expected)
    write_zip(wheel, "inferrsi/", payload)

    with tarfile.open(sdist, "w:gz") as archive:
        member = tarfile.TarInfo("inferrsi-test/src/inferrsi/data/skill_library")
        member.type = tarfile.DIRTYPE
        archive.addfile(member)
    with pytest.raises(ValueError, match="contains legacy Knowledge"):
        check_generation(staged, *artifacts, expected_generation=expected)
    (source / RELEASE_INTAKE_PIN).unlink()
    with tarfile.open(sdist, "w:gz") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(f"inferrsi-test/src/inferrsi/_atomic/{name}")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    write_zip(wheel, "inferrsi/_atomic/", files)

    with pytest.raises(ValueError, match="Source distribution differs"):
        check_generation(source / "absent", sdist, wheel, codex, workswarm)

    asset = "skills/analysis-example/assets/example.bin"
    payload = {"_atomic/" + name: data for name, data in files.items()}
    write_plugin_zip(codex, payload | {f"_atomic/{asset}": b"xyz"}, compact=codex_compact)
    with pytest.raises(ValueError, match="Codex ZIP differs"):
        check_generation(staged, sdist, wheel, codex, workswarm)
    write_plugin_zip(codex, payload, compact=codex_compact)

    payload.pop(f"_atomic/{asset}")
    write_plugin_zip(workswarm, payload)
    with pytest.raises(ValueError, match="WorkSwarm ZIP differs"):
        check_generation(staged, sdist, wheel, codex, workswarm)

    (staged / asset).unlink()
    with pytest.raises(ValueError, match="Plugin payload differs"):
        bundle_runtime(
            source, tmp_path / "incomplete", plugin_version="test", runtime_version="test",
            include_generation=True,
        )


def test_intake_uses_packaged_release_pin_as_its_default(author_root, tmp_path, monkeypatch):
    package = tmp_path / "inferrsi"
    monkeypatch.setattr(
        atomic_generation, "__file__", str(package / "knowledge/atomic/generation.py"),
    )
    monkeypatch.delenv(atomic_generation.GENERATION_SELECTOR, raising=False)
    staged = package / "_atomic"
    generation = build_release(author_root, staged, permits=allow)
    marker = package / RELEASE_INTAKE_PIN
    # The author fixture has no Intake JSON. Exercise the real installed and pinned
    # selection while the existing task schema source has its own tests.
    monkeypatch.setattr(task_intake, "_sealed_spec", lambda task, chosen: (task, chosen.generation))
    assert task_intake.load_spec("task-day-0")["task"] == "task-day-0"
    assert atomic_knowledge.AtomicKnowledgeCLI.installed() is None
    marker.write_bytes((generation + "\n").encode("ascii"))
    assert task_intake.load_spec("task-day-0") == ("task-day-0", generation)
    assert atomic_knowledge.AtomicKnowledgeCLI.installed().generation == generation
    monkeypatch.setenv(atomic_generation.GENERATION_SELECTOR, "sha256:" + "0" * 64)
    with pytest.raises(IntakeError, match="Requested generation is unavailable"):
        task_intake.load_spec("task-day-0")
    marker.write_bytes(b"invalid\n")
    monkeypatch.setenv(atomic_generation.GENERATION_SELECTOR, generation)
    assert task_intake.load_spec("task-day-0") == ("task-day-0", generation)
    monkeypatch.delenv(atomic_generation.GENERATION_SELECTOR)
    with pytest.raises(IntakeError, match="Invalid release Knowledge generation pin"):
        task_intake.load_spec("task-day-0")


@pytest.mark.parametrize("compiler_options", [
    pytest.param([], id="default"),
    pytest.param(
        ["-X", "no_debug_ranges"], id="no-debug-ranges",
        marks=pytest.mark.skipif(sys.version_info < (3, 11), reason="Requires Python 3.11"),
    ),
])
def test_default_wheel_install_verifies_generation(tmp_path, compiler_options):
    root = make_author_root(tmp_path, with_script=True)
    staged = tmp_path / "stage"
    expected = build_release(root, staged, permits=allow)
    wheel = tmp_path / "atomic_fixture-0.0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in file_bytes(staged).items():
            archive.writestr(f"inferrsi/_atomic/{name}", data)
        archive.writestr(f"inferrsi/{RELEASE_INTAKE_PIN}", expected + "\n")
        dist = "atomic_fixture-0.0.0.dist-info"
        archive.writestr(
            f"{dist}/METADATA", "Metadata-Version: 2.1\nName: atomic-fixture\nVersion: 0.0.0\n",
        )
        archive.writestr(
            f"{dist}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        archive.writestr(f"{dist}/RECORD", "")

    site = tmp_path / "site"
    subprocess.run(
        [sys.executable, "-I", *compiler_options, "-m", "pip", "--isolated", "install",
         "--no-deps", "--no-index", "--target", str(site), str(wheel)],
        check=True,
    )
    installed = site / "inferrsi/_atomic"
    script = installed / "skills/analysis-example/scripts/probe.py"
    cache = Path(cache_from_source(str(script)))
    assert cache.is_file()
    check_installed_generation(installed, expected)
    if sys.version_info >= (3, 11):
        verifier_options = [] if compiler_options else ["-X", "no_debug_ranges"]
        subprocess.run(
            [sys.executable, "-I", "-B", *verifier_options, "-c", """
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from inferrsi.knowledge.atomic_generation import InstalledGeneration

InstalledGeneration(Path(sys.argv[2]), expected=sys.argv[3])
""", str(Path(__file__).resolve().parents[2] / "src"), str(installed), expected],
            check=True,
        )
    with pytest.raises(ValueError, match="differ from the sealed generation"):
        InstalledGeneration(installed, expected=expected, allow_install_cache=False)

    orphan = cache.with_name(cache.name.replace("probe.", "orphan."))
    orphan.write_bytes(cache.read_bytes())
    with pytest.raises(ValueError, match="differ from the sealed generation"):
        check_installed_generation(installed, expected)
    orphan.unlink()

    original_source = script.read_bytes()
    original_cache = cache.read_bytes()
    cache.write_bytes(original_cache[:-1] + bytes([original_cache[-1] ^ 1]))
    with pytest.raises(ValueError, match="Installed Python cache differs from sealed source"):
        check_installed_generation(installed, expected)
    assert script.read_bytes() == original_source
    cache.write_bytes(original_cache)
    check_installed_generation(installed, expected)

    py_compile.compile(
        str(script),
        dfile="生成/" * 100 + script.name,
        optimize=2,
        invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
        doraise=True,
    )
    check_installed_generation(installed, expected)

    script.write_bytes(b"VALUE = 43\n")
    with pytest.raises(ValueError, match="differ from the sealed generation"):
        check_installed_generation(installed, expected)


def test_source_attestation_needs_the_callers_release_pin(author_root, tmp_path):
    destination = tmp_path / "install"
    release_id = build_release(author_root, destination, permits=allow)
    pinned = InstalledGeneration(destination, expected=release_id)
    unpinned = InstalledGeneration(destination)
    ref = pinned.tasks["task-debug"]
    request = dict(revision=pinned.catalog[ref]["revision"], layer="L2", max_bytes=2383,
                   context={"query": "acceptance criteria"})
    attested = AtomicReader(pinned, permits=allow).read_selection(ref, **request)
    declared = AtomicReader(unpinned, permits=allow).read_selection(ref, **request)
    assert attested.bodies == declared.bodies
    assert [len(body) for body in attested.bodies] == [845, 1538]
    verified = attested.receipt["delivered"]
    assert [item["source_range_verification"] for item in verified] == ["verified_at_build"] * 2
    assert declared.receipt == {
        **attested.receipt,
        "delivered": [{**item, "source_range_verification": "declared"} for item in verified],
    }
    with pytest.raises(UnavailableRevision):
        InstalledGeneration(destination, expected="sha256:" + "0" * 64)


def test_one_read_reports_the_external_source_check_for_each_atom(author_root, tmp_path):
    external = tmp_path / "original"
    external.mkdir()
    body = (author_root / "atoms/inputs/attachment").read_bytes()
    (external / "sample").write_bytes(body)
    roots = {RELEASE: RELEASE_ROOT, digest(body): external}
    target = tmp_path / "installation"
    generation = build_generation(author_root, target, permits=allow, source_roots=roots)
    installed = InstalledGeneration(target, expected=generation)
    uses = []
    for name in ("ceiling-l1", "navigation", "attachment"):
        ref = "package:" + name
        uses.append(AtomUse(AtomPin(ref, installed.catalog[ref]["revision"]), (name,)))
    delivery = AtomicReader(installed, permits=allow).read_group(
        uses, context={}, max_bytes=10000,
    )
    assert [item["source_range_verification"] for item in delivery.receipt["delivered"]] == [
        "verified_at_build", "declared", "verified_at_build",
    ]
    assert delivery.bodies[-1] == body
    (external / "sample").write_bytes(b"wrong external source")
    with pytest.raises(ValueError, match="Complete pinned source file differs"):
        build_generation(author_root, tmp_path / "corrupt", permits=allow, source_roots=roots)
    assert not (tmp_path / "corrupt").exists()


def test_host_procedure_assembles_pinned_sections_without_changing_l0(author_root, tmp_path):
    descriptor = author_root / "compositions/task-debug.json"
    spec = json.loads(descriptor.read_bytes())
    skill = spec["metadata"]["composition"]["skill"]
    skill["sections"] = ["ceiling-l1", "ceiling-l2"]
    skill["resources"]["references/acceptance-criteria.md"] = "ceiling-l2"
    write_json(descriptor, spec)
    destination = tmp_path / "install"
    build_release(author_root, destination, permits=allow)
    installed = InstalledGeneration(destination)
    ref = installed.tasks["task-debug"]
    navigation = AtomicReader(installed, permits=allow).read_selection(
        ref, revision=installed.catalog[ref]["revision"], layer="L0", context={}, max_bytes=100,
    )
    assert navigation.bodies == (b"See [criteria](references/criteria.md).\n",)
    host = (destination / "skills/task-debug/SKILL.md").read_bytes()
    assert host.split(b"\n---\n\n", 1)[1] == navigation.bodies[0] + b"".join(
        next(iter(excerpt(layer).content.values())) for layer in ("L1", "L2")
    )


@pytest.mark.parametrize("header", [
    None,
    "---\nname: task-performance\ndescription: Inspect the fixture.\n---\n",
    "---\nname: task-debug\ndescription: Inspect the fixture.\n---\nextra instructions\n",
    "---\nname: task-debug\ndescription: Inspect the fixture.\n",
])
def test_invalid_host_header_rejects_generation(author_root, tmp_path, header):
    descriptor = author_root / "compositions/task-debug.json"
    spec = json.loads(descriptor.read_bytes())
    spec["metadata"]["composition"]["skill"]["frontmatter"] = "host.yaml"
    if header is not None:
        spec.setdefault("content", {})["host.yaml"] = {"text": header}
    write_json(descriptor, spec)
    target = tmp_path / "install"
    with pytest.raises(ValueError, match="frontmatter"):
        build_release(author_root, target, permits=allow)
    assert not target.exists()


@pytest.mark.parametrize("change", [
    "missing task", "missing revision", "retain", "license", "policy", "outside",
    "alias", "wrong layer", "incomplete skill", "missing relative link",
    "undeclared section", "repeated section", "missing section link", "no license",
])
def test_invalid_candidate_publishes_no_partial_tree(author_root, tmp_path, change):
    descriptor = author_root / "compositions/task-debug.json"
    spec = json.loads(descriptor.read_bytes())
    dec = spec["metadata"]["composition"]
    if change == "missing task":
        descriptor.unlink()
    elif change == "outside":
        spec["content"] = {"source": {"path": "../sibling"}}
    elif change == "missing revision":
        dec["nodes"]["navigation"]["revision"] = "sha256:" + "0" * 64
    elif change == "retain":
        dec["permissions"]["retain"] = False
    elif change == "license":
        dec["license"] = "NOASSERTION"
    elif change == "no license":
        dec["license"] = "NO_LICENSE"
    elif change == "wrong layer":
        dec["routes"]["rules"]["required"] = ["attachment"]
    elif change == "incomplete skill":
        dec["skill"]["resources"]["assets/missing"] = "not-declared"
    elif change == "missing relative link":
        del dec["skill"]["resources"]["references/criteria.md"]
    elif change == "undeclared section":
        dec["skill"]["sections"] = ["absent"]
    elif change == "repeated section":
        dec["skill"]["sections"] = ["navigation"]
    elif change == "missing section link":
        dec["skill"]["sections"] = ["ceiling-l1"]
    elif change == "alias":
        dec["skill"]["resources"]["assets/Example.bin"] = "attachment"
    if descriptor.exists():
        write_json(descriptor, spec)

    def policy(pin, op):
        return not (change == "policy" and pin.ref == "package:ceiling-l1" and op == "redistribute")

    with pytest.raises((ValueError, PermissionError)):
        build_release(author_root, tmp_path / "generation", permits=policy)
    assert not (tmp_path / "generation").exists()


def test_pinned_history_survives_new_build_and_mixed_install_is_rejected(author_root, tmp_path):
    first, second = tmp_path / "release-a", tmp_path / "release-b"
    old_id = build_release(author_root, first, permits=allow)
    original = InstalledGeneration(first)
    spec = author_root / "compositions/task-debug.json"
    obj = json.loads(spec.read_bytes())
    obj["metadata"]["limitations"] = ["revision B"]
    write_json(spec, obj)
    new_id = build_release(author_root, second, permits=allow)
    assert new_id != old_id
    with pytest.raises(UnavailableRevision):
        build_release(author_root, first, permits=allow)
    new = InstalledGeneration(second)
    ref = original.tasks["task-debug"]
    revision = original.catalog[ref]["revision"]
    assert original.read_resolved(ref, revision=revision)[1].revision == revision
    with pytest.raises(UnavailableRevision):
        new.read_resolved(ref, revision=revision)
    (first / SEAL).write_bytes((second / SEAL).read_bytes())
    with pytest.raises(ValueError, match="differ"):
        InstalledGeneration(first)
    assert original.read_resolved(ref, revision=revision)[1].revision == revision


def test_concurrent_identical_builders_share_one_complete_destination(author_root, tmp_path):
    destination = tmp_path / "generation"
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [pool.submit(build_release, author_root, destination, permits=allow)
                         for _ in range(2)]
    assert first.result() == second.result() == InstalledGeneration(destination).generation


@pytest.mark.parametrize(
    ("resource", "link_type"),
    [
        ("skills/task-day-0/SKILL.md", "symlink"),
        ("skills/task-day-0", "symlink"),
        pytest.param(
            "skills/task-day-0", "junction",
            marks=pytest.mark.skipif(sys.platform != "win32", reason="Windows directory junction"),
        ),
        pytest.param(
            "knowledge/atoms", "junction",
            marks=pytest.mark.skipif(sys.platform != "win32", reason="Windows directory junction"),
        ),
    ],
)
def test_installed_inventory_does_not_follow_linked_resources(
    author_root, tmp_path, resource, link_type,
):
    destination = tmp_path / "install"
    generation = build_release(author_root, destination, permits=allow)
    entry = destination / resource
    directory = entry.is_dir()
    original = entry.rename(tmp_path / "original")
    if link_type == "junction":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(entry), str(original)],
            capture_output=True, text=True, check=False,
        )
        if result.returncode:
            pytest.skip(f"Junctions are unavailable: {result.stdout}{result.stderr}")
    else:
        try:
            entry.symlink_to(original, target_is_directory=directory)
        except OSError as exc:
            pytest.skip(f"Symbolic links are unavailable: {exc.strerror}")

    with pytest.raises(ValueError, match=f"Linked generation resource: {resource}"):
        InstalledGeneration(destination, expected=generation)


def test_installed_catalog_must_match_the_exporter_even_if_resealed(author_root, tmp_path):
    destination = tmp_path / "generation"
    build_release(author_root, destination, permits=allow)
    path = destination / SEAL
    seal = json.loads(path.read_bytes())
    del seal["generation"]
    seal["skills"]["task-debug"] = seal["skills"]["task-accuracy"]
    seal["generation"] = "sha256:" + digest(_json(seal))
    path.write_bytes(_json(seal))
    with pytest.raises(ValueError, match="composition exports"):
        InstalledGeneration(destination)


def test_same_length_shift_cannot_publish_a_false_source_range(author_root, tmp_path):
    descriptor = author_root / "atoms/ceiling-l1.json"
    spec = json.loads(descriptor.read_bytes())
    span = spec["metadata"]["atom"]["source_span"]
    start, end = span["byte_range"]
    original = (RELEASE_ROOT / span["path"]).read_bytes()
    body = (author_root / "atoms/inputs/ceiling-l1").read_bytes()
    assert original[start:end] == body and original[start + 1:end + 1] != body
    span["byte_range"] = [start + 1, end + 1]
    write_json(descriptor, spec)
    changed = Bundle(spec["metadata"], {"rule.md": body}, {})
    for path in (author_root / "compositions").glob("*.json"):
        composition_spec = json.loads(path.read_bytes())
        nodes = composition_spec["metadata"]["composition"]["nodes"]
        nodes["ceiling-l1"]["revision"] = changed.revision
        write_json(path, composition_spec)
    with pytest.raises(ValueError, match="pinned source range"):
        build_release(author_root, tmp_path / "install", permits=allow)
    assert not (tmp_path / "install").exists()


def test_pinned_source_checks_the_complete_file_and_its_immutable_root(author_root, tmp_path):
    alternate = tmp_path / "wrong-release"
    path = UPSTREAM + "SKILL.md"
    old = (RELEASE_ROOT / path).read_bytes()
    (alternate / path).parent.mkdir(parents=True)
    (alternate / path).write_bytes(b"X" + old[1:])
    destination = tmp_path / "install"
    for roots, reason in (({RELEASE: alternate}, "Complete pinned source file differs"),
                          ({"0" * 40: RELEASE_ROOT}, "Missing pinned source root")):
        with pytest.raises(ValueError, match=reason):
            build_generation(author_root, destination, source_roots=roots, permits=allow)
        assert not destination.exists()
