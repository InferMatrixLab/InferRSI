import hashlib
import json
import os
import py_compile
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

import inferrsi
from inferrsi.knowledge.knowledge_find import find, load_corpus
from inferrsi.knowledge.knowledge_operations import (
    Bundle,
    IdentityError,
    KnowledgeReader,
    RevisionConflict,
)
from inferrsi.knowledge.knowledge_store import KnowledgeStore
from inferrsi.knowledge.skill_catalog import is_bytecode_cache
from tests.fixtures.legacy_catalog import legacy_package as legacy_package

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "src/inferrsi/knowledge/data/skill_library"
NOTES = "playbooks/measurement/calibrate-serving-simulation/references/source-notes.md"
LOCAL = "calibrate-serving-simulation-local"


def adaptation(source="calibrate-serving-simulation", identity=LOCAL):
    bundle = KnowledgeReader(skill_root=ROOT).read(source)
    metadata = {
        **bundle.metadata,
        "id": identity,
        "state": "candidate",
        "derived_from": [{"ref": f"checkout:{source}", "revision": bundle.revision}],
    }
    return Bundle(metadata, dict(bundle.content), dict(bundle.dependencies))


def changed(bundle, suffix):
    content = dict(bundle.content)
    content[NOTES] += suffix
    return Bundle(dict(bundle.metadata), content, dict(bundle.dependencies))


def store_at(path):
    return KnowledgeStore(path, skill_root=ROOT)


def test_duplicate_stale_update_and_immutable_resources(tmp_path):
    store = store_at(tmp_path)
    original = adaptation()
    revision = store.create(original)
    with pytest.raises(RevisionConflict, match="Duplicate"):
        store.create(original)
    successor = changed(original, b"\nScoped interpretation amendment.\n")
    with pytest.raises(ValueError, match="evidence must be a list"):
        store.update(successor, expected=revision, reason="clarify", evidence="log.txt")
    next_revision = store.update(successor, expected=revision, reason="clarify", evidence=[])
    assert next_revision != revision
    with pytest.raises(RevisionConflict, match="Stale"):
        store.update(original, expected=revision, reason="stale", evidence=[])
    with pytest.raises(RevisionConflict, match="retained revision"):
        store.update(original, expected=next_revision, reason="revert", evidence=[])
    assert store.resource(LOCAL, NOTES, revision=revision) == original.content[NOTES]
    assert store.read(LOCAL).revision == next_revision
    assert store.history(LOCAL)[1]["parent"] == revision
    collected = store.collect(ids=[LOCAL], revisions={LOCAL: revision}, material=True)
    item = collected["items"][0]
    assert (item["revision"], item["authority"]) == (revision, "store")
    assert item["ref"] == f"store:{LOCAL}"


def test_store_find_searches_the_delivered_revision(tmp_path, capsys):
    from inferrsi.apps.cli import main

    store = KnowledgeStore(tmp_path, skill_root=None)
    ref = "store:local-budget-notes"
    metadata = {
        "id": "local-budget-notes",
        "kind": "knowledge",
        "entrypoint": "note.md",
        "state": "candidate",
        "title": "Local capacity experiment",
        "sources": [{"type": "unknown"}],
        "applicability": {},
        "limitations": [],
        "attribution": [],
    }
    original = Bundle(metadata, {"note.md": b"borealcapacitymarker"}, {})
    successor = Bundle(metadata, {"note.md": b"alpinecapacitymarker"}, {})
    old_revision = store.create(original)
    new_revision = store.update(successor, expected=old_revision, reason="amend", evidence=[])
    current = load_corpus(store=store, kinds=("record",))
    archived = load_corpus(store=store, kinds=("record",), revisions={ref: old_revision})
    assert find("borealcapacitymarker", current)["no_match"]
    assert find("alpinecapacitymarker", archived)["no_match"]
    for corpus, query, revision in ((current, "alpinecapacitymarker", new_revision),
                                    (archived, "borealcapacitymarker", old_revision)):
        item, = find(query, corpus, pin_material=True)["items"]
        assert (item["material_ref"], item["revision"]) == (ref, revision)
        assert store.reader().read(ref, revision=revision).view(material=True)["content"] == query
    for query, expected in (("alpinecapacitymarker", new_revision),
                            ("borealcapacitymarker", old_revision)):
        flags = [] if expected == new_revision else ["--revision", f"{ref}={expected}"]
        argv = ["find", query, "--store", str(tmp_path), "--no-external",
                "--json", *flags]
        assert main(argv) == 0
        hit, = json.loads(capsys.readouterr().out)["items"]
        assert main(hit["read_args"]) == 0
        opened = json.loads(capsys.readouterr().out)
        assert (opened["ref"], opened["revision"], opened["content"]) == (ref, expected, query)


def test_package_only_store_find_respects_its_reserved_sources(tmp_path):
    query = "cache per-step masks ran out of device memory"
    ordinary = find(query, load_corpus(kinds=("case",)), limit=1)
    assert ordinary["items"][0]["authority"] == "checkout"
    store = KnowledgeStore(tmp_path, skill_root=None)
    result = find(query, load_corpus(kinds=("case",), store=store), limit=1, pin_material=True)
    assert result["no_match"] and result["corpus_size"] == 0
    assert result["sources"] == ["package", "store"]
    result = find("cgroupv2", load_corpus(kinds=("skill",), store=store),
                  limit=1, pin_material=True)
    item, = result["items"]
    assert item["material_ref"] == "package:inferrsi.common.skills.cgroup_resource_controls"
    opened = store.reader().read(item["material_ref"], revision=item["revision"])
    assert opened.revision == item["revision"]


def test_store_cannot_shadow_read_only_identities(tmp_path):
    store = store_at(tmp_path)
    for source in ("calibrate-serving-simulation", "case.admission-drain-occupancy"):
        bundle = KnowledgeReader(skill_root=ROOT).read(source)
        copied = Bundle({**bundle.metadata, "state": "candidate"}, bundle.content, {})
        with pytest.raises(IdentityError, match="read-only checkout"):
            store.create(copied)
    package_id = KnowledgeReader().identities()[0].partition(":")[2]
    record = KnowledgeReader().read(package_id)
    copied = Bundle({**record.metadata, "state": "candidate"}, record.content, record.dependencies)
    with pytest.raises(IdentityError, match="read-only package"):
        store.create(copied)
    looped = adaptation()
    looped.metadata["derived_from"] = [{"ref": f"store:{LOCAL}", "revision": None}]
    with pytest.raises(IdentityError, match="distinct identity"):
        store.create(looped)
    malformed = adaptation()
    malformed.metadata["derived_from"] = [{"ref": "calibrate-serving-simulation"}]
    with pytest.raises(ValueError, match="authority"):
        store.create(malformed)
    assert store.identities() == []


def test_store_reserves_derived_skill_ids_and_rejects_changed_registry(tmp_path, monkeypatch):
    from inferrsi.knowledge import _source_snapshot as snapshot
    from inferrsi.knowledge.atomic import knowledge_store

    package = tmp_path / "package"
    library = package / "knowledge/data/skill_library"
    (library / "_compiled").mkdir(parents=True)
    raw = json.dumps({"schema_version": 1, "skills": {
        "new-skill": {"path": "playbooks/new-skill", "backend": "common"},
    }}).encode()
    registry = library / "skill-index.json"
    registry.write_bytes(raw)
    manifest = snapshot.manifest("b" * 40, "a" * 64, derived_registry=raw)
    (library / "_compiled/_provenance.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(knowledge_store.InstalledGeneration, "from_package", lambda **kw: None)
    monkeypatch.setattr(knowledge_store, "files", lambda name: package)
    monkeypatch.setattr(knowledge_store, "authored_records", lambda root: [])
    workspace = tmp_path / "store"
    workspace.mkdir()
    store = store_at(workspace)
    with pytest.raises(IdentityError, match="read-only package"):
        store.create(adaptation(identity="inferrsi.common.skills.new_skill"))
    assert not store.identities()
    assert store.create(adaptation()) == store.read(LOCAL).revision

    registry.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="registry disagrees"):
        store_at(workspace).create(adaptation(identity="another-local-id"))


def test_store_reserves_authored_records_hidden_from_legacy_readers(tmp_path, monkeypatch):
    from inferrsi.knowledge.atomic import knowledge_store
    from tests.knowledge.test_record_contract import record

    row = record("decision_only")
    monkeypatch.setattr(knowledge_store.InstalledGeneration, "from_package", lambda **kw: None)
    monkeypatch.setattr(knowledge_store, "authored_records", lambda root: [row])
    store = store_at(tmp_path)
    with pytest.raises(IdentityError, match="read-only package"):
        store.create(adaptation(identity=row["id"]))
    assert not store.identities()


def test_identity_added_later_to_checkout_is_ambiguous(tmp_path):
    skills = tmp_path / "checkout" / "skills"
    (skills / "later").mkdir(parents=True)
    (skills / "later" / "SKILL.md").write_text(
        "---\nname: later\ndescription: test\n---\nBody", encoding="utf-8"
    )
    workspace = tmp_path / "store"
    workspace.mkdir()
    store = KnowledgeStore(workspace, skill_root=skills)
    store.create(adaptation(identity="arrives-later"))
    (skills / "arrives-later").mkdir()
    (skills / "arrives-later" / "SKILL.md").write_text(
        "---\nname: arrives-later\ndescription: test\n---\nBody", encoding="utf-8"
    )
    reader = store.reader()
    with pytest.raises(IdentityError, match="Ambiguous"):
        reader.read("arrives-later")
    assert reader.read("store:arrives-later").metadata["state"] == "candidate"
    assert reader.collect(ids=["arrives-later"])["omissions"][0]["reason"] == "ambiguous_identity"
    with pytest.raises(IdentityError, match="read-only checkout"):
        current = store.read("arrives-later")
        store.update(changed(current, b"x"), expected=current.revision, reason="r", evidence=[])
    with pytest.raises(ValueError, match="same checkout"):
        KnowledgeReader(skill_root=ROOT, store=store)


def test_concurrent_writers_compare_expected_inside_transaction(tmp_path, monkeypatch):
    store = store_at(tmp_path)
    original = adaptation()
    revision = store.create(original)
    lock_attempts = []
    connect = store._connect

    def traced_connect():
        connection = connect()
        connection.set_trace_callback(
            lambda sql: lock_attempts.append(sql) if sql == "BEGIN IMMEDIATE" else None
        )
        return connection

    monkeypatch.setattr(store, "_connect", traced_connect)

    def update(index):
        try:
            return store.update(
                changed(original, str(index).encode()),
                expected=revision,
                reason="concurrent amendment",
                evidence=[],
            )
        except RevisionConflict:
            return "conflict"

    # Hold the write lock so both writers pass any pre-transaction check before
    # either can publish; only an in-transaction comparison yields one conflict.
    blocker = sqlite3.connect(store.database, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = [workers.submit(update, index) for index in (1, 2)]
        # Wait (load-tolerantly) until both writers have entered the write
        # transaction. Reaching BEGIN IMMEDIATE while the blocker holds the lock
        # means neither has published yet; a slow machine just takes longer.
        reached = time.monotonic() + 10
        while len(lock_attempts) < 2 and time.monotonic() < reached:
            time.sleep(0.02)
        assert len(lock_attempts) >= 2, "concurrent writers did not both enter the transaction"
        blocker.execute("ROLLBACK")
        blocker.close()
        results = [future.result() for future in pending]
    assert results.count("conflict") == 1
    assert len(store.history(LOCAL)) == 2


def test_database_rejection_rolls_back_complete_publication(tmp_path):
    store = store_at(tmp_path)
    original = adaptation()
    revision = store.create(original)
    with sqlite3.connect(store.database) as connection:
        connection.execute(
            "CREATE TRIGGER reject_resource BEFORE INSERT ON resources "
            "WHEN NEW.path LIKE '%source-notes.md' "
            "BEGIN SELECT RAISE(ABORT, 'resource rejected'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="resource rejected"):
        store.update(changed(original, b"new"), expected=revision, reason="blocked", evidence=[])
    assert store.read(LOCAL).revision == revision
    assert len(store.history(LOCAL)) == 1


def test_store_lock_exhaustion_is_a_domain_error(tmp_path):
    # A held write lock must surface as a contention error, not a raw sqlite3 one.
    store = store_at(tmp_path)
    blocker = sqlite3.connect(store.database, isolation_level=None, timeout=1)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        started = time.monotonic()
        with pytest.raises(RevisionConflict, match="locked by another writer"):
            store.create(adaptation())
        assert time.monotonic() - started >= 1
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()
    assert store.identities() == []


def test_incomplete_unsafe_and_promotion_writes_fail(tmp_path):
    store = store_at(tmp_path)
    original = adaptation()
    incomplete = dict(original.content)
    del incomplete[NOTES]
    with pytest.raises(ValueError, match="Missing required"):
        store.create(Bundle(original.metadata, incomplete, {}))
    bad_metadata = {**original.metadata, "required_resources": ["missing.md"]}
    with pytest.raises(ValueError, match="Missing required"):
        store.create(Bundle(bad_metadata, original.content, {}))
    with pytest.raises(ValueError, match="Unsafe"):
        store.create(Bundle(original.metadata, {**original.content, "../outside": b"no"}, {}))
    with pytest.raises(ValueError, match="Missing dependency"):
        store.create(Bundle(original.metadata, original.content, {"missing": "sha256:" + "0" * 64}))
    with pytest.raises(ValueError, match="candidate"):
        store.create(Bundle({**original.metadata, "state": "active"}, original.content, {}))
    entry = original.metadata["entrypoint"]
    with pytest.raises(ValueError, match="UTF-8"):
        store.create(Bundle(original.metadata, {**original.content, entry: b"\xff\xfe"}, {}))
    bad_lineage = {**original.metadata, "derived_from": [{"ref": "checkout:x", "revision": 7}]}
    with pytest.raises(ValueError, match="content revision"):
        store.create(Bundle(bad_lineage, original.content, {}))
    revision = store.create(original)
    with pytest.raises(ValueError, match="promote"):
        store.update(
            Bundle({**original.metadata, "state": "active"}, original.content, {}),
            expected=revision,
            reason="promote",
            evidence=[],
        )
    assert len(store.history(LOCAL)) == 1


def test_workspace_location_and_symlinks(tmp_path):
    with pytest.raises(ValueError, match="existing authorized"):
        store_at(tmp_path / "not-authorized-or-created")
    for skill_root in (ROOT, None):
        with pytest.raises(ValueError, match="outside read-only"):
            KnowledgeStore(REPO / "trace/evidence", skill_root=skill_root)
    with pytest.raises(ValueError, match="outside read-only"):
        KnowledgeStore(Path(inferrsi.__file__).parent / "knowledge" / "data", skill_root=None)
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink unavailable: {exc}")
    with pytest.raises(ValueError, match="existing authorized"):
        store_at(link)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "knowledge.sqlite3").symlink_to(target / "elsewhere.sqlite3")
    with pytest.raises(ValueError, match="symlink"):
        store_at(workspace)


EXPORT_CHECK = """
import sys
from pathlib import Path

from inferrsi.knowledge.knowledge_operations import Bundle, IdentityError
from inferrsi.knowledge.knowledge_store import KnowledgeStore

export = Path(sys.argv[1])
workspace = Path(sys.argv[2])
assert not (export / ".git").exists()
assert (export / "pyproject.toml").is_file()
for skill_root in (export / "src/inferrsi/knowledge/data/skill_library", None):
    try:
        KnowledgeStore(export / "trace/evidence", skill_root=skill_root)
    except ValueError as exc:
        assert "outside read-only sources" in str(exc), exc
    else:
        raise AssertionError("exported source tree was accepted as a store workspace")
store = KnowledgeStore(workspace, skill_root=None)
metadata = {
    "id": "export-candidate",
    "kind": "skill",
    "entrypoint": "export-candidate/SKILL.md",
    "sources": [{"type": "unknown", "note": "export fixture"}],
    "applicability": {},
    "state": "candidate",
    "limitations": [],
    "attribution": [],
    "required_resources": ["export-candidate/SKILL.md"],
}
content = {"export-candidate/SKILL.md": b"Body"}
store.create(Bundle(metadata, content, {}))
held = "ascend-operator-profiling"
root = export / "src/inferrsi/knowledge/data/skill_library"
assert not (root / "systems/platforms/ascend" / held / "SKILL.md").exists()
reserved = "inferrsi.ascend.skills.ascend_operator_profiling"
try:
    store.create(Bundle({**metadata, "id": reserved}, content, {}))
except IdentityError as exc:
    assert exc.code == "collision" and "read-only package" in str(exc), exc
else:
    raise AssertionError("the exported package lost ownership of a registered Skill")
assert store.identities() == ["export-candidate"]
assert not any(path.suffix == ".sqlite3" for path in (export / "trace/evidence").iterdir())
"""


def test_exported_tree_without_git_metadata_stays_protected(tmp_path):
    # git archive and sdist layouts carry no .git entry; they are the snapshots in
    # which someone is most likely to open a store next to the sources.
    if not (REPO / ".git").exists():
        pytest.skip("Git metadata is required to produce an export")
    head = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    if head.returncode != 0:
        pytest.skip(f"git unavailable: {head.stderr}")
    archive = subprocess.run(
        ["git", "-C", str(REPO), "archive", "--format=tar", head.stdout.strip()],
        capture_output=True,
    )
    export = tmp_path / "export"
    export.mkdir()
    subprocess.run(["tar", "-xf", "-", "-C", str(export)], input=archive.stdout, check=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = {**os.environ, "PYTHONPATH": str(export / "src"), "PYTHONUTF8": "1"}
    result = subprocess.run(
        [sys.executable, "-c", EXPORT_CHECK, str(export), str(workspace)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_real_shared_resource_bundle_keeps_old_dependency_bytes(tmp_path):
    original = adaptation("inference-benchmark-design", "inference-benchmark-design-local")
    store = store_at(tmp_path)
    revision = store.create(original)
    shared = (
        "casebooks/inference/inference-optimization-casebook/cases/admission-drain-occupancy.md"
    )
    identity = original.metadata["id"]
    assert store.resource(identity, shared, revision=revision) == original.content[shared]
    altered = dict(original.content)
    altered[shared] += b"changed"
    with pytest.raises(RevisionConflict, match="Dependency bytes"):
        store.update(
            Bundle(original.metadata, altered, original.dependencies),
            expected=revision,
            reason="stale dependency",
            evidence=[],
        )


def _digest(paths, *, base=REPO):
    digest = hashlib.sha256()
    for root in paths:
        files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
        for path in files:
            # Parallel tests import evidence validators and can generate bytecode here.
            if is_bytecode_cache(path):
                continue
            digest.update(path.relative_to(base).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def test_source_digest_ignores_import_bytecode(tmp_path):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    validator = evidence / "validator.py"
    validator.write_text("value = 1\n", encoding="utf-8")
    before = _digest([evidence], base=tmp_path)

    cache = evidence / "__pycache__" / f"validator.{sys.implementation.cache_tag}.pyc"
    py_compile.compile(str(validator), cfile=str(cache), doraise=True)
    assert _digest([evidence], base=tmp_path) == before

    validator.write_text("value = 2\n", encoding="utf-8")
    assert _digest([evidence], base=tmp_path) != before


def test_operations_leave_sources_evidence_and_matrices_unchanged(tmp_path):
    watched = [
        ROOT,
        REPO / "src" / "inferrsi" / "knowledge" / "data",
        REPO / "src" / "inferrsi" / "resources" / "repo_packs",
        REPO / "trace/evidence",
        REPO / "docs" / "reference-matrix.md",
        REPO / "docs" / "searchspace-matrix.md",
    ]
    before = _digest(watched)
    store = store_at(tmp_path)
    revision = store.create(adaptation())
    store.update(changed(adaptation(), b"amend"), expected=revision, reason="r", evidence=[])
    store.collect(limit=500, material=True)
    find("calibration", load_corpus(store=store, skill_root=store.skill_root), limit=1)
    store.read(LOCAL, revision=revision)
    assert _digest(watched) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["knowledge.sqlite3"]


@pytest.mark.parametrize("released", [False, True])
def test_package_only_collect_without_checkout_or_yaml(tmp_path, released, request):
    root = request.getfixturevalue("legacy_package").parent if released else REPO / "src"
    script = (
        "import sys; sys.modules['yaml'] = None\n"
        "from inferrsi.knowledge.knowledge_operations import KnowledgeReader\n"
        "reader = KnowledgeReader()\n"
        "result = reader.collect(tier='dependency', material=True, limit=2)\n"
        f"if not {released}:\n"
        "    assert result['items'] == []\n"
        "    result = reader.collect(tier='contribution', material=True, limit=2)\n"
        "item = result['items'][0]\n"
        "assert item['authority'] == 'package', item\n"
        "assert reader.read(item['ref'], revision=item['revision']).revision == item['revision']\n"
        "assert 'inferrsi.knowledge.skill_catalog' not in sys.modules\n"
    )
    env = {**os.environ, "PYTHONPATH": str(root), "PYTHONUTF8": "1"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_read_only_store_requires_existing_database_and_creates_nothing(tmp_path):
    workspace = tmp_path / "empty"
    workspace.mkdir()
    with pytest.raises(ValueError, match="existing database"):
        KnowledgeStore(workspace, skill_root=ROOT, read_only=True)
    assert list(workspace.iterdir()) == []


def test_read_only_store_serves_reads_without_modification(tmp_path):
    # Spaces and non-ASCII in the workspace exercise the read-only file: URI quoting.
    workspace = tmp_path / "space store 文本"
    workspace.mkdir()
    store = store_at(workspace)
    revision = store.create(adaptation())
    expected = store.resource(LOCAL, NOTES, revision=revision)
    digest = hashlib.sha256(store.database.read_bytes()).hexdigest()
    viewer = KnowledgeStore(workspace, skill_root=ROOT, read_only=True)
    assert viewer.identities() == [LOCAL]
    assert viewer.read(LOCAL).revision == revision
    assert viewer.read(LOCAL, revision=revision).content[NOTES] == expected
    assert viewer.resource(LOCAL, NOTES, revision=revision) == expected
    assert [entry["revision"] for entry in viewer.history(LOCAL)] == [revision]
    item = viewer.collect(ids=[LOCAL], revisions={LOCAL: revision}, material=True)["items"][0]
    assert (item["authority"], item["revision"]) == ("store", revision)
    with closing(viewer._connect()) as connection:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("CREATE TABLE forbidden (id TEXT)")
    assert hashlib.sha256(viewer.database.read_bytes()).hexdigest() == digest
    assert sorted(p.name for p in workspace.iterdir()) == ["knowledge.sqlite3"]


def test_read_only_store_rejects_writes(tmp_path):
    store = store_at(tmp_path)
    revision = store.create(adaptation())
    viewer = KnowledgeStore(tmp_path, skill_root=ROOT, read_only=True)
    with pytest.raises(ValueError, match="read-only"):
        viewer.create(adaptation())
    with pytest.raises(ValueError, match="read-only"):
        viewer.update(adaptation(), expected=revision, reason="amend", evidence=[])
    assert [entry["revision"] for entry in viewer.history(LOCAL)] == [revision]


def test_default_writer_construction_still_initializes_database(tmp_path):
    workspace = tmp_path / "writer"
    workspace.mkdir()
    store = KnowledgeStore(workspace, skill_root=ROOT)
    assert store.database.is_file()
    assert store.identities() == []
    assert sorted(p.name for p in workspace.iterdir()) == ["knowledge.sqlite3"]


def test_store_records_reserved_skill_root_and_rejects_mismatch(tmp_path):
    workspace = tmp_path / "reserved"
    workspace.mkdir()
    KnowledgeStore(workspace, skill_root=ROOT).create(adaptation())
    assert KnowledgeStore(workspace, skill_root=ROOT, read_only=True).identities() == [LOCAL]
    with pytest.raises(ValueError, match="reserves the skills checkout"):
        KnowledgeStore(workspace, skill_root=None, read_only=True)
    with pytest.raises(ValueError, match="reserves the skills checkout"):
        KnowledgeStore(workspace, skill_root=None)
    other = tmp_path / "nested" / "other-skills"
    other.mkdir(parents=True)
    with pytest.raises(ValueError, match="reserves the skills checkout"):
        KnowledgeStore(workspace, skill_root=other)
    package_only = tmp_path / "package-only"
    package_only.mkdir()
    KnowledgeStore(package_only, skill_root=None)
    with pytest.raises(ValueError, match="package-only"):
        KnowledgeStore(package_only, skill_root=ROOT, read_only=True)
    assert KnowledgeStore(package_only, skill_root=None, read_only=True).identities() == []
