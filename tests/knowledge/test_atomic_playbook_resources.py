"""Released Playbook resources that other Workflow guides navigate to."""
import hashlib
import json
import posixpath
import shutil
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from inferrsi.apps.cli import main
from inferrsi.knowledge import atomic_generation
from inferrsi.knowledge.atomic_build import build_generation
from inferrsi.knowledge.atomic_generation import InstalledGeneration
from inferrsi.knowledge.atomic_reader import AtomicReader, AtomPin, AtomUse
from tests.knowledge.test_atomic_dense_evidence import stage_atom
from tests.knowledge.test_atomic_generation import RELEASE_ROOT, make_author_root
from tests.knowledge.test_atomic_reader import RELEASE, allow

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/atomic-reader/playbook-domain-v0.3.4.json"
ATOMS = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/atoms"
LIBRARY = "src/inferrsi/knowledge/data/skill_library/"
# Canonical digests of the metadata inherited from each released checkout manifest.
OWNER_METADATA = {
    "checkout:optimization-search-policy":
        "f69689fea3effe0f8186347430ad2d0fcc6d92406e9ab43158ae9d74fbfa76e4",
    "checkout:performance-ceiling-analysis":
        "fb72e7a467bbb83077c17670d3f777f52ff01579ae1a32fede5c56e0c18886b2",
}


def test_released_playbook_guide_links_preserve_directory_and_read_scope():
    baseline = json.loads(FIXTURE.read_bytes())
    required_external = {}
    local_count = denied_count = 0
    for owner, entry in baseline["refs"].items():
        for href, link in entry.get("relative_guide_links", {}).items():
            directory = PurePosixPath(entry["guide"]).parent
            path = posixpath.normpath(posixpath.join(str(directory), urlsplit(href).path))
            assert path == (link.get("path") or link["normalized"])
            assert link["in_directory"] == PurePosixPath(path).is_relative_to(directory)
            if link["in_directory"]:
                assert entry["required_resources"][path] == link["sha256"]
                local_count += 1
            elif path in entry["required_resources"]:
                assert entry["required_resources"][path] == link["sha256"]
                assert entry["dependencies"][path] == "sha256:" + link["sha256"]
                required_external.setdefault(owner, []).append(path)
            else:
                assert path not in entry["dependencies"]
                denied_count += 1

    assert (local_count, denied_count) == (68, 27)
    assert {owner: len(paths) for owner, paths in required_external.items()} == {
        "checkout:dense-performance-evidence": 1,
        "checkout:inference-benchmark-design": 1,
        "checkout:optimization-search-policy": 8,
    }


def test_installed_reader_reopens_original_playbook_navigation_material(tmp_path):
    baseline = json.loads(FIXTURE.read_bytes())
    assert baseline["source_commit"] == RELEASE
    authors = make_author_root(tmp_path)
    release = tmp_path / "release"
    shutil.copytree(RELEASE_ROOT, release)
    targets = list(baseline["workflow_navigation_targets"].items())
    policy = "checkout:optimization-search-policy"
    adaptation = PurePosixPath(baseline["workflow_navigation_targets"][policy])
    notes = adaptation.parent.parent / "references/source-notes.md"
    targets.append((policy, notes.as_posix()))
    resources = {}
    for owner, old_path in targets:
        path = PurePosixPath(old_path)
        old_entry = PurePosixPath(baseline["refs"][owner]["entrypoint"])
        atom_id = old_entry.parent.name + "." + path.stem
        descriptor = atom_id + ".json"
        shutil.copyfile(ATOMS / descriptor, authors / "atoms" / descriptor)
        owner_root = PurePosixPath("playbooks", old_entry.parent.name)
        location = owner_root / path.relative_to(old_entry.parent)
        body = (ATOMS / location).read_bytes()
        checksum = hashlib.sha256(body).hexdigest()
        assert baseline["files"][old_path] == {"bytes": len(body), "sha256": checksum}
        assert baseline["refs"][owner]["required_resources"][old_path] == checksum
        for copy in (authors / "atoms" / location, release / LIBRARY / path):
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(body)
        resources["checkout:" + atom_id] = (owner, old_path, body)

    target = tmp_path / "installed"
    generation = build_generation(authors, target, source_roots={RELEASE: release}, permits=allow)
    installed = InstalledGeneration(target, expected=generation)
    reader = AtomicReader(installed, permits=allow)
    for ref, (owner, path, body) in resources.items():
        pin = AtomPin(ref, installed.catalog[ref]["revision"])
        use = AtomUse(pin, (ref,))
        request = {"max_bytes": len(body), "context": {}, "operations": ("retain", "redistribute")}
        delivery = reader.read_group([use], **request)
        assert delivery.bodies == (body,)
        record, = delivery.receipt["delivered"]
        assert record["ref"] == ref and record["revision"] == pin.revision
        assert record["layer"] == "L3"
        assert record["source_range_verification"] == "verified_at_build"
        assert record["source"]["commit"] == RELEASE and record["source_path"] == LIBRARY + path
        assert record["source_byte_range"] == [0, len(body)]
        assert record["source"]["sha256"] == record["sha256"] == baseline["files"][path]["sha256"]
        _, original = installed.read_resolved(ref, revision=pin.revision)
        metadata = original.metadata
        fields = ("origin", "applicability", "limitations", "state",
                  "empirical_validation", "attribution")
        inherited = {key: metadata[key] for key in fields}
        encoded = json.dumps(inherited, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode()
        assert hashlib.sha256(encoded).hexdigest() == OWNER_METADATA[owner]
        assert metadata["state"] == "candidate" and metadata["empirical_validation"] == "not_run"

        short = reader.read_group([use], **{**request, "max_bytes": len(body) - 1})
        assert short.receipt == {"status": "over_budget", "body_bytes": 0,
                                 "delivered": [], "required_bytes": len(body)}
        stale = AtomUse(AtomPin(ref, baseline["refs"][owner]["revision"]), (ref,))
        expired = reader.read_group([stale], **request)
        denied = AtomicReader(installed, permits=lambda _, action: action != "retain").read_group(
            [use], **request)
        assert expired.receipt["status"] == "unavailable_revision"
        assert denied.receipt["status"] == "permission_denied"
        assert short.bodies == expired.bodies == denied.bodies == ()
        assert not expired.receipt["delivered"] and not denied.receipt["delivered"]

    assert b"[source notes](../references/source-notes.md)" in resources[
        "checkout:optimization-search-policy.adaptation-interfaces"][2]
    notes_body = resources["checkout:optimization-search-policy.source-notes"][2]
    assert b"No source PDF is redistributed." in notes_body


def test_find_reopens_the_bottleneck_skill_and_trace_at_the_same_revision(
    tmp_path, monkeypatch, capsys,
):
    name = "diagnose-inference-bottleneck"
    ref = "checkout:" + name
    commit = "cd79716d97699e4b769844f133c280f21c5cc88e"
    directory = f"playbooks/measurement/{name}/"
    expected = {
        directory + "SKILL.md": "19fd01f8183b1ae10c2cc4bf1d863f12b805354331f4a3fb7fda67e3f02d16d2",
        directory + "references/trace-evidence.md": (
            "8135413a96ddbb35a3bb01bd42f71aeb7ba5bcdaeda419e54778dcba1b4c335e"
        ),
    }
    author, snapshot = make_author_root(tmp_path), tmp_path / "upstream"
    descriptor = ATOMS.parent / "compositions" / f"{name}.json"
    shutil.copyfile(descriptor, author / "compositions" / descriptor.name)
    spec = json.loads(descriptor.read_bytes())
    nodes = spec["metadata"]["composition"]["nodes"]
    assert {path: stage_atom(author, snapshot, path, nodes[node])
            for path, node in spec["directory_resources"].items()} == expected
    package = tmp_path / "package"
    generation = build_generation(author, package / "_atomic", permits=allow,
                                  source_roots={RELEASE: RELEASE_ROOT, commit: snapshot})
    (package / atomic_generation.RELEASE_INTAKE_PIN).write_bytes((generation + "\n").encode())
    monkeypatch.setattr(atomic_generation, "__file__",
                        str(package / "knowledge/atomic/generation.py"))
    monkeypatch.delenv(atomic_generation.GENERATION_SELECTOR, raising=False)

    def cli(argv):
        assert main(argv) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["knowledge_generation"] == generation
        return result

    found = cli(["find", name + " trace evidence", "--no-external", "--json"])
    item = next(item for item in found["items"] if item["id"] == name)
    args = item["read_args"]
    assert args[:2] == ["read", ref]
    assert cli(args)["status"] == "delivered"
    revision = args[args.index("--revision") + 1]
    for path, checksum in expected.items():
        answer = cli(["read", ref, "--revision", revision, "--layer", "L3", "--resource", path])
        assert (answer["status"], answer["revision"], answer["content_resource"]) == (
            "delivered", revision, path,
        )
        body = answer["content"].encode()
        (record,) = answer["receipt"]["delivered"]
        assert hashlib.sha256(body).hexdigest() == record["source"]["sha256"] == checksum
        assert record["source"]["commit"] == commit and record["source"]["path"] == LIBRARY + path
        assert record["source_range_verification"] == "verified_at_build"
        assert record["source_byte_range"] == [0, len(body)]

    denied = cli(["read", ref, "--revision", "sha256:" + "0" * 64, "--layer", "L3",
                  "--resource", directory + "references/trace-evidence.md"])
    assert denied["status"] == "unavailable_revision" and denied["receipt"]["body_bytes"] == 0
    assert "content" not in denied and "content_base64" not in denied
