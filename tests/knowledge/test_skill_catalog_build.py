"""The build derives candidates, while the legacy snapshot remains a read-only input."""

import hashlib
import json
import os
import runpy
import shutil
import subprocess

import pytest

from tools.knowledge import build_skill_index as builder


def git(project, *args):
    return subprocess.check_output(
        ["git", "-C", str(project), "-c", "user.name=Test", "-c",
         "user.email=builder@example.invalid", "-c", "core.autocrlf=false", *args]
    ).decode().strip()


def commit(project):
    git(project, "add", ".")
    git(project, "commit", "-sm", "Fixture")
    return git(project, "rev-parse", "HEAD")


def candidate(directory, **fields):
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "profile": "local-skill-v1", "kind": "skill", "schema_version": 1,
        "status": "candidate", "provenance_readsets": ["notes.md"], **fields,
    }
    (directory / "SKILL.md").write_text(
        f"---\nname: {directory.name}\ndescription: Candidate\nmetadata:\n"
        f"  inferrsi: |\n    {json.dumps(metadata)}\n---\nInstructions\n",
        encoding="utf-8", newline="\n",
    )
    (directory / "notes.md").write_bytes(b"evidence")


@pytest.fixture
def project(tmp_path):
    git(tmp_path, "init")
    root = tmp_path / builder.LIBRARY
    legacy = root / "methods/old"
    legacy.mkdir(parents=True)
    (legacy / "SKILL.md").write_bytes(b"---\nname: old\ndescription: Reviewed\n---\n")
    (root / "skill-index.json").write_text(json.dumps({
        "schema_version": 1, "skills": {"old": {"path": "methods/old", "backend": "cuda"}},
    }), encoding="utf-8")
    return tmp_path


def test_prebuild_inventory_survives_source_loss_and_uses_local_metadata(project):
    from tests.knowledge.skill_inventory import freeze_skills

    root = project / builder.LIBRARY
    manifest = root / "workflows/research/inference-engine-research/references/source-manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(b'{"sources":[]}')
    candidate(root / "methods/old")
    owner = root / "systems/platforms/cuda/prefetch"
    candidate(owner)
    entry = owner / "SKILL.md"
    entry.write_bytes(entry.read_bytes().replace(b"Candidate", b"Candidate --- procedure"))
    candidate(owner / "sub-skills/prefetch")
    frozen = freeze_skills(root)
    entry.unlink()
    assert set(frozen) == {"old", "prefetch"}
    assert frozen["old"]["registration"]["backend"] == "cuda"
    assert frozen["prefetch"]["registration"] == {
        "backend": "cuda", "path": "systems/platforms/cuda/prefetch",
    }
    assert frozen["prefetch"]["status"] == "candidate"
    inputs = frozen["prefetch"]["inputs"]
    assert inputs["header"] == {"name": "prefetch", "description": "Candidate --- procedure"}
    assert inputs["files"]["notes.md"] == hashlib.sha256(b"evidence").hexdigest()
    assert "sub-skills/prefetch/SKILL.md" in inputs["files"]


@pytest.mark.parametrize("injected", ["disk full", "Incomplete staged"])
def test_catalog_publication_is_atomic(project, monkeypatch, injected):
    monkeypatch.setattr(builder, "PROJECT", project)
    commit(project)
    destination = project / "stage"
    args = ["--source-revision", "HEAD", "--catalog-dir", str(destination)]
    write = builder.Path.write_text

    def second_write(path, data, **options):
        if path.name == "inputs.json":
            if injected == "disk full":
                raise OSError("disk full")
            data = data[:-1]
        return write(path, data, **options)

    with monkeypatch.context() as failure:
        failure.setattr(builder.Path, "write_text", second_write)
        with pytest.raises(OSError, match=injected):
            builder.main(args)
    assert not destination.exists()
    assert builder.main(args) == builder.main(args) == 0
    first = builder.build_catalog(project, "HEAD")
    candidate(project / builder.LIBRARY / "playbooks/new")
    commit(project)
    with pytest.raises(ValueError, match="fresh"):
        builder.main(args)
    assert builder.main([*args, "--check"]) == 1
    for name, text in first.items():
        assert (destination / name).read_bytes() == text.encode()


def test_candidate_build_keeps_source_and_generated_hashes_distinct(project, monkeypatch):
    root = project / builder.LIBRARY
    seed = (root / "skill-index.json").read_bytes()
    candidate(root / "systems/platforms/cuda/one",
              references=["../../../../methods/old/SKILL.md"])
    candidate(root / "systems/platforms/ascend/two")
    candidate(root / "systems/platforms/host/three")
    candidate(root / "playbooks/optimization/four")
    candidate(root / "methods/five", backend="rocm")
    nested = root / "methods/five/sub-skills/detail/SKILL.md"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"nested")
    revision = commit(project)
    catalog = builder.build_catalog(project, revision)
    assert catalog == builder.build_catalog(project, "HEAD")
    index = catalog["skill-index.json"].encode()
    entries = json.loads(index)["skills"]
    assert {name: x["backend"] for name, x in entries.items()} == {
        "one": "cuda", "two": "ascend", "three": "common", "four": "common",
        "five": "rocm", "old": "cuda",
    }
    owners = json.loads(catalog["_compiled/inputs.json"])
    assert owners.keys() == entries.keys()
    assert owners["five"]["files"]["sub-skills/detail/SKILL.md"] == hashlib.sha256(
        b"nested"
    ).hexdigest()
    assert owners["one"]["files"]["notes.md"] == hashlib.sha256(b"evidence").hexdigest()
    pin = json.loads(catalog["_compiled/_provenance.json"])
    assert pin["schema_version"] == 2
    assert pin["source_revision"] == revision
    assert pin["registry"] == {
        "path": (builder.PINNED_LIBRARY / "skill-index.json").as_posix(),
        "sha256": hashlib.sha256(seed).hexdigest(),
    }
    assert pin["derived_registry_sha256"] == hashlib.sha256(index).hexdigest()
    assert seed != index
    monkeypatch.setattr(builder, "PROJECT", project)
    stage = project / "stage"
    args = ["--source-revision", "HEAD", "--catalog-dir", str(stage)]
    assert builder.main([*args, "--check"]) == 1
    assert not stage.exists()
    assert builder.main(args) == builder.main([*args, "--check"]) == 0
    for path, content in catalog.items():
        assert (stage / path).read_bytes() == content.encode()
    (stage / "skill-index.json").write_bytes(seed)
    assert builder.main([*args, "--check"]) == 1
    with pytest.raises(ValueError, match="catalog-dir"):
        builder.build_index(project, "HEAD")
    with pytest.raises(ValueError, match="outside"):
        builder.main(["--source-revision", "HEAD", "--catalog-dir", str(root)])
    assert (root / "skill-index.json").read_bytes() == seed
    assert not (root / "_compiled").exists()


@pytest.mark.parametrize(("path", "fields", "message"), [
    ("methods/new", {}, "backend"),
    ("systems/platforms/host/new", {"backend": "cuda"}, "backend"),
    ("playbooks/new", {"backend": "unknown"}, "backend"),
    ("playbooks/new", {"status": "promoted"}, "candidate"),
    ("playbooks/new", {"schema_version": True}, "candidate"),
    ("playbooks/new", {"kind": "atom"}, "candidate"),
    ("playbooks/new", {"profile": None}, "candidate"),
    ("playbooks/new", {"provenance_readsets": ["../../methods/old/SKILL.md"]}, "owner"),
    ("playbooks/new", {"provenance_readsets": ["missing.md"]}, "Missing"),
    ("playbooks/new", {"references": ["../../../outside.md"]}, "inside"),
    ("playbooks/old", {}, "Duplicate"),
    ("methods/old/new", {"backend": "common"}, "Nested"),
])
def test_invalid_candidate(project, path, fields, message):
    candidate(project / builder.LIBRARY / path, **fields)
    with pytest.raises(ValueError, match=message):
        builder.build_catalog(project, commit(project))


def test_deleted_untracked_and_dirty_candidates_cannot_use_an_old_pin(project):
    root = project / builder.LIBRARY
    owner = root / "playbooks/new"
    base = commit(project)
    candidate(owner)
    with pytest.raises(ValueError, match="input paths differ"):
        builder.build_catalog(project, base)
    revision = commit(project)
    (owner / "notes.md").write_bytes(b"different")
    with pytest.raises(ValueError, match="inputs differ"):
        builder.build_catalog(project, revision)
    shutil.rmtree(owner)
    with pytest.raises(ValueError, match="input paths differ"):
        builder.build_catalog(project, revision)


def test_shared_reference_must_be_in_the_pinned_library(project):
    root = project / builder.LIBRARY
    candidate(root / "playbooks/new", references=["../../shared.md"])
    old = commit(project)
    reference = root / "shared.md"
    reference.write_bytes(b"before")
    with pytest.raises(ValueError, match="input paths differ"):
        builder.build_catalog(project, old)
    pin = commit(project)
    builder.build_catalog(project, pin)
    reference.write_bytes(b"after")
    with pytest.raises(ValueError, match="inputs differ"):
        builder.build_catalog(project, pin)


def test_new_profile_must_be_embedded(project):
    root = project / builder.LIBRARY
    owner = root / "playbooks/new"
    owner.mkdir(parents=True)
    (owner / "SKILL.md").write_bytes(
        b"---\nname: new\ndescription: Skill\nprofile: local-skill-v1\n"
        b"kind: skill\nschema_version: 1\nstatus: candidate\n---\n"
    )
    with pytest.raises(ValueError, match="candidate"):
        builder.build_catalog(project, commit(project))


def test_new_profile_requires_readsets(project):
    owner = project / builder.LIBRARY / "playbooks/new"
    candidate(owner)
    path = owner / "SKILL.md"
    path.write_bytes(path.read_bytes().replace(b', "provenance_readsets": ["notes.md"]', b''))
    with pytest.raises(ValueError, match="provenance_readsets"):
        builder.build_catalog(project, commit(project))


@pytest.mark.parametrize("link", ["symlink_to", "hardlink_to"])
def test_staging_does_not_overwrite_sources_through_links(project, monkeypatch, link):
    monkeypatch.setattr(builder, "PROJECT", project)
    seed = project / builder.LIBRARY / "skill-index.json"
    original = seed.read_bytes()
    pin = commit(project)
    stage = project / "stage"
    stage.mkdir()
    try:
        getattr(stage / "skill-index.json", link)(seed)
    except OSError as error:
        pytest.skip(f"Cannot create {link}: {error}")
    with pytest.raises(ValueError, match="links"):
        builder.main(["--source-revision", pin, "--catalog-dir", str(stage)])
    assert seed.read_bytes() == original


def test_notice_must_be_present_and_pinned(project):
    root = project / builder.LIBRARY
    candidate(root / "playbooks/new", sources=[{"third_party_notices": "../../NOTICE.md"}])
    with pytest.raises(ValueError, match="Missing skill reference"):
        builder.build_catalog(project, commit(project))
    notice = root / "NOTICE.md"
    notice.write_bytes(b"before")
    revision = commit(project)
    builder.build_catalog(project, revision)
    notice.write_bytes(b"after")
    with pytest.raises(ValueError, match="inputs differ"):
        builder.build_catalog(project, revision)


@pytest.mark.parametrize("directory", [False, True])
def test_untracked_link_cannot_substitute_for_a_declared_path(project, directory):
    root = project / builder.LIBRARY
    owner = root / "playbooks/new"
    if directory:
        candidate(owner, provenance_readsets=["alias/notes.md"])
        link, target = owner / "alias", owner / "real"
        target.mkdir()
        (target / "notes.md").write_bytes(b"notes")
    else:
        candidate(owner, references=["../../shared.md"])
        link, target = root / "shared.md", root / "other.md"
        target.write_bytes(b"other")
    revision = commit(project)
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as error:
        pytest.skip(f"Cannot create symlink: {error}")
    with pytest.raises(ValueError, match="link"):
        builder.build_catalog(project, revision)


@pytest.mark.parametrize(("flag", "relative", "old", "new"), [
    ("--assume-unchanged", "skill-index.json", b"cuda", b"rocm"),
    ("--skip-worktree", "methods/old/SKILL.md", b"Reviewed", b"Changed"),
])
def test_hidden_edit_cannot_inherit_a_revision(project, flag, relative, old, new):
    path = builder.LIBRARY / relative
    revision = commit(project)
    git(project, "update-index", flag, path.as_posix())
    file = project / path
    file.write_bytes(file.read_bytes().replace(old, new))
    assert not git(project, "diff", "--name-only", revision)
    with pytest.raises(ValueError, match="inputs differ"):
        builder.build_catalog(project, revision)


def test_checkout_newlines_may_differ_from_git_blobs(project):
    (project / ".gitattributes").write_bytes(b"*.md text eol=crlf\n")
    path = builder.LIBRARY / "methods/old/SKILL.md"
    revision = commit(project)
    expected = builder.build_catalog(project, revision)
    (project / path).unlink()
    git(project, "checkout", "--", path.as_posix())
    assert b"\r\n" in (project / path).read_bytes()
    assert builder.build_catalog(project, revision) == expected
    # A caller can reproduce the Git catalog, but the packaged reader checks raw bytes.
    output = project / "wheel"
    shutil.copytree(project / "src", output)
    with pytest.raises(ValueError, match="SKILL.md"):
        package(project, output)


def test_deleted_parent_leaves_an_orphan(project):
    owner = project / builder.LIBRARY / "playbooks/new"
    candidate(owner)
    candidate(owner / "sub-skills/detail")
    builder.build_catalog(project, commit(project))
    (owner / "SKILL.md").unlink()
    with pytest.raises(ValueError, match="Orphan"):
        builder.build_catalog(project, commit(project))


def package(project, destination, *, sdist=False):
    stage = runpy.run_path(str(builder.PROJECT / "src/_catalog_build.py"))["stage_catalog"]
    stage(project, destination, sdist=sdist)


def test_catalog_survives_sdist_without_git_or_tools(project, tmp_path, monkeypatch):
    root = project / builder.LIBRARY
    seed = (root / "skill-index.json").read_bytes()
    candidate(root / "playbooks/optimize/one")
    revision = commit(project)
    # A release tree can contain hard links to the checkout.
    sdist = tmp_path / "dist"
    shutil.copytree(project / "src", sdist / "src", copy_function=os.link)
    package(project, sdist / "src", sdist=True)
    assert (root / "skill-index.json").read_bytes() == seed
    assert not (root / "_compiled").exists()
    assert not (sdist / ".git").exists()
    expected = builder.build_catalog(project, revision)
    for name, value in expected.items():
        assert (sdist / builder.LIBRARY / name).read_bytes() == value.encode()
    direct = tmp_path / "direct"
    shutil.copytree(project / "src", direct)
    package(project, direct)
    assert not (direct / "_skill_catalog.sha256").exists()
    for name in expected:
        assert (direct / builder.LIBRARY.relative_to("src") / name).read_bytes() == (
            sdist / builder.LIBRARY / name
        ).read_bytes()

    from inferrsi.knowledge.atomic import _skill_build

    monkeypatch.setattr(_skill_build, "build_catalog", lambda *a, **kw: pytest.fail("checkout"))
    wheel = tmp_path / "wheel"
    shutil.copytree(sdist / "src/inferrsi", wheel / "inferrsi")
    package(sdist, wheel)
    original = wheel / builder.LIBRARY.relative_to("src") / "playbooks/optimize/one/notes.md"
    original.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        package(sdist, wheel)
    original.write_bytes(b"evidence")
    # The same loss from both inputs and output must still fail.
    original.unlink()
    (sdist / builder.LIBRARY / "playbooks/optimize/one/notes.md").unlink()
    with pytest.raises(ValueError, match="digest"):
        package(sdist, wheel)
    (sdist / "src/_skill_catalog.sha256").unlink()
    with pytest.raises(ValueError, match="sdist"):
        package(sdist, wheel)


def test_atomic_build_has_no_stock_catalog(project, tmp_path):
    marker = project / "src/inferrsi/_release_intake_generation.txt"
    marker.write_bytes(b"pinned")
    build = tmp_path / "build"
    with pytest.raises(ValueError, match="atomic"):
        package(project, build)
    shutil.rmtree(project / builder.LIBRARY)
    package(project, build, sdist=True)
    assert not (build / "_skill_catalog.sha256").exists()
    (build / builder.LIBRARY.relative_to("src")).mkdir(parents=True)
    with pytest.raises(ValueError, match="atomic"):
        package(project, build)
