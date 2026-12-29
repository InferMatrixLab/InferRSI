"""Build offline source fixtures for released knowledge contracts."""

import copy
import json
import shutil
import tempfile
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import yaml

from inferrsi.knowledge.atomic.atom_parts import atom_material
from inferrsi.knowledge.atomic.build import _authored_inputs
from inferrsi.knowledge.atomic.json import member_spans
from inferrsi.knowledge.atomic.skill_directory import skill_spans

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/atomic-reader"
REPO = FIXTURES.parents[2]
HISTORY_COMMIT = "e2f3be102c66c358803ed2186ed67bf627ebcbdf"
REPIN_COMMIT = "d608a8bce3e7192e7da53528336a4b3d27533ddb"
R4C_COMMIT = "1e58d1c3f0279c5e9d5fb7e472d67db9c5b108f8"
HISTORY_DESCRIPTORS = ("r3-v0.3.4-descriptors.zip", "r4c-v0.3.4-descriptors.zip")
HISTORICAL_COMPOSITIONS = "r5-v0.3.4-compositions.json"
HISTORICAL_ATOM_COMMITS = {
    "ascend-optimization-casebook": "e2f3be102c66c358803ed2186ed67bf627ebcbdf",
    "audit-h3-runtime-residency": "e2f3be102c66c358803ed2186ed67bf627ebcbdf",
    "diagnose-attention-bottlenecks": "e2f3be102c66c358803ed2186ed67bf627ebcbdf",
    "diagnose-inference-bottleneck": "cd79716d97699e4b769844f133c280f21c5cc88e",
    "kernel-writing-guide": "80d0a33f24517e0cf4ab725786d380592b758a70",
    "reason-blackwell-kernels": "7ad48dfd939de5df84430aaf3b8f09414941911e",
    "reason-hopper-kernels": "e2f3be102c66c358803ed2186ed67bf627ebcbdf",
    "reason-moe-kernels": "363c551f4922444c328b2bf4c4805b27dadd5873",
    "vllm-ascend": "e2f3be102c66c358803ed2186ed67bf627ebcbdf",
}
HISTORICAL_ATOM_COMMIT_OVERRIDES = {
    "kernel-writing-guide.original": "e2f3be102c66c358803ed2186ed67bf627ebcbdf",
}
ROLLED_COMMIT = "d04e50d9b4dd0e569f0bcb9ee306b19bb2430500"
HISTORICAL_SKILL_SOURCES = {
    "weight-loading-optimization": (
        "src/inferrsi/knowledge/data/skill_library/playbooks/optimization/"
        "weight-loading-optimization/SKILL.md"
    ),
}


def read_v034_library_original(path: str) -> bytes:
    archive_name = (
        "library-root-sources-v0.3.4.zip"
        if path in {"README.md", "skill-index.json"}
        else "task-sources-v0.3.4.zip"
    )
    with ZipFile(FIXTURES / archive_name) as archive:
        return archive.read(path)


def release_skill_index(atoms: Path) -> Path:
    (descriptor,) = (
        path for path in atoms.glob("skill-library.*.index.json")
        if json.loads(path.read_bytes()).get("register_skills") is True
    )
    return descriptor


def stage_v034_skill_registry(author: Path, pinned: Path) -> bytes:
    """Select the historical registry for a partial v0.3.4 fixture build."""
    knowledge = Path("src/inferrsi/knowledge")
    descriptor = REPO / knowledge / "atoms/skill-library.v0-3-4.index.json"
    original = read_v034_library_original("skill-index.json")
    target = pinned / knowledge / "data/skill_library/skill-index.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(original)

    registry = json.loads(descriptor.read_bytes())
    registry["register_skills"] = True
    (author / "atoms" / descriptor.name).write_bytes(json.dumps(registry).encode("utf-8"))
    return original


def stage_library_atom(descriptor: Path, author: Path, pinned: Path) -> bytes:
    """Stage a descriptor and its verified source for a partial generation build."""
    return _stage_descriptor_bytes(descriptor.read_bytes(), descriptor, author, pinned)


@lru_cache(maxsize=None)
def _archive_members(name: str) -> dict[str, bytes]:
    with ZipFile(FIXTURES / name) as archive:
        return {member: archive.read(member) for member in archive.namelist()}


def historical_source_bytes(source_path: str, commit: str = HISTORY_COMMIT) -> bytes:
    """Return the historical bytes for a source file at its original commit."""
    members = _archive_members("pinned-library-test-sources.zip")
    member = f"{commit}/{source_path}"
    if member in members:
        return members[member]
    return (REPO / source_path).read_bytes()


def _historical_commit(source: dict) -> str:
    """Map a re-pinned source commit back to the v0.3.4 source commit."""
    commit = source["commit"]
    return HISTORY_COMMIT if commit in {REPIN_COMMIT, R4C_COMMIT} else commit


@lru_cache(maxsize=None)
def _historical_skill_metadata(skill_id: str) -> tuple[str, str]:
    raw = historical_source_bytes(HISTORICAL_SKILL_SOURCES[skill_id], HISTORY_COMMIT)
    frontmatter = raw.decode("utf-8").split("---\n", 2)[1]
    fields = yaml.safe_load(frontmatter)
    metadata = json.loads(fields["metadata"]["inferrsi"])
    return fields["description"], metadata["applicability"]["scope"]


def _restore_historical_metadata(descriptor: dict) -> None:
    metadata = descriptor["metadata"]
    skill_id = metadata["id"].split(".", 1)[0]
    if skill_id not in HISTORICAL_SKILL_SOURCES:
        return
    description, scope = _historical_skill_metadata(skill_id)
    if metadata["id"] in {skill_id, f"{skill_id}.original"}:
        metadata["title"] = description
    if "applicability" in metadata:
        metadata["applicability"]["scope"] = scope


def _historical_parts(parts: dict, raw: bytes, source_path: str) -> None:
    if source_path.endswith("/SKILL.md"):
        spans = skill_spans(raw)
        for name, part in parts.items():
            _, start, end = spans[part.get("skill_section", name)]
            part["byte_range"] = [start, end]
            part["sha256"] = sha256(raw[start:end]).hexdigest()
        return
    members = member_spans(raw)
    for part in parts.values():
        selected = [members[pointer] for pointer in part["pointers"]]
        start, end = selected[0].start, selected[-1].end
        part["byte_range"] = [start, end]
        part["sha256"] = sha256(raw[start:end]).hexdigest()


def historical_atom(descriptor: dict, raw: bytes) -> dict:
    """Rebuild a v0.3.4 atom descriptor from its current metadata and old source bytes."""
    result = copy.deepcopy(descriptor)
    span = result["metadata"]["atom"]["source_span"]
    source = result["metadata"]["sources"][span["source_index"]]
    if source["commit"] in {REPIN_COMMIT, R4C_COMMIT}:
        _restore_historical_metadata(result)
    digest = sha256(raw).hexdigest()
    source["commit"] = _historical_commit(source)
    if span["sha256"] == digest:
        return result
    if span["byte_range"][0] != 0:
        raise ValueError(f"Changed historical source is an excerpt: {span['path']}")
    source["sha256"] = digest
    span["byte_range"] = [0, len(raw)]
    span["sha256"] = digest
    if "parts" in result:
        _historical_parts(result["parts"], raw, source["path"])
    return result


def historical_composition(descriptor: dict) -> dict:
    """Rebuild a v0.3.4 composition declaration around its old source bytes."""
    result = copy.deepcopy(descriptor)
    source = result["metadata"]["sources"][0]
    if source["commit"] in {REPIN_COMMIT, R4C_COMMIT}:
        _restore_historical_metadata(result)
    source["commit"] = _historical_commit(source)
    raw = historical_source_bytes(source["path"], source["commit"])
    if "sha256" in source:
        source["sha256"] = sha256(raw).hexdigest()
    return result


@lru_cache(maxsize=None)
def _historical_compositions() -> dict:
    raw = (FIXTURES / HISTORICAL_COMPOSITIONS).read_bytes()
    return json.loads(raw)["compositions"]


def _historical_atom_commit(atom_id: str, source: dict) -> str:
    if source["commit"] != ROLLED_COMMIT:
        return _historical_commit(source)
    group = atom_id.split(".", 1)[0]
    return (
        HISTORICAL_ATOM_COMMIT_OVERRIDES.get(atom_id)
        or HISTORICAL_ATOM_COMMITS[group]
    )


def historical_descriptor(path: Path) -> dict:
    """Return the v0.3.4 descriptor for a live or retired atom/composition path."""
    family = path.parent.name
    member = f"{family}/{path.name}"
    for archive_name in HISTORY_DESCRIPTORS:
        archived = _archive_members(archive_name)
        if member in archived:
            return json.loads(archived[member])
    current = json.loads(path.read_bytes())
    if family == "compositions":
        patches = _historical_compositions().get(path.stem)
        if patches is not None:
            result = copy.deepcopy(current)
            for node in result["metadata"]["composition"]["nodes"].values():
                node.pop("revision", None)
            for segments, value in patches:
                target = result
                for segment in segments[:-1]:
                    target = target[segment]
                key = segments[-1]
                if value == "<delete>":
                    del target[key]
                else:
                    target[key] = copy.deepcopy(value)
            return result
    if family == "atoms":
        span = current["metadata"]["atom"]["source_span"]
        source = current["metadata"]["sources"][span["source_index"]]
        if source["commit"] == ROLLED_COMMIT:
            commit = _historical_atom_commit(current["metadata"]["id"], source)
            result = copy.deepcopy(current)
            result["metadata"]["sources"][span["source_index"]]["commit"] = commit
            return historical_atom(result, historical_source_bytes(source["path"], commit))
        commit = _historical_commit(source)
        return historical_atom(current, historical_source_bytes(source["path"], commit))
    if family == "compositions":
        return historical_composition(current)
    raise ValueError(f"Unsupported descriptor family: {family}")


def stage_historical_atom(descriptor: Path, author: Path, pinned: Path) -> bytes:
    """Stage the v0.3.4 descriptor revision and its old source bytes."""
    spec = historical_descriptor(descriptor)
    data = json.dumps(spec, indent=2, ensure_ascii=False).encode("utf-8")
    return _stage_descriptor_bytes(data, descriptor, author, pinned)


def stage_historical_composition(composition: Path, author: Path) -> dict:
    """Write the v0.3.4 composition declaration into an authored source tree."""
    spec = historical_descriptor(composition)
    (author / "compositions" / composition.name).write_bytes(
        json.dumps(spec, indent=2, ensure_ascii=False).encode("utf-8")
    )
    return spec


def revise_composition_nodes(
    author: Path, pinned: Path, declaration: dict, composition: Path,
) -> dict:
    """Point composition nodes at the revisions of the historical atoms staged in author."""
    refs = {node.get("ref") for node in declaration["metadata"]["composition"]["nodes"].values()}
    commits = set()
    with tempfile.TemporaryDirectory(prefix="revise-") as temporary:
        atoms = Path(temporary) / "atoms"
        shutil.copytree(author / "atoms", atoms)
        for path in list(atoms.glob("*.json")):
            metadata = json.loads(path.read_bytes()).get("metadata", {})
            atom_id = metadata.get("id")
            if "atom" not in metadata or not any(
                ref == f"checkout:{atom_id}" or ref.startswith(f"checkout:{atom_id}.")
                for ref in refs
            ):
                path.unlink()
                continue
            span = metadata["atom"]["source_span"]
            commit = metadata["sources"][span["source_index"]].get("commit")
            if commit:
                commits.add(commit)
        roots = {commit: pinned for commit in commits}
        material, revisions = {}, {}
        for _stem, pin, bundle, _register, recipe in _authored_inputs(
            atoms, "atom", material, roots
        ):
            if recipe is None:
                material[pin] = atom_material(bundle, bundle.view())
            revisions[pin.ref] = pin.revision
    for node in declaration["metadata"]["composition"]["nodes"].values():
        if node.get("ref") in revisions:
            node["revision"] = revisions[node["ref"]]
    (author / "compositions" / composition.name).write_bytes(
        json.dumps(declaration, indent=2, ensure_ascii=False).encode("utf-8")
    )
    return declaration

def _stage_descriptor_bytes(
    descriptor_bytes: bytes, descriptor: Path, author: Path, pinned: Path,
) -> bytes:
    spec = json.loads(descriptor_bytes)
    metadata = spec["metadata"]
    span = metadata["atom"]["source_span"]
    source = metadata["sources"][span["source_index"]]
    (resource,) = spec["content"].values()
    stored_path = resource.get("path")
    stored = descriptor.parent / stored_path if stored_path is not None else None

    source_path = source["path"]
    source_digest = source["sha256"].removeprefix("sha256:")
    target = pinned / source_path
    for path in (target, REPO / source_path, stored):
        if path is not None and path.is_file():
            raw = path.read_bytes()
            if sha256(raw).hexdigest() == source_digest:
                break
    else:
        # Preserve historical test input when the current authored file has changed.
        with ZipFile(FIXTURES / "pinned-library-test-sources.zip") as archive:
            raw = archive.read(f"{source['commit']}/{source_path}")
        assert sha256(raw).hexdigest() == source_digest, source_path

    start, end = span["byte_range"]
    assert span["path"] == source_path and 0 <= start < end <= len(raw), descriptor
    body = raw[start:end]
    assert sha256(body).hexdigest() == span["sha256"].removeprefix("sha256:"), descriptor
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    (author / "atoms" / descriptor.name).write_bytes(descriptor_bytes)
    if stored_path is not None:
        assert stored.read_bytes() == body, descriptor
        local = author / "atoms" / stored_path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(body)
    return body
