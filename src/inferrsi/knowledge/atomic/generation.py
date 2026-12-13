"""Open one immutable installed Knowledge generation and resolve only its exact pins."""

from __future__ import annotations

import hashlib
import json
import marshal
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from importlib.util import MAGIC_NUMBER, source_hash
from pathlib import Path, PurePosixPath
from uuid import uuid4

from .atom_parts import (
    atom_material,
    atom_part,
    record_path,
    record_target,
    validate_pinned_records,
)
from .composition import AtomPin
from .json import member_spans
from .knowledge_operations import Bundle, UnavailableRevision, _json, safe_path

PUBLIC_TASKS = frozenset({
    "task-day-0", "task-performance", "task-debug", "task-accuracy", "task-version-alignment",
    "task-derived-engine", "task-independent-engine",
})
GENERATION_SELECTOR = "INFERRSI_KNOWLEDGE_GENERATION"
SEAL = "knowledge/generation.json"
RELEASE_INTAKE_PIN = "_release_intake_generation.txt"
LEGACY_FORMAT = 2
FORMAT = 3
LEGACY_PACKAGE_PATH = "knowledge/legacy-package"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def filesystem_root(root: Path) -> Path:
    """Use absolute filesystem paths that accommodate deep installed resources on Windows."""
    absolute = Path(root).absolute()
    if os.name != "nt":
        return absolute
    name = str(absolute)
    if name.startswith(("\\\\?\\", "\\\\.\\")):
        return absolute
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def directory_skill_path(metadata: dict, name: str) -> str:
    entry = PurePosixPath(safe_path(metadata["entrypoint"]))
    relative = PurePosixPath(safe_path(name)).relative_to(entry.parent)
    return f"skills/{safe_path(metadata['id'])}/{relative.as_posix()}"


def _check_owned_resource(path: Path, name: str) -> None:
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Linked generation resource: {name}")


def owned_path(root: Path, name: str) -> Path:
    """Resolve a portable resource within its owner, rejecting links and Windows junctions."""
    path = root
    for part in safe_path(name).split("/"):
        path = path / part
        _check_owned_resource(path, name)
    return path


def inventory(root: Path) -> dict[str, bytes]:
    def visit(entry: os.DirEntry[str], relative: str, files: dict[str, bytes]) -> None:
        name = safe_path(f"{relative}/{entry.name}")
        path = Path(entry.path)
        _check_owned_resource(path, name)
        if entry.is_dir(follow_symlinks=False):
            with os.scandir(path) as entries:
                for child in entries:
                    visit(child, name, files)
        elif name != SEAL and entry.is_file(follow_symlinks=False):
            files[name] = path.read_bytes()

    def subtrees(*, split_atoms: bool = False) -> Iterator[tuple[os.DirEntry[str], str]]:
        for family in ("knowledge", "skills"):
            directory = owned_path(root, family)
            if not directory.is_dir():
                raise ValueError(f"Missing generation directory: {family}")
            with os.scandir(directory) as entries:
                for entry in entries:
                    # Most resources live under knowledge/atoms.
                    if split_atoms and family == "knowledge" and entry.name == "atoms":
                        name = safe_path(f"{family}/{entry.name}")
                        path = Path(entry.path)
                        _check_owned_resource(path, name)
                        if entry.is_dir(follow_symlinks=False):
                            with os.scandir(path) as children:
                                for child in children:
                                    yield child, name
                            continue
                    yield entry, family

    result = {}
    if os.name != "nt":
        for entry, relative in subtrees():
            visit(entry, relative, result)
        return result

    def read_subtree(job: tuple[os.DirEntry[str], str]) -> dict[str, bytes]:
        entry, relative = job
        files = {}
        visit(entry, relative, files)
        return files

    # Resolve and read independent subtrees concurrently on Windows, with the
    # same checks before descending into directories or opening files.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for files in pool.map(read_subtree, subtrees(split_atoms=True)):
            result.update(files)
    return result


def _install_cache_sources(files: dict[str, str]) -> dict[str, tuple[str, int]]:
    """Map installer cache paths to the sealed source and optimization level."""
    tag = sys.implementation.cache_tag
    sources = {}
    if tag is not None:
        for name in files:
            path = PurePosixPath(name)
            if path.suffix == ".py":
                cache = path.parent / "__pycache__"
                for level, suffix in enumerate(("", ".opt-1", ".opt-2")):
                    cache_name = (cache / f"{path.stem}.{tag}{suffix}.pyc").as_posix()
                    if cache_name not in files:
                        sources[cache_name] = (name, level)
    return sources


def _cache_filename(payload: bytes, offset: int) -> str:
    # Read only the framed filename string. Never deserialize installer bytecode.
    if not 0 <= offset < len(payload):
        raise ValueError("Missing cache filename")
    tag = chr(payload[offset] & 0x7f)
    if tag in "zZ":
        width = 1
    elif tag in "aAut":
        width = 4
    else:
        raise ValueError("Invalid cache filename tag")
    start = offset + 1 + width
    end = start + int.from_bytes(payload[offset + 1:start], "little")
    if start > len(payload) or end > len(payload):
        raise ValueError("Truncated cache filename")
    return payload[start:end].decode("utf-8", errors="surrogatepass")


def _install_cache_payload(
    data: bytes, source: bytes, optimization: int,
) -> tuple[str, bytes] | None:
    if len(data) <= 16 or data[:4] != MAGIC_NUMBER:
        return None
    flags = int.from_bytes(data[4:8], "little")
    if flags == 0:
        if int.from_bytes(data[12:16], "little") != (len(source) & 0xffffffff):
            return None
    elif flags not in (1, 3) or data[8:16] != source_hash(source):
        return None

    payload = data[16:]
    # pip can compile in a staging directory. Locate the filename field by
    # compiling trusted bytes with a short ASCII marker, then compare the
    # complete payload against a fresh compile using the recorded filename.
    marker = f"<inferrsi-{uuid4().hex}>"
    try:
        probe = marshal.dumps(compile(source, marker, "exec", dont_inherit=True,
                                      optimize=optimization))
        marker_bytes = marker.encode("ascii")
        offset = probe.find(marker_bytes) - 2
        if _cache_filename(probe, offset) != marker:
            return None
        return _cache_filename(payload, offset), payload
    except (SyntaxError, ValueError):
        return None


def _installer_cache_digests(
    requests: list[tuple[str, str, int]], *, debug_ranges: bool,
) -> list[str]:
    """Reproduce installer serialization using only the sealed source bytes."""
    options = [] if debug_ranges else ["-X", "no_debug_ranges"]
    script = """\
import hashlib
import json
import py_compile
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as directory:
    source_path = Path(directory) / "source.py"
    cache_path = Path(directory) / "source.pyc"
    for source, filename, optimization in json.load(sys.stdin):
        source_path.write_bytes(bytes.fromhex(source))
        py_compile.compile(
            str(source_path), cfile=str(cache_path), dfile=filename,
            doraise=True, optimize=optimization,
        )
        print(hashlib.sha256(cache_path.read_bytes()[16:]).hexdigest())
"""
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", *options, "-c", script],
            input=json.dumps(requests), encoding="ascii", capture_output=True,
            check=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return result.stdout.splitlines()


def _verify_install_caches(
    caches: dict[str, bytes], cache_sources: dict[str, tuple[str, int]], files: dict[str, bytes],
) -> None:
    mismatches = []
    for path, data in caches.items():
        name, optimization = cache_sources[path]
        source = files[name]
        parts = _install_cache_payload(data, source, optimization)
        if parts is None:
            raise ValueError(f"Installed Python cache differs from sealed source: {path}")
        filename, payload = parts
        try:
            compiled = compile(source, filename, "exec", dont_inherit=True, optimize=optimization)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Installed Python cache differs from sealed source: {path}") from exc
        if marshal.dumps(compiled) != payload:
            mismatches.append((path, digest(payload), (source.hex(), filename, optimization)))

    # CPython 3.10 can assign different marshal reference flags in py_compile.
    # On 3.11+ pip can also install with either debug-range setting.
    debug_modes = (True, False) if sys.version_info >= (3, 11) else (True,)
    for debug_ranges in debug_modes:
        if not mismatches:
            return
        actual = _installer_cache_digests(
            [request for _, _, request in mismatches], debug_ranges=debug_ranges,
        )
        mismatches = [item for i, item in enumerate(mismatches)
                      if i >= len(actual) or actual[i] != item[1]]
    if mismatches:
        path, _, _ = mismatches[0]
        raise ValueError(f"Installed Python cache differs from sealed source: {path}")


class InstalledGeneration:
    """An internally consistent snapshot, optionally pinned by its caller's release record."""

    def __init__(
        self, root: Path, *, expected: str | None = None, allow_install_cache: bool = True,
        allow_legacy: bool = True,
    ):
        root = filesystem_root(root).resolve(strict=True)
        seal = json.loads(owned_path(root, SEAL).read_bytes())
        generation = seal.pop("generation")
        version = seal.get("format")
        if (type(version) is not int or version not in (LEGACY_FORMAT, FORMAT)
                or generation != "sha256:" + digest(_json(seal))):
            raise ValueError("Invalid Knowledge generation seal")
        if expected is not None and expected != generation:
            raise UnavailableRevision(f"Requested generation is unavailable: {expected}")
        files = inventory(root)
        cache_sources = _install_cache_sources(seal["files"]) if allow_install_cache else {}
        caches = {path: files.pop(path) for path in files.keys() & cache_sources.keys()}
        if {path: digest(data) for path, data in files.items()} != seal["files"]:
            raise ValueError("Installed Knowledge and skills differ from the sealed generation")
        _verify_install_caches(caches, cache_sources, files)
        self.generation = generation
        self._format = version
        self.skill_root = owned_path(root, "skills")
        self._catalog = seal["entries"]
        self._skills = seal["skills"]
        self._bundles = {}
        exports = {}
        originals, compositions, parts = {}, {}, {}
        # Load independent atoms before compositions, regardless of catalog order.
        for ref in sorted(self._catalog, key=lambda key: "layer" not in self._catalog[key]):
            entry = self._catalog[ref]
            pin = AtomPin(ref, entry["revision"])
            if "record_part" in entry:
                if version != FORMAT or "manifest" in entry:
                    raise ValueError(f"Invalid installed Record part: {ref}")
                parts[pin] = entry
                continue
            path = safe_path(entry["manifest"])
            manifest = json.loads(files[path])
            metadata = manifest["metadata"]
            skill = metadata.get("composition", {}).get("skill")
            if skill == {"directory_entry": True}:
                content = {name: files[directory_skill_path(metadata, name)]
                           for name in manifest["resources"]}
            else:
                prefix = path.removesuffix(".json") + "/"
                canonical = (version == FORMAT and "composition" in metadata
                             and metadata["kind"] == "knowledge"
                             and metadata.get("entrypoint") == "record.json")
                content = {name: files[prefix + safe_path(name)] for name in manifest["resources"]
                           if not (canonical and name == "record.json")}
                if canonical:
                    target = record_target(metadata)
                    if target not in originals or prefix + "record.json" in files:
                        raise ValueError(f"Expected one pinned Record original: {ref}")
                    content["record.json"] = _json(json.loads(originals[target][0]))
            bundle = Bundle(manifest["metadata"], content, manifest["dependencies"])
            if (ref.partition(":")[2] != bundle.metadata["id"] or bundle.manifest() != manifest
                    or (version == FORMAT and entry.get("kind") != metadata["kind"])
                    or bundle.revision != pin.revision):
                raise ValueError(f"Installed Bundle differs from its catalog entry: {ref}")
            self._bundles[pin] = bundle
            if "composition" in metadata:
                compositions[pin] = bundle
            elif record_path(metadata["atom"]["source_span"]["path"]):
                if version == FORMAT and (entry.get("source_range_verified") is not True
                                          or metadata["kind"] != "knowledge"
                                          or entry.get("layer") != "L3"):
                    raise ValueError(f"Invalid installed Record original: {ref}")
                originals[pin] = atom_material(bundle, bundle.view())
            if skill is not None:
                name = metadata["id"] if skill == {"directory_entry": True} else skill["name"]
                if name in exports or f"skills/{name}/SKILL.md" not in files:
                    raise ValueError(f"Invalid host skill export: {name}")
                exports[name] = ref
        reviewed = validate_pinned_records(originals, compositions)
        if bool(reviewed) != (version == FORMAT):
            raise ValueError("Record schema differs from Knowledge generation format")
        self._restore_parts(parts, originals, reviewed)
        if reviewed:
            # A missing recipe must fail installation, even if its route was never selected.
            for owner, bundle in compositions.items():
                for node in bundle.metadata["composition"]["nodes"].values():
                    target = AtomPin(node["ref"], node["revision"])
                    if target not in self._bundles or target in compositions:
                        raise ValueError(f"Missing pinned atom {target.ref} for {owner.ref}")
        if exports != self._skills or PUBLIC_TASKS - exports.keys():
            raise ValueError("Installed skill catalog differs from the public composition exports")
        self._release_pinned = expected is not None
        self.legacy_packages = {}
        legacy_prefix = LEGACY_PACKAGE_PATH + "/"
        legacy_files = {path.removeprefix(legacy_prefix): body for path, body in files.items()
                        if path.startswith(legacy_prefix)}
        if legacy_files:
            from .legacy_package import LegacyPackage

            package = LegacyPackage.from_files(legacy_files)
            for declaration in package.callers:
                pin = declaration.proof.pin
                if self._catalog.get(pin.ref, {}).get("revision") == pin.revision:
                    raise ValueError("Legacy package revision conflicts with the current catalog")
            if self._release_pinned:
                bound_legacy = package.bind(self)
                if allow_legacy:
                    self.legacy_packages = bound_legacy

    def _restore_parts(self, parts: dict, originals: dict, reviewed: set[AtomPin]) -> None:
        members = {}
        for pin, entry in parts.items():
            recipe = entry["record_part"]
            if not isinstance(recipe, dict) or recipe.keys() != {"ref", "revision", "part"}:
                raise ValueError(f"Invalid Record recipe: {pin.ref}")
            parent = AtomPin(recipe["ref"], recipe["revision"])
            name = pin.ref.removeprefix(parent.ref + ".")
            if parent not in reviewed or name == pin.ref:
                raise ValueError(f"Invalid Record part parent: {pin.ref}")
            source = self._bundles[parent]
            part = recipe["part"]
            required = {"byte_range", "pointers", "layer", "sha256"}
            if (not isinstance(part, dict)
                    or not required <= part.keys()
                    or part.keys() - required - {"title", "summary"}
                    or part["layer"] not in ("L0", "L1", "L2")
                    or len(source.content) != 1 or source.dependencies):
                raise ValueError(f"Invalid Record part declaration: {pin.ref}")
            raw, _ = originals[parent]
            if parent not in members:
                members[parent] = member_spans(raw)
            child = atom_part(source, raw, name, part, members[parent])
            view = child.view()
            atom_material(child, view)
            if (child.revision != pin.revision or entry.get("source_range_verified") is not True
                    or entry.get("layer") != part["layer"]
                    or any(entry.get(k) != view[k] for k in ("kind", "title", "summary"))):
                raise ValueError(f"Record part differs from its catalog entry: {pin.ref}")
            self._bundles[pin] = child

    def part_parent(self, pin: AtomPin) -> AtomPin | None:
        """The exact original also required for a derived part, never an extra delivery."""
        entry = self._catalog.get(pin.ref, {})
        if entry.get("revision") != pin.revision or "record_part" not in entry:
            return None
        recipe = entry["record_part"]
        return AtomPin(recipe["ref"], recipe["revision"])

    @staticmethod
    def _release_pin(package: Path) -> str | None:
        marker = owned_path(filesystem_root(package), RELEASE_INTAKE_PIN)
        try:
            data = marker.read_bytes()
        except FileNotFoundError:
            return None
        if not re.fullmatch(rb"sha256:[0-9a-f]{64}\n", data):
            raise ValueError("Invalid release Knowledge generation pin")
        return data[:-1].decode("ascii")

    @classmethod
    def verify_bundled_pin(cls, files: dict[str, str]) -> None:
        """A hosted release must include the same pin in its package and manifest."""
        name = f"inferrsi/{RELEASE_INTAKE_PIN}"
        try:
            pin = cls._release_pin(Path(__file__).resolve().parents[2])
        except OSError as exc:
            raise ValueError("Cannot read bundled Knowledge generation pin") from exc
        if pin is None and name not in files:
            return  # A legacy development bundle can be staged without a release pin.
        if pin is None or files.get(name) != digest((pin + "\n").encode("ascii")):
            raise ValueError("Knowledge generation pin differs from the plugin manifest")

    @classmethod
    def from_package(cls, *, release_default: bool = False) -> InstalledGeneration | None:
        """Open the staged release default or an explicitly selected generation."""
        expected = os.environ.get(GENERATION_SELECTOR)
        package = Path(__file__).resolve().parents[2]
        root = filesystem_root(package / "_atomic")
        if expected is None and release_default:
            expected = cls._release_pin(package)
            if expected is None and root.exists():
                # Only a pre-Record development stage can fall back to source.
                seal = json.loads(owned_path(root, SEAL).read_bytes())
                if not isinstance(seal, dict) or seal.get("format") != LEGACY_FORMAT:
                    raise ValueError("Missing release Knowledge generation pin")
        if expected is None:
            return None
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", expected):
            raise ValueError(f"{GENERATION_SELECTOR} requires a full SHA-256 generation")
        installed = cls(root, expected=expected)
        if installed._format == FORMAT and cls._release_pin(package) != installed.generation:
            raise ValueError("Release pin differs from the sealed Knowledge generation")
        return installed

    @classmethod
    def from_bundled_package(cls, seal_sha256: str) -> InstalledGeneration:
        """Bind a hosted read to the seal bytes recorded in that plugin manifest."""
        package = Path(__file__).resolve().parents[2]
        root = filesystem_root(package / "_atomic")
        try:
            seal = owned_path(root, SEAL).read_bytes()
            if digest(seal) != seal_sha256:
                raise ValueError("Knowledge seal checksum differs from the plugin manifest")
            descriptor = json.loads(seal)
            expected = descriptor["generation"]
            pin = cls._release_pin(package)
            if pin != expected and (pin is not None or descriptor["format"] != LEGACY_FORMAT):
                raise ValueError("Release pin differs from the sealed Knowledge generation")
            return cls(root, expected=expected, allow_legacy=pin is not None)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot open bundled Knowledge generation: {exc}") from exc

    @property
    def release_pinned(self) -> bool:
        """Whether this installation matched a generation ID supplied by the caller."""
        return self._release_pinned

    def source_range_verified(self, pin: AtomPin) -> bool:
        entry = self._catalog.get(pin.ref, {})
        return (self.release_pinned and entry.get("revision") == pin.revision
                and entry.get("source_range_verified") is True)

    @property
    def catalog(self) -> dict:
        return {ref: deepcopy(entry) if "record_part" in entry else dict(entry)
                for ref, entry in self._catalog.items()}

    @property
    def compositions(self) -> dict:
        """Installed composition entries, excluding their underlying atoms."""
        return {
            pin.ref: dict(self._catalog[pin.ref])
            for pin, bundle in self._bundles.items()
            if "composition" in bundle.metadata
        }

    @property
    def skills(self) -> dict[str, str]:
        """Generated host skill name to its owning composition."""
        return dict(self._skills)

    @property
    def tasks(self) -> dict[str, str]:
        return {name: self._skills[name] for name in sorted(PUBLIC_TASKS)}

    def read_resolved(self, reference: str, *, revision: str) -> tuple[str, Bundle]:
        pin = AtomPin(reference, revision)
        if pin not in self._bundles:
            raise UnavailableRevision(f"Revision unavailable in {self.generation}: {pin.ref}")
        bundle = self._bundles[pin]
        return pin.ref, Bundle(bundle.metadata, dict(bundle.content), dict(bundle.dependencies))
