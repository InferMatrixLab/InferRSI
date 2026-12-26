"""Shared standalone host-plugin packaging from canonical runtime bytes."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
FEEDBACK_SCRIPTS = (
    "submit_optimization_record.py", "optimization_records.py", "evidence_archives.py",
)


def _io_path(path: Path) -> Path:
    # Deep knowledge resource names must also work when Windows long-path
    # support is disabled. Keep normal paths in user-facing output.
    path = path.resolve()
    if os.name == "nt" and not str(path).startswith("\\\\?\\"):
        return Path("\\\\?\\UNC\\" + str(path)[2:] if str(path).startswith("\\\\")
                    else "\\\\?\\" + str(path))
    return path


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _version(path: Path) -> str:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise ValueError("Runtime __version__ is missing")


def bundle_feedback(project: Path, skills: Path) -> dict[str, str]:
    """Ship one local submission workflow without the checkout or any run data."""
    feedback = skills / "inferrsi-feedback"
    scripts = feedback / "scripts"
    scripts.mkdir(parents=True)
    shutil.copyfile(project / "plugins/inferrsi/skills/inferrsi-feedback/SKILL.md",
                    feedback / "SKILL.md")
    hashes = {}
    for name in FEEDBACK_SCRIPTS:
        source = project / "tools/evidence" / name
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Missing or linked feedback helper: {name}")
        data = source.read_bytes()
        (scripts / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def bundle_runtime(source: Path, runtime: Path, *, plugin_version: str,
                   runtime_version: str, include_generation: bool = False,
                   feedback_files: dict[str, str] | None = None) -> int:
    """Stage the canonical runtime and resource manifest for a host package."""
    # The K02 resource roots add a directory level to every canonical resource
    # name. Stage through an extended path so a caller's ordinary destination
    # still works when Windows long-path support is disabled.
    source = _io_path(source)
    runtime = _io_path(runtime)
    generation_root = source / "_atomic"
    generation_prefix = "inferrsi/_atomic/"
    expected_generation = {}
    if include_generation and (generation_root.exists() or generation_root.is_symlink()):
        directories = (generation_root, generation_root / "knowledge", generation_root / "skills")
        for directory in directories:
            if not directory.is_dir() or directory.is_symlink() or directory.resolve() != directory:
                raise ValueError(f"Invalid sealed Knowledge directory: {directory}")
        seal_name = "knowledge/generation.json"
        seal = generation_root / seal_name
        if not seal.is_file() or seal.is_symlink():
            raise ValueError("Missing or linked Knowledge generation seal")
        seal_bytes = seal.read_bytes()
        expected_generation = {
            generation_prefix + name: checksum
            for name, checksum in json.loads(seal_bytes)["files"].items()
        }
        expected_generation[generation_prefix + seal_name] = hashlib.sha256(seal_bytes).hexdigest()
    hashes = {}
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        atomic = relative.parts[0] == "_atomic"
        if atomic:
            if not expected_generation:
                continue
            if path.is_symlink() or path.resolve() != path:
                raise ValueError(f"Linked sealed Knowledge input: {relative}")
        if not path.is_file():
            continue
        # Match the package-data declarations used by the wheel.
        package_data = relative.parts[:2] == ("knowledge", "data") and (
            path.suffix in (".md", ".json", ".txt")
            or path.name in ("LICENSE", "THIRD_PARTY_NOTICES", "upstream-NOTICE")
        )
        package_data = package_data or (
            relative.parent.parts == ("resources", "repo_packs") and path.suffix == ".json"
        )
        package_data = package_data or (
            bool(expected_generation) and relative.as_posix() == "_release_intake_generation.txt"
        )
        package_data = package_data or (
            relative.parts[:2] == ("benchmark", "tasks")
            and (path.suffix in (".json", ".md", ".jsonl") or path.name == "LICENSE")
        )
        package_data = package_data or (
            relative.parts[:3] == ("benchmark", "validators", "veriserve_observer")
            and path.name in ("LICENSE", "upstream-NOTICE")
        )
        template = relative.parent.parts == ("apps", "views") and path.suffix == ".html"
        template = template or (
            relative.parent.parts == ("apps", "cli", "task-input", "v1")
            and path.suffix in (".json", ".yaml")
        )
        if path.suffix != ".py" and not (atomic or package_data or template):
            continue
        if path.is_symlink():
            raise ValueError(f"Package input must not be a symlink: {relative}")
        destination = runtime / "inferrsi" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        destination.write_bytes(data)
        hashes[(Path("inferrsi") / relative).as_posix()] = hashlib.sha256(data).hexdigest()
    packaged_generation = {
        name: digest for name, digest in hashes.items() if name.startswith(generation_prefix)
    }
    if packaged_generation != expected_generation:
        raise ValueError("Plugin payload differs from the sealed Knowledge generation")
    identity = "\n".join(f"{name}\0{digest}" for name, digest in sorted(hashes.items()))
    _json(runtime / "manifest.json", {
        "schema_version": 1,
        "plugin_version": plugin_version,
        "runtime_version": runtime_version,
        "content_sha256": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
        "files": hashes,
        **({"feedback_files": feedback_files} if feedback_files else {}),
    })
    return len(hashes)


def _zip_tree(root: Path, destination: Path, prefix: str = "") -> None:
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                info = zipfile.ZipInfo(
                    prefix + path.relative_to(root).as_posix(),
                    date_time=(1980, 1, 1, 0, 0, 0),
                )
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                bundle.writestr(info, path.read_bytes())


def build_bundle(
    output: Path, *, template_path: str, metadata_file: str, readme: str,
    project: Path = PROJECT, release_version: str | None = None, nested: bool = False,
    compact_runtime: bool = False, readme_replacement: tuple[bytes, bytes] | None = None,
    shared_content_from: str | None = None,
    shared_ignore_patterns: tuple[str, ...] = (),
) -> dict:
    """Create a fresh distribution; never replace user configuration or earlier builds."""
    output = output.resolve()
    package = output / "inferrsi" if nested else output
    archive = output.with_name(output.name + ".zip")
    if output.exists() or archive.exists():
        raise ValueError("Output or archive already exists; select a fresh --output directory")
    project = project.resolve()
    for protected in ("src", "plugins", "docs", "tests", "tools"):
        if output.is_relative_to(project / protected) or output == project:
            raise ValueError("Output must be outside the source directories")

    source = _io_path(project / "src" / "inferrsi")
    template = _io_path(project / template_path)
    generated = source / "_version.py"
    runtime_version = _version(generated if generated.is_file() else source / "__init__.py")
    if release_version is not None:
        number = r"(?:0|[1-9][0-9]*)"
        if not re.fullmatch(rf"{number}\.{number}\.{number}", release_version):
            raise ValueError("Release version must have the numeric form MAJOR.MINOR.PATCH")
        if release_version != runtime_version:
            raise ValueError(
                "Release version must match the built runtime; build the runtime first"
            )
    _io_path(output.parent).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="irsi-", dir=_io_path(output.parent)) as staging:
        plugin = Path(staging) / "inferrsi"
        shutil.copytree(template, plugin, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if shared_content_from is not None:
            shared_root = _io_path(project / shared_content_from)
            ignore = shutil.ignore_patterns("__pycache__", "*.pyc", *shared_ignore_patterns)
            for subdir in ("assets", "skills"):
                src_dir = shared_root / subdir
                if src_dir.is_dir():
                    shutil.copytree(src_dir, plugin / subdir, ignore=ignore, dirs_exist_ok=True)
        shutil.copyfile(project / "LICENSE", plugin / "LICENSE")
        readme_bytes = (project / readme).read_bytes()
        if readme_replacement is not None:
            old, new = readme_replacement
            readme_bytes = readme_bytes.replace(old, new, 1)
        (plugin / "README.md").write_bytes(readme_bytes)
        launcher = plugin / "skills/inferrsi/scripts/inferrsi.py"
        launcher.parent.mkdir(parents=True, exist_ok=True)
        shared_launcher = project / "plugins/inferrsi/skills/inferrsi/scripts/inferrsi.py"
        for name in ("optimization-components.md", "agent-trace.md"):
            guide = Path("skills/inferrsi/references") / name
            if not (plugin / guide).is_file():
                (plugin / guide).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(project / "plugins/inferrsi" / guide, plugin / guide)
        entrypoint = (project / "plugins/_shared/compact_runtime.py"
                      if compact_runtime else shared_launcher)
        shutil.copyfile(entrypoint, launcher)
        runtime = plugin / "runtime"
        metadata = json.loads((plugin / metadata_file).read_text(encoding="utf-8"))
        if metadata.get("id", metadata.get("name")) != "inferrsi":
            raise ValueError("Plugin identity must match its inferrsi package directory")
        if release_version is not None:
            metadata["version"] = release_version
            _json(plugin / metadata_file, metadata)
        runtime_files = bundle_runtime(
            source, runtime, plugin_version=metadata["version"], runtime_version=runtime_version,
            include_generation=True,
            feedback_files=bundle_feedback(project, plugin / "skills"),
        )
        if compact_runtime:
            manifest = json.loads((runtime / "manifest.json").read_text(encoding="utf-8"))
            if metadata_file == "plugin.json":
                manifest["host"] = "codex"
            # The host must never copy the deep canonical tree during import/install.
            # Only the bootstrap expands it, using extended paths on Windows.
            payload = runtime / "payload.zip"
            _zip_tree(runtime / "inferrsi", payload, "inferrsi/")
            manifest["payload_sha256"] = hashlib.sha256(payload.read_bytes()).hexdigest()
            manifest["launcher_sha256"] = hashlib.sha256(shared_launcher.read_bytes()).hexdigest()
            shutil.copyfile(shared_launcher, runtime / "launcher.py")
            assert (runtime / "inferrsi").resolve().is_relative_to(Path(staging).resolve())
            shutil.rmtree(runtime / "inferrsi")
            _json(runtime / "manifest.json", manifest)
        # Stable ZIP metadata makes repeated builds of identical bytes comparable.
        _zip_tree(plugin, archive, "inferrsi/")
        shutil.copytree(plugin, _io_path(package))
    return {
        "plugin": str(package),
        "archive": str(archive),
        "runtime_files": runtime_files,
    }
