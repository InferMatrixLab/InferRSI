"""Plan daily previews and weekly stable releases and validate their packages."""

import argparse
import ast
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

CODEX_MAX_ZIP_ENTRIES = 5_000


def release_version(tag: str) -> str:
    number = r"(?:0|[1-9][0-9]*)"
    if not re.fullmatch(rf"v{number}\.{number}\.{number}", tag):
        raise ValueError("Release tags must have the stable form vMAJOR.MINOR.PATCH")
    return tag[1:]


def version_tuple(tag: str) -> tuple[int, ...]:
    return tuple(map(int, release_version(tag).split(".")))


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, stderr=subprocess.PIPE).strip()


def plan_release(default_branch: str, releases: list[dict], initial_version: str,
                 prerelease: bool = True, *, release_v020: bool = False,
                 weekly: bool = False, now: datetime | None = None) -> dict:
    if type(prerelease) is not bool:
        raise ValueError("Release prerelease setting must be a boolean")
    if release_v020 and weekly:
        raise ValueError("Choose a single release channel")
    initial = version_tuple(f"v{initial_version}")
    source = git("rev-parse", "--verify", f"refs/remotes/origin/{default_branch}^{{commit}}")
    stable = {}
    for tag in git("tag", "--list").splitlines():
        try:
            stable[tag] = version_tuple(tag)
        except ValueError:
            continue
    published = []
    published_stable = []
    if weekly:
        shanghai = timezone(timedelta(hours=8))
        today = (now or datetime.now(shanghai)).astimezone(shanghai).date()
        sunday = today - timedelta(days=today.isoweekday() % 7)
    reserved = []
    for release in releases:
        tag = release["tag_name"]
        try:
            value = version_tuple(tag)
        except ValueError:
            continue
        reserved.append(value)
        if release["draft"] is False:
            published.append((value, tag))
            if release["prerelease"] is False:
                published_stable.append((value, tag))
                if weekly:
                    stamp = datetime.fromisoformat(release["published_at"].replace("Z", "+00:00"))
                    if stamp.astimezone(shanghai).date() >= sunday:
                        return {"release": "false"}
    if release_v020:
        baseline = git("rev-parse", "--verify", "refs/tags/v0.1.1^{commit}")
        subprocess.run(["git", "merge-base", "--is-ancestor", baseline, source],
                       check=True, capture_output=True)
        target = (0, 2, 0)
        if any(value >= target for value in [*stable.values(), *reserved]):
            raise ValueError("One-off v0.2.0 requires an unused target newer than "
                             "every reserved version")
    previous_tag = max(published)[1] if published else ""
    notes_start_tag = previous_tag
    if weekly:
        notes_start_tag = max(published_stable)[1] if published_stable else ""
    elif release_v020:
        notes_start_tag = "v0.1.1"
    for tag in dict.fromkeys(filter(None, (previous_tag, notes_start_tag))):
        previous = git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}")
        subprocess.run(["git", "merge-base", "--is-ancestor", previous, source],
                       check=True, capture_output=True)
        if (tag == notes_start_tag and not release_v020 and
                git("rev-parse", f"{previous}^{{tree}}") == git("rev-parse", f"{source}^{{tree}}")):
            return {"release": "false"}
    used = [*stable.values(), *reserved]
    if used:
        major, minor, patch = max(used)
        next_version = (major, minor + 1, 0) if weekly else (major, minor, patch + 1)
        version = max(initial, next_version)
    else:
        version = initial
    if release_v020:
        version = (0, 2, 0)
    if release_v020 or weekly:
        prerelease = False
    return {"release": "true", "tag": "v" + ".".join(map(str, version)),
            "version": ".".join(map(str, version)),
            "prerelease": str(prerelease).lower(),
            "commit": source, "previous_tag": previous_tag, "notes_start_tag": notes_start_tag}


def check_versions(tag: str, distribution: str, runtime: str) -> None:
    version = release_version(tag)
    if distribution != version or runtime != version:
        raise ValueError("Tag, installed distribution and runtime versions must agree exactly")


def check_sdist(path: Path) -> None:
    # setuptools-scm's file finder must not expand the release to all tracked files.
    allowed = {"src", "pyproject.toml", "README.md", "LICENSE", "MANIFEST.in",
               "PKG-INFO", "setup.cfg"}
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            parts = Path(member.name).parts
            if ".." in parts or Path(member.name).is_absolute():
                raise ValueError("Unsafe source-distribution path")
            if len(parts) > 1 and parts[1] not in allowed:
                raise ValueError("Source distribution includes repository-only material")


def _reject_unsealed_knowledge_member(name: str, package: str) -> None:
    if not name.startswith(package):
        return
    relative = name.removeprefix(package).rstrip("/")
    for root, kind in (
        ("knowledge/data/skill_library", "legacy"),
        ("data/skill_library", "legacy"),
        ("knowledge/atoms", "unsealed"),
        ("knowledge/compositions", "unsealed"),
        ("knowledge/skill-registry.json", "unsealed"),
    ):
        if relative == root or relative.startswith(root + "/"):
            raise ValueError(f"Atomic release contains {kind} Knowledge: {name}")


def _sdist_generation(path: Path, pin_file: str, *, stock_free: bool) -> dict[str, str]:
    files = {}
    prefix = "src/inferrsi/_atomic"
    package_root = None
    with tarfile.open(path) as archive:
        for member in archive:
            package, _, name = member.name.partition("/")
            if stock_free:
                _reject_unsealed_knowledge_member(name, "src/inferrsi/")
            is_pin = name == f"src/inferrsi/{pin_file}"
            if not is_pin and name != prefix and not name.startswith(prefix + "/"):
                continue
            if package_root is None:
                package_root = package
            if package != package_root:
                raise ValueError("Multiple Knowledge roots in source distribution")
            if member.isdir() and not is_pin:
                continue
            name = name.removeprefix("src/inferrsi/")
            if not member.isfile() or name in files:
                raise ValueError(f"Invalid Knowledge entry in source distribution: {member.name}")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(
                    f"Unreadable Knowledge entry in source distribution: {member.name}"
                )
            with stream:
                files[name] = hashlib.sha256(stream.read()).hexdigest()
    return files


def _zip_generation(
    archive: zipfile.ZipFile, package: str, pin_file: str, *, stock_free: bool,
) -> dict[str, str]:
    files = {}
    prefix = package + "_atomic/"
    for entry in archive.infolist():
        if stock_free:
            _reject_unsealed_knowledge_member(entry.filename, package)
        is_pin = entry.filename.rstrip("/") == package + pin_file
        if not is_pin and not entry.filename.startswith(prefix):
            continue
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if entry.is_dir() and not is_pin and mode in (0, stat.S_IFDIR):
            continue
        name = entry.filename.removeprefix(package)
        if entry.is_dir() or mode not in (0, stat.S_IFREG) or name in files:
            raise ValueError(f"Invalid ZIP Knowledge entry: {entry.filename}")
        files[name] = hashlib.sha256(archive.read(entry)).hexdigest()
    return files


def _plugin_generation(
    path: Path, pin_file: str, *, stock_free: bool, allow_expanded: bool = False,
) -> dict[str, str]:
    prefix = "inferrsi/runtime/"
    with zipfile.ZipFile(path) as archive:
        if allow_expanded and prefix + "payload.zip" not in archive.namelist():
            return _zip_generation(archive, prefix + "inferrsi/", pin_file, stock_free=stock_free)
        with zipfile.ZipFile(io.BytesIO(archive.read(prefix + "payload.zip"))) as runtime:
            return _zip_generation(runtime, "inferrsi/", pin_file, stock_free=stock_free)


def check_generation(
    source: Path, sdist: Path, wheel: Path, codex: Path, workswarm: Path,
    *, expected_generation: str | None = None,
) -> str | None:
    """Check the sealed Knowledge files and the opted-in Intake pin in every artifact."""
    from inferrsi.knowledge.atomic.generation import (
        RELEASE_INTAKE_PIN,
        SEAL,
        InstalledGeneration,
        filesystem_root,
        owned_path,
    )

    generation = None
    expected = {}
    root = filesystem_root(source)
    if source.exists() or source.is_symlink():
        if root.is_symlink() or root.resolve() != root:
            raise ValueError("Linked Knowledge generation root")
        generation = InstalledGeneration(root, allow_install_cache=False).generation
        seal = owned_path(root, SEAL).read_bytes()
        expected = {f"_atomic/{name}": sha for name, sha in json.loads(seal)["files"].items()}
        expected[f"_atomic/{SEAL}"] = hashlib.sha256(seal).hexdigest()
    if expected_generation is not None and generation != expected_generation:
        raise ValueError(
            f"Release source is missing the planned Knowledge generation {expected_generation}"
        )

    stock_free = expected_generation is not None
    pin = _check_intake_pin(root.parent, expected_generation)
    if pin is not None:
        expected[RELEASE_INTAKE_PIN] = hashlib.sha256(pin).hexdigest()
    with zipfile.ZipFile(wheel) as archive:
        wheel_files = _zip_generation(
            archive, "inferrsi/", RELEASE_INTAKE_PIN, stock_free=stock_free,
        )
    codex_files = _plugin_generation(
        codex, RELEASE_INTAKE_PIN, stock_free=stock_free, allow_expanded=True,
    )
    workswarm_files = _plugin_generation(workswarm, RELEASE_INTAKE_PIN, stock_free=stock_free)
    sdist_files = _sdist_generation(sdist, RELEASE_INTAKE_PIN, stock_free=stock_free)
    artifacts = (
        ("Source distribution", sdist_files),
        ("Wheel", wheel_files), ("Codex ZIP", codex_files), ("WorkSwarm ZIP", workswarm_files),
    )
    for label, files in artifacts:
        if files != expected:
            raise ValueError(f"{label} differs from the sealed Knowledge generation")
    return generation


def _check_intake_pin(package: Path, expected: str | None) -> bytes | None:
    from inferrsi.knowledge.atomic.generation import RELEASE_INTAKE_PIN, owned_path

    marker = owned_path(package, RELEASE_INTAKE_PIN)
    if expected is None:
        if marker.exists():
            raise ValueError("Unexpected release Intake generation pin")
        return None
    pin = f"{expected}\n".encode("ascii")
    if not marker.is_file() or marker.read_bytes() != pin:
        raise ValueError("Release Intake pin differs from the planned Knowledge generation")
    return pin


def check_installed_generation(source: Path, expected: str | None) -> None:
    """Open the installed wheel's Knowledge with the same generation pin as its archives."""
    from inferrsi.knowledge.atomic.generation import InstalledGeneration, filesystem_root

    root = filesystem_root(source)
    if root.is_symlink() or root.resolve() != root:
        raise ValueError("Linked installed Knowledge generation root")
    _check_intake_pin(root.parent, expected)
    if expected is None:
        if root.exists():
            raise ValueError("Unexpected Knowledge generation in installed wheel")
        return
    InstalledGeneration(root, expected=expected)


def _standalone_entries(archive: zipfile.ZipFile) -> list[str]:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("Plugin ZIP must contain one standalone inferrsi plugin")
    roots = set()
    destinations = set()
    spellings = {}
    for member in archive.infolist():
        name = PurePosixPath(member.filename)
        canonical = name.as_posix() + ("/" if member.is_dir() else "")
        if (not name.parts or name.is_absolute() or ".." in name.parts
                or "\\" in member.filename or ":" in member.filename
                or member.filename != canonical
                or name.as_posix().casefold() in destinations
                or any(part.endswith((".", " ")) or re.search(r'[<>"|?*]', part)
                       or re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]",
                                       part.split(".")[0], re.IGNORECASE)
                       for part in name.parts)
                or stat.S_ISLNK(member.external_attr >> 16)):
            raise ValueError("Unsafe plugin ZIP entry")
        destinations.add(name.as_posix().casefold())
        for depth in range(1, len(name.parts) + 1):
            prefix = "/".join(name.parts[:depth])
            if spellings.setdefault(prefix.casefold(), prefix) != prefix:
                raise ValueError("Unsafe plugin ZIP directory alias")
        roots.add(name.parts[0])
    if roots != {"inferrsi"}:
        raise ValueError("Plugin ZIP must contain one standalone inferrsi plugin")
    return names


def _check_comparison_reads(invoke, generation: str | None) -> None:
    """Exercise the navigation and pinned criteria reads in the host guides."""
    criteria = "references/acceptance-criteria.md"
    if generation is None:
        if not invoke("knowledge", "find", "--records", "--limit", "1", "--json"):
            raise ValueError("Source plugin inventory is empty")
        body = invoke("read", "inferrsi.common.skills.performance_ceiling_analysis", "--material")
        attachment = invoke("read", body["ref"], "--revision", body["revision"],
                            "--material", "--resource", criteria)
        if (not body.get("content") or not attachment.get("content")
                or attachment.get("revision") != body["revision"]):
            raise ValueError("Source plugin did not deliver the pinned comparison criteria")
        return

    navigation = invoke("knowledge", "find")
    if navigation.get("knowledge_generation") != generation:
        raise ValueError("Plugin navigation and Collect used different generations")
    ref = "checkout:performance-ceiling-analysis"
    entry = next((item for group in navigation["materials"] for item in group["items"]
                  if item["ref"] == ref), None)
    if entry is None:
        raise ValueError("Plugin navigation is missing the comparison playbook")
    revision = entry["revision"]
    read = ("read", ref, "--revision", revision)
    body = invoke(*read, "--layer", "L2")
    resource = f"playbooks/measurement/performance-ceiling-analysis/{criteria}"
    attachment = invoke(*read, "--layer", "L3", "--resource", resource)
    if any(result.get("status") != "delivered" or result.get("revision") != revision
           or result.get("knowledge_generation") != generation for result in (body, attachment)):
        raise ValueError("Plugin comparison reads lost their navigation pin")
    if (not body.get("bodies") or attachment.get("content_resource") != resource
            or not attachment.get("content")):
        raise ValueError("Plugin did not deliver the comparison playbook and criteria")


def _check_dsh_runtime(project: Path, read, manifest: dict) -> None:
    metadata = json.loads(read("package/package.json"))
    remote = metadata.get("inferrsiRemoteRuntime") if isinstance(metadata, dict) else None
    archive = read("package/remote-runtime.zip")
    digest = hashlib.sha256(archive).hexdigest()
    if not isinstance(remote, dict) or remote.get("sha256") != digest:
        raise ValueError("DSH remote-runtime.zip checksum mismatch in package.json")
    source = project / "src"
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing DSH runtime file checksums")
    marker = "inferrsi/_entry_protocol.txt"
    package = json.loads((project / "plugins/inferrsi-dsh/package.json").read_bytes())
    protocol = package["inferrsiRemoteRuntime"]["entryProtocol"]
    with zipfile.ZipFile(io.BytesIO(archive)) as runtime:
        if sorted(runtime.namelist()) != sorted([*files, marker, "manifest.json"]):
            raise ValueError("Unexpected or missing DSH remote-runtime.zip members")
        if remote.get("entryProtocol") != protocol or runtime.read(marker) != protocol.encode():
            raise ValueError("DSH remote-runtime.zip entry protocol differs from the checkout")
        if json.loads(runtime.read("manifest.json")) != manifest:
            raise ValueError("DSH remote-runtime.zip manifest differs from the local runtime")
        checked = set()
        for path in (source / "inferrsi").rglob("*"):
            name = path.relative_to(source).as_posix()
            if name not in files and path.suffix != ".py":
                continue
            if path.is_symlink() or not path.is_file() or name not in files:
                raise ValueError("DSH remote-runtime.zip differs from the build checkout")
            data = path.read_bytes()
            if (hashlib.sha256(data).hexdigest() != files[name]
                    or runtime.read(name) != data):
                raise ValueError(f"DSH remote-runtime.zip differs from the checkout: {name}")
            checked.add(name)
        if checked != set(files):
            raise ValueError("DSH remote-runtime.zip contains files absent from the checkout")


def _check_feedback(read, names, host: str) -> None:
    """Verify the feedback entry points and the exact helper set used by the launcher."""
    project = Path(__file__).resolve().parents[2]
    shared = project / "plugins/inferrsi/skills"
    primary = project / "plugins/workswarm/inferrsi/skills" if host == "workswarm" else shared
    package, skills = (("package", "assets") if host == "dsh" else ("inferrsi", "skills"))
    root = f"{package}/{skills}"
    try:
        for name, source in (("inferrsi", primary), ("inferrsi-feedback", shared)):
            if read(f"{root}/{name}/SKILL.md") != (source / name / "SKILL.md").read_bytes():
                raise ValueError(f"Stale or modified feedback instructions in {name}/SKILL.md")
        if host == "codex":
            interface = "inferrsi-feedback/agents/openai.yaml"
            if read(f"{root}/{interface}") != (shared / interface).read_bytes():
                raise ValueError(f"Stale Codex feedback interface: {interface}")
        launcher = "inferrsi/scripts/inferrsi.py"
        entry = shared / launcher
        if host in {"codex", "workswarm"} and f"{package}/runtime/payload.zip" in names:
            if read(f"{package}/runtime/launcher.py") != entry.read_bytes():
                raise ValueError("Stale feedback runtime launcher")
            entry = project / "plugins/_shared/compact_runtime.py"
        if read(f"{root}/{launcher}") != entry.read_bytes():
            raise ValueError(f"Stale feedback launcher: {launcher}")
        scripts = f"{root}/inferrsi-feedback/scripts/"
        helpers = ("submit_optimization_record.py", "optimization_records.py",
                   "evidence_archives.py")
        actual = {n for n in names if n.startswith(scripts) and n != scripts}
        if actual != {scripts + name for name in helpers}:
            raise ValueError("Unexpected or missing feedback helper")
        manifest = json.loads(read(f"{package}/runtime/manifest.json"))
        digests = {}
        for name in helpers:
            data = read(scripts + name)
            if data != (project / "tools/evidence" / name).read_bytes():
                raise ValueError(f"Stale feedback helper: {name}")
            digests[name] = hashlib.sha256(data).hexdigest()
        if digests != manifest.get("feedback_files"):
            raise ValueError("Plugin feedback helper checksum mismatch")
        if host == "dsh":
            for name in ("index.js", "remote-host.cjs", "remote.cjs"):
                source = project / "plugins/inferrsi-dsh" / name
                if read(f"package/{name}") != source.read_bytes():
                    raise ValueError(f"DSH {name} differs from the release source")
            try:
                _check_dsh_runtime(project, read, manifest)
            except zipfile.BadZipFile as error:
                raise ValueError("Invalid DSH remote-runtime.zip") from error
    except KeyError as error:
        raise ValueError(f"Missing feedback package member: {error}") from error


def check_manual_feedback(path: Path, host: str) -> None:
    """Check the two manual distributions without extracting or running their code."""
    if host == "antigravity":
        with zipfile.ZipFile(path) as archive:
            names = _standalone_entries(archive)
            _check_feedback(archive.read, names, host)
        return
    if host != "dsh":
        raise ValueError("Unknown manual plugin host")
    with tarfile.open(path, "r:gz") as bundle:
        members = {}
        for member in bundle:
            if not member.isfile() or member.name in members:
                raise ValueError("Expected unique regular files in the DSH feedback bundle")
            members[member.name] = member

        def read(name):
            with bundle.extractfile(members[name]) as stream:
                return stream.read()

        _check_feedback(read, members, host)


def check_plugin(path: Path, tag: str, host: str = "codex") -> None:
    version = release_version(tag)
    if host not in {"codex", "workswarm"}:
        raise ValueError("Unknown plugin host")
    with zipfile.ZipFile(path) as archive:
        if host == "codex" and len(archive.infolist()) > CODEX_MAX_ZIP_ENTRIES:
            raise ValueError(f"Codex plugin ZIP exceeds the {CODEX_MAX_ZIP_ENTRIES:,}-entry limit")
        names = _standalone_entries(archive)
        plugin = "inferrsi"
        metadata_file = "plugin.json" if host == "codex" else "manifest.json"
        allowed = {metadata_file, "skills", "runtime", "LICENSE", "README.md", "assets"}
        if host == "workswarm":
            allowed.add("tools")
        if any(len(PurePosixPath(name).parts) > 1
               and PurePosixPath(name).parts[1] not in allowed for name in names):
            raise ValueError("Plugin ZIP includes a marketplace or unrelated wrapper")
        metadata = json.loads(archive.read(f"{plugin}/{metadata_file}"))
        manifest = json.loads(archive.read(f"{plugin}/runtime/manifest.json"))
        files = {name for name in names if not name.endswith("/")}
        if host == "codex":
            if metadata.get("$schema") != "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json":
                raise ValueError("Plugin manifest must use the portable plugin schema")
            interface = metadata.get("extensions", {}).get("com.openai", {}).get("interface", {})
            for field in ("logo", "composerIcon"):
                icon = interface.get(field)
                if not isinstance(icon, str) or f"{plugin}/{icon.removeprefix('./')}" not in files:
                    raise ValueError(f"Codex {field} must reference a file in the plugin ZIP")
            identity = metadata["name"]
        else:
            expected = {
                "tools/runtime_info_tool.py": {"InferRSIRuntimeInfoTool"},
                "tools/knowledge_tool.py": {"InferRSIFindTool", "InferRSIReadTool"},
            }
            expected_tools = {(file, name) for file, names in expected.items() for name in names}
            tools = metadata.get("tools")
            if (metadata.get("package_type") != "plugin"
                    or metadata.get("skills") != [
                        {"dir": "./skills/inferrsi", "mode": "all"},
                        {"dir": "./skills/inferrsi-feedback", "mode": "all"},
                    ]
                    or not isinstance(tools, list) or len(tools) != len(expected_tools)
                    or not all(isinstance(tool, dict) and isinstance(tool.get("file"), str)
                               and isinstance(tool.get("class"), str) for tool in tools)
                    or {(tool["file"], tool["class"]) for tool in tools} != expected_tools):
                raise ValueError("WorkSwarm manifest must declare both skills and three tools")
            for file, expected_classes in expected.items():
                try:
                    module = ast.parse(archive.read(f"{plugin}/{file}"))
                except (SyntaxError, ValueError) as error:
                    raise ValueError(
                        f"WorkSwarm tool module {file} must be valid Python"
                    ) from error
                classes = {node.name for node in module.body if isinstance(node, ast.ClassDef)}
                if not expected_classes <= classes:
                    raise ValueError(f"WorkSwarm tool module {file} lacks a declared tool class")
            avatar = metadata.get("avatar")
            if not isinstance(avatar, str) or f"{plugin}/{avatar.removeprefix('./')}" not in files:
                raise ValueError("WorkSwarm avatar must reference a file in the plugin ZIP")
            identity = metadata["id"]
        _check_feedback(archive.read, names, host)
        archive.getinfo(f"{plugin}/README.md")
        archive.getinfo(f"{plugin}/LICENSE")
        check_versions(tag, metadata["version"], manifest["runtime_version"])
        if identity != "inferrsi" or manifest["plugin_version"] != version:
            raise ValueError("Plugin identity/version does not match the release")
        prefix = f"{plugin}/runtime/"
        actual = {name[len(prefix):] for name in names
                  if name.startswith(prefix) and name != prefix + "manifest.json"
                  and not name.endswith("/")}
        compact = host == "workswarm" or "payload.zip" in actual
        if compact:
            if actual != {"payload.zip", "launcher.py"}:
                raise ValueError("Unexpected file outside the bundled runtime package")
            payload_bytes = archive.read(prefix + "payload.zip")
            if (hashlib.sha256(payload_bytes).hexdigest() != manifest["payload_sha256"]
                    or hashlib.sha256(archive.read(prefix + "launcher.py")).hexdigest()
                    != manifest["launcher_sha256"]):
                raise ValueError("Plugin bundled runtime checksum mismatch")
            with zipfile.ZipFile(io.BytesIO(payload_bytes)) as payload:
                payload_names = _standalone_entries(payload)
                runtime_bytes = {name: payload.read(name) for name in payload_names
                                 if not name.endswith("/")}
        else:
            runtime_bytes = {name: archive.read(prefix + name) for name in actual}
        actual = set(runtime_bytes)
        if any(not name.startswith("inferrsi/") for name in actual):
            raise ValueError("Unexpected file outside the bundled runtime package")
        hashes = manifest["files"]
        if not hashes or set(hashes) != actual:
            raise ValueError("Plugin manifest must cover every bundled runtime file")
        for name, digest in hashes.items():
            if hashlib.sha256(runtime_bytes[name]).hexdigest() != digest:
                raise ValueError("Plugin bundled runtime checksum mismatch")
        identity = "\n".join(f"{name}\0{digest}" for name, digest in sorted(hashes.items()))
        if hashlib.sha256(identity.encode("utf-8")).hexdigest() != manifest["content_sha256"]:
            raise ValueError("Plugin content identity mismatch")
        # Cleanup must use the same extended path as the deep runtime cache.
        temp_root = Path(tempfile.gettempdir()).resolve()
        value = str(temp_root)
        if os.name == "nt" and not value.startswith("\\\\?\\"):
            temp_root = Path("\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\")
                             else "\\\\?\\" + value)
        with tempfile.TemporaryDirectory(prefix="irsi-", dir=temp_root) as staging:
            destination = Path(staging).resolve()
            archive.extractall(destination)
            launcher = destination / plugin / "skills/inferrsi/scripts/inferrsi.py"
            command = [sys.executable, "-I", "-S", "-X", "utf8", str(launcher)]
            cache_base = destination / "runtime-cache"
            cache_base.mkdir()
            env = dict(os.environ, LOCALAPPDATA=str(cache_base), TMPDIR=str(cache_base),
                       TEMP=str(cache_base), TMP=str(cache_base))
            env.pop("INFERRSI_KNOWLEDGE_GENERATION", None)
            # A sealed compact package can materialize thousands of files on its first launch.
            timeout = 120 if compact and os.name == "nt" else 45

            def invoke(*args):
                try:
                    result = subprocess.run(command + list(args), cwd=staging, check=True,
                                            capture_output=True, text=True, encoding="utf-8",
                                            timeout=timeout, env=env)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                    raise ValueError(
                        f"Extracted {host} plugin failed isolated validation"
                    ) from error
                return json.loads(result.stdout)

            info = invoke("--plugin-info")
            check_versions(tag, info["plugin_version"], info["runtime_version"])
            if info["runtime"] != "bundled" or info["content_sha256"] != manifest["content_sha256"]:
                raise ValueError("Plugin launcher did not select the verified bundled runtime")
            collected = invoke("knowledge", "read", "--limit", "1", "--json")
            items = collected["items"]
            if not items:
                raise ValueError("Plugin has no bundled knowledge")
            item = items[0]
            read = ["read", item["ref"], "--revision", item["revision"]]
            if generation := collected.get("knowledge_generation"):
                read += ["--layer", "L0"]
                if item.get("read_args") != read or item.get("knowledge_generation") != generation:
                    raise ValueError("Plugin Collect lost its installed generation read locator")
                material = invoke(*read)
                if (material.get("knowledge_generation") != generation
                        or material.get("receipt") != item.get("receipt")
                        or material.get("status") != "delivered"):
                    raise ValueError("Plugin Collect and Read used different generation receipts")
            else:
                material = invoke(*read, "--material")
            if material["revision"] != item["revision"]:
                raise ValueError("Plugin knowledge read lost its revision identity")
            _check_comparison_reads(invoke, generation)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--default-branch", required=True)
    plan.add_argument("--releases", type=Path, required=True)
    channels = plan.add_mutually_exclusive_group()
    channels.add_argument("--release-v020", action="store_true")
    channels.add_argument("--weekly", action="store_true")
    installed = commands.add_parser("installed")
    installed.add_argument("--tag", required=True)
    sdist = commands.add_parser("sdist")
    sdist.add_argument("path", type=Path)
    plugin = commands.add_parser("plugin")
    plugin.add_argument("path", type=Path)
    plugin.add_argument("--tag", required=True)
    plugin.add_argument("--host", choices=("codex", "workswarm"), default="codex")
    feedback = commands.add_parser("feedback", help="Verify a manual plugin's feedback workflow")
    feedback.add_argument("path", type=Path)
    feedback.add_argument("--host", choices=("antigravity", "dsh"), required=True)
    generation = commands.add_parser("generation")
    generation.add_argument("--expected-generation")
    for name in ("source", "sdist", "wheel", "codex", "workswarm"):
        generation.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "plan":
            # The workflow uses Python 3.11; importing these helpers remains 3.10-safe.
            import tomllib

            config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
            pages = json.loads(args.releases.read_text(encoding="utf-8"))
            releases = [release for page in pages for release in page]
            settings = config["tool"]["inferrsi"]["release"]
            result = plan_release(args.default_branch, releases,
                                  settings["initial_version"], settings["prerelease"],
                                  release_v020=args.release_v020, weekly=args.weekly)
            if result["release"] == "true":
                path = f"docs/release-notes/{result['tag']}.md"
                curated = result["prerelease"] == "false" and bool(
                    git("ls-tree", "--name-only", result["commit"], "--", path))
                result["reviewed_notes"] = str(curated or args.release_v020).lower()
            for key, value in result.items():
                print(f"{key}={value}")
        elif args.command == "sdist":
            check_sdist(args.path)
        elif args.command == "plugin":
            check_plugin(args.path, args.tag, args.host)
        elif args.command == "feedback":
            check_manual_feedback(args.path, args.host)
        elif args.command == "generation":
            from inferrsi import __file__ as installed_package

            identifier = check_generation(
                args.source, args.sdist, args.wheel, args.codex, args.workswarm,
                expected_generation=args.expected_generation,
            )
            check_installed_generation(Path(installed_package).parent / "_atomic", identifier)
            if identifier is None:
                print("Release artifacts have no staged Knowledge generation")
            else:
                print(f"Release artifacts share Knowledge generation {identifier}")
        else:
            from importlib.metadata import version

            from inferrsi import __version__

            check_versions(args.tag, version("inferrsi"), __version__)
            print("Installed release versions agree")
    except (ValueError, KeyError, OSError, tarfile.TarError, zipfile.BadZipFile,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"Release validation failed: {error}\n")


if __name__ == "__main__":
    main()
