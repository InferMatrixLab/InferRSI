"""Expand a verified private runtime without exposing deep paths to the host importer."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import runpy
import shutil
import stat
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from uuid import uuid4

_COLD_WINDOWS_CODEX_CACHE = (
    "No matching Windows Codex runtime cache is available. "
    "Run InferRSI once in a writable Codex session to initialize this bundle"
)


def _io_path(path: Path) -> Path:
    value = str(path.resolve())
    if os.name == "nt" and not value.startswith("\\\\?\\"):
        return Path("\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value)
    return Path(value)


def verified_files(archive: zipfile.ZipFile, manifest: dict) -> dict[str, bytes]:
    """Reject aliases/traversal and verify every byte before writing or executing it."""
    hashes = manifest["files"]
    names = archive.namelist()
    if not hashes or len(names) != len(set(names)) or set(names) != set(hashes):
        raise ValueError("Runtime manifest must cover every bundled runtime file")
    destinations = set()
    spellings = {}
    result = {}
    for member in archive.infolist():
        name = PurePosixPath(member.filename)
        if (not name.parts or name.parts[0] != "inferrsi" or len(name.parts) < 2
                or name.is_absolute() or ".." in name.parts or member.is_dir()
                or member.filename != name.as_posix()
                or "\\" in member.filename or ":" in member.filename
                or name.as_posix().casefold() in destinations
                or stat.S_ISLNK(member.external_attr >> 16)
                or any(part.endswith((".", " ")) or re.search(r'[<>"|?*]', part)
                       or re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]",
                                       part.split(".")[0], re.IGNORECASE)
                       for part in name.parts)):
            raise ValueError("Unsafe runtime ZIP entry")
        destinations.add(name.as_posix().casefold())
        for depth in range(1, len(name.parts) + 1):
            prefix = "/".join(name.parts[:depth])
            if spellings.setdefault(prefix.casefold(), prefix) != prefix:
                raise ValueError("Unsafe runtime ZIP directory alias")
        data = archive.read(member)
        if hashlib.sha256(data).hexdigest() != hashes[member.filename]:
            raise ValueError("Bundled runtime checksum mismatch")
        result[member.filename] = data
    identity = "\n".join(f"{name}\0{digest}" for name, digest in sorted(hashes.items()))
    if hashlib.sha256(identity.encode("utf-8")).hexdigest() != manifest["content_sha256"]:
        raise ValueError("Runtime content identity mismatch")
    return result


def _plain(path: str | Path, attributes=None) -> None:
    attributes = os.lstat(path) if attributes is None else attributes
    if (stat.S_ISLNK(attributes.st_mode)
            or getattr(attributes, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
        raise ValueError("Runtime cache must not contain links or reparse points")


def _publish_cache(staging: Path, root: Path) -> bool:
    for delay in (0.05, 0.2, 0.5, 1.0, 2.0, None):
        try:
            staging.rename(root)
        except OSError as error:
            # A concurrent invocation may have published this key first.
            if root.is_dir():
                return False
            # A Windows scanner can briefly hold open a newly written file.
            if delay is None or getattr(error, "winerror", None) not in {5, 32, 33}:
                raise
            time.sleep(delay)
        else:
            return True


def cache_runtime(
    manifest_bytes: bytes, launcher: bytes, content: dict[str, bytes], *, codex: bool,
) -> Path:
    """Publish verified files privately and verify existing caches before reuse.

    The Windows Codex cache inherits permissions under the default profile
    Temp. Custom Windows temporary directories use private staging with mode
    0o700, which can deny access to a restricted Codex process.
    """
    identity = hashlib.sha256(manifest_bytes + launcher).hexdigest()
    inherit_temp_acl = False
    reuse_only = False
    if codex:
        cache_name = "inferrsi-codex-runtime"
        profile_temp = None
        base = None
        if os.name == "nt" and (local_app_data := os.environ.get("LOCALAPPDATA")):
            profile = Path(local_app_data)
            if profile.is_absolute():
                profile_temp = profile.resolve() / "Temp"
                preferred_temp = next(
                    (Path(value) for key in ("TMPDIR", "TEMP", "TMP")
                     if (value := os.environ.get(key))),
                    profile_temp,
                )
                # gettempdir() probes by writing. Locate an existing profile
                # cache before that probe, honoring an explicit custom temp.
                if preferred_temp.is_absolute() and preferred_temp.resolve() == profile_temp:
                    cached_root = _io_path(profile_temp) / f"{cache_name}-windows" / identity
                    try:
                        cached_root.lstat()
                    except FileNotFoundError:
                        pass
                    else:
                        base = profile_temp
                        reuse_only = True
        if base is None:
            try:
                base = Path(tempfile.gettempdir())
            except FileNotFoundError:
                if os.name == "nt":
                    raise ValueError(_COLD_WINDOWS_CODEX_CACHE) from None
                raise
        resolved_base = base.resolve()
        if resolved_base == Path.cwd().resolve():
            raise ValueError("Codex needs a writable temporary directory outside the target repo")
        if os.name == "nt":
            inherit_temp_acl = resolved_base == profile_temp
            if inherit_temp_acl:
                # Python 3.12.4+ mode 0o700 removes the Codex sandbox SID
                # from the ACL. Leave legacy entries with that ACL alone.
                cache_name += "-windows"
        else:
            cache_name += f"-{os.getuid()}"
        directories = (cache_name,)
    else:
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache")
        directories = ("InferRSI", "workswarm-runtime")
    if not base.is_absolute():
        raise ValueError("Runtime cache base must be absolute, outside the target repository")
    # Extend the base before parent I/O, keeping owned children unresolved so
    # _plain still rejects links in the directories owned by the plugin.
    cache_parent = _io_path(base)
    for part in directories:
        cache_parent /= part
        if not reuse_only:
            cache_parent.mkdir(
                mode=0o777 if inherit_temp_acl else 0o700, parents=True, exist_ok=True,
            )
        _plain(cache_parent)
        if os.name != "nt":
            attributes = cache_parent.stat()
            if attributes.st_uid != os.getuid() or attributes.st_mode & 0o022:
                raise ValueError("Runtime cache must be owned by this user and not shared writable")
    root = cache_parent / identity
    entrypoint = "skills/inferrsi/scripts/inferrsi.py"
    expected = {"runtime/" + name: data for name, data in content.items()}
    expected["runtime/manifest.json"] = manifest_bytes
    expected[entrypoint] = launcher
    if not root.exists():
        if reuse_only:
            raise ValueError(_COLD_WINDOWS_CODEX_CACHE)
        if inherit_temp_acl:
            staging = cache_parent / f".staging-{uuid4().hex}"
            staging.mkdir()
        else:
            staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=cache_parent))
        try:
            _plain(staging)
            directories = {parent for name in expected for parent in Path(name).parents
                           if parent != Path(".")}
            for directory in sorted(directories, key=lambda path: len(path.parts)):
                (staging / directory).mkdir()
            for name, data in expected.items():
                path = staging / name
                path.write_bytes(data)
            if _publish_cache(staging, root) and not inherit_temp_acl:
                # This invocation wrote the already verified bytes to private staging.
                _plain(root)
                return root / entrypoint
        finally:
            if staging.exists():
                _plain(staging)
                if staging.parent != cache_parent:
                    raise ValueError("Runtime cache staging escaped its owned parent")
                shutil.rmtree(staging)
    _plain(root)

    def mismatch(reason):
        return ValueError(
            f"Runtime cache verification failed; {reason}. Stop owned InferRSI invocations, "
            f"remove only cache entry {root}, then retry"
        )

    actual = set()
    # Carry the manifest's slash-separated names alongside native paths.
    pending = [(str(root), "")]
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                # Windows DirEntry caches enumeration attributes, avoiding a
                # separate lstat/is_file round trip for every knowledge file.
                attributes = entry.stat(follow_symlinks=False)
                _plain(entry.path, attributes)
                name = prefix + entry.name
                if stat.S_ISDIR(attributes.st_mode):
                    pending.append((entry.path, name + "/"))
                elif stat.S_ISREG(attributes.st_mode):
                    actual.add(name)
                    if name not in expected:
                        raise mismatch("cached files were modified")
                    with open(entry.path, "rb") as stream:
                        if stream.read() != expected[name]:
                            raise mismatch("cached files were modified")
                else:
                    raise mismatch("cache contains a special file")
    if actual != set(expected):
        raise mismatch("cached files are missing")
    return root / entrypoint


def main() -> int:
    if sys.version_info < (3, 10):
        print("InferRSI requires Python 3.10 or newer.", file=sys.stderr)
        return 2
    root = _io_path(Path(__file__).resolve().parents[3])
    runtime = root / "runtime"
    try:
        manifest_bytes = (runtime / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        payload = (runtime / "payload.zip").read_bytes()
        launcher = (runtime / "launcher.py").read_bytes()
        if (hashlib.sha256(payload).hexdigest() != manifest["payload_sha256"]
                or hashlib.sha256(launcher).hexdigest() != manifest["launcher_sha256"]):
            raise ValueError("Runtime payload or launcher checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            content = verified_files(archive, manifest)
        entry = cache_runtime(
            manifest_bytes, launcher, content, codex=manifest.get("host") == "codex",
        )
        # No wrapper subprocess: the host still owns the foreground CLI process.
        try:
            runtime_main = runpy.run_path(str(entry))["main"]
            return runtime_main(launcher_path=Path(__file__))
        except SystemExit as exit_status:
            return exit_status.code if isinstance(exit_status.code, int) else 1
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f"InferRSI plugin bundle is incomplete: {error}. "
              "See the package-integrity and runtime-cache repair steps in the bundled README.",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
