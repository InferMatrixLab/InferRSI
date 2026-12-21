"""Private bare-repo Git materializer for Q1 text-artifact rule slots (Option (b)).

Stdlib + Harness internals only (zero Benchmark, Knowledge, Apps, or tools imports).
Never reads or writes any caller repository: builds a private bare Git repository
solely from Apps-injected ``(posix_relpath, bytes)`` records, emits ``100644``
non-executable blobs unconditionally via ``git fast-import``, rejects any raw path
that ``_validate_single_file_name`` would normalize, and writes durable candidate
receipts recording caller-asserted ``baseline_sha`` provenance (plus optional
Apps-pinned tree OID verification).
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import subprocess
import tempfile
import unicodedata
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import Any

from ..records.atomic_json import durable_write_json
from ._snapshot_git import _quoted, _validate_single_file_name
from .candidates import private_git_environment

MATERIALIZER_SCHEMA_VERSION = 1
FORMAT_VERSION = 2
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CANDIDATE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_FORBIDDEN_SEGMENTS_CASEFOLD = frozenset({".git", "__pycache__"})
_WINDOWS_RESERVED_STEMS = frozenset({
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


def validate_injected_relpath(raw_path: object) -> str:
    """Validate an injected POSIX relative path, rejecting any raw path that normalizes."""
    if not isinstance(raw_path, str):
        raise ValueError("Injected path must be a string")
    normalized = _validate_single_file_name(raw_path)
    if normalized != raw_path:
        raise ValueError(
            f"Injected path must already be normalized without redundant slashes/dots: "
            f"{raw_path!r}"
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        raise ValueError(f"Injected path contains control character: {raw_path!r}")
    if unicodedata.normalize("NFC", raw_path) != raw_path:
        raise ValueError(f"Injected path must be NFC-normalized Unicode: {raw_path!r}")
    for part in raw_path.split("/"):
        if part.casefold() in _FORBIDDEN_SEGMENTS_CASEFOLD:
            raise ValueError(f"Forbidden path segment rejected: {raw_path!r}")
        if part.endswith((".", " ")) or part.split(".")[0].upper() in _WINDOWS_RESERVED_STEMS:
            raise ValueError(f"Aliased filesystem path component rejected: {raw_path!r}")
    if PurePosixPath(raw_path).suffix.casefold() == ".pyc":
        raise ValueError(f"Compiled bytecode path rejected: {raw_path!r}")
    return raw_path


def _validate_records_map(records: Mapping[str, bytes]) -> dict[str, bytes]:
    if not isinstance(records, Mapping) or not records:
        raise ValueError("Injected records must be a non-empty mapping")
    validated: dict[str, bytes] = {}
    aliases: dict[str, str] = {}
    for raw_path, payload in records.items():
        path = validate_injected_relpath(raw_path)
        if not isinstance(payload, bytes):
            raise ValueError(f"Injected payload must be bytes for {path!r}")
        parts = path.split("/")
        for end in range(1, len(parts) + 1):
            prefix = "/".join(parts[:end])
            key = prefix.casefold()
            if key in aliases and aliases[key] != prefix:
                raise ValueError(f"Case-folded alias collision: {prefix!r} vs {aliases[key]!r}")
            aliases[key] = prefix
        validated[path] = payload
    return dict(sorted(validated.items()))


def _validate_oid(value: str, *, object_format: str, field: str) -> str:
    pattern = _HEX40_RE if object_format == "sha1" else _HEX64_RE
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"{field} must be a valid {object_format} hex OID")
    return value


def stage_injected_records(
    dest_dir: Path, records: Mapping[str, bytes]
) -> dict[str, dict[str, Any]]:
    """Stage exact injected records non-executably (0o644) into a brand-new directory.

    Enforces Pin A: the destination must not already exist, contains exclusively the
    validated injected records (no symlinks, executables, or extra files), and every
    written file is verified non-executable on POSIX.
    """
    dest_dir = Path(dest_dir)
    if dest_dir.exists() or dest_dir.is_symlink():
        raise ValueError(f"Staging directory must not already exist: {dest_dir}")
    validated = _validate_records_map(records)

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    staged_meta: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(
        dir=dest_dir.parent, prefix=f".{dest_dir.name}."
    ) as temporary:
        staging = Path(temporary) / "staged"
        staging.mkdir(parents=True, exist_ok=False)
        for relpath, payload in validated.items():
            target = staging / relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            for parent in target.parents:
                if parent == staging:
                    break
                if parent.is_symlink():
                    raise ValueError(f"Symlink encountered inside staging directory: {parent}")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            fd = os.open(target, flags, 0o644)
            try:
                stream = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            with stream:
                stream.write(payload)
                stream.flush()
            if os.name == "posix":
                os.chmod(target, 0o644)
                info = os.lstat(target)
                if not stat.S_ISREG(info.st_mode) or (info.st_mode & 0o111):
                    raise ValueError(
                        f"Staged file is not a non-executable regular file: {relpath!r}"
                    )
            staged_meta[relpath] = {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
                "mode": "100644",
            }

        # Confirm staging directory contains exclusively the injected records before publishing.
        discovered: set[str] = set()
        for item in staging.rglob("*"):
            if item.is_symlink():
                raise ValueError(f"Unexpected symlink inside staging directory: {item}")
            if item.is_file():
                discovered.add(item.relative_to(staging).as_posix())
        if discovered != set(validated.keys()):
            raise ValueError("Staging directory file set disagrees with injected records")
        staging.rename(dest_dir)
    return staged_meta


def _git_run(repo_dir: Path, *args: str) -> bytes:
    env = private_git_environment()
    result = subprocess.run(
        ["git", "-C", str(repo_dir), "--no-replace-objects", *args],
        env=env,
        capture_output=True,
        check=True,
    )
    return result.stdout


def _verify_private_tree(
    repo_dir: Path,
    revision: str,
    skill_root: str,
    expected_records: Mapping[str, bytes],
) -> None:
    raw = _git_run(repo_dir, "ls-tree", "-rz", revision)
    prefix = skill_root + "/"
    seen: set[str] = set()
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        header, name_bytes = entry.split(b"\t", 1)
        mode, kind, _oid = header.decode("ascii").split()
        tree_path = name_bytes.decode("utf-8")
        if mode != "100644" or kind != "blob":
            raise ValueError(
                f"Materialized Git entry must be a 100644 blob: {tree_path!r} ({mode} {kind})"
            )
        if not tree_path.startswith(prefix):
            raise ValueError(f"Materialized entry escapes skill_root {skill_root!r}: {tree_path!r}")
        relpath = tree_path[len(prefix) :]
        seen.add(relpath)
    if seen != set(expected_records.keys()):
        raise ValueError("Materialized Git tree path set disagrees with injected records")


def read_materialized_tree_oids(
    repo_dir: Path, revision: str, skill_root: str
) -> dict[str, str]:
    """Read root and skill_root tree OIDs from a private bare repository revision."""
    repo_dir = Path(repo_dir)
    skill_root = validate_injected_relpath(skill_root)
    if not repo_dir.is_dir() or repo_dir.is_symlink():
        raise ValueError(f"Private bare repository is missing or symbolic: {repo_dir}")
    root_tree_oid = (
        _git_run(repo_dir, "rev-parse", f"{revision}^{{tree}}").decode("ascii").strip()
    )
    skill_root_tree_oid = (
        _git_run(repo_dir, "rev-parse", f"{revision}:{skill_root}").decode("ascii").strip()
    )
    return {
        "root_tree_oid": root_tree_oid,
        "skill_root_tree_oid": skill_root_tree_oid,
    }


def read_materialized_tree(repo_dir: Path, revision: str, skill_root: str) -> dict[str, bytes]:
    """Read all blobs from a private bare repository revision, enforcing 100644 blob-only."""
    repo_dir = Path(repo_dir)
    skill_root = validate_injected_relpath(skill_root)
    if not repo_dir.is_dir() or repo_dir.is_symlink():
        raise ValueError(f"Private bare repository is missing or symbolic: {repo_dir}")
    raw = _git_run(repo_dir, "ls-tree", "-rz", revision)
    prefix = skill_root + "/"
    files: dict[str, bytes] = {}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        header, name_bytes = entry.split(b"\t", 1)
        mode, kind, blob_oid = header.decode("ascii").split()
        tree_path = name_bytes.decode("utf-8")
        if mode != "100644" or kind != "blob":
            raise ValueError(
                f"Materialized Git entry must be a 100644 blob: {tree_path!r} ({mode} {kind})"
            )
        if not tree_path.startswith(prefix):
            raise ValueError(f"Materialized entry escapes skill_root: {tree_path!r}")
        relpath = validate_injected_relpath(tree_path[len(prefix) :])
        files[relpath] = _git_run(repo_dir, "cat-file", "blob", blob_oid)
    if not files:
        raise ValueError("Materialized Git tree is empty")
    return dict(sorted(files.items()))


def materialize_text_artifact_repo(
    repo_dir: Path,
    *,
    skill_root: str,
    baseline_sha: str,
    baseline_records: Mapping[str, bytes],
    candidate_records: Mapping[str, Mapping[str, bytes]] | None = None,
    candidate_identities: Mapping[str, Mapping[str, Any]] | None = None,
    receipts_dir: Path | None = None,
    baseline_tree_oid: str | None = None,
    baseline_skill_root_tree_oid: str | None = None,
    object_format: str = "sha1",
) -> dict[str, Any]:
    """Materialize baseline + candidates into a new private bare repository from injected bytes.

    Never accesses any caller repository. Streams ``100644`` blobs unconditionally via
    ``git fast-import`` and optionally verifies Apps-pinned tree OIDs against the built
    baseline tree. ``baseline_sha`` always records the 40-hex SHA-1 source repository
    commit SHA (matching ``text_artifact_slot.py`` and ``snapshot.py``), while
    ``object_format`` (``"sha1"`` or ``"sha256"``) pins the private bare repository's
    Git object format for deterministic tree OID comparison.
    """
    repo_dir = Path(repo_dir)
    if repo_dir.exists() or repo_dir.is_symlink():
        raise ValueError(f"Private bare repository path must not already exist: {repo_dir}")
    if object_format not in ("sha1", "sha256"):
        raise ValueError("object_format must be 'sha1' or 'sha256'")
    if not isinstance(baseline_sha, str) or not _HEX40_RE.fullmatch(baseline_sha):
        raise ValueError("baseline_sha must be a 40-character lowercase hex SHA")
    skill_root = validate_injected_relpath(skill_root)
    validated_baseline = _validate_records_map(baseline_records)

    if baseline_tree_oid is not None:
        _validate_oid(baseline_tree_oid, object_format=object_format, field="baseline_tree_oid")
    if baseline_skill_root_tree_oid is not None:
        _validate_oid(
            baseline_skill_root_tree_oid,
            object_format=object_format,
            field="baseline_skill_root_tree_oid",
        )

    validated_candidates: dict[str, dict[str, bytes]] = {}
    if candidate_records is not None:
        for name, records in candidate_records.items():
            if not isinstance(name, str) or not _CANDIDATE_NAME_RE.fullmatch(name) or name == "h0":
                raise ValueError(f"Invalid candidate name: {name!r}")
            cand_map = _validate_records_map(records)
            if set(cand_map.keys()) != set(validated_baseline.keys()):
                raise ValueError(
                    f"Candidate {name!r} file set must match baseline file set exactly"
                )
            validated_candidates[name] = cand_map

    env = private_git_environment()
    repo_dir.parent.mkdir(parents=True, exist_ok=True)

    ordered_arms: list[tuple[str, dict[str, bytes]]] = [("h0", validated_baseline)]
    for name in sorted(validated_candidates.keys()):
        ordered_arms.append((name, validated_candidates[name]))

    revisions: dict[str, str] = {}
    receipts: dict[str, dict[str, Any]] = {}
    receipt_paths: dict[str, Path] = {}

    # Build and verify inside a sibling temporary directory; failure publishes no destination.
    with tempfile.TemporaryDirectory(
        dir=repo_dir.parent, prefix=f".{repo_dir.name}."
    ) as temporary:
        staging_repo = Path(temporary) / "bare.git"
        subprocess.run(
            [
                "git",
                "init",
                "--quiet",
                "--bare",
                f"--object-format={object_format}",
                "--template=",
                str(staging_repo),
            ],
            env=env,
            check=True,
            capture_output=True,
        )

        command = [
            "git",
            "-C",
            str(staging_repo),
            "-c",
            "fastimport.unpackLimit=0",
            "fast-import",
            "--quiet",
            "--done",
        ]
        with subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as child:
            assert (
                child.stdin is not None
                and child.stdout is not None
                and child.stderr is not None
            )
            try:
                for mark_index, (arm_name, records) in enumerate(ordered_arms, 1):
                    ref = f"refs/heads/{arm_name}".encode("ascii")
                    child.stdin.write(b"commit " + ref + b"\nmark :%d\n" % mark_index)
                    child.stdin.write(
                        b"committer InferRSI <snapshot@example.invalid> 1 +0000\ndata 0\n"
                    )
                    if mark_index > 1:
                        child.stdin.write(b"from :1\n")
                    child.stdin.write(b"deleteall\n")
                    for relpath, payload in records.items():
                        tree_path = f"{skill_root}/{relpath}"
                        # Pin A: emit 100644 non-executable blob unconditionally.
                        child.stdin.write(b"M 100644 inline " + _quoted(tree_path) + b"\n")
                        child.stdin.write(b"data %d\n" % len(payload))
                        child.stdin.write(payload)
                        child.stdin.write(b"\n")
                    child.stdin.write(b"\n")
                for mark_index in range(1, len(ordered_arms) + 1):
                    child.stdin.write(b"get-mark :%d\n" % mark_index)
                child.stdin.write(b"done\n")
                child.stdin.close()
                raw_marks = child.stdout.read().decode("ascii").splitlines()
                stderr_output = child.stderr.read().decode("utf-8", errors="replace")
            except BaseException:
                child.kill()
                with suppress(OSError):
                    child.stdin.close()
                raise
            returncode = child.wait()
            if returncode:
                raise subprocess.CalledProcessError(returncode, command, stderr=stderr_output)

        if len(raw_marks) != len(ordered_arms):
            raise RuntimeError("fast-import returned unexpected mark count")

        for (arm_name, records), commit_oid in zip(ordered_arms, raw_marks):
            commit_oid = commit_oid.strip()
            _verify_private_tree(staging_repo, commit_oid, skill_root, records)
            root_tree_oid = (
                _git_run(staging_repo, "rev-parse", f"{commit_oid}^{{tree}}")
                .decode("ascii")
                .strip()
            )
            skill_root_tree_oid = (
                _git_run(staging_repo, "rev-parse", f"{commit_oid}:{skill_root}")
                .decode("ascii")
                .strip()
            )

            if arm_name == "h0":
                if baseline_tree_oid is not None and root_tree_oid != baseline_tree_oid:
                    raise ValueError(
                        f"Materialized baseline root tree OID {root_tree_oid} disagrees with "
                        f"pinned baseline_tree_oid {baseline_tree_oid}"
                    )
                if (
                    baseline_skill_root_tree_oid is not None
                    and skill_root_tree_oid != baseline_skill_root_tree_oid
                ):
                    raise ValueError(
                        f"Materialized baseline skill_root tree OID {skill_root_tree_oid} "
                        f"disagrees with pinned baseline_skill_root_tree_oid "
                        f"{baseline_skill_root_tree_oid}"
                    )

            file_digests = {
                relpath: {
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "bytes": len(payload),
                    "mode": "100644",
                }
                for relpath, payload in records.items()
            }
            receipt: dict[str, Any] = {
                "schema_version": MATERIALIZER_SCHEMA_VERSION,
                "format_version": FORMAT_VERSION,
                "candidate_name": arm_name,
                "baseline_sha": baseline_sha,
                "baseline_sha_provenance": "caller_asserted",
                "baseline_tree_oid": baseline_tree_oid,
                "baseline_tree_oid_verified": baseline_tree_oid is not None,
                "baseline_skill_root_tree_oid": baseline_skill_root_tree_oid,
                "baseline_skill_root_tree_oid_verified": (
                    baseline_skill_root_tree_oid is not None
                ),
                "object_format": object_format,
                "private_repo_revision": commit_oid,
                "root_tree_oid": root_tree_oid,
                "skill_root_tree_oid": skill_root_tree_oid,
                "skill_root": skill_root,
                "file_digests": file_digests,
            }
            if candidate_identities is not None and arm_name in candidate_identities:
                ident = candidate_identities[arm_name]
                for key in (
                    "allowlist_version",
                    "section_boundary_schema_version",
                    "section_boundaries_sha256",
                    "max_diff_bytes_per_proposal",
                    "artifact_tree_sha256",
                    "candidate_identity_sha256",
                ):
                    if key in ident:
                        receipt[key] = ident[key]

            revisions[arm_name] = commit_oid
            receipts[arm_name] = receipt

        staging_repo.rename(repo_dir)

    if receipts_dir is not None:
        for arm_name, receipt in receipts.items():
            cand_dir = Path(receipts_dir) / arm_name
            cand_dir.mkdir(parents=True, exist_ok=True)
            receipt_file = cand_dir / "candidate_receipt.json"
            durable_write_json(receipt_file, receipt)
            receipt_paths[arm_name] = receipt_file

    return {
        "repo_dir": repo_dir,
        "object_format": object_format,
        "revisions": revisions,
        "receipts": receipts,
        "receipt_paths": receipt_paths,
    }
