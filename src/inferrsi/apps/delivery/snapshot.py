"""Read-only, bounded snapshots with independent availability and integrity facts."""

import hashlib
import mimetypes
import stat
from pathlib import Path, PurePosixPath

from ...harness.executor import candidates
from ..storage.artifacts import sha256
from .schema import decode

MAX_DOCUMENT_BYTES = 8 * 1024 * 1024


def relative_path(name):
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or name.startswith("/")
    ):
        raise ValueError("Unsafe delivery source path")
    path = PurePosixPath(name)
    if ".." in path.parts or path.as_posix() != name or name == ".":
        raise ValueError("Unsafe delivery source path")
    return path


def _file_version(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class Snapshot:
    def __init__(self, root: Path, observed_at: str):
        self.root = root
        self.observed_at = observed_at
        self.entries = {}
        self.documents = {}
        self.document_names = set()
        self.observations = {}
        self.unhashed_metadata = {}
        self.trees = {}
        self.included = []

    def include(self, other, prefix):
        """Retain references and stability checks for an explicit external input."""
        refs = {}
        for identity, entry in other.entries.items():
            ref = prefix + identity
            if ref in self.entries:
                raise ValueError("Duplicate delivery source identity")
            self.entries[ref] = {**entry, "id": ref,
                                 "location": relative_path(entry["location"]).as_posix(),
                                 "source_root": prefix.removesuffix(":")}
            refs[identity] = ref
        self.included.append(other)
        return refs

    def path(self, name):
        relative_path(name)
        path = self.root / name
        for parent in (
            self.root,
            *[self.root / Path(*Path(name).parts[:i]) for i in range(1, len(Path(name).parts) + 1)],
        ):
            if parent.is_symlink():
                raise ValueError("Symbolic delivery source path")
        return path

    def file(self, name, role, expected=None, *, document=False):
        path = self.path(name)
        is_document = document or name in self.document_names
        identity = "source:" + name
        previous = self.entries.get(identity)
        previous_sha = (previous or {}).get("sha256")
        previous_observed = (previous or {}).get("observed_sha256")
        previous_availability = (previous or {}).get("availability")
        previous_size = (previous or {}).get("size_bytes")
        previous_metadata = self.unhashed_metadata.get(name)
        conflict = bool(previous and expected and previous_sha and previous_sha != expected)
        sticky_mismatch = bool(previous and previous["integrity"] == "mismatch")
        expected_sha = previous_sha if conflict else (expected or previous_sha)
        raw = None
        observed = None
        size = None
        unread_metadata = None
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Delivery source must be a regular file")
            if previous_metadata is not None and _file_version(info) != previous_metadata:
                raise SnapshotChanged("Source changed during snapshot")
            size = info.st_size
            availability = "available"
            if size > MAX_DOCUMENT_BYTES and is_document:
                availability = "unreadable"
                if not document or previous_observed is not None:
                    observed = sha256(path)
                else:
                    unread_metadata = _file_version(info)
            elif document:
                raw = path.read_bytes()
                size = len(raw)
                observed = hashlib.sha256(raw).hexdigest()
            else:
                observed = sha256(path)
            if previous_metadata is not None and observed is not None:
                if _file_version(path.stat()) != previous_metadata:
                    raise SnapshotChanged("Source changed during snapshot")
        except FileNotFoundError:
            availability = "missing"
            size = None
        except PermissionError:
            availability = "restricted"
            size = None
        if sticky_mismatch or conflict:
            integrity = "mismatch"
        elif observed:
            integrity = "mismatch" if expected_sha and observed != expected_sha else "verified"
        else:
            integrity = "not_checked"
        if availability == "unreadable":
            access = (
                "Document exceeds the 8 MiB read limit; hashed without loading as a document"
                if observed is not None
                else "Document exceeds the 8 MiB read limit; bytes were not read"
            )
        else:
            access = "Requires the original input directory; no remote fetch was performed"
        entry = {
            "id": identity,
            "role": role,
            "location": name,
            "location_kind": "source",
            "media_type": mimetypes.guess_type(name)[0] or "application/octet-stream",
            "size_bytes": size,
            "sha256": expected_sha or observed,
            "observed_sha256": observed,
            "source_revision": expected_sha or observed,
            "availability": availability,
            "integrity": integrity,
            "checked_at": self.observed_at,
            "access": access,
        }
        if previous:
            upgraded_unreadable = (
                previous_availability == "unreadable"
                and previous_observed is None
                and availability == "unreadable"
                and observed is not None
                and previous_size == size
            )
            if not upgraded_unreadable and (
                previous_observed != observed
                or previous_size != size
                or (
                    previous_availability != availability
                    and not (previous_availability == "available" and availability == "unreadable")
                )
            ):
                raise SnapshotChanged("Source changed during snapshot")
        if document:
            self.document_names.add(name)
        self.entries[identity] = entry
        self.observations[name] = (availability, observed, size)
        if unread_metadata is None:
            self.unhashed_metadata.pop(name, None)
        else:
            self.unhashed_metadata[name] = unread_metadata
        if raw is not None:
            self.documents[name] = raw
        return identity

    def object(self, name, role, expected=None, *, required=False):
        ref = self.file(name, role, expected, document=True)
        raw = self.documents.get(name)
        if raw is not None and self.entries[ref]["integrity"] != "mismatch":
            try:
                value = decode(raw)
                if isinstance(value, dict):
                    return value, ref
            except (ValueError, UnicodeError):
                pass
            self.entries[ref]["integrity"] = "mismatch"
        if required:
            raise ValueError("Required delivery control document is missing or invalid")
        return None, ref

    def candidate(self, name, expected):
        path = self.path(name)
        try:
            members = candidates.members(path)
            actual = candidates.identity(path)
            names = [p.relative_to(self.root).as_posix() for p in members.values()]
            refs = [
                self.file(n, "source_code", expected if path.is_file() else None) for n in names
            ]
            self.trees[name] = actual
            return {
                "path": name,
                "fingerprint": expected,
                "observed_fingerprint": actual,
                "artifact_refs": refs,
                "verified": bool(expected) and actual == expected,
            }
        except (FileNotFoundError, PermissionError):
            pass
        except ValueError:
            # Missing code is a verification gap. Links/unsafe paths are rejected.
            if path.exists() or path.is_symlink():
                raise
        self.trees[name] = None
        ref = self.file(name, "source_code", expected)
        return {
            "path": name,
            "fingerprint": expected,
            "observed_fingerprint": None,
            "artifact_refs": [ref],
            "verified": False,
        }

    def verified(self, refs):
        return bool(refs) and all(self.entries[ref]["integrity"] == "verified" for ref in refs)

    def watch_tree(self, name):
        self.trees[name] = candidates.identity(self.path(name))

    def stable(self):
        """Detect uncoordinated writes, including candidate member-set changes."""
        probe = Snapshot(self.root, self.observed_at)
        for name, (availability, observed, _) in self.observations.items():
            if name in self.document_names:
                probe.document_names.add(name)
            probe.file(
                name,
                "snapshot_check",
                document=name in self.document_names
                and not (availability == "unreadable" and observed is not None),
            )
        if (probe.observations != self.observations
                or probe.unhashed_metadata != self.unhashed_metadata):
            return False
        for name, expected in self.trees.items():
            path = probe.path(name)
            try:
                actual = candidates.identity(path)
            except (FileNotFoundError, PermissionError, ValueError):
                actual = None
            if actual != expected:
                return False
        return all(snapshot.stable() for snapshot in self.included)


class SnapshotChanged(ValueError):
    pass


class SnapshotBusy(ValueError):
    pass
