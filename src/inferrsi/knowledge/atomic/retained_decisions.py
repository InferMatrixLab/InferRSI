"""Service snapshots hold exact source bytes. Only the host supplies grants and pins."""

from __future__ import annotations

import re
from dataclasses import replace
from hashlib import sha256
from typing import TYPE_CHECKING

from .json import stable_json

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime
    from pathlib import Path

    from .decision_view import DecisionReader, RecordPin
    from .read_contract import DecisionQuery


def _path(root: Path, pin: RecordPin) -> Path:
    # Never join identifiers supplied by a client. Keep reviewed sources
    # outside the legacy record.json and Skill resource namespace.
    if not re.fullmatch(r"package:[a-z0-9][a-z0-9._-]*", pin.ref):
        raise ValueError("Invalid retained Record identity")
    return root / pin.ref.removeprefix("package:") / "reviewed.json"


def retain(root: Path, authority: DecisionReader, required: dict[str, dict]) -> None:
    """Recheck each distinct selected source before publishing the private snapshot."""
    pins = {pin.ref: pin for pin in authority.pins}
    for ref, identity in required.items():
        pin = pins[ref]
        raw = authority.open_record(authority.generation, pin)
        if (raw is None or pin.identity(by_value=authority.by_value) != identity
                or sha256(raw).hexdigest() != pin.sha256):
            raise ValueError("Record changed during Find. Repeat Find")
        path = _path(root, pin)
        path.parent.mkdir()
        path.write_bytes(raw)
        path.chmod(path.stat().st_mode & ~0o222)


def _retained_bytes(root: Path, pin: RecordPin, *, size: int | None = None) -> bytes | None:
    path = _path(root, pin)
    try:
        expected = root.parent.resolve(strict=True) / path.relative_to(root.parent)
        if (root.is_symlink() or path.parent.is_symlink() or path.is_symlink()
                or not path.is_file() or path.resolve(strict=True) != expected):
            return None
        if size is None:
            return path.read_bytes()
        with path.open("rb") as stream:
            return stream.read(size + 1)
    except (OSError, RuntimeError):
        return None


def _by_value_reader(authority: DecisionReader, root: Path, expected: dict) -> DecisionReader:
    """Only the original authorized release can witness a service attempt's retained text."""
    pins = {pin.ref: pin for pin in authority.pins}
    checked = {}
    for ref, identity in expected.items():
        pin = pins.get(ref)
        if pin is None or pin.identity(by_value=True) != identity:
            raise ValueError("Original Record generation unavailable. Repeat Find")
        original = authority.open_record(authority.generation, pin)
        if original is None or original != _retained_bytes(root, pin, size=len(original)):
            raise ValueError("Retained Record does not match its authorized source. Repeat Find")
        # Return the authorized package input only after comparing the retained
        # bytes. Never compute a fingerprint of an attempt's files.
        checked[pin] = original
    return replace(authority, open_record=lambda generation, pin: (
        checked.get(pin) if generation == authority.generation else None
    ))


def _retained_reader(
    authority: DecisionReader, root: Path, registered: dict,
) -> DecisionReader:
    """Reopen only sources registered for this hit, even within a shared snapshot."""
    expected = {source["ref"]: source for source in registered["sources"]}
    if authority.by_value:
        return _by_value_reader(authority, root, expected)

    def reopen(generation, pin):
        if expected.get(pin.ref) != pin.identity():
            return None
        if authority.authorize_retained is not None:
            if not authority.authorize_retained(generation, pin):
                return None
        else:
            # Without an independent permission check, require the original
            # authority to still grant this exact revision. Never use its bytes.
            current = authority.open_record(generation, pin)
            if current is None or sha256(current).hexdigest() != pin.sha256:
                return None
        raw = _retained_bytes(root, pin)
        return raw if raw is not None and sha256(raw).hexdigest() == pin.sha256 else None

    return replace(authority, open_record=reopen)


def registered_binding(hit: dict, registered: dict | None) -> dict:
    """Only the host's recorded receipt may bind a subsequent Read or Collect."""
    if (not registered or registered.get("kind") != "decision_view"
            or stable_json(hit.get("decision_receipt")) != stable_json(registered)):
        raise ValueError("Read requires a registered Record decision")
    if "decision_view" in hit:
        if "sha256" not in registered:
            raise ValueError("A by-value registration cannot supply a prior decision body")
        raw = stable_json(hit["decision_view"])
        if len(raw) != registered["bytes"] or sha256(raw).hexdigest() != registered["sha256"]:
            raise ValueError("Record view differs from the registered receipt")
    binding = registered["binding"]
    if (binding["ref"] != f"package:{hit.get('id', '')}"
            or hit.get("authority", "package") != "package" or hit.get("kind", "record") != "record"
            or "material_ref" in hit or "body_resource" in hit):
        raise ValueError("Record decision request changed. Repeat Find")
    return binding


def read_decision_hit(
    authority: DecisionReader | None, hit: dict, registered: dict | None,
    query: DecisionQuery | None, as_of: datetime | Callable[[], datetime], max_bytes: int | None,
    retained_source: Path | None,
) -> tuple[dict, dict]:
    """The host supplies the receipt from its registered Find, separate from the hit."""
    project = _prepare_decision_hit(authority, hit, registered, query, max_bytes, retained_source)
    return project(as_of)


def _prepare_decision_hit(
    authority: DecisionReader | None, hit: dict, registered: dict | None,
    query: DecisionQuery | None, max_bytes: int | None, retained_source: Path | None,
) -> Callable[[datetime | Callable[[], datetime]], tuple[dict, dict]]:
    """Open one request's authorized inputs before choosing its delivery time."""
    if authority is None or query is None:
        raise ValueError("Read requires a registered Record decision")
    binding = registered_binding(hit, registered)
    ref = binding["ref"]
    if (binding["generation"] != authority.generation
            or authority.by_value and retained_source is None
            or retained_source is not None and retained_source.name != hit["id"]):
        raise ValueError("Record decision request changed. Repeat Find")
    if retained_source is not None:
        from .generation import filesystem_root

        authority = _retained_reader(authority, filesystem_root(retained_source.parent), registered)
    inputs = authority._open(ref)

    def project(as_of):
        view = inputs.read(
            ref, target=query.target, purpose=query.purpose, as_of=as_of,
            max_bytes=max_bytes, registered=binding,
        )
        if view is None:
            raise ValueError("Record decision unavailable")
        return view.payload(), view.context()

    return project
