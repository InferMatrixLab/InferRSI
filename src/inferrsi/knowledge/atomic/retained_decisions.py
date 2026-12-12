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
        if (raw is None or pin.identity() != identity or sha256(raw).hexdigest() != pin.sha256):
            raise ValueError("Record changed during Find. Repeat Find")
        path = _path(root, pin)
        path.parent.mkdir()
        path.write_bytes(raw)
        path.chmod(path.stat().st_mode & ~0o222)


def _retained_reader(
    authority: DecisionReader, root: Path, registered: dict,
) -> DecisionReader:
    """Reopen only sources registered for this hit, even within a shared snapshot."""
    expected = {source["ref"]: source for source in registered["sources"]}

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
        path = _path(root, pin)
        if root.is_symlink() or path.parent.is_symlink() or path.is_symlink():
            return None
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        return raw if sha256(raw).hexdigest() == pin.sha256 else None

    return replace(authority, open_record=reopen)


def registered_binding(hit: dict, registered: dict | None) -> dict:
    """Only the host's recorded receipt may bind a subsequent Read or Collect."""
    if (not registered or registered.get("kind") != "decision_view"
            or stable_json(hit.get("decision_receipt")) != stable_json(registered)):
        raise ValueError("Read requires a registered Record decision")
    if "decision_view" in hit:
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
    if authority is None or query is None:
        raise ValueError("Read requires a registered Record decision")
    binding = registered_binding(hit, registered)
    ref = binding["ref"]
    if (binding["generation"] != authority.generation
            or retained_source is not None and retained_source.name != hit["id"]):
        raise ValueError("Record decision request changed. Repeat Find")
    if retained_source is not None:
        authority = _retained_reader(authority, retained_source.parent, registered)
    view = authority.read(
        ref, target=query.target, purpose=query.purpose, as_of=as_of,
        max_bytes=max_bytes, registered=binding,
    )
    if view is None:
        raise ValueError("Record decision unavailable")
    return view.payload(), view.context()
