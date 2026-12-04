"""Input for a read at one installed Knowledge revision."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PinnedRead:
    ref: str
    revision: str | None
    layer: str | None = None
    finding: str | None = None
    resource: str | None = None
    max_bytes: int | None = None
    compact: bool = False
    material: bool = False
    omit_resources: bool = False
    installed_library: bool = False
