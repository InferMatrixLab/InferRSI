"""Explicit local CPU replay. Synthetic contract data, not a hardware result."""

from pathlib import Path

from ....harness.manager.stream_pool.controller import replay
from ....harness.records.service_io import read, safe_path
from ....harness.records.stream_pool.receipts import commit, identifier


def _identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


def _check_roots(control: Path, roots: list[str], saved: list) -> list:
    """Check physical ancestry once per admission, including aliases across mounts."""
    owners = {_identity(control)} if control.exists() else set()
    ancestors = {_identity(p) for p in control.parents if p.exists()}
    chains = list(saved)
    for name in roots[len(saved):]:
        path = Path(name)
        if path.is_symlink() or not path.is_dir():
            raise ValueError("Expected an existing non-symbolic fixture root")
        root = path.resolve(strict=True)
        if root.is_relative_to(control) or control.is_relative_to(root):
            raise ValueError("The control directory overlaps a fixture root")
        chains.append([list(_identity(p)) for p in (root, *root.parents)])

    # A new root may be an ancestor or a descendant of a previously admitted one.
    for chain in chains:
        if not isinstance(chain, list) or not chain or not all(
            isinstance(pair, list) and len(pair) == 2 and all(type(n) is int for n in pair)
            for pair in chain
        ):
            raise ValueError("Invalid fixture root identity")
        current, *parents = map(tuple, chain)
        if current in owners or current in ancestors or owners.intersection(parents):
            raise ValueError("Each slot generation requires an independent fixture root")
        owners.add(current)
        ancestors.update(parents)
    return chains


def run_fixture(pool_root: Path, fixture: Path) -> dict:
    """Resolve only named fixture roots and commit the ordered run under control/."""
    script = read(fixture)
    slots = script.get("slots")
    events = script.get("events")
    if not isinstance(slots, list) or len(slots) != 2 or not isinstance(events, list):
        raise ValueError("Expected two fixture slots and an ordered list of events")
    control = safe_path(pool_root.resolve(), "control")
    if any(not isinstance(entry, dict) for entry in [*slots, *events]):
        raise ValueError("Expected a slot or event object")
    # Resolve the fixture base, leaving individual directory lookups to successful admissions.
    base = fixture.parent.resolve()
    bindings = [*slots, *(event for event in events if event.get("event_kind") == "bind")]
    for binding in bindings:
        binding["root"] = str(base / identifier(binding, "root"))
    return commit(control, script, replay, _check_roots)
