"""Materialize editable copies and frozen source panels for the benchmark CLI."""

import json
from pathlib import Path

from ...harness.manager.variants import combine, derive
from ...harness.records.optimization_log import read_regular

_KIND = "source-variants-v1"


def _snapshot(path):
    before = path.lstat()
    data = read_regular(path, before.st_size)
    after = path.lstat()
    if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) != (
        after.st_dev,
        after.st_ino,
        after.st_mtime_ns,
        len(data),
    ):
        raise ValueError("Variant file changed during capture")
    return data


def _unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate field in variant manifest")
    return record


def _load_edit(spec, base):
    name, _, filename = spec.partition("=")
    if not name or not filename:
        raise ValueError("Expected --edit NAME=FILE")
    path = Path(filename)
    source = _snapshot(path)
    saved = path.parent / ".base"
    manifest = path.parent / "manifest.json"
    data = None
    if manifest.exists() or manifest.is_symlink():
        data = json.loads(_snapshot(manifest), object_pairs_hook=_unique)
    if not isinstance(data, dict) or data.get("kind") != _KIND:
        if saved.exists() or saved.is_symlink():
            raise ValueError("Missing or invalid variant manifest")
        # Unrelated project manifests do not prove ancestry for external files.
        return derive(name, base, source), "declared"
    if _snapshot(saved) != base:
        raise ValueError("The variant was derived from a different base")
    try:
        entries = list(data["variants"].values()) + list(data["inputs"].values())
        (record,) = (item for item in entries if item["path"] == path.name)
        pinned = record["sha256"]
        base_pin = data["base_sha256"]
        editable = data["editable"]
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError("Missing or ambiguous variant provenance") from exc
    if not isinstance(pinned, str) or not isinstance(base_pin, str) or type(editable) is not bool:
        raise ValueError("Malformed variant provenance")
    if editable and pinned != base_pin:
        raise ValueError("Unexpected initial copy digest")
    return derive(
        name,
        base,
        source,
        expected_base_sha256=base_pin,
        expected_sha256=None if editable else pinned,
    ), "derived" if editable else "frozen"


def _write(path, data, *, editable=False):
    with path.open("xb") as stream:
        stream.write(data)
    if not editable:
        path.chmod(0o400)


def run_variants(args):
    """Take a single snapshot per input and finish validation before writing files."""
    base = _snapshot(args.base)
    inputs = {}
    editable = bool(args.names)
    if editable:
        if args.leave_one_out:
            raise ValueError("--leave-one-out requires --edit")
        if len(set(name.casefold() for name in args.names)) != len(args.names):
            raise ValueError("Duplicate variant names")
        panel = {name: derive(name, base) for name in args.names}
    else:
        edits = [_load_edit(spec, base) for spec in args.edits]
        panel = combine(base, (v for v, _ in edits), leave_one_out=args.leave_one_out)
        inputs = {v.name: (v, origin) for v, origin in edits}

    suffix = args.base.suffix
    files = {
        name: {"path": name + suffix, "sha256": v.sha256, "parents": dict(v.parents)}
        for name, v in panel.items()
    }
    if any(entry["path"].casefold() == "manifest.json" for entry in files.values()):
        raise ValueError("Variant name collides with the manifest")
    record = {
        "kind": _KIND,
        "editable": editable,
        "base_sha256": next(iter(panel.values())).base_sha256,
        "inputs": {
            name: {"path": "input-" + name + suffix, "sha256": v.sha256, "origin": origin}
            for name, (v, origin) in inputs.items()
        },
        "variants": files,
    }
    out = args.out
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    _write(out / ".base", base)
    for name, (v, _) in inputs.items():
        _write(out / record["inputs"][name]["path"], v.source)
    for name, v in panel.items():
        _write(out / files[name]["path"], v.source, editable=editable)
    _write(out / "manifest.json", (json.dumps(record, indent=2) + "\n").encode())
    return record
