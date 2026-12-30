"""Freeze operator-owned device probe inputs and bind them to the managed plan."""

import hashlib
import os
import re
import stat
import tempfile
from pathlib import Path

from ..evaluator._l1_gate import DEFAULT_PROBE_THRESHOLDS
from ..executor.artifact_sandbox import read_regular
from ..executor.protocol_child import loads_strict
from ..records import service_io
from ..records.artifact_primitives import digest
from ..records.atomic_json import durable_write_json, sync_directory

_DIRECTORY = ".private/l1-probes"
_ID = "l1_manifest_id"
_ASSET_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_PROBES = frozenset({
    "L1_A", "L1_B", "cache_content_aliasing", "env_invariance", "graph_and_trace_attribution",
    "lookup_neighbor_pair", "multistream_fork_join", "precision_reference", "scope_attribution",
    "shape_domain_sweep", "stream_resource_50x",
})


def _thresholds(raw):
    if not isinstance(raw, dict) or raw.keys() - DEFAULT_PROBE_THRESHOLDS.keys():
        raise ValueError("Unknown L1 probe threshold")
    if "complexity_non_aligned_multiplier" in raw:
        raise ValueError("The L1 complexity multiplier is fixed by the sampling protocol")
    values = {**DEFAULT_PROBE_THRESHOLDS, **raw}
    if not all(service_io.positive_number(value) for value in values.values()):
        raise ValueError("L1 probe thresholds must be finite and positive")
    count = values["shape_target_count"]
    if (type(count) is not int or not 30 <= count <= 50
            or type(values["steady_state_rounds"]) is not int or values["steady_state_rounds"] < 50
            or values["cliff_neighbor_loss_ratio"] > 1):
        raise ValueError("Invalid L1 sampling thresholds")
    return values


def prepare(path: Path, public_inputs) -> dict:
    """Validate the operator manifest before creating the session directory."""
    path = path.parent.resolve() / path.name
    try:
        record = loads_strict(read_regular(path, service_io.JSON_SIZE_LIMIT))
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError("Invalid L1 probe manifest") from error
    fields = {"schema_version", "backend", "device_model", "probes", "assets"}
    if (not isinstance(record, dict)
            or not fields <= record.keys() <= fields | {"thresholds", "scheduler_prefix"}
            or type(record["schema_version"]) is not int or record["schema_version"] != 1):
        raise ValueError("Invalid L1 probe manifest schema")
    if "scheduler_prefix" in record:
        prefix = record["scheduler_prefix"]
        if (not isinstance(prefix, list) or not prefix
                or any(not isinstance(arg, str) or not arg.strip() or "\x00" in arg
                       for arg in prefix)):
            raise ValueError("L1 scheduler_prefix must be a nonempty argument list")
    if (record["backend"] not in ("cuda", "npu") or not isinstance(record["device_model"], str)
            or not record["device_model"].strip()):
        raise ValueError("L1 probe manifest requires a backend and a device model")
    probes = record["probes"]
    if (not isinstance(probes, list) or not probes
            or any(not isinstance(probe, str) or probe not in _PROBES for probe in probes)
            or len(probes) != len(set(probes))):
        raise ValueError("Invalid or duplicate L1 probe name")
    if not isinstance(record["assets"], dict):
        raise ValueError("L1 probe assets must be a map of names to relative paths")
    assets = {}
    for name, relative in record["assets"].items():
        if not _ASSET_NAME.fullmatch(name):
            raise ValueError("Invalid L1 probe asset name")
        source = service_io.safe_path(path.parent, relative)
        if not source.is_file():
            raise ValueError("L1 probe asset must be an existing regular file")
        assets[name] = source
    if any(source.resolve().is_relative_to(entry) for entry in public_inputs
           for source in (path, *assets.values())):
        raise ValueError("Keep private L1 probe inputs outside the candidate and task protocol")
    return {**record, "probes": sorted(probes), "assets": assets,
            "thresholds": _thresholds(record.get("thresholds", {}))}


def asset_id(path: Path, output=None) -> str:
    # Weight files can exceed memory. Hash exactly the bytes supplied to the frozen copy.
    if path.is_symlink():
        raise ValueError("L1 probe assets must be regular files")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("L1 probe asset must be a regular file")
        checksum = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
            if output is not None:
                output.write(block)
        after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("L1 probe asset changed during capture")
    return checksum.hexdigest()


def freeze(root: Path, plan: dict, manifest: dict, *, source_root: Path, initialize):
    """Publish the complete private bundle before the enclosing plan is committed."""
    directory = service_io.safe_path(root, _DIRECTORY)
    directory.parent.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as scratch:
        stage = Path(scratch) / "bundle"
        (stage / "assets").mkdir(parents=True)
        identities = {}
        for name, source in manifest["assets"].items():
            source = service_io.safe_path(source_root, source.relative_to(source_root).as_posix())
            with (stage / "assets" / name).open("xb") as output:
                identities[name] = asset_id(source, output)
                output.flush()
                os.fsync(output.fileno())
            (stage / "assets" / name).chmod(0o400)
        frozen = {**manifest, "assets": identities}
        if plan.get("candidate_pre_check") == "multistage" and "adapter" in identities:
            try:
                adapter = loads_strict(read_regular(stage / "assets/adapter",
                                                    service_io.JSON_SIZE_LIMIT))
            except (OSError, ValueError, RecursionError):
                adapter = None
            if "s2_policy" in plan["candidate_static_check"]:
                from ..evaluator import _s2_policy

                plan["candidate_static_check"]["s2_policy"] = _s2_policy.freeze(
                    plan.get("evaluation_settings", {}), adapter, frozen["probes"],
                )
            if isinstance(adapter, dict):
                profile = adapter.get("token_check")
                if isinstance(profile, dict):
                    frozen["token_check"] = {
                        key: profile[key] for key in ("centers", "max_windows", "relative_limit",
                                                     "noise_us") if key in profile
                    }
                if "op_shape_corpus" in identities:
                    from ..evaluator import _token_check

                    try:
                        corpus = loads_strict(read_regular(stage / "assets/op_shape_corpus",
                                                           service_io.JSON_SIZE_LIMIT))
                        frozen["token_domain"] = _token_check.domain(adapter, corpus)
                    except (OSError, ValueError, KeyError, TypeError, RecursionError):
                        frozen["token_domain"] = []
                anchors = adapter.get("expected_kernels")
                if isinstance(anchors, dict):
                    frozen["trace_workloads"] = [p for p in ("L1_A", "L1_B") if p in anchors]
        sync_directory(stage / "assets")
        durable_write_json(stage / "manifest.json", frozen, exclusive=True)
        stage.rename(directory)
        sync_directory(directory.parent)
    plan["candidate_static_check"][_ID] = digest(frozen)
    plan["candidate_static_check"].pop("probe_thresholds")
    return initialize(root, plan)


class InvalidManifestHeader(ValueError):
    """The private manifest is unreadable or differs from its frozen identity."""


def header(root, plan):
    config = plan.get("candidate_static_check") or {}
    if _ID not in config:
        return None
    try:
        path = service_io.safe_path(root.resolve(), _DIRECTORY + "/manifest.json")
        frozen = loads_strict(read_regular(path, service_io.JSON_SIZE_LIMIT))
        if not isinstance(frozen, dict) or digest(frozen) != config[_ID]:
            raise ValueError
    except (OSError, ValueError, RecursionError) as error:
        raise InvalidManifestHeader("Frozen L1 probe manifest changed or is missing") from error
    return frozen


def thresholds(root: Path, plan: dict) -> dict:
    frozen = header(root, plan)
    if frozen is None:
        return plan["candidate_static_check"]["probe_thresholds"]
    return frozen["thresholds"]


def load(root: Path, plan: dict) -> dict | None:
    """Verify all frozen assets and return their local paths for this worker."""
    frozen = header(root, plan)
    if frozen is None:
        return None
    assets = {}
    try:
        for name, identity in frozen["assets"].items():
            path = service_io.safe_path(root.resolve(), f"{_DIRECTORY}/assets/{name}")
            if asset_id(path) != identity:
                raise ValueError
            assets[name] = path
    except (OSError, ValueError) as error:
        raise ValueError("Frozen L1 probe asset changed or is missing") from error
    return {**frozen, "assets": assets}
