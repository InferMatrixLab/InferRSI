"""Own one leased service for a sequence of diagnostic Box activations."""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from tokenize import detect_encoding
from uuid import uuid4

from inferrsi.box.control import Box
from inferrsi.box.kernel.syntax import check_unstarted_edit
from inferrsi.box.patch import (
    CompoundPatchSpec,
    PatchSpec,
    module_key,
    module_role,
    validate_source,
)
from inferrsi.box.protocol import (
    BoxError,
    Identity,
    decode,
    encode,
    runtime_manifest_digest,
    source_hash,
)
from inferrsi.box.serving import exchange

from ... import evaluator
from ...records import service_io
from ...records.atomic_json import atomic_write_json
from ..candidates import members, private_git_environment
from ..device_lease import DeviceLease, LeaseError
from ..local_process import _normalize_drain_seconds, supervised_service
from ._plan import is_private_service_snapshot

ENROLLMENT_REGISTERED = "registered_profile"
ENROLLMENT_AD_HOC_LOCAL = "ad_hoc_local_search_only"
ENROLLMENT_QUALIFIED_RESULT = "qualified_profile"
_LOCAL_ADAPTERS = frozenset({"attached_serving", "native_vllm_serve"})
_NATIVE_BACKENDS = frozenset({"vllm", "vllm_ascend"})
_CONTROL_PLANES = frozenset({"native_http"})
_ALLOWED_REBUILD = frozenset({"recapture"})
_BOX_ZYGOTE_KEYS = frozenset({
    "enabled",
    "physical_devices",
    "enable_forksafe_npu",
    "base_modules",
    "excluded_prefixes",
    "hbm_tolerance_mb",
    "hbm_timeout_seconds",
    "startup_timeout_seconds",
    "drain_seconds",
    "spawn_timeout_seconds",
    "idle_timeout_seconds",
    "executable_module_map",
    "python_executable",
})
DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS = 600.0


def _zygote_finite_float(value: object, label: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{label} must be non-negative")
    elif fval <= 0.0:
        raise ValueError(f"{label} must be positive")
    return fval


def parse_box_zygote_settings(settings: dict | None) -> dict:
    """Parse ``evaluation_settings["box_zygote"]`` with screening default ``enabled=True``.

    When ``"box_zygote"`` is omitted, returns ``enabled=True`` and ``explicit=False``
    so Ascend hosts with an available ``npu-smi`` HBM probe automatically activate
    Zygote screening while non-Ascend/CPU hosts safely fall back to cold launch.
    When ``"box_zygote"`` is explicitly provided with ``enabled=True`` (or ``enabled``
    omitted), ``explicit=True`` enforces fail-closed behavior if the Ascend HBM probe
    is unavailable. Setting ``{"enabled": False}`` opts out unconditionally.
    """
    defaults = {
        "enabled": True,
        "explicit": False,
        "physical_devices": None,
        "enable_forksafe_npu": True,
        "base_modules": None,
        "excluded_prefixes": None,
        "hbm_tolerance_mb": 128.0,
        "hbm_timeout_seconds": 10.0,
        "startup_timeout_seconds": 120.0,
        "drain_seconds": None,
        "spawn_timeout_seconds": 30.0,
        "idle_timeout_seconds": DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS,
        "executable_module_map": None,
        "python_executable": None,
    }
    if not isinstance(settings, dict) or "box_zygote" not in settings:
        return defaults
    raw = settings["box_zygote"]
    if not isinstance(raw, dict):
        raise ValueError("box_zygote must be a JSON object")
    unknown = sorted(set(raw) - _BOX_ZYGOTE_KEYS)
    if unknown:
        raise ValueError(f"box_zygote contains unknown keys: {', '.join(unknown)}")

    enabled = raw.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("box_zygote.enabled must be a bool")

    enable_forksafe_npu = raw.get("enable_forksafe_npu", True)
    if type(enable_forksafe_npu) is not bool:
        raise ValueError("box_zygote.enable_forksafe_npu must be a bool")

    physical_devices = None
    if "physical_devices" in raw and raw["physical_devices"] is not None:
        raw_devs = raw["physical_devices"]
        if not isinstance(raw_devs, (list, tuple)) or not raw_devs:
            raise ValueError("box_zygote.physical_devices must be a non-empty list of ints")
        devs: list[int] = []
        for item in raw_devs:
            if type(item) is not int or item < 0:
                raise ValueError(
                    "box_zygote.physical_devices must contain non-negative ints"
                )
            if item not in devs:
                devs.append(item)
        physical_devices = tuple(devs)

    def _parse_dotted_list(key: str) -> tuple[str, ...] | None:
        if key not in raw or raw[key] is None:
            return None
        items = raw[key]
        if not isinstance(items, (list, tuple)):
            raise ValueError(f"box_zygote.{key} must be a list of dotted module names")
        parsed_items: list[str] = []
        for item in items:
            if (
                not isinstance(item, str)
                or not item
                or not all(part.isidentifier() for part in item.split("."))
            ):
                raise ValueError(
                    f"box_zygote.{key} entries must be valid dotted module identifiers"
                )
            parsed_items.append(item)
        return tuple(parsed_items)

    base_modules = _parse_dotted_list("base_modules")
    excluded_prefixes = _parse_dotted_list("excluded_prefixes")

    hbm_tolerance_mb = _zygote_finite_float(
        raw.get("hbm_tolerance_mb", 128.0),
        "box_zygote.hbm_tolerance_mb",
        allow_zero=True,
    )
    hbm_timeout_seconds = _zygote_finite_float(
        raw.get("hbm_timeout_seconds", 10.0),
        "box_zygote.hbm_timeout_seconds",
    )
    startup_timeout_seconds = _zygote_finite_float(
        raw.get("startup_timeout_seconds", 120.0),
        "box_zygote.startup_timeout_seconds",
    )
    spawn_timeout_seconds = _zygote_finite_float(
        raw.get("spawn_timeout_seconds", 30.0),
        "box_zygote.spawn_timeout_seconds",
    )
    raw_idle = raw.get("idle_timeout_seconds", DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS)
    idle_timeout_seconds = (
        DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS
        if raw_idle is None
        else _zygote_finite_float(raw_idle, "box_zygote.idle_timeout_seconds")
    )
    drain_seconds = _normalize_drain_seconds(raw.get("drain_seconds"))

    executable_module_map = None
    if "executable_module_map" in raw and raw["executable_module_map"] is not None:
        raw_map = raw["executable_module_map"]
        if (
            not isinstance(raw_map, dict)
            or any(
                not _nonempty_str(k) or not _nonempty_str(v)
                for k, v in raw_map.items()
            )
        ):
            raise ValueError(
                "box_zygote.executable_module_map must map non-empty executables to modules"
            )
        executable_module_map = dict(raw_map)

    python_executable = None
    if "python_executable" in raw and raw["python_executable"] is not None:
        if not _nonempty_str(raw["python_executable"]):
            raise ValueError("box_zygote.python_executable must be a non-empty string")
        python_executable = raw["python_executable"]

    return {
        "enabled": enabled,
        "explicit": True,
        "physical_devices": physical_devices,
        "enable_forksafe_npu": enable_forksafe_npu,
        "base_modules": base_modules,
        "excluded_prefixes": excluded_prefixes,
        "hbm_tolerance_mb": hbm_tolerance_mb,
        "hbm_timeout_seconds": hbm_timeout_seconds,
        "startup_timeout_seconds": startup_timeout_seconds,
        "drain_seconds": drain_seconds,
        "spawn_timeout_seconds": spawn_timeout_seconds,
        "idle_timeout_seconds": idle_timeout_seconds,
        "executable_module_map": executable_module_map,
        "python_executable": python_executable,
    }


class BoxSearchError(RuntimeError):
    """A managed search boundary could not be verified."""


def decode_module_source(data: bytes) -> str:
    """Read Git and workspace bytes with the same encoding and newlines as tokenize.open."""
    try:
        encoding, _ = detect_encoding(BytesIO(data).readline)
    except SyntaxError as error:
        raise BoxSearchError("invalid Python module source encoding") from error
    return data.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")


@dataclass(frozen=True)
class EnrolledModule:
    module: str
    module_path: str
    targets: tuple[str, ...] = ()
    role: str = "worker"

    @property
    def roles(self) -> tuple[str, ...]:
        return ("worker", "core") if self.role == "all" else (self.role,)

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(module_key(role, self.module) for role in self.roles)


def _profile_registration(payload):
    # Keep existing enrollment digests when worker-check evidence is disabled.
    if payload.get("worker_check_evidence") is False:
        del payload["worker_check_evidence"]
    if payload.get("round_qualification") is None:
        payload.pop("round_qualification", None)
    return "sha256:" + source_hash(encode(payload).decode("ascii"))


class _RegisteredProfile:
    worker_check_evidence = False
    create_module_roots = ()
    rebuild = ()
    sizes = None
    release_old = False

    def __post_init__(self):
        if self.native_serve is not None:
            native = _parse_native_serve(self.native_serve)
            if native is None:
                raise ValueError("Invalid registered native_serve configuration")
            topology = native["engine_args"]
            tp = topology.get("tensor_parallel_size", 1)
            pp = topology.get("pipeline_parallel_size", 1)
            dp = topology.get("data_parallel_size", 1)
            if (
                any(type(size) is not int for size in (tp, pp, dp))
                or tp < 1 or pp != 1 or dp != 1
                or any(
                    arg.split("=", 1)[0].replace("_", "-") in {
                        "--tensor-parallel-size", "--pipeline-parallel-size",
                        "--data-parallel-size",
                        "-tp", "-pp", "-dp",
                    }
                    for arg in native["serve_args"]
                )
            ):
                raise ValueError("Declare one native Box tensor-parallel group in engine_args")
            if self.round_qualification and tp > 1 and (
                not isinstance(self.workload_input, dict)
                or self.workload_input.get("witness_policy") != "all_ranks"
            ):
                raise ValueError("Formal native Box requires an all-rank workload witness")
            object.__setattr__(self, "native_serve", native)

    @property
    def enrollment_mode(self) -> str:
        return ENROLLMENT_QUALIFIED_RESULT

    @property
    def registration(self):
        payload = asdict(self)
        if self.native_serve is None:
            del payload["native_serve"]
        return _profile_registration(payload)

    def supports(self, root, plan, parent, candidates, *, formal=False):
        settings = plan["evaluation_settings"]
        mode = settings.get("box_enrollment_mode", ENROLLMENT_REGISTERED)
        if mode != ENROLLMENT_REGISTERED:
            return False
        protocol = service_io.safe_path(root, parent["protocol_path"])
        configuration = (
            service_io.safe_path(root, parent["stage_protocol"])
            if "stage_protocol" in parent else None
        )
        registered = (
            plan["box_round"]["registration"] if formal else settings.get("box_search_profile")
        )
        return (
            os.name == "posix"
            and hasattr(socket, "AF_UNIX")
            and bool(self.qualification)
            and registered == self.registration
            and (not formal or (
                self.round_qualification
                and settings.get("box_search_profile", registered) == registered
                and "short_check" not in plan["comparison"].get("reference_guard", {})
                and settings.get("profiler", {}).get("driver") != "wrap"
                and settings.get("profiler", {}).get("window", {}).get("kind", "requests")
                == "requests"
            ))
            and (plan.get("comparison") or {}).get("protocol") == "reference_then_candidate"
            and plan.get("service_lifetime") == {"scope": "attempt"}
            and "reference_path" not in settings["quality"]
            and self.conditions_digest == conditions_digest(parent["conditions"])
            and all(
                job["conditions"] == parent["conditions"]
                and job["protocol_path"] == parent["protocol_path"] for job in candidates
            )
            and self.protocol_digest == protocol_digest(
                protocol, settings, python=plan["python"], prefix=plan["evaluation_prefix"],
                configuration=configuration,
            )
        )


@dataclass(frozen=True)
class BoxSearchProfile(_RegisteredProfile):
    """An explicitly enrolled runtime profile supplied by the application.

    Enrollment identifies independent qualification for the exact conditions.
    A session records its registration digest and cannot enroll a profile itself.
    """

    id: str
    qualification: str
    device: str
    conditions_digest: str
    protocol_digest: str
    module: str
    module_path: str
    targets: tuple[str, ...]
    workload: str
    workload_input: object
    reset_items: tuple[str, ...]
    warmup_requests: int
    participant: str
    round_qualification: str | None = None
    native_serve: dict | None = None

    is_compound = False

    @property
    def runtime_modules(self):
        return (EnrolledModule(self.module, self.module_path, self.targets),)


@dataclass(frozen=True)
class CompoundBoxSearchProfile(_RegisteredProfile):
    id: str
    qualification: str
    device: str
    conditions_digest: str
    protocol_digest: str
    modules: tuple[EnrolledModule, ...]
    workload: str
    workload_input: object
    reset_items: tuple[str, ...]
    warmup_requests: int
    participant: str
    create_module_roots: tuple[tuple[str, str], ...] = ()
    companion_test_paths: tuple[str, ...] = ()
    worker_check_evidence: bool = False
    round_qualification: str | None = None
    native_serve: dict | None = None

    is_compound = True

    @property
    def runtime_modules(self):
        return self.modules

    def __post_init__(self):
        super().__post_init__()
        _validate_modules(self, attached=self.native_serve is None)


@dataclass(frozen=True)
class LocalBoxSearchSpec:
    """Frozen ad-hoc local Box specification derived only under explicit search_only approval.

    Results produced under this spec are always tagged ``ad_hoc_local_search_only`` and
    ``qualification: search_only``; they never qualify as enrolled profile evidence.
    """

    device: str
    conditions_digest: str
    protocol_digest: str
    module: str | None
    module_path: str | None
    targets: tuple[str, ...]
    workload: str
    workload_input: object
    reset_items: tuple[str, ...]
    warmup_requests: int
    participant: str
    adapter: str = "attached_serving"
    rebuild: tuple[str, ...] = ()
    sizes: tuple[int, ...] | None = None
    release_old: bool = False
    drain_seconds: float | None = None
    native_serve: dict | None = None
    modules: tuple[EnrolledModule, ...] = ()
    create_module_roots: tuple[tuple[str, str], ...] = ()
    companion_test_paths: tuple[str, ...] = ()
    worker_check_evidence: bool = False

    @property
    def is_compound(self):
        return bool(self.modules)

    @property
    def runtime_modules(self):
        return self.modules or (EnrolledModule(self.module, self.module_path, self.targets),)

    def __post_init__(self):
        if type(self.release_old) is not bool:
            raise ValueError("release_old must be a bool")
        object.__setattr__(self, "drain_seconds", _normalize_drain_seconds(self.drain_seconds))
        if self.native_serve is not None and (
            type(self.native_serve.get("workspace_on_pythonpath", True)) is not bool
        ):
            raise ValueError("workspace_on_pythonpath must be a bool")
        if self.release_old and (
            "recapture" not in self.rebuild or self.adapter != "native_vllm_serve"
        ):
            raise ValueError(
                "release_old requires native_vllm_serve with rebuild=['recapture']"
            )
        if self.is_compound:
            if self.module is not None or self.module_path is not None or self.targets:
                raise ValueError("compound local spec cannot include single-module fields")
            _validate_modules(self, attached=self.adapter == "attached_serving")
        elif (
            self.create_module_roots or self.companion_test_paths
            or self.worker_check_evidence is not False
        ):
            raise ValueError("compound settings require compound enrollment")
        if isinstance(self.native_serve, dict):
            control_plane = self.native_serve.get("control_plane", "native_http")
            if control_plane not in _CONTROL_PLANES:
                raise ValueError("control_plane must be native_http")
            if self.native_serve.get("drain", "quiesce") != "quiesce":
                raise ValueError("native_http control_plane only supports drain='quiesce'")
            if any(mod.role != "worker" for mod in self.runtime_modules):
                raise ValueError(
                    "native_http control_plane only supports worker role modules"
                )

    @property
    def enrollment_mode(self) -> str:
        return ENROLLMENT_AD_HOC_LOCAL

    @property
    def registration(self) -> str:
        payload = asdict(self)
        for key in (
            ("module", "module_path", "targets") if self.is_compound
            else ("modules", "create_module_roots", "companion_test_paths")
        ):
            del payload[key]
        if payload.get("release_old") is False:
            del payload["release_old"]
        if payload.get("drain_seconds") is None:
            del payload["drain_seconds"]
        return _profile_registration(payload)

    def supports(self, root, plan, parent, candidates) -> bool:
        settings = plan["evaluation_settings"]
        protocol = service_io.safe_path(root, parent["protocol_path"])
        configuration = (
            service_io.safe_path(root, parent["stage_protocol"])
            if "stage_protocol" in parent else None
        )
        return (
            os.name == "posix"
            and hasattr(socket, "AF_UNIX")
            and settings.get("box_enrollment_mode") == ENROLLMENT_AD_HOC_LOCAL
            and "box_search_profile" not in settings
            and (plan.get("comparison") or {}).get("protocol") == "reference_then_candidate"
            and plan.get("service_lifetime") == {"scope": "attempt"}
            and "reference_path" not in settings["quality"]
            and self.conditions_digest == conditions_digest(parent["conditions"])
            and all(
                job["conditions"] == parent["conditions"]
                and job["protocol_path"] == parent["protocol_path"] for job in candidates
            )
            and self.protocol_digest == protocol_digest(
                protocol, settings, python=plan["python"], prefix=plan["evaluation_prefix"],
                configuration=configuration,
            )
        )


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _safe_relative(path):
    return (
        _nonempty_str(path) and "\\" not in path and ":" not in path and "\0" not in path
        and all(part not in ("", ".", "..") for part in path.split("/"))
    )


def _under(path, root):
    return path == root or path.startswith(root + "/")


def _validate_modules(spec, *, attached):
    if type(spec.worker_check_evidence) is not bool or (
        spec.worker_check_evidence and not attached
    ):
        raise ValueError("worker_check_evidence is a boolean for attached compound profiles")
    paths = set()
    keys = set()
    for mod in spec.modules:
        if (
            not _nonempty_str(mod.module)
            or not all(p.isidentifier() for p in mod.module.split("."))
            or not _safe_relative(mod.module_path) or mod.module_path in paths
            or mod.role not in ("worker", "core", "all") or (attached and mod.role != "worker")
            or not isinstance(mod.targets, tuple) or any(not _nonempty_str(t) for t in mod.targets)
            or len(set(mod.targets)) != len(mod.targets) or keys.intersection(mod.keys)
        ):
            raise ValueError("invalid or overlapping enrolled module")
        paths.add(mod.module_path)
        keys.update(mod.keys)
    if not paths:
        raise ValueError("compound enrollment needs at least one module")
    roots = []
    for package, directory in spec.create_module_roots:
        if (
            not _nonempty_str(package) or not all(p.isidentifier() for p in package.split("."))
            or not _safe_relative(directory)
            or any(_under(root, directory) or _under(directory, root) for root in roots)
        ):
            raise ValueError("invalid or overlapping create_module_roots")
        roots.append(directory)
    for test in spec.companion_test_paths:
        path = test.removesuffix("/")
        if not _safe_relative(path) or any(
            _under(runtime, path) or _under(path, runtime) for runtime in (*paths, *roots)
        ):
            raise ValueError("invalid companion test path or overlap with runtime code")


def compound_module_fields(data):
    """Decode the enrollment fields shared by file, local-plan and resident profiles."""
    modules = data["modules"]
    if not isinstance(modules, (list, tuple)) or not modules:
        raise ValueError("modules must be a non-empty list")
    result = []
    for row in modules:
        if (
            not isinstance(row, dict) or not {"module", "module_path"} <= row.keys()
            or row.keys() - {"module", "module_path", "targets", "role"}
            or not isinstance(row.get("targets", ()), (tuple, list))
        ):
            raise ValueError("invalid enrolled module fields")
        result.append(EnrolledModule(
            row["module"], row["module_path"], tuple(row.get("targets", ())),
            row.get("role", "worker"),
        ))
    roots = data.get("create_module_roots", ())
    if isinstance(roots, dict):
        roots = tuple(roots.items())
    if not isinstance(roots, (list, tuple)) or any(
        not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in roots
    ):
        raise ValueError("create_module_roots must map packages to directories")
    tests = data.get("companion_test_paths", ())
    if not isinstance(tests, (list, tuple)) or any(not _nonempty_str(t) for t in tests):
        raise ValueError("companion_test_paths must be a string list")
    return {
        "modules": tuple(result), "create_module_roots": tuple(tuple(pair) for pair in roots),
        "companion_test_paths": tuple(tests),
        "worker_check_evidence": data.get("worker_check_evidence", False),
    }


def _parse_native_serve(raw: object) -> dict | None:
    if not isinstance(raw, dict):
        return None
    allowed = {
        "backend", "model", "executable", "drain", "control_plane",
        "engine_args", "serve_args", "env", "default_sampling_params",
        "workspace_on_pythonpath", "source_roots", "expected_versions",
    }
    if not set(raw).issubset(allowed):
        return None
    backend = raw.get("backend", "vllm")
    model = raw.get("model")
    executable = raw.get("executable", "vllm")
    drain = raw.get("drain", "quiesce")
    control_plane = raw.get("control_plane", "native_http")
    engine_args = raw.get("engine_args", {})
    serve_args = raw.get("serve_args", [])
    env = raw.get("env", {})
    sampling = raw.get("default_sampling_params", {})
    workspace_on_pythonpath = raw.get("workspace_on_pythonpath", True)
    if (
        backend not in _NATIVE_BACKENDS
        or not _nonempty_str(model)
        or not _nonempty_str(executable)
        or drain != "quiesce"
        or control_plane not in _CONTROL_PLANES
        or not isinstance(engine_args, dict)
        or not isinstance(serve_args, list)
        or any(not isinstance(item, str) for item in serve_args)
        or not isinstance(env, dict)
        or any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items())
        or not isinstance(sampling, dict)
        or type(workspace_on_pythonpath) is not bool
        or any(
            not isinstance(raw[key], dict)
            or any(not _nonempty_str(k) or not _nonempty_str(v) for k, v in raw[key].items())
            for key in ("source_roots", "expected_versions") if key in raw
        )
    ):
        return None
    parsed = {
        "backend": backend,
        "model": model,
        "executable": executable,
        "drain": drain,
        "control_plane": control_plane,
        "engine_args": dict(engine_args),
        "serve_args": list(serve_args),
        "env": dict(env),
        "default_sampling_params": dict(sampling),
    }
    if not workspace_on_pythonpath:
        parsed["workspace_on_pythonpath"] = False
    for key in ("source_roots", "expected_versions"):
        if key in raw:
            parsed[key] = dict(raw[key])
    return parsed


def local_box_search_spec(root, plan, parent, candidates) -> LocalBoxSearchSpec | None:
    """Derive a validated LocalBoxSearchSpec strictly from frozen ad_hoc_local_search_only plan."""
    settings = plan["evaluation_settings"]
    if settings.get("box_enrollment_mode") != ENROLLMENT_AD_HOC_LOCAL:
        return None
    raw = settings.get("box_local_spec")
    if not isinstance(raw, dict):
        return None
    required = {
        "device", "workload", "workload_input", "reset_items", "warmup_requests", "participant",
    }
    optional = {
        "adapter", "rebuild", "sizes", "release_old", "drain_seconds", "native_serve",
    }
    compound = "modules" in raw
    if compound:
        required.add("modules")
        optional.update(("create_module_roots", "companion_test_paths", "worker_check_evidence"))
    else:
        required.update(("module", "module_path", "targets"))
    if not required.issubset(raw) or not set(raw).issubset(required | optional):
        return None
    if any(not _nonempty_str(raw[key]) for key in ("device", "workload", "participant")):
        return None
    if compound:
        try:
            module_fields = compound_module_fields(raw)
        except ValueError:
            return None
    else:
        targets = raw["targets"]
        if (
            not _nonempty_str(raw["module"]) or not _nonempty_str(raw["module_path"])
            or not isinstance(targets, list) or not targets
            or any(not _nonempty_str(item) for item in targets)
        ):
            return None
        module_fields = {}
    reset_items = raw["reset_items"]
    if not isinstance(reset_items, list) or any(not _nonempty_str(item) for item in reset_items):
        return None
    warmup = raw["warmup_requests"]
    if type(warmup) is not int or warmup < 0:
        return None
    adapter = raw.get("adapter", "attached_serving")
    if adapter not in _LOCAL_ADAPTERS:
        return None
    rebuild_raw = raw.get("rebuild", [])
    if (
        not isinstance(rebuild_raw, list)
        or any(item not in _ALLOWED_REBUILD for item in rebuild_raw)
    ):
        return None
    sizes_raw = raw.get("sizes")
    sizes = None
    if sizes_raw is not None:
        if (
            "recapture" not in rebuild_raw
            or not isinstance(sizes_raw, list)
            or not sizes_raw
            or any(type(item) is not int or item <= 0 for item in sizes_raw)
        ):
            return None
        sizes = tuple(sizes_raw)
    release_old = raw.get("release_old", False)
    if type(release_old) is not bool or (
        release_old and ("recapture" not in rebuild_raw or adapter != "native_vllm_serve")
    ):
        return None
    try:
        drain_seconds = _normalize_drain_seconds(raw.get("drain_seconds"))
    except ValueError:
        return None
    native_serve = None
    if adapter == "native_vllm_serve":
        native_serve = _parse_native_serve(raw.get("native_serve"))
        if native_serve is None:
            return None
    elif raw.get("native_serve") is not None:
        return None
    protocol = service_io.safe_path(root, parent["protocol_path"])
    configuration = (
        service_io.safe_path(root, parent["stage_protocol"])
        if "stage_protocol" in parent else None
    )
    try:
        spec = LocalBoxSearchSpec(
            device=raw["device"],
            conditions_digest=conditions_digest(parent["conditions"]),
            protocol_digest=protocol_digest(
                protocol, settings, python=plan["python"], prefix=plan["evaluation_prefix"],
                configuration=configuration,
            ),
            module=raw.get("module"),
            module_path=raw.get("module_path"),
            targets=tuple(raw.get("targets", ())),
            **module_fields,
            workload=raw["workload"],
            workload_input=raw["workload_input"],
            reset_items=tuple(reset_items),
            warmup_requests=warmup,
            participant=raw["participant"],
            adapter=adapter,
            rebuild=tuple(rebuild_raw),
            sizes=sizes,
            release_old=release_old,
            drain_seconds=drain_seconds,
            native_serve=native_serve,
        )
    except ValueError:
        return None
    return spec if spec.supports(root, plan, parent, candidates) else None


def conditions_digest(conditions):
    return "sha256:" + source_hash(encode(conditions).decode("ascii"))


def protocol_digest(protocol, settings, *, python, prefix, configuration=None):
    """Bind enrollment to the actual retained launcher and evaluation scripts."""
    # The active configuration is already bound through its parsed settings below.
    # A later stage can name its own enrollment in that JSON without hashing its own digest.
    config_file = (
        configuration.relative_to(protocol).as_posix()
        if configuration is not None and configuration.is_relative_to(protocol) else None
    )
    document = {
        "configuration": config_file,
        "files": {
            name: [sha256(path.read_bytes()).hexdigest(), path.stat().st_mode & 0o111]
            for name, path in members(protocol).items() if name != config_file
        },
        "settings": {key: value for key, value in settings.items() if key != "box_search_profile"},
        "python": python,
        "launcher_prefix": prefix,
    }
    return "sha256:" + source_hash(encode(document).decode("ascii"))


@dataclass(frozen=True)
class CandidateDelta:
    edits: tuple[EnrolledModule, ...]
    creates: tuple[tuple[str, str, str], ...]
    companion_tests: tuple[str, ...]


def _classify_candidate_delta(
    parent, candidate, spec, deadline, *, includes=None, sealed=False, before_launch=False,
):
    """Bind every changed Git path before a worker can receive candidate code."""
    outside = (
        "candidate_delta_outside_enrolled_modules" if spec.is_compound
        else "candidate_delta_outside_enrolled_module"
    )
    git = ["git", "--no-replace-objects", "--literal-pathspecs", "-C", candidate["source_repo"]]
    options = {}

    def remaining():
        seconds = deadline - time.time()
        if seconds <= 0:
            raise BoxSearchError("search deadline expired during candidate admission")
        return seconds

    def read_git(*args):
        return subprocess.check_output(
            [*git, *args], stderr=subprocess.DEVNULL, timeout=remaining(), **options,
        )

    try:
        if sealed:
            objects = subprocess.check_output(
                ["git", "-C", parent["source_repo"], "rev-parse",
                 "--path-format=absolute", "--git-path", "objects"],
                stderr=subprocess.DEVNULL, timeout=remaining(), text=True,
            ).rstrip("\n")
            options["env"] = {
                **private_git_environment(),
                "GIT_ALTERNATE_OBJECT_DIRECTORIES": json.dumps(objects, ensure_ascii=False),
            }
        raw = read_git(
            "diff", "--raw", "-z", "--no-renames", "--no-ext-diff", "--ignore-submodules=none",
            parent["revision"], candidate["revision"], "--", *(includes if sealed else ()),
        )
    except subprocess.CalledProcessError:
        return None, outside
    except subprocess.TimeoutExpired as error:
        raise BoxSearchError("search deadline expired during candidate admission") from error
    records = raw.split(b"\0")
    modules = {m.module_path: m for m in spec.runtime_modules}
    regular = (b"100644", b"100755")
    edits, creates, tests = [], [], []
    names = {m.module for m in modules.values()}
    workspace_roots = {Path(name) for name in includes or ()}
    for header, raw_path in zip(records[0:-1:2], records[1:-1:2]):
        old_mode, new_mode, _, _, status = header.split()
        path = os.fsdecode(raw_path)
        if workspace_roots:
            relative = Path(path)
            if relative not in workspace_roots and workspace_roots.isdisjoint(relative.parents):
                return None, "candidate_delta_outside_workspace"
        if path in modules:
            if status != b"M" or old_mode != b":" + new_mode or new_mode not in regular:
                return None, outside
            edits.append(modules[path])
            continue
        if not spec.is_compound or not _safe_relative(path):
            return None, outside
        if any(
            path.startswith(t) if t.endswith("/") else path == t
            for t in spec.companion_test_paths
        ):
            if (
                status not in (b"M", b"A", b"D")
                or (status != b"A" and old_mode[1:] not in regular)
                or (status != b"D" and new_mode not in regular)
            ):
                return None, outside
            tests.append(path)
            continue
        if status != b"A" or new_mode not in regular or not path.endswith(".py"):
            return None, outside
        for package, directory in spec.create_module_roots:
            if path.startswith(directory + "/"):
                parts = path[len(directory) + 1:-3].split("/")
                name = ".".join((package, *parts))
                if (
                    parts[-1] == "__init__" or not all(p.isidentifier() for p in parts)
                    or name in names
                ):
                    return None, outside
                names.add(name)
                creates.append((name, path, "worker"))
                break
        else:
            return None, outside
    if not edits and not creates:
        return None, "candidate_delta_has_no_runtime_change" if spec.is_compound else outside
    if before_launch:
        try:
            for module in edits:
                old = read_git("cat-file", "blob", f"{parent['revision']}:{module.module_path}")
                new = read_git("cat-file", "blob", f"{candidate['revision']}:{module.module_path}")
                check_unstarted_edit(
                    decode_module_source(old), validate_source(decode_module_source(new)),
                )
        except subprocess.CalledProcessError:
            return None, "cannot_read_enrolled_sources"
        except subprocess.TimeoutExpired as error:
            raise BoxSearchError("search deadline expired during candidate admission") from error
    return CandidateDelta(
        tuple(sorted(edits, key=lambda m: m.module_path)),
        tuple(sorted(creates, key=lambda row: row[1])), tuple(sorted(tests)),
    ), None


class _AttachedLab:
    """Box control attached to the process launched by the Executor."""

    def __init__(self, owner):
        self.owner = owner
        self.reset_items = owner.profile.reset_items

    def start(self, deadline):
        saw_socket = False
        last_refused = None
        while time.monotonic() < min(deadline, self.owner.end):
            self.owner.require_owner()
            if self.owner.socket.is_socket():
                saw_socket = True
                try:
                    startup = self.owner.control({"action": "startup"}, deadline)
                except BoxSearchError as error:
                    # bind() exposes the Unix socket path before listen() activates it.
                    if isinstance(error.__cause__, ConnectionRefusedError):
                        last_refused = error.__cause__
                        time.sleep(0.01)
                        continue
                    raise
                if startup != {"pid": self.owner.process.pid, **self.owner.provenance(
                    self.owner.loaded_revision, self.owner.parent_hash, self.owner.start_identity
                )}:
                    raise BoxSearchError("Box readiness did not bind the loaded parent and owner")
                return self.owner.start_identity
            time.sleep(0.01)
        if last_refused is not None:
            raise TimeoutError(
                "Box service startup deadline expired (socket refused connections)"
            ) from last_refused
        detail = "socket never appeared" if not saw_socket else "socket not ready"
        raise TimeoutError(f"Box service startup deadline expired ({detail})")

    def exchange(self, data, deadline, cancellation):
        return encode(self.owner.control(
            {"action": "transaction", "command": decode(data)}, deadline,
        ))

    def cleanup(self, deadline):
        return self.owner.close()


class ManagedBoxSearch:
    def __init__(self, directory, profile, settings, cancellation):
        self.directory = directory
        self.profile = profile
        self.settings = settings
        self.cancellation = cancellation
        self.service_id = uuid4().hex
        self.start_identity = Identity(
            uuid4().hex, uuid4().hex, profile.participant, 0, uuid4().hex
        )
        self.service_receipt = directory / "service-endpoint.json"
        self._timeout = settings["sampling"]["stage_timeout_seconds"]
        self._scratch = TemporaryDirectory(prefix="bx-search-")
        self.socket = Path(self._scratch.name) / "box.sock"
        self.bootstrap = self.socket.with_suffix(".json")
        self._domain = self.process = self.owner = self.box = None
        self._sealed = False
        self._launch_unconfirmed = False
        self.cleanup_verified = None
        self.cleanup_error = None
        self.client_cleanup_verified = True
        self.end = self._close_external = None
        self.parent_hashes = {}
        self._parent_sources = {}
        self._parent_witnesses = self._active_witnesses = ()
        self.loaded_root = self.loaded_revision = self.parent_hash = None
        self._observed_requests = set()
        self._provenance = None
        self._current_evidence = None
        self._worker_check_identity = None
        self.formal = False
        self.parent_stack = []
        self.parent_revision = None
        self._active_hashes = {}

    def provenance(self, revision, artifact, identity, modules=None):
        return {
            "profile": self.profile.registration,
            "loaded_root": str(self.loaded_root),
            "loaded_revision": self.loaded_revision,
            "revision": revision,
            "artifact_id": "sha256:" + artifact,
            "identity": asdict(identity),
            **({"modules": self.parent_hashes if modules is None else modules}
               if self.profile.is_compound else {}),
            **({"worker_check_evidence": True} if self.profile.worker_check_evidence else {}),
        }

    def require_owner(self):
        if self.cancellation is not None and self.cancellation.is_set():
            raise BoxSearchError("managed Box search cancelled")
        if (
            self._sealed or self.process is None or self.process.poll() is not None
            or self.owner.get("pid") != self.process.pid
        ):
            raise BoxSearchError("managed Box process owner was lost")
        try:
            if os.getpgid(self.process.pid) != self.owner["process_group_id"]:
                raise BoxSearchError("managed Box owner moved outside its process domain")
        except ProcessLookupError as error:
            raise BoxSearchError("managed Box process owner was lost") from error

    def control(self, message, deadline):
        self.require_owner()
        try:
            response = exchange(self.socket, message, min(self.end, deadline), self.cancellation)
        except TimeoutError:
            raise
        except (OSError, BoxError) as error:
            raise BoxSearchError("managed Box control channel failed") from error
        self.require_owner()
        if "error" in response:
            raise BoxSearchError("managed Box service rejected control: " + response["error"])
        return response["result"]

    def _load_parent(self, workspace, revision):
        self.loaded_root = workspace.resolve()
        self.loaded_revision = self.parent_revision = revision
        for module in self.profile.runtime_modules:
            digest = source_hash(self.module_source(workspace, module.module_path))
            self.parent_hashes.update(dict.fromkeys(module.keys, digest))
        self.parent_hash = (
            runtime_manifest_digest(self.parent_hashes) if self.profile.is_compound
            else next(iter(self.parent_hashes.values()))
        )

    @staticmethod
    def module_source(workspace, path):
        return decode_module_source(service_io.safe_path(workspace, path).read_bytes())

    def open(
        self, workspace, argv, environment, expected, pending, end, close_external, evidence,
        *, on_launch_rejected, launch=None,
    ):
        self.end = end
        started = time.monotonic()
        if self.process is None:
            launch_root = Path(launch["workspace"]) if launch else workspace
            launch_expected = launch["expected"] if launch else expected
            self._load_parent(launch_root, launch_expected["revision"])
            atomic_write_json(
                self.bootstrap,
                {
                    "socket": str(self.socket),
                    "identity": asdict(self.start_identity),
                    "profile": self.profile.registration,
                    "loaded_root": str(self.loaded_root),
                    "loaded_revision": self.loaded_revision,
                    "parent_hash": self.parent_hash,
                    "startup_deadline": self.end,
                    **({"allow_compound": True, "parent_modules": self.parent_hashes}
                       if self.profile.is_compound else {}),
                },
            )
            self._close_external = close_external
            def launch_rejected():
                self._launch_unconfirmed = False
                on_launch_rejected()

            domain = supervised_service(
                launch["argv"] if launch else argv,
                launch_root,
                {**(launch["environment"] if launch else environment),
                 "INFERRSI_BOX_SERVICE": str(self.bootstrap)},
                self.directory / "service", launch_expected, on_launch_rejected=launch_rejected,
                drain_seconds=getattr(self.profile, "drain_seconds", None),
            )
            self._launch_unconfirmed = True
            self.process, self.owner = domain.__enter__()
            self._domain = domain
            self.box = Box(_AttachedLab(self), timeout=self._timeout)
        self.require_owner()
        if launch and launch.get("cold"):
            evidence.update(cold_loaded=True, startup_seconds=time.monotonic() - started)
            self._current_evidence = evidence
            return self.process, self.owner
        self._activate(workspace, expected, pending, evidence, started)
        evidence["drain_window_verification"] = {
            "mode": "serving_admission_stage_ledger",
            "activation_id": self._provenance["identity"]["activation_id"],
            "verified": True,
            "stages": [],
        }
        evidence["ready_seconds"] = time.monotonic() - started
        return self.process, self.owner

    def _activate(self, workspace, expected, pending, evidence, started, **install_kwargs):
        self._worker_check_identity = None
        if self._parent_sources:
            self._prove_parent(evidence, key="source_before")
        else:
            self._snapshot_parent(evidence)
            evidence["source_before"] = evidence["parent_source"]
            evidence["startup_seconds"] = time.monotonic() - started
        modules = self.parent_hashes.copy()
        revision = self.parent_revision
        self._active_witnesses = self._parent_witnesses
        if pending["role"] == "candidate":
            revision = expected["revision"]
            self._install_candidate(workspace, revision, pending, evidence, modules, install_kwargs)
        if self.formal:
            self._receipt(evidence, "evaluation_reset", self.box.reset("state"))
        digest = (runtime_manifest_digest(modules) if self.profile.is_compound
                  else next(iter(modules.values())))
        self._provenance = self.provenance(revision, digest, self.box.identity, modules)
        self._active_hashes = modules
        self._current_evidence = evidence
        evidence["enrollment_mode"] = self.profile.enrollment_mode
        evidence["activation"] = self._provenance
        details = self._check(evidence, "check", self._active_witnesses)
        if self.profile.worker_check_evidence:
            if details.get("source_hashes") != modules:
                raise BoxSearchError("Box worker check did not prove the active runtime manifest")
            self._worker_check_identity = self.box.identity

    def _install_candidate(self, workspace, revision, pending, evidence, modules, install_kwargs):
        creates = ()
        edits = self.profile.runtime_modules
        if self.profile.is_compound:
            delta = evidence["delta"] = pending["box_delta"]
            edits = tuple(EnrolledModule(**row) for row in delta["edits"])
            creates = tuple(EnrolledModule(name, path, role=role)
                            for name, path, role in delta["creates"])
        patch_id = evidence["patch_id"] = uuid4().hex
        identity = self.box.identity
        patches = []
        affected = (*edits, *creates)
        for module in affected:
            source = self.module_source(workspace, module.module_path)
            patches.append(PatchSpec(
                patch_id, module.module, identity.instance_id, identity.generation,
                self.parent_hashes.get(module.keys[0]), module.targets, source,
                self.parent_revision, revision, role=module.role,
                action="create" if module in creates else "edit",
            ))
            modules.update(dict.fromkeys(module.keys, source_hash(source)))
        patch = (CompoundPatchSpec(patch_id, tuple(patches))
                 if self.profile.is_compound else patches[0])
        receipt = self.box.install(patch, cancellation=self.cancellation, **install_kwargs)
        try:
            details = self._receipt(evidence, "install", receipt)
        except BoxSearchError:
            if self.formal:
                evidence["restart_required"] = (
                    receipt["code"] == "restart_required" and receipt["phase"] == "rejected"
                    and not self.box.isolated
                )
            elif (self.profile.is_compound and receipt["phase"] == "rejected"
                    and not self.box.isolated):
                # A settled rejection can continue only after fresh proof of the parent.
                self._restore_parent(evidence, creates)
                evidence["candidate_rejected"] = True
            raise
        if self.profile.is_compound and details["source_hashes"] != modules:
            raise BoxSearchError("Box install did not prove the materialized candidate")
        self._active_witnesses = self._witness_groups(affected, details["bindings"])

    def _witness_groups(self, modules, bindings):
        groups = []
        for module in modules:
            for key in module.keys:
                if module.targets:
                    groups.extend({f"{key}:{target}"} for target in module.targets)
                elif self.profile.is_compound:
                    groups.append({f"{key}:{target}" for target in bindings[key]})
        return groups

    @staticmethod
    def _hits(witnesses, groups, *, all_ranks=False):
        if not isinstance(witnesses, dict):
            return False
        hits = {name for name, sample in witnesses.items()
                if isinstance(sample, dict) and sample.get("hit") is True
                and (not all_ranks or sample.get("policy_satisfied") is True)}
        return all(hits & group for group in groups)

    def _check(self, evidence, key, groups):
        check = self.box.check(
            self.profile.workload, self.profile.workload_input, cancellation=self.cancellation
        )
        details = self._receipt(evidence, key, check)
        all_ranks = self.formal and details.get("witness_policy") == "all_ranks"
        if not self.box.accept_evidence(check) or not self._hits(
            details["witnesses"], groups, all_ranks=all_ranks,
        ):
            raise BoxSearchError("Box check did not prove the current workload and target")
        return details

    def _sources(self, evidence, key, *, hashes=None):
        rows = evidence.setdefault(key, {}) if self.profile.is_compound else evidence
        sources = {}
        for name in self.parent_hashes if hashes is None else hashes:
            role, module = module_role(name)
            sources[name] = self._receipt(
                rows, name if self.profile.is_compound else key,
                self.box.source(module, role=role, cancellation=self.cancellation),
            )
        return sources

    def _snapshot_parent(self, evidence):
        self._parent_sources = self._sources(evidence, "parent_source")
        if any(
            src["source_hash"] != self.parent_hashes[name] or src["patch_stack"] != []
            or (self.profile.is_compound and src.get("registered") is not True)
            for name, src in self._parent_sources.items()
        ):
            raise BoxSearchError("loaded Box module differs from materialized parent")
        if self.profile.is_compound:
            self._parent_witnesses = self._witness_groups(
                self.profile.runtime_modules,
                {name: source["bindings"] for name, source in self._parent_sources.items()},
            )

    def _receipt(self, evidence, key, receipt):
        evidence[key] = {
            k: receipt[k] for k in ("operation_id", "transaction_id", "identity", "code", "phase")
        }
        details = receipt["details"]
        evidence[key]["details"] = {
            k: v for k, v in details.items() if k not in ("source", "output")
        }
        if receipt["code"] != "ok" or self.box.isolated:
            raise BoxSearchError(f"Box {key} did not settle (code {receipt['code']})")
        return details

    def _prove_parent(self, evidence, key):
        for name, source in self._sources(evidence, key).items():
            parent = self._parent_sources[name]
            if any(source.get(field) != parent.get(field)
                   for field in ("module", "source_hash", "patch_stack", "bindings", "registered")):
                raise BoxSearchError("Box source did not prove restoration of the parent")

    def _restore_parent(self, evidence, creates):
        for module in creates:
            receipt = self.box.source(
                module.module, role=module.role, cancellation=self.cancellation
            )
            if receipt["code"] != "restart_required" or self.box.isolated:
                raise BoxSearchError("created Box module remains accessible after restoration")
        if self.profile.is_compound:
            self._check(evidence, "parent_check", self._parent_witnesses)
        reset = self._receipt(
            evidence, "reset", self.box.reset("state", cancellation=self.cancellation)
        )
        if self.profile.is_compound and reset["source_hashes"] != self.parent_hashes:
            raise BoxSearchError("Box reset did not restore the enrolled manifest")
        self._prove_parent(evidence, key="source_after")
        self.require_owner()
        evidence["parent_restored"] = True

    def _uninstall_kwargs(self, evidence):
        return {}

    def restored(self, evidence):
        started = time.monotonic()
        self.require_owner()
        creates = ()
        if "patch_id" in evidence:
            patch_id = evidence["patch_id"]
            uninstall_kwargs = self._uninstall_kwargs(evidence)
            details = self._receipt(
                evidence,
                "uninstall",
                self.box.uninstall(
                    patch_id, cancellation=self.cancellation, **uninstall_kwargs
                ),
            )
            if self.profile.is_compound:
                if details["source_hashes"] != self.parent_hashes:
                    raise BoxSearchError("Box uninstall did not restore the enrolled manifest")
                creates = tuple(EnrolledModule(name, path, role=role)
                                for name, path, role in evidence["delta"]["creates"])
        self._restore_parent(evidence, creates)
        evidence["restore_seconds"] = time.monotonic() - started

    def settle_round(self, evidence, *, keep):
        """Prove the retained cold revision or settle the provisional patch."""
        self.end = time.monotonic() + self._timeout
        self.require_owner()
        if self._current_evidence and self._current_evidence.get("cold_loaded"):
            if not keep:
                raise BoxSearchError("An unselected cold service must retire")
            self._snapshot_parent(evidence)
        else:
            if evidence.get("activation") != self._provenance or self.box.isolated:
                raise BoxSearchError("Box round settlement does not bind the active revision")
            patch = evidence.get("patch_id")
            if keep and not patch:
                raise BoxSearchError("Cannot retain a round without a settled patch")
            if patch and not keep:
                undo = self._receipt(evidence, "uninstall", self.box.uninstall(patch))
                if undo["patch_stack"] != self.parent_stack or (
                    self.profile.is_compound and undo["source_hashes"] != self.parent_hashes
                ):
                    raise BoxSearchError("Box uninstall did not prove the retained prefix")
            reset = self._receipt(evidence, "idle_reset", self.box.reset("state"))
            if keep:
                stack = [*self.parent_stack, patch]
                sources = self._sources(evidence, "source_retained", hashes=self._active_hashes)
                if any(
                    src["source_hash"] != self._active_hashes[name] or src["patch_stack"] != stack
                    or (self.profile.is_compound and src.get("registered") is not True)
                    for name, src in sources.items()
                ):
                    raise BoxSearchError("Box source did not prove the retained revision")
                self.parent_stack = stack
                self.parent_hashes = self._active_hashes
                self._parent_sources = sources
                self._parent_witnesses = self._active_witnesses
                self.parent_hash = self._provenance["artifact_id"].removeprefix("sha256:")
                self.parent_revision = self._provenance["revision"]
            if reset.get("patch_stack", self.parent_stack) != self.parent_stack:
                raise BoxSearchError("Box reset did not preserve the retained prefix")
        self.require_owner()
        evidence["handoff"] = {
            "retained": keep, "revision": self.parent_revision,
            "patch_stack": self.parent_stack, "identity": asdict(self.box.identity),
        }

    def begin_stage(self, name, deadline, *, requests=None):
        if self._current_evidence and self._current_evidence.get("cold_loaded"):
            return None
        phase = name.split("-", 1)[0]
        if phase not in ("warmup", "screening", "measure", "quality") and not (
            self.formal and phase == "profile"
        ):
            return None
        if requests is not None:
            required = requests
        elif phase == "warmup":
            required = self.profile.warmup_requests
        elif phase == "quality":
            required = self.settings["quality"]["samples"]
        else:
            required = sum(row["requests"] for row in self.settings["scenarios"])
        if phase == "profile":
            self.end = deadline
        stage_id = uuid4().hex
        reply = self.control(
            {"action": "begin", "stage": {
                "stage_id": stage_id, "provenance": self._provenance,
                "limit": required, "deadline": min(deadline, self.end),
            }},
            deadline,
        )
        if reply != {"stage_id": stage_id}:
            raise BoxSearchError("invalid Box stage admission receipt")
        return stage_id, required

    def finish_stage(self, scope, document, deadline, definition):
        self.require_owner()
        if scope is None:
            return
        stage_id, required = scope
        reply = self.control(
            {"action": "finish", "stage_id": stage_id, "deadline": deadline}, deadline
        )
        trusted = reply.get("requests")
        claimed = document.get("box_requests")
        definition["box_request_audit"] = {"stage_id": stage_id, "requests": trusted}
        if (
            reply.get("stage_id") != stage_id or not isinstance(claimed, list)
            or not isinstance(trusted, list) or len(claimed) != required
            or len(trusted) != required or not all(isinstance(row, dict) for row in claimed)
        ):
            raise BoxSearchError("incomplete Box request evidence for the current stage")
        claimed_ids = {request.get("request_id"): request for request in claimed
                       if isinstance(request.get("request_id"), str)}
        if len(claimed_ids) != required:
            raise BoxSearchError("ambiguous Box request identities in stage result")
        if self.profile.worker_check_evidence and (
            self.box.isolated or self.box.identity != self._worker_check_identity
        ):
            raise BoxSearchError("Box stage did not bind a verified worker check to the activation")
        ids = set()
        for request in trusted:
            request_id = request.get("request_id")
            lineage = {**self._provenance, "stage_id": stage_id, "request_id": request_id}
            attestation = lineage
            if self.profile.is_compound and not self.profile.worker_check_evidence:
                witnesses = request.get("witnesses")
                if not self._hits(witnesses, self._active_witnesses) or any(
                    not isinstance(hit, dict) or type(hit.get("calls")) is not int
                    or hit["calls"] <= 0 or hit.get("hit") is not True
                    for hit in witnesses.values()
                ):
                    raise BoxSearchError("Box stage request lacks an enrolled target witness")
                attestation = {**lineage, "witnesses": witnesses}
            if (
                not isinstance(request_id, str) or not request_id or request_id in ids
                or request_id in self._observed_requests
                or request != attestation or claimed_ids.get(request_id) != lineage
            ):
                raise BoxSearchError("stale or incompatible Box request evidence")
            ids.add(request_id)
        self._observed_requests.update(ids)
        if self._current_evidence is not None:
            self._current_evidence["drain_window_verification"]["stages"].append({
                "stage": definition["id"],
                "stage_id": stage_id,
                "activation_id": self._provenance["identity"]["activation_id"],
                "requests_verified": required,
                "verified": True,
            })

    def close(self):
        if self._sealed:
            return self.cleanup_verified
        self._sealed = True
        if self.process is None:
            self.cleanup_verified = not self._launch_unconfirmed and self.client_cleanup_verified
        else:
            external = False
            try:
                external = self._close_external()
            except (Exception, KeyboardInterrupt):
                # The process domain still has to be torn down when the stop command fails.
                pass
            finally:
                # Reap an already-exited leader before the supervisor signals its domain.
                try:
                    self.process.poll()
                    self._domain.__exit__(None, None, None)
                except (OSError, KeyboardInterrupt) as error:
                    self.cleanup_error = service_io.error_excerpt(
                        str(error) or "cleanup interrupted"
                    )
                self.cleanup_verified = (
                    self.owner["domain_empty"] is True and external is True
                    and self.client_cleanup_verified
                )
        self._scratch.cleanup()
        return self.cleanup_verified


class NativeVllmBoxSearch(ManagedBoxSearch):
    """Manage one native vLLM process domain and its worker ranks."""

    def __init__(
        self, directory, spec, settings, cancellation, *, session_root=None, lease_dir=None,
    ):
        super().__init__(directory, spec, settings, cancellation)
        self._lab = None
        self._stage_identity = None
        self._session_root = Path(session_root).resolve() if session_root is not None else None
        self._lease_dir = str(Path(lease_dir).resolve()) if lease_dir is not None else None
        self._zygote_session_scoped = self._session_root is not None
        self._zygote_settings = parse_box_zygote_settings(settings)
        self._zygote_campaign = None
        self._zygote_parent_root = None
        self._zygote_hbm_probe = None
        self._zygote_state = {
            "enabled": self._zygote_settings["enabled"],
            "explicit": self._zygote_settings["explicit"],
            "session_scoped": self._zygote_session_scoped,
            "active": False,
            "reason": "not_started",
        }
        self.zygote_cleanup_receipt = None

    def _prepare_zygote_launcher(
        self,
        workspace,
        base_env,
        native_env,
        resolved_executable,
        include_workspace,
        expected,
        cold_launch_domain,
        *,
        launch=None,
    ):
        # Preserve backwards compatibility for unit tests that bypass __init__
        # via object.__new__(NativeVllmBoxSearch) without supplying settings.
        if not hasattr(self, "_zygote_settings") and not hasattr(self, "settings"):
            return cold_launch_domain

        zcfg = getattr(self, "_zygote_settings", None)
        if zcfg is None:
            zcfg = parse_box_zygote_settings(getattr(self, "settings", None))
            self._zygote_settings = zcfg
        session_scoped = bool(getattr(self, "_zygote_session_scoped", False))
        state = getattr(self, "_zygote_state", None)
        if not isinstance(state, dict):
            state = {
                "enabled": zcfg["enabled"],
                "explicit": zcfg["explicit"],
                "session_scoped": session_scoped,
                "active": False,
                "reason": "not_started",
            }
            self._zygote_state = state

        if os.name != "posix":
            state.update(active=False, reason="non_posix_host")
            return cold_launch_domain
        native = self.profile.native_serve
        if not isinstance(native, dict) or native.get("backend") != "vllm_ascend":
            state.update(active=False, reason="non_ascend_backend")
            return cold_launch_domain
        engine_args = native.get("engine_args") or {}
        tp = engine_args.get("tensor_parallel_size", 1)
        pp = engine_args.get("pipeline_parallel_size", 1)
        dp = engine_args.get("data_parallel_size", 1)
        if tp != 1 or pp != 1 or dp != 1:
            state.update(active=False, reason="topology_not_tp1")
            return cold_launch_domain
        if launch and launch.get("prefix"):
            state.update(active=False, reason="launch_prefix_present")
            return cold_launch_domain
        if not zcfg["enabled"]:
            state.update(active=False, reason="disabled_by_config")
            return cold_launch_domain

        is_cold_launch = bool(launch and launch.get("cold"))
        if is_cold_launch:
            raw_changed = launch.get("changed_files")
            if raw_changed is None or not isinstance(raw_changed, (list, tuple)):
                state.update(active=False, reason="cold_launch_changed_files_unspecified")
                return cold_launch_domain
            changed_files: tuple[str, ...] = tuple(str(p) for p in raw_changed)
            candidate_root: Path | None = Path(workspace).resolve()
        else:
            changed_files = ()
            candidate_root = None

        exe_map = zcfg["executable_module_map"]
        exe_name = Path(resolved_executable).name
        entrypoint_ok = exe_name == "vllm" or (
            isinstance(exe_map, dict)
            and (resolved_executable in exe_map or exe_name in exe_map)
        )
        if not entrypoint_ok:
            state.update(active=False, reason="unsupported_zygote_entrypoint")
            return cold_launch_domain

        from inferrsi.box.repos.vllm_ascend import (
            DEFAULT_FROZEN_BASE_MODULES,
            DEFAULT_HOT_ZONE_PREFIXES,
            ZygoteCampaign,
            ZygoteCampaignConfig,
            ZygotePreloadPolicy,
            probe_ascend_hbm_mb,
            query_ascend_hbm_snapshot,
            resolve_ascend_physical_devices,
        )

        zygote_env = {**base_env, **native_env}
        injected_probe = getattr(self, "_zygote_hbm_probe", None)
        observed_devices = None
        if injected_probe is None:
            observed_devices = query_ascend_hbm_snapshot(
                timeout_seconds=zcfg["hbm_timeout_seconds"],
            )

            def hbm_probe(devs: tuple[int, ...]) -> dict[str, float] | None:
                return probe_ascend_hbm_mb(
                    devs, timeout_seconds=zcfg["hbm_timeout_seconds"],
                )
        else:
            hbm_probe = injected_probe

        physical_devices = resolve_ascend_physical_devices(
            self.profile.device,
            zygote_env,
            explicit_devices=zcfg["physical_devices"],
            observed_devices=observed_devices,
        )

        if injected_probe is None:
            initial_hbm = (
                {str(d): observed_devices[d] for d in physical_devices}
                if observed_devices and all(d in observed_devices for d in physical_devices)
                else None
            )
        else:
            try:
                raw_hbm = injected_probe(physical_devices)
            except Exception:
                raw_hbm = None
            if (
                isinstance(raw_hbm, dict)
                and all(
                    str(d) in raw_hbm
                    and not isinstance(raw_hbm[str(d)], bool)
                    and isinstance(raw_hbm[str(d)], (int, float))
                    and math.isfinite(float(raw_hbm[str(d)]))
                    and float(raw_hbm[str(d)]) >= 0.0
                    for d in physical_devices
                )
            ):
                initial_hbm = {str(d): float(raw_hbm[str(d)]) for d in physical_devices}
            else:
                initial_hbm = None

        if initial_hbm is None:
            state.update(
                active=False,
                reason="ascend_hbm_probe_unavailable",
                physical_devices=list(physical_devices),
            )
            if zcfg["explicit"]:
                raise BoxSearchError(
                    "box_zygote is explicitly enabled but Ascend HBM probe (npu-smi) "
                    f"is unavailable for physical_devices={list(physical_devices)}"
                )
            return cold_launch_domain

        policy = ZygotePreloadPolicy(
            base_modules=(
                zcfg["base_modules"]
                if zcfg["base_modules"] is not None
                else DEFAULT_FROZEN_BASE_MODULES
            ),
            excluded_prefixes=(
                zcfg["excluded_prefixes"]
                if zcfg["excluded_prefixes"] is not None
                else DEFAULT_HOT_ZONE_PREFIXES
            ),
            enable_forksafe_npu=zcfg["enable_forksafe_npu"],
        )
        desired_parent_root = (
            Path(workspace).resolve() if (include_workspace and not is_cold_launch) else None
        )
        drain_s = (
            zcfg["drain_seconds"]
            if zcfg["drain_seconds"] is not None
            else (
                getattr(self.profile, "drain_seconds", None)
                if getattr(self.profile, "drain_seconds", None) is not None
                else 10.0
            )
        )
        purpose = "round" if getattr(self, "formal", False) else "screening"
        campaign = getattr(self, "_zygote_campaign", None)
        reused = False
        if campaign is None:
            campaign_dir = (
                (self._session_root / "zygote").resolve()
                if session_scoped
                else (self.directory / "zygote").resolve()
            )
            cfg = ZygoteCampaignConfig(
                campaign_dir=campaign_dir,
                device_id=self.profile.device,
                physical_devices=physical_devices,
                tensor_parallel_size=1,
                purpose=purpose,
                policy=policy,
                parent_root=desired_parent_root,
                python_executable=zcfg["python_executable"],
                env=zygote_env,
                use_watchdog_pipe=not session_scoped,
                idle_timeout_seconds=(
                    zcfg["idle_timeout_seconds"] if session_scoped else None
                ),
                lease_dir=getattr(self, "_lease_dir", None),
                hbm_tolerance_mb=zcfg["hbm_tolerance_mb"],
                hbm_timeout_seconds=zcfg["hbm_timeout_seconds"],
                drain_seconds=drain_s,
                startup_timeout_seconds=zcfg["startup_timeout_seconds"],
            )
            if session_scoped:
                try:
                    campaign, reused = ZygoteCampaign.attach_or_start(cfg, hbm_probe=hbm_probe)
                except BaseException as exc:
                    if (campaign_dir / "campaign-owner.json").is_file():
                        self._launch_unconfirmed = True
                        self.cleanup_error = service_io.error_excerpt(
                            str(exc) or "Session Ascend Zygote startup or reconciliation failed"
                        )
                    state.update(active=False, reason="zygote_startup_failed")
                    raise BoxSearchError(f"Ascend Zygote startup failed: {exc}") from exc
            else:
                campaign = ZygoteCampaign(cfg, hbm_probe=hbm_probe)
                try:
                    campaign.start()
                except BaseException as exc:
                    receipt = campaign.cleanup_receipt
                    if receipt is not None:
                        self.zygote_cleanup_receipt = receipt.to_dict()
                        if not receipt.cleanup_complete:
                            self._launch_unconfirmed = True
                            self.cleanup_error = service_io.error_excerpt(
                                receipt.quarantine_reason
                                or str(exc)
                                or "Ascend Zygote startup failed"
                            )
                    elif (campaign.campaign_dir / "campaign-owner.json").is_file():
                        self._launch_unconfirmed = True
                        self.cleanup_error = service_io.error_excerpt(
                            str(exc) or "Ascend Zygote startup failed with uncleaned owner record"
                        )
                    state.update(active=False, reason="zygote_startup_failed")
                    raise BoxSearchError(f"Ascend Zygote startup failed: {exc}") from exc
            self._zygote_campaign = campaign
            self._zygote_parent_root = campaign.parent_root
        elif (
            desired_parent_root is not None
            and campaign.parent_root is not None
            and campaign.parent_root != desired_parent_root
            and campaign.has_preloaded_under(campaign.parent_root)
        ):
            try:
                campaign.promote(desired_parent_root, env=zygote_env)
            except BaseException as exc:
                state.update(active=False, reason="zygote_promote_failed")
                raise BoxSearchError(f"Ascend Zygote promote failed: {exc}") from exc
            self._zygote_parent_root = campaign.parent_root

        state.update(
            active=True,
            reason="active",
            purpose=purpose,
            session_scoped=session_scoped,
            reused=reused,
            campaign_id=campaign.campaign_id,
            generation=campaign.generation,
            physical_devices=list(physical_devices),
            campaign_dir=str(campaign.campaign_dir),
            preloaded_files_count=len(campaign.preloaded_files),
            preloaded_modules_count=len(campaign.preloaded_modules),
        )

        resolved_ws = Path(workspace).resolve()
        remove_sys_path: tuple[Path, ...] = ()
        if campaign.parent_root is not None and (
            not include_workspace or campaign.parent_root != resolved_ws
        ):
            remove_sys_path = (campaign.parent_root,)

        zygote_domain = campaign.launcher(
            cold_launch=cold_launch_domain,
            changed_files=changed_files,
            candidate_root=candidate_root,
            remove_sys_path=remove_sys_path,
            cwd=resolved_ws,
            base_env=base_env,
            executable_module_map=exe_map,
            spawn_timeout_seconds=zcfg["spawn_timeout_seconds"],
        )

        @contextmanager
        def zygote_launch_domain(argv, launch_number):
            self._launch_unconfirmed = True
            service_dir = self.directory / "service"
            owner_path = service_dir / "owner.json"
            wrote_zygote_owner = False
            receipt_ref = None
            try:
                with zygote_domain(argv, launch_number) as (process, receipt):
                    receipt_ref = receipt
                    route_info = (
                        receipt.get("zygote_route")
                        if isinstance(receipt, dict)
                        else None
                    )
                    if isinstance(route_info, dict):
                        state["last_route"] = dict(route_info)
                    if (
                        isinstance(receipt, dict)
                        and isinstance(route_info, dict)
                        and route_info.get("mode") == "zygote"
                    ):
                        receipt.setdefault("argv", list(argv))
                        receipt.setdefault("cwd", str(resolved_ws))
                        for key, value in (expected or {}).items():
                            receipt.setdefault(key, value)
                        service_dir.mkdir(parents=True, exist_ok=True)
                        atomic_write_json(owner_path, receipt)
                        wrote_zygote_owner = True
                    try:
                        yield process, receipt
                    finally:
                        if wrote_zygote_owner and process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(timeout=4)
                            except (TimeoutExpired, RuntimeError):
                                pass
            finally:
                if wrote_zygote_owner and isinstance(receipt_ref, dict):
                    atomic_write_json(owner_path, receipt_ref)

        return zygote_launch_domain

    def _build_lab(self, workspace, environment, expected, on_launch_rejected, *, launch=None):
        from inferrsi.box.repos.vllm_ascend import VllmAscendConfig
        from inferrsi.box.repos.vllm_common import (
            NativeHttpVllmLab,
            VllmConfig,
        )

        native = self.profile.native_serve
        paths = launch["paths"] if launch else {}

        def resolve(value):
            for key, path in paths.items():
                value = value.replace("{" + key + "}", path)
            return value

        cfg_cls = VllmAscendConfig if native["backend"] == "vllm_ascend" else VllmConfig
        native_env = {key: resolve(value) for key, value in native["env"].items()}
        base_env = dict(environment)
        extra_pythonpath = native_env.pop("PYTHONPATH", "")
        include_workspace = native.get("workspace_on_pythonpath", True)
        existing = base_env.get("PYTHONPATH", "")
        if not include_workspace:
            workspace_path = Path(workspace)
            workspace_root = workspace_path.resolve()
            kept_existing = []
            if existing:
                for entry in existing.split(os.pathsep):
                    if not entry:
                        continue
                    try:
                        if (workspace_path / entry).resolve() == workspace_root:
                            continue
                    except OSError:
                        pass
                    kept_existing.append(entry)
            extra_parts = (
                [e for e in extra_pythonpath.split(os.pathsep) if e] if extra_pythonpath else []
            )
            parts = extra_parts + kept_existing
            if parts:
                base_env["PYTHONPATH"] = os.pathsep.join(parts)
            else:
                base_env.pop("PYTHONPATH", None)
        elif extra_pythonpath:
            base_env["PYTHONPATH"] = (
                f"{extra_pythonpath}{os.pathsep}{existing}" if existing else extra_pythonpath
            )
        spec = self.profile
        modules = spec.runtime_modules
        config = cfg_cls(
            model=native["model"],
            engine_args=dict(native["engine_args"]),
            allowed_modules=tuple(key for m in modules for key in m.keys),
            allowed_targets=tuple(
                f"{key}:{target}" for m in modules for key in m.keys
                for target in (m.targets or (("*",) if spec.is_compound else ()))
            ),
            preload_modules=tuple(m.module for m in modules) if spec.is_compound else (),
            create_module_prefixes=tuple(prefix for prefix, _ in spec.create_module_roots),
            env=native_env,
            default_sampling_params=dict(native["default_sampling_params"]),
            source_roots={
                key: resolve(path) for key, path in native.get("source_roots", {}).items()
            } if "source_roots" in native else None,
            expected_versions=native.get("expected_versions"),
        )

        resolved_executable = resolve(native["executable"])

        @contextmanager
        def launch_domain(argv, launch_number):
            def launch_rejected():
                self._launch_unconfirmed = False
                on_launch_rejected()

            self._launch_unconfirmed = True
            service_dir = self.directory / "service"
            cold_dir = (
                service_dir
                if launch_number == 1 and not service_dir.exists()
                else self.directory / f"service-{launch_number}"
            )
            owner_ref = None
            try:
                with supervised_service(
                    [*(launch["prefix"] if launch else ()), *argv],
                    workspace, base_env, cold_dir, expected,
                    on_launch_rejected=launch_rejected,
                    drain_seconds=getattr(self.profile, "drain_seconds", None),
                ) as domain:
                    process, owner_ref = domain
                    if cold_dir != service_dir and isinstance(owner_ref, dict):
                        service_dir.mkdir(parents=True, exist_ok=True)
                        atomic_write_json(service_dir / "owner.json", owner_ref)
                    try:
                        yield domain
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(timeout=4)
                            except TimeoutExpired:
                                pass
            finally:
                if cold_dir != service_dir and isinstance(owner_ref, dict):
                    service_dir.mkdir(parents=True, exist_ok=True)
                    atomic_write_json(service_dir / "owner.json", owner_ref)

        active_launch_domain = self._prepare_zygote_launcher(
            workspace,
            base_env,
            native_env,
            resolved_executable,
            include_workspace,
            expected,
            launch_domain,
            launch=launch,
        )

        return NativeHttpVllmLab(
            config,
            self.start_identity.lease_id,
            active_launch_domain,
            executable=resolved_executable,
            serve_args=tuple(resolve(value) for value in native["serve_args"]),
        )

    def _assert_admission_open(self):
        if self._lab is None or self._lab.isolated:
            raise BoxSearchError("native HTTP Box control plane is unavailable or isolated")

    def open(
        self, workspace, argv, environment, expected, pending, end, close_external, evidence,
        *, on_launch_rejected, launch=None,
    ):
        self.end = end
        started = time.monotonic()
        if self.process is None:
            launch_root = Path(launch["workspace"]) if launch else workspace
            launch_expected = launch["expected"] if launch else expected
            self._load_parent(launch_root, launch_expected["revision"])
            self._close_external = close_external
            self._lab = self._build_lab(
                launch_root, launch["environment"] if launch else environment, launch_expected,
                on_launch_rejected, **({"launch": launch} if launch else {}),
            )
            self.box = Box(self._lab, timeout=self._timeout)
            self.process = self._lab._process
            self.owner = self._lab._owner
            self.start_identity = self.box.identity
            zygote_state = getattr(self, "_zygote_state", None)
            atomic_write_json(
                self.service_receipt,
                {
                    "endpoint": self._lab.base_url,
                    "owner_pid": self.process.pid,
                    "loaded_root": str(self.loaded_root),
                    "loaded_revision": self.loaded_revision,
                    **({"workers": self._workers()} if self.formal else {}),
                    **(
                        {"zygote": dict(zygote_state)}
                        if isinstance(zygote_state, dict) and zygote_state.get("active")
                        else {}
                    ),
                },
            )
        self.require_owner()
        self._assert_admission_open()
        if launch and launch.get("cold"):
            self._stage_identity = self.box.identity
            evidence.update(
                cold_loaded=True, workers=self._workers(),
                startup_seconds=time.monotonic() - started,
                drain_window_verification={"verified": False, "stages": []},
            )
            self._current_evidence = evidence
            return self.process, self.owner
        install_kwargs = {}
        if self.profile.rebuild:
            install_kwargs["rebuild"] = list(self.profile.rebuild)
        if self.profile.sizes is not None:
            install_kwargs["sizes"] = list(self.profile.sizes)
        if self.profile.release_old:
            install_kwargs["release_old"] = True
        self._activate(workspace, expected, pending, evidence, started, **install_kwargs)
        if self.formal:
            workers = self._workers()
            details = evidence["check"]["details"]
            if any(
                details["participants"].get(f"workers/rank{worker['rank']}", {}).get("pid")
                != worker["pid"]
                for worker in workers
            ) or (len(workers) > 1 and details.get("witness_policy") != "all_ranks"):
                raise BoxSearchError("Native Box check did not prove the launched worker ranks")
            evidence["workers"] = workers
        self._stage_identity = self.box.identity
        evidence["drain_window_verification"] = {
            "mode": "native_vllm_pause",
            "control_plane": "native_http",
            "check_transaction_id": evidence["check"]["transaction_id"],
            "activation_id": self._stage_identity.activation_id,
            "verified": False,
            "stages": [],
        }
        evidence["ready_seconds"] = time.monotonic() - started
        return self.process, self.owner

    def _workers(self):
        return [
            {key: worker[key] for key in ("rank", "pid", "device")}
            for worker in self._lab.startup["workers"]
        ]

    def require_owner(self):
        super().require_owner()
        if self.formal:
            pids = (self.process.pid, *(worker["pid"] for worker in self._workers()))
            try:
                if self._lab._verify_http_domain(pids):
                    return
            except OSError:
                pass
            raise BoxSearchError("Native Box worker left the owned process domain")

    def begin_stage(self, name, deadline, *, requests=None):
        phase = name.split("-", 1)[0]
        profiling = self.formal and phase == "profile"
        if not profiling and self._current_evidence and self._current_evidence.get("cold_loaded"):
            return None
        if phase not in ("warmup", "screening", "measure", "quality") and not profiling:
            return None
        if profiling:
            self.end = deadline
        self.require_owner()
        self._assert_admission_open()
        if self.box is None or self.box.identity != self._stage_identity:
            raise BoxSearchError("native Box activation identity drifted before stage")
        if requests is not None:
            required = requests
        elif profiling:
            required = 0
        elif phase == "warmup":
            required = self.profile.warmup_requests
        elif phase == "quality":
            required = self.settings["quality"]["samples"]
        else:
            required = sum(row["requests"] for row in self.settings["scenarios"])
        stage_id = uuid4().hex
        check_deadline = min(deadline, self.end, time.monotonic() + self._timeout)
        try:
            if self._lab.is_paused(check_deadline) is not False:
                raise BoxSearchError(
                    "native HTTP Box engine is unexpectedly paused before stage"
                )
            metrics_before = self._lab.request_success_total(check_deadline)
            stage_begin = getattr(self._lab, "begin_inference_stage", None)
            stage_finish = getattr(self._lab, "finish_inference_stage", None)
            stage_owned = (
                callable(stage_begin)
                and callable(stage_finish)
                and bool(stage_begin(stage_id, allow_profiler=True)
                         if profiling and name in ("profile", "profile-active")
                         else stage_begin(stage_id))
            )
        except (BoxError, OSError, TimeoutError) as error:
            raise BoxSearchError(
                f"native HTTP Box control check failed before stage: {error}"
            ) from error
        return stage_id, name, required, stage_owned, metrics_before

    def finish_stage(self, scope, document, deadline, definition):
        if scope is None:
            self.require_owner()
            return
        stage_id, stage_name, required, stage_owned, metrics_before = scope
        self.require_owner()
        self._assert_admission_open()
        if self.box is None or self.box.isolated or self.box.identity != self._stage_identity:
            raise BoxSearchError(
                "native HTTP Box control plane was isolated or activation drifted"
            )
        check_deadline = min(deadline, self.end, time.monotonic() + self._timeout)
        try:
            if self._lab.is_paused(check_deadline) is not False:
                raise BoxSearchError(
                    "native HTTP Box engine was unexpectedly paused during stage"
                )
        except (BoxError, OSError, TimeoutError) as error:
            raise BoxSearchError(
                f"native HTTP Box control check failed after stage: {error}"
            ) from error
        expected_activation = self._stage_identity.activation_id
        stage_finish = getattr(self._lab, "finish_inference_stage", None)
        doc_status = document.get("status") if isinstance(document, dict) else None
        if doc_status != "completed":
            if stage_owned and callable(stage_finish):
                try:
                    stage_finish(stage_id, check_deadline)
                except (BoxError, OSError, TimeoutError):
                    pass
            audit = {
                "stage": stage_name,
                "stage_id": stage_id,
                "activation_id": expected_activation,
                "mode": "native_vllm_pause",
                "control_plane": "native_http",
                "stage_status": doc_status,
                "verified": False,
            }
            definition["box_request_audit"] = audit
            if self._current_evidence is not None:
                self._current_evidence["drain_window_verification"]["stages"].append(audit)
            return
        if not stage_owned or not callable(stage_finish):
            raise BoxSearchError(
                "missing native HTTP Box stage-owned request-count evidence"
            )
        completed_requests_delta = stage_finish(stage_id, check_deadline)
        if completed_requests_delta is None or completed_requests_delta < required:
            raise BoxSearchError(
                "incomplete native HTTP Box stage request count on stage-owned proxy counter"
            )
        metrics_delta = None
        if metrics_before is not None:
            try:
                metrics_after = self._lab.request_success_total(check_deadline)
            except (BoxError, OSError, TimeoutError) as error:
                raise BoxSearchError(
                    f"native HTTP Box metrics check failed after stage: {error}"
                ) from error
            if metrics_after is None or (metrics_after - metrics_before) < required:
                raise BoxSearchError(
                    "incomplete native HTTP Box stage request count on /metrics"
                )
            metrics_delta = metrics_after - metrics_before
        counter_source = (
            "proxy_stage+metrics" if metrics_delta is not None else "proxy_stage"
        )
        audit = {
            "stage": stage_name,
            "stage_id": stage_id,
            "activation_id": expected_activation,
            "mode": "native_vllm_pause",
            "control_plane": "native_http",
            "counter_source": counter_source,
            "requests_required": required,
            "completed_requests_delta": completed_requests_delta,
            "metrics_delta": metrics_delta,
            "verified": True,
        }
        definition["box_request_audit"] = audit
        if self._current_evidence is not None:
            dwv = self._current_evidence["drain_window_verification"]
            dwv["stages"].append(audit)
            dwv["verified"] = True

    def _uninstall_kwargs(self, evidence):
        if not (self.profile.release_old and self.profile.rebuild):
            return {}
        # Recapture parent graphs on uninstall only when install actually released prior graphs.
        install_details = (evidence.get("install") or {}).get("details") or {}
        graphs = install_details.get("graphs")
        released = isinstance(graphs, dict) and graphs.get("release_old") is True
        if not released:
            participants = install_details.get("participants")
            if isinstance(participants, dict):
                released = any(
                    isinstance(info, dict)
                    and isinstance(info.get("graphs"), dict)
                    and info["graphs"].get("release_old") is True
                    for info in participants.values()
                )
        if not released:
            return {}
        kwargs = {"rebuild": list(self.profile.rebuild)}
        if self.profile.sizes is not None:
            kwargs["sizes"] = list(self.profile.sizes)
        return kwargs

    def restored(self, evidence):
        self._assert_admission_open()
        super().restored(evidence)
        self._assert_admission_open()

    def close(self):
        if self._sealed:
            return self.cleanup_verified
        self._sealed = True
        external = True
        if self.formal and self._lab is not None and self._lab._process is not None:
            try:
                external = self._close_external() is True
            except (OSError, ValueError, KeyboardInterrupt) as error:
                self.cleanup_error = service_io.error_excerpt(str(error))
                external = False
        if self.box is None:
            if self._lab is not None:
                if self._lab.cleanup_proof is None:
                    try:
                        self._lab.cleanup(time.monotonic() + self._timeout)
                    except (OSError, BoxError, KeyboardInterrupt) as error:
                        self.cleanup_error = service_io.error_excerpt(
                            str(error) or "native Box cleanup interrupted"
                        )
                proof = getattr(self._lab, "cleanup_proof", None) or {}
                self.cleanup_verified = (
                    (proof.get("domain_empty") is True or not self._launch_unconfirmed)
                    and self.client_cleanup_verified
                )
            else:
                self.cleanup_verified = (
                    not self._launch_unconfirmed and self.client_cleanup_verified
                )
        else:
            closed = False
            try:
                closed = bool(self.box.close())
            except (OSError, BoxError, KeyboardInterrupt) as error:
                self.cleanup_error = service_io.error_excerpt(
                    str(error) or "native Box cleanup interrupted"
                )
            proof = getattr(self._lab, "cleanup_proof", None) or {}
            self.cleanup_verified = (
                closed and proof.get("domain_empty") is True and self.client_cleanup_verified
            )
        self.cleanup_verified = self.cleanup_verified and external
        campaign = getattr(self, "_zygote_campaign", None)
        if campaign is not None:
            zstate = getattr(self, "_zygote_state", None)
            if getattr(self, "_zygote_session_scoped", False):
                # Session-scoped Zygote stays warm across round/screening restarts ONLY
                # when consumer cleanup is verified AND post-consumer HBM returned to baseline.
                post_hbm, hbm_ok, hbm_reason = campaign.verify_post_consumer_hbm()
                if isinstance(zstate, dict):
                    zstate["post_consumer_hbm_verified"] = hbm_ok
                    zstate["post_consumer_hbm_mb"] = post_hbm
                if self.cleanup_verified is True and hbm_ok:
                    if isinstance(zstate, dict):
                        zstate["session_kept_warm"] = True
                else:
                    if not hbm_ok and self.cleanup_error is None:
                        self.cleanup_error = service_io.error_excerpt(
                            hbm_reason or "Ascend post-consumer HBM check failed"
                        )
                    try:
                        receipt = campaign.close()
                        self.zygote_cleanup_receipt = receipt.to_dict()
                        if isinstance(zstate, dict):
                            zstate["session_kept_warm"] = False
                            zstate["cleanup_complete"] = receipt.cleanup_complete is True
                            zstate["hbm_verified"] = receipt.hbm_verified
                            if receipt.quarantine_reason:
                                zstate["quarantine_reason"] = receipt.quarantine_reason
                        if not receipt.cleanup_complete and self.cleanup_error is None:
                            self.cleanup_error = service_io.error_excerpt(
                                receipt.quarantine_reason
                                or "Session Ascend Zygote cleanup unverified"
                            )
                    except (Exception, KeyboardInterrupt) as error:
                        if self.cleanup_error is None:
                            self.cleanup_error = service_io.error_excerpt(
                                str(error) or "Session Ascend Zygote cleanup failed"
                            )
                    self.cleanup_verified = False
            else:
                zygote_ok = False
                try:
                    receipt = campaign.close()
                    self.zygote_cleanup_receipt = receipt.to_dict()
                    zygote_ok = receipt.cleanup_complete is True
                    if isinstance(zstate, dict):
                        zstate["cleanup_complete"] = zygote_ok
                        zstate["hbm_verified"] = receipt.hbm_verified
                        if receipt.quarantine_reason:
                            zstate["quarantine_reason"] = receipt.quarantine_reason
                    if not zygote_ok and self.cleanup_error is None:
                        self.cleanup_error = service_io.error_excerpt(
                            receipt.quarantine_reason or "Ascend Zygote cleanup unverified"
                        )
                except (Exception, KeyboardInterrupt) as error:
                    zygote_ok = False
                    if self.cleanup_error is None:
                        self.cleanup_error = service_io.error_excerpt(
                            str(error) or "Ascend Zygote cleanup failed"
                        )
                self.cleanup_verified = bool(self.cleanup_verified) and zygote_ok
        self._scratch.cleanup()
        return self.cleanup_verified


def execute_service_search(
    root, directory, plan, parent, candidates, deadline, *,
    profile: BoxSearchProfile | CompoundBoxSearchProfile | None = None,
    lease: DeviceLease | None = None,
    cancellation=None, begin_ownership=None, end_ownership=None,
):
    """Evaluate a managed diagnostic batch using the frozen service attempt protocol."""
    from ._attempt import execute_service_attempt

    comparison = plan.get("comparison")
    lifetime = plan.get("service_lifetime")
    if (
        comparison is not None and comparison.get("protocol") != "reference_then_candidate"
        or lifetime not in (None, {"scope": "attempt"})
    ):
        raise ValueError("Screening requires the sequential comparison and attempt lifetime")
    if "short_check" in (comparison or {}).get("reference_guard", {}):
        raise ValueError("Use session round for the frozen reference short-check")
    candidates = tuple(candidates)
    if len(candidates) < 1 or parent["role"] != "baseline" or any(
        job["role"] != "candidate" for job in candidates
    ) or any(job["kind"] != "search" for job in (parent, *candidates)):
        raise ValueError("service search needs a diagnostic parent and at least one candidate")
    if len({job["attempt_id"] for job in (parent, *candidates)}) != 1 + len(candidates):
        raise ValueError("search attempt IDs must be unique")
    if directory.exists():
        raise ValueError("service search requires a fresh evidence directory")
    directory.mkdir(parents=True)
    started = time.monotonic()
    result = {
        "source": "independent_search", "qualification": "search_only",
        "comparison": comparison, "service_lifetime": lifetime,
        "attempts": [], "cleanup_verified": True,
    }

    ownership_started = False
    resident_cfg = plan["evaluation_settings"].get("box_resident")
    resident_enabled = isinstance(resident_cfg, dict) and resident_cfg.get("enabled") is True
    resident_idle_timeout = (
        float(resident_cfg.get("idle_timeout_seconds", 300.0))
        if resident_enabled else None
    )
    if resident_enabled and (
        not service_io.positive_number(resident_idle_timeout)
    ):
        raise ValueError("box_resident.idle_timeout_seconds must be a positive number")
    parse_box_zygote_settings(plan["evaluation_settings"])

    def before_runtime():
        nonlocal ownership_started
        if not ownership_started:
            ownership_started = True
            if begin_ownership is not None:
                begin_ownership()
        result["cleanup_verified"] = False

    def run(managed=None):
        parent_result = None
        for index, job in enumerate((parent, *candidates)):
            if cancellation is not None and cancellation.is_set() or time.time() >= deadline:
                raise BoxSearchError("service search deadline expired or was cancelled")
            child = directory / ("parent" if index == 0 else f"candidate-{index:03d}")
            child.mkdir()
            if index:
                job = {**job, "parent": parent_result}
                if job.get("initial") is None and not plan.get("stage_parent_only"):
                    job["initial"] = parent_result
            else:
                job = {**job, "reference_kind": "stage_baseline", "parent": None, "initial": None}
            execution = execute_service_attempt(
                root, child, plan, job, deadline, managed_search=managed, cancellation=cancellation,
                before_runtime=before_runtime,
            )
            result["attempts"].append({
                "candidate_id": job["candidate_id"], "revision": job["revision"],
                "path": child.relative_to(root).as_posix(), "execution": execution,
            })
            if managed is None:
                result["cleanup_verified"] = execution["cleanup_verified"] is True
                if not result["cleanup_verified"]:
                    break
            verdict = execution["assessment"]["verdict"]
            if execution.get("box", {}).get("candidate_rejected"):
                continue
            if verdict == "INCONCLUSIVE" or (index == 0 and verdict != "PASS"):
                break
            if index == 0:
                parent_result = {
                    "measurements": execution["measurements"],
                    "quality_score": execution["quality_score"],
                }

    try:
        settings = plan["evaluation_settings"]
        enrollment_policy = settings.get("box_enrollment_mode", ENROLLMENT_REGISTERED)
        fallback_reason = None
        selected_spec = None
        if enrollment_policy == ENROLLMENT_REGISTERED:
            if (
                profile is not None and lease is not None
                and profile.supports(root, plan, parent, candidates)
            ):
                selected_spec = profile
            else:
                fallback_reason = "profile_or_frozen_policy_not_enrolled"
        elif enrollment_policy == ENROLLMENT_AD_HOC_LOCAL:
            if profile is not None or "box_search_profile" in settings:
                fallback_reason = "conflicting_box_enrollment_policy"
            elif lease is None:
                fallback_reason = "box_lease_unavailable"
            else:
                selected_spec = local_box_search_spec(root, plan, parent, candidates)
                if selected_spec is None:
                    fallback_reason = "local_box_spec_not_admitted"
        else:
            fallback_reason = "invalid_box_enrollment_mode"

        if fallback_reason is None and any(
            job["revision"] == parent["revision"] for job in candidates
        ):
            fallback_reason = "candidate_matches_parent_revision"
        elif fallback_reason is None:
            admitted = []
            for job in candidates:
                includes = None
                if selected_spec.is_compound and not is_private_service_snapshot(
                    root, Path(job["source_repo"]),
                ):
                    includes = plan["candidate_includes"]
                delta, fallback_reason = _classify_candidate_delta(
                    parent, job, selected_spec, deadline, includes=includes,
                )
                if fallback_reason is not None:
                    break
                if selected_spec.is_compound:
                    job = {**job, "box_delta": json.loads(json.dumps(asdict(delta)))}
                admitted.append(job)
            else:
                candidates = tuple(admitted)
        if fallback_reason is not None:
            from .box_resident import (
                read_owner_record,
                retire_resident_box,
                retire_session_zygote,
            )

            if read_owner_record(root) is not None and not retire_resident_box(root):
                result["cleanup_verified"] = False
                raise BoxSearchError(
                    "resident Box retirement is unverified; refusing independent cold start"
                )
            if not retire_session_zygote(root, lease=lease):
                result["cleanup_verified"] = False
                raise BoxSearchError(
                    "session Zygote retirement is unverified; refusing independent cold start"
                )
            result["fallback_reason"] = fallback_reason
            run()
        elif resident_enabled:
            from .box_resident import (
                finish_resident_batch,
                read_owner_record,
                verify_and_acquire_resident,
            )

            ownership_started = True
            result["cleanup_verified"] = False
            try:
                proxy, owner_record = verify_and_acquire_resident(
                    root, plan, parent, selected_spec, lease,
                    idle_timeout_seconds=resident_idle_timeout,
                )
            except (LeaseError, subprocess.SubprocessError) as error:
                if read_owner_record(root) is None:
                    result["cleanup_verified"] = True
                if isinstance(error, subprocess.SubprocessError):
                    raise BoxSearchError("cannot read resident parent module from Git") from error
                raise
            result.update(
                source="box_hot_search",
                enrollment_mode=selected_spec.enrollment_mode,
                resident_reused=proxy.reused,
                service_id=proxy.service_id,
                instance_id=proxy.start_identity.instance_id,
                lease_id=proxy.start_identity.lease_id,
            )
            if isinstance(selected_spec, _RegisteredProfile):
                result.update(
                    profile=selected_spec.registration,
                    qualification_reference=selected_spec.qualification,
                )
            else:
                result.update(
                    profile=None,
                    local_spec_digest=selected_spec.registration,
                    conditions_digest=selected_spec.conditions_digest,
                    protocol_digest=selected_spec.protocol_digest,
                )
            batch_failed = False
            try:
                run(proxy)
            except BaseException:
                batch_failed = True
                raise
            finally:
                keep_alive = (
                    not batch_failed
                    and len(result["attempts"]) == len(candidates) + 1
                    and all(
                        row["execution"]["assessment"]["verdict"] != "INCONCLUSIVE"
                        for row in result["attempts"]
                    )
                    and proxy.client_cleanup_verified is True
                )
                summary = finish_resident_batch(root, proxy, owner_record, keep_alive=keep_alive)
                result["resident_state"] = summary["state"]
                result["cleanup_verified"] = summary["cleanup_verified"] is True
                if summary.get("cleanup_error") is not None:
                    result["cleanup_error"] = summary["cleanup_error"]
                if proxy._observed_instance_id:
                    result["instance_id"] = proxy._observed_instance_id
                if proxy._observed_lease_id:
                    result["lease_id"] = proxy._observed_lease_id
        else:
            from .box_resident import read_owner_record, retire_resident_box

            if read_owner_record(root) is not None and not retire_resident_box(root):
                result["cleanup_verified"] = False
                raise BoxSearchError("resident Box retirement is unverified")
            if selected_spec.native_serve is not None:
                managed = NativeVllmBoxSearch(
                    directory,
                    selected_spec,
                    settings,
                    cancellation,
                    session_root=root,
                    lease_dir=lease.directory,
                )
            else:
                managed = ManagedBoxSearch(
                    directory, selected_spec, settings, cancellation,
                )
            try:
                with lease.guard(selected_spec.device) as reservation:
                    result.update(
                        source="box_hot_search",
                        enrollment_mode=selected_spec.enrollment_mode,
                        service_id=managed.service_id,
                        instance_id=managed.start_identity.instance_id,
                        lease_id=managed.start_identity.lease_id,
                    )
                    if isinstance(selected_spec, _RegisteredProfile):
                        result.update(
                            profile=selected_spec.registration,
                            qualification_reference=selected_spec.qualification,
                        )
                    else:
                        result.update(
                            profile=None,
                            local_spec_digest=selected_spec.registration,
                            conditions_digest=selected_spec.conditions_digest,
                            protocol_digest=selected_spec.protocol_digest,
                        )
                    try:
                        run(managed)
                    finally:
                        result["instance_id"] = managed.start_identity.instance_id
                        result["lease_id"] = managed.start_identity.lease_id
                        result["cleanup_verified"] = False
                        result["cleanup_verified"] = managed.close()
                        if isinstance(managed, NativeVllmBoxSearch):
                            zstate = getattr(managed, "_zygote_state", None)
                            if isinstance(zstate, dict) and zstate.get("active"):
                                result["zygote"] = dict(zstate)
                            if managed.zygote_cleanup_receipt is not None:
                                result["zygote_cleanup_receipt"] = managed.zygote_cleanup_receipt
                        if managed.cleanup_error is not None:
                            result["cleanup_error"] = managed.cleanup_error
                        if result["cleanup_verified"] is True:
                            reservation.confirm_cleanup()
            finally:
                managed.close()
    except (BoxSearchError, LeaseError, OSError, ValueError, KeyError, TypeError,
            KeyboardInterrupt) as error:
        result["error"] = service_io.error_excerpt(str(error) or "service search interrupted")
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        result["status"] = "completed" if (
            len(result["attempts"]) == len(candidates) + 1
            and result["cleanup_verified"] is True and "error" not in result
            and all(
                row["execution"]["assessment"]["verdict"] != "INCONCLUSIVE"
                for row in result["attempts"]
            )
        ) else "inconclusive"
        try:
            for attempt in result["attempts"]:
                execution = attempt["execution"]
                execution["cleanup_verified"] = result["cleanup_verified"]
                if not result["cleanup_verified"]:
                    execution["diagnostic_assessment"] = execution["assessment"]
                    execution["assessment"] = evaluator.service_assessment(
                        "INCONCLUSIVE", "managed_search_cleanup_unverified", eligible=False,
                    )
                    if "checkpoint" in execution:
                        execution["checkpoint"]["assessment"] = execution["assessment"]
                attempt_dir = service_io.safe_path(root, attempt["path"])
                atomic_write_json(attempt_dir / "execution/execution.json", execution)
            atomic_write_json(directory / "search.json", result)
        finally:
            if (
                result["cleanup_verified"]
                and ownership_started
                and result.get("resident_state") != "idle_ready"
                and end_ownership is not None
            ):
                end_ownership()
    return result
