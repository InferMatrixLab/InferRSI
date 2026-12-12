"""Shared configuration, target policy, and workload parsing for vLLM-Omni Box."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _metadata_version
from pathlib import Path
from typing import Any

from ...protocol import BoxError, Command, fields, identifier
from .dit_graph import DitGraphProfile

WORKER_EXTENSION_CLS = "inferrsi.box.repos.vllm_omni.worker.AscendDiffusionWorkerExtension"
STAGE_KINDS = ("dit_diffusion", "ar_encoder")


def extension_for_device_prefix(device_prefix: str, *, stage_kind: str = "dit_diffusion") -> str:
    """Resolve the worker extension one device prefix and stage kind publish.

    The backend registry is imported here so this module stays a leaf for ``backend.py``.
    """
    if stage_kind == "ar_encoder":
        from .ar_stage_worker import resolve_ar_stage_backend

        return type(resolve_ar_stage_backend(device_prefix)).extension_cls
    from .backend import resolve_diffusion_backend

    return resolve_diffusion_backend(device_prefix).extension_cls


DEFAULT_MODULE_PREFIXES = ("vllm_omni.", "vllm_ascend.", "vllm.")
DEFAULT_DISTRIBUTIONS = ("vllm-omni", "vllm", "vllm-ascend", "torch", "torch-npu", "mindiesd")
WORKLOADS = ("video_sync", "models")


def _read_version(distribution: str, reader: Callable[[str], str]) -> str | None:
    try:
        return reader(distribution)
    except PackageNotFoundError:
        return None


def _normalize_tuple(
    value: tuple[str, ...] | list[str] | None,
    *,
    field_name: str,
    optional: bool = False,
    allow_empty: bool = False,
) -> tuple[str, ...] | None:
    if value is None and optional:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise ValueError(f"{field_name} must be a sequence of strings")
    items = tuple(identifier(item) for item in value)
    if not items and not allow_empty:
        raise ValueError(f"{field_name} cannot be empty when explicitly configured")
    return items


def _normalize_mapping(
    value: Mapping[str, Any] | None,
    *,
    field_name: str,
    optional: bool = False,
    stringify: bool = False,
    ident_values: bool = False,
) -> dict[str, Any] | None:
    if value is None and optional:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    if ident_values:
        return {identifier(k): identifier(v) for k, v in value.items()}
    if stringify:
        return {identifier(k): str(v) for k, v in value.items()}
    return dict(value)


@dataclass(frozen=True)
class VllmOmniConfig:
    """Configuration for an owned native ``vllm serve --omni`` Diffusion Box instance.

    Pilot scope is a single diffusion stage (``stage_id=0``) with eager execution,
    one replica spread over ``num_gpus`` ranks, and explicit
    ``distributed_executor_backend="mp"``. Data-parallel replicas and HSDP weight
    sharding are refused by the topology guard.
    Policy constraints (``allowed_modules``, ``allowed_targets``, ``source_roots``,
    ``expected_versions``) are opt-in; when omitted, the adapter records observed
    runtime metadata without blocking startup.
    """

    model: str
    engine_args: Mapping[str, Any] = field(default_factory=dict)
    default_request_fields: Mapping[str, Any] = field(default_factory=dict)
    env: Mapping[str, str] = field(default_factory=dict)
    stage_id: int = 0
    stage_kind: str = "dit_diffusion"
    module_prefixes: tuple[str, ...] = DEFAULT_MODULE_PREFIXES
    allowed_modules: tuple[str, ...] | None = None
    allowed_targets: tuple[str, ...] | None = None
    preload_modules: tuple[str, ...] = ()
    source_roots: Mapping[str, str] | None = None
    expected_versions: Mapping[str, str] | None = None
    observed_distributions: tuple[str, ...] = DEFAULT_DISTRIBUTIONS
    dit_graph_profile: DitGraphProfile | None = None
    connector_bindings: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if type(self.stage_id) is not int or self.stage_id < 0:
            raise ValueError("stage_id must be a non-negative integer")
        if self.stage_kind not in STAGE_KINDS:
            raise ValueError(f"stage_kind must be one of {STAGE_KINDS}")
        engine_args = _normalize_mapping(self.engine_args, field_name="engine_args")
        assert engine_args is not None
        if "model" in engine_args and engine_args["model"] != self.model:
            raise ValueError("engine_args['model'] conflicts with config.model")
        normalized = {
            "engine_args": engine_args,
            "default_request_fields": _normalize_mapping(
                self.default_request_fields, field_name="default_request_fields"
            ),
            "env": _normalize_mapping(self.env, field_name="env", stringify=True),
            "module_prefixes": _normalize_tuple(
                self.module_prefixes, field_name="module_prefixes"
            ),
            "allowed_modules": _normalize_tuple(
                self.allowed_modules, field_name="allowed_modules", optional=True
            ),
            "allowed_targets": _normalize_tuple(
                self.allowed_targets, field_name="allowed_targets", optional=True
            ),
            "preload_modules": _normalize_tuple(
                self.preload_modules, field_name="preload_modules", allow_empty=True
            ),
            "source_roots": _normalize_mapping(
                self.source_roots, field_name="source_roots", optional=True, ident_values=True
            ),
            "expected_versions": _normalize_mapping(
                self.expected_versions,
                field_name="expected_versions",
                optional=True,
                ident_values=True,
            ),
            "observed_distributions": _normalize_tuple(
                self.observed_distributions,
                field_name="observed_distributions",
                allow_empty=True,
            ),
            "connector_bindings": _normalize_mapping(
                self.connector_bindings,
                field_name="connector_bindings",
                optional=True,
                ident_values=True,
            ),
        }
        if self.dit_graph_profile is not None and not isinstance(
            self.dit_graph_profile, DitGraphProfile
        ):
            raise ValueError("dit_graph_profile must be a DitGraphProfile or None")
        for name, value in normalized.items():
            object.__setattr__(self, name, value)

    def effective_engine_args(self, device_prefix: str | None = None) -> dict[str, Any]:
        """Merge caller overrides over eager or declared DiT graph diffusion defaults.

        ``device_prefix`` is resolved by the worker process, which is the only place the device is
        known; ``WORKER_EXTENSION_CLS`` stays the module-level Ascend default.
        """
        graph_mode = self.dit_graph_profile is not None
        merged: dict[str, Any] = {
            "model": self.model,
            "enforce_eager": not graph_mode,
            "num_gpus": 1,
            "distributed_executor_backend": "mp",
            "worker_extension_cls": (
                extension_for_device_prefix(device_prefix, stage_kind=self.stage_kind)
                if device_prefix is not None
                else WORKER_EXTENSION_CLS
            ),
            "diffusion_use_graph": graph_mode,
        }
        merged.update(self.engine_args)
        merged["model"] = self.model
        return merged

    def effective_env(self) -> dict[str, str]:
        values = {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        values.update(self.env)
        return values

    @property
    def reset_items(self) -> tuple[str, ...]:
        return ("requests",)

    @property
    def prefix_caching_enabled(self) -> bool:
        return False

    def is_module_allowed(self, module_name: str) -> bool:
        if self.allowed_modules is not None:
            return module_name in self.allowed_modules
        return any(
            module_name == prefix.rstrip(".") or module_name.startswith(prefix)
            for prefix in self.module_prefixes
        )

    def is_target_allowed(self, module_name: str, target_name: str) -> bool:
        if self.allowed_targets is None:
            return True
        qualified = f"{module_name}:{target_name}"
        return qualified in self.allowed_targets or target_name in self.allowed_targets

    def module_may_have_allowed_targets(self, module_name: str) -> bool:
        if self.allowed_targets is None:
            return True
        return any(
            ":" not in entry or entry.partition(":")[0] == module_name
            for entry in self.allowed_targets
        )

    def check_versions(
        self,
        *,
        version_reader: Callable[[str], str] = _metadata_version,
    ) -> dict[str, str | None]:
        distributions = sorted(
            set(self.observed_distributions) | set((self.expected_versions or {}).keys())
        )
        observed = {dist: _read_version(dist, version_reader) for dist in distributions}
        for dist, expected in (self.expected_versions or {}).items():
            actual = observed.get(dist)
            if actual != expected:
                raise BoxError(
                    "restart_required",
                    f"distribution {dist!r} version {actual!r} differs from expected {expected!r}",
                )
        return observed

    def check_source_roots(self, modules_map: Mapping[str, Any]) -> dict[str, str | None]:
        packages = sorted(
            {prefix.split(".", 1)[0] for prefix in self.module_prefixes}
            | set(self.source_roots or {})
        )
        observed: dict[str, str | None] = {}
        resolved_files: dict[str, Path | None] = {}
        for package in packages:
            file_attr = getattr(modules_map.get(package), "__file__", None)
            if isinstance(file_attr, str) and file_attr:
                try:
                    resolved = Path(file_attr).resolve(strict=True)
                    resolved_files[package] = resolved
                    observed[package] = str(
                        resolved.parent if resolved.name == "__init__.py" else resolved
                    )
                    continue
                except OSError:
                    pass
            resolved_files[package] = None
            observed[package] = None
        for package, expected_root in (self.source_roots or {}).items():
            file_attr = getattr(modules_map.get(package), "__file__", None)
            if not isinstance(file_attr, str) or not file_attr:
                raise BoxError(
                    "binding_mismatch", f"package {package!r} is not loaded from a file path"
                )
            actual = resolved_files.get(package)
            try:
                expected = Path(expected_root).resolve(strict=True)
                if actual is None:
                    actual = Path(file_attr).resolve(strict=True)
            except OSError as exc:
                raise BoxError(
                    "binding_mismatch",
                    f"configured source root for {package!r} could not be resolved",
                ) from exc
            if not actual.is_relative_to(expected):
                raise BoxError(
                    "binding_mismatch",
                    f"package {package!r} loaded outside configured source root",
                )
        return observed

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "engine_args": dict(self.engine_args),
            "default_request_fields": dict(self.default_request_fields),
            "env": dict(self.env),
            "stage_id": self.stage_id,
            "stage_kind": self.stage_kind,
            "module_prefixes": list(self.module_prefixes),
            "allowed_modules": (
                list(self.allowed_modules) if self.allowed_modules is not None else None
            ),
            "allowed_targets": (
                list(self.allowed_targets) if self.allowed_targets is not None else None
            ),
            "preload_modules": list(self.preload_modules),
            "source_roots": dict(self.source_roots) if self.source_roots is not None else None,
            "expected_versions": (
                dict(self.expected_versions) if self.expected_versions is not None else None
            ),
            "observed_distributions": list(self.observed_distributions),
            "connector_bindings": (
                dict(self.connector_bindings) if self.connector_bindings is not None else None
            ),
            "dit_graph_profile": (
                self.dit_graph_profile.to_dict() if self.dit_graph_profile is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VllmOmniConfig:
        if not isinstance(data, Mapping):
            raise BoxError("invalid_request", "config payload must be an object")
        try:
            allowed_modules = data.get("allowed_modules")
            allowed_targets = data.get("allowed_targets")
            raw_profile = data.get("dit_graph_profile")
            return cls(
                model=data["model"],
                engine_args=data.get("engine_args") or {},
                default_request_fields=data.get("default_request_fields") or {},
                env=data.get("env") or {},
                stage_id=data.get("stage_id", 0),
                stage_kind=data.get("stage_kind", cls.stage_kind),
                module_prefixes=tuple(data.get("module_prefixes") or cls.module_prefixes),
                allowed_modules=tuple(allowed_modules) if allowed_modules is not None else None,
                allowed_targets=tuple(allowed_targets) if allowed_targets is not None else None,
                preload_modules=tuple(data.get("preload_modules") or ()),
                source_roots=data.get("source_roots"),
                expected_versions=data.get("expected_versions"),
                observed_distributions=tuple(
                    data.get("observed_distributions") or cls.observed_distributions
                ),
                dit_graph_profile=(
                    DitGraphProfile.from_dict(raw_profile) if raw_profile is not None else None
                ),
                connector_bindings=data.get("connector_bindings"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BoxError("invalid_request", f"invalid VllmOmniConfig: {exc}") from exc


def parse_qualified_target(spec: object) -> tuple[str, str]:
    text = identifier(spec)
    module_name, sep, target_name = text.partition(":")
    if not sep or ":" in target_name or not module_name or not target_name:
        raise BoxError("invalid_request", f"invalid qualified target {spec!r}")
    return identifier(module_name), identifier(target_name)


def parse_omni_workload(command: Command) -> tuple[str, dict[str, Any]]:
    """Parse diffusion check payloads for ``video_sync`` and zero-hit ``models``."""
    payload = fields(command.payload, {"workload", "input"})
    name = identifier(payload["workload"])
    if name not in WORKLOADS:
        raise BoxError("invalid_request", f"unknown diffusion workload {name!r}")
    parameters = payload["input"]
    if not isinstance(parameters, dict):
        raise BoxError("invalid_request", "workload input must be an object")
    allowed = {"observe_targets", "witness_policy"}
    if name == "video_sync":
        allowed.update(("prompt", "fields", "artifact_path"))
    unexpected = set(parameters) - allowed
    if unexpected:
        raise BoxError("invalid_request", f"unexpected workload input fields: {sorted(unexpected)}")
    policy = parameters.get("witness_policy", "any_rank")
    if policy not in ("any_rank", "all_ranks"):
        raise BoxError("invalid_request", "witness_policy must be any_rank or all_ranks")
    raw_observe = parameters.get("observe_targets", ())
    if isinstance(raw_observe, (str, bytes)) or not isinstance(raw_observe, (list, tuple)):
        raise BoxError("invalid_request", "observe_targets must be a list of strings")
    observe_targets = tuple(dict.fromkeys(identifier(item) for item in raw_observe))
    options: dict[str, Any] = {
        "observe_targets": observe_targets,
        "witness_policy": policy,
    }
    if name == "video_sync":
        prompt = parameters.get("prompt")
        raw_fields = parameters.get("fields", {})
        if not isinstance(raw_fields, dict):
            raise BoxError("invalid_request", "fields must be an object")
        merged_fields = dict(raw_fields)
        if prompt is not None:
            if not isinstance(prompt, str) or not prompt:
                raise BoxError("invalid_request", "prompt must be a non-empty string")
            merged_fields["prompt"] = prompt
        if not isinstance(merged_fields.get("prompt"), str) or not merged_fields["prompt"]:
            raise BoxError("invalid_request", "video_sync requires a non-empty prompt")
        artifact_path = parameters.get("artifact_path")
        if artifact_path is not None and (
            not isinstance(artifact_path, str) or not artifact_path.strip()
        ):
            raise BoxError("invalid_request", "artifact_path must be a non-empty string")
        options["fields"] = merged_fields
        options["artifact_path"] = artifact_path
    return name, options
