"""Shared vLLM configuration, module policy, and workload parsing."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _metadata_version
from pathlib import Path
from typing import Any

from ...protocol import BoxError, Command, fields, identifier

DEFAULT_MODULE_PREFIXES = ("vllm.",)
DEFAULT_DISTRIBUTIONS = ("vllm", "torch")
WORKLOADS = ("generate", "tokenize")
_DEFAULT_SAMPLING_PARAMS = {"temperature": 0.0, "max_tokens": 16}


def _read_version(distribution: str, reader: Callable[[str], str]) -> str | None:
    try:
        return reader(distribution)
    except PackageNotFoundError:
        return None


def _normalize_optional_tuple(
    value: tuple[str, ...] | list[str] | None,
    *,
    field_name: str,
) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise ValueError(f"{field_name} must be a sequence of strings or None")
    items = tuple(identifier(item) for item in value)
    if not items:
        raise ValueError(f"{field_name} cannot be empty when explicitly configured")
    return items


def _normalize_optional_mapping(
    value: Mapping[str, str] | None,
    *,
    field_name: str,
) -> dict[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping or None")
    return {identifier(k): identifier(v) for k, v in value.items()}


@dataclass(frozen=True)
class VllmConfig:
    """Unified configuration for the vLLM Box adapter.

    Engine parameters pass through ``engine_args`` with single-device eager defaults.
    Policy constraints (``allowed_modules``, ``allowed_targets``, ``source_roots``,
    ``expected_versions``) are all opt-in; when omitted, the adapter records observed
    runtime metadata without blocking startup.
    """

    model: str
    engine_args: Mapping[str, Any] = field(default_factory=dict)
    default_sampling_params: Mapping[str, Any] = field(
        default_factory=lambda: dict(_DEFAULT_SAMPLING_PARAMS)
    )
    use_v2_model_runner: bool | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    module_prefixes: tuple[str, ...] = DEFAULT_MODULE_PREFIXES
    allowed_modules: tuple[str, ...] | None = None
    allowed_targets: tuple[str, ...] | None = None
    preload_modules: tuple[str, ...] = ()
    source_roots: Mapping[str, str] | None = None
    expected_versions: Mapping[str, str] | None = None
    observed_distributions: tuple[str, ...] = DEFAULT_DISTRIBUTIONS

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(self.engine_args, Mapping):
            raise ValueError("engine_args must be a mapping")
        engine_args = dict(self.engine_args)
        if "model" in engine_args and engine_args["model"] != self.model:
            raise ValueError("engine_args['model'] conflicts with config.model")
        object.__setattr__(self, "engine_args", engine_args)
        if not isinstance(self.default_sampling_params, Mapping):
            raise ValueError("default_sampling_params must be a mapping")
        object.__setattr__(self, "default_sampling_params", dict(self.default_sampling_params))
        if self.use_v2_model_runner is not None and type(self.use_v2_model_runner) is not bool:
            raise ValueError("use_v2_model_runner must be a bool or None")
        if not isinstance(self.env, Mapping):
            raise ValueError("env must be a mapping")
        object.__setattr__(
            self,
            "env",
            {identifier(k): str(v) for k, v in self.env.items()},
        )
        prefixes = _normalize_optional_tuple(self.module_prefixes, field_name="module_prefixes")
        assert prefixes is not None
        object.__setattr__(self, "module_prefixes", prefixes)
        object.__setattr__(
            self,
            "allowed_modules",
            _normalize_optional_tuple(self.allowed_modules, field_name="allowed_modules"),
        )
        object.__setattr__(
            self,
            "allowed_targets",
            _normalize_optional_tuple(self.allowed_targets, field_name="allowed_targets"),
        )
        if isinstance(self.preload_modules, (str, bytes)) or not isinstance(
            self.preload_modules, (tuple, list)
        ):
            raise ValueError("preload_modules must be a sequence of module names")
        object.__setattr__(
            self,
            "preload_modules",
            tuple(identifier(item) for item in self.preload_modules),
        )
        object.__setattr__(
            self,
            "source_roots",
            _normalize_optional_mapping(self.source_roots, field_name="source_roots"),
        )
        object.__setattr__(
            self,
            "expected_versions",
            _normalize_optional_mapping(self.expected_versions, field_name="expected_versions"),
        )
        if isinstance(self.observed_distributions, (str, bytes)) or not isinstance(
            self.observed_distributions, (tuple, list)
        ):
            raise ValueError("observed_distributions must be a sequence of distribution names")
        object.__setattr__(
            self,
            "observed_distributions",
            tuple(identifier(item) for item in self.observed_distributions),
        )

    def effective_engine_args(self) -> dict[str, Any]:
        """Merge caller overrides over single-device eager defaults."""
        merged: dict[str, Any] = {
            "model": self.model,
            "enforce_eager": True,
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "data_parallel_size": 1,
            "enable_expert_parallel": False,
            "distributed_executor_backend": "mp",
            "enable_prefix_caching": True,
            "disable_log_stats": True,
        }
        merged.update(self.engine_args)
        merged["model"] = self.model
        if merged.get("enforce_eager", True):
            merged.setdefault("compilation_config", {"mode": 0, "cudagraph_mode": "NONE"})
        return merged

    def effective_env(self) -> dict[str, str]:
        """Environment overrides applied before creating the engine."""
        values = {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
        if self.use_v2_model_runner is not None:
            values["VLLM_USE_V2_MODEL_RUNNER"] = "1" if self.use_v2_model_runner else "0"
        values.update(self.env)
        return values

    @property
    def prefix_caching_enabled(self) -> bool:
        return bool(self.effective_engine_args().get("enable_prefix_caching", True))

    @property
    def reset_items(self) -> tuple[str, ...]:
        return ("requests", "prefix_cache") if self.prefix_caching_enabled else ("requests",)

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
        """Return False when allowed_targets is fully qualified and never names module_name."""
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
        """Record observed distribution versions and enforce expected_versions when opted in."""
        distributions = sorted(
            set(self.observed_distributions) | set((self.expected_versions or {}).keys())
        )
        observed = {dist: _read_version(dist, version_reader) for dist in distributions}
        if self.expected_versions is not None:
            for dist, expected in self.expected_versions.items():
                actual = observed.get(dist)
                if actual != expected:
                    raise BoxError(
                        "restart_required",
                        f"distribution {dist!r} version {actual!r} "
                        f"differs from expected {expected!r}",
                    )
        return observed

    def check_source_roots(self, modules_map: Mapping[str, Any]) -> dict[str, str | None]:
        """Record observed package paths and enforce source_roots when opted in."""
        packages = sorted(
            {prefix.split(".", 1)[0] for prefix in self.module_prefixes}
            | set(self.source_roots or {})
        )
        observed: dict[str, str | None] = {}
        for package in packages:
            module = modules_map.get(package)
            file_attr = getattr(module, "__file__", None) if module is not None else None
            if isinstance(file_attr, str) and file_attr:
                try:
                    resolved = Path(file_attr).resolve(strict=True)
                    root = resolved.parent if resolved.name == "__init__.py" else resolved
                    observed[package] = str(root)
                except OSError:
                    observed[package] = None
            else:
                observed[package] = None
        if self.source_roots is not None:
            for package, expected_root in self.source_roots.items():
                module = modules_map.get(package)
                file_attr = getattr(module, "__file__", None) if module is not None else None
                if not isinstance(file_attr, str) or not file_attr:
                    raise BoxError(
                        "binding_mismatch",
                        f"package {package!r} is not loaded from a file path",
                    )
                try:
                    expected = Path(expected_root).resolve(strict=True)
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
            "default_sampling_params": dict(self.default_sampling_params),
            "use_v2_model_runner": self.use_v2_model_runner,
            "env": dict(self.env),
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
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VllmConfig:
        if not isinstance(data, Mapping):
            raise BoxError("invalid_request", "config payload must be an object")
        try:
            default_sampling = data.get("default_sampling_params")
            return cls(
                model=data["model"],
                engine_args=data.get("engine_args") or {},
                default_sampling_params=(
                    default_sampling
                    if default_sampling is not None
                    else dict(_DEFAULT_SAMPLING_PARAMS)
                ),
                use_v2_model_runner=data.get("use_v2_model_runner"),
                env=data.get("env") or {},
                module_prefixes=tuple(data.get("module_prefixes") or cls.module_prefixes),
                allowed_modules=(
                    tuple(data["allowed_modules"])
                    if data.get("allowed_modules") is not None
                    else None
                ),
                allowed_targets=(
                    tuple(data["allowed_targets"])
                    if data.get("allowed_targets") is not None
                    else None
                ),
                preload_modules=tuple(data.get("preload_modules") or ()),
                source_roots=data.get("source_roots"),
                expected_versions=data.get("expected_versions"),
                observed_distributions=tuple(
                    data.get("observed_distributions") or cls.observed_distributions
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BoxError("invalid_request", f"invalid VllmConfig: {exc}") from exc


def parse_qualified_target(spec: object) -> tuple[str, str]:
    """Validate and split a ``<module>:<target>`` target specifier."""
    text = identifier(spec)
    module_name, sep, target_name = text.partition(":")
    if not sep or ":" in target_name or not module_name or not target_name:
        raise BoxError("invalid_request", f"invalid qualified target {spec!r}")
    return identifier(module_name), identifier(target_name)


def parse_workload(command: Command, *, native_http: bool = False) -> tuple[str, dict[str, Any]]:
    """Parse generic ``generate`` and ``tokenize`` check payloads."""
    payload = fields(command.payload, {"workload", "input"})
    name = identifier(payload["workload"])
    if name not in WORKLOADS:
        raise BoxError("invalid_request", f"unknown workload {name!r}")
    parameters = payload["input"]
    if not isinstance(parameters, dict):
        raise BoxError("invalid_request", "workload input must be an object")
    allowed_keys = (
        {"prompt", "prompts", "sampling_params", "observe_targets"}
        if name == "generate"
        else {"prompt", "prompts", "observe_targets"}
    )
    http_options = {}
    if native_http:
        allowed_keys.update(("concurrent", "witness_policy"))
        policy = parameters.get("witness_policy", "any_rank")
        if policy not in ("any_rank", "all_ranks"):
            raise BoxError("invalid_request", "witness_policy must be any_rank or all_ranks")
        http_options["witness_policy"] = policy
        if name == "generate":
            allowed_keys.add("stream")
        for option in ("stream", "concurrent"):
            value = parameters.get(option, False)
            if not isinstance(value, bool):
                raise BoxError("invalid_request", f"{option} must be a boolean")
            http_options[option] = value
    unexpected = set(parameters) - allowed_keys
    if unexpected:
        raise BoxError(
            "invalid_request",
            f"unexpected workload input fields: {sorted(unexpected)}",
        )
    has_prompt = "prompt" in parameters
    has_prompts = "prompts" in parameters
    if has_prompt == has_prompts:
        raise BoxError(
            "invalid_request",
            "workload input requires exactly one of prompt or prompts",
        )
    if has_prompt:
        prompt = parameters["prompt"]
        if not isinstance(prompt, str) or not prompt:
            raise BoxError("invalid_request", "prompt must be a non-empty string")
        prompts = [prompt]
        multi = False
    else:
        raw_prompts = parameters["prompts"]
        if (
            not isinstance(raw_prompts, list)
            or not raw_prompts
            or any(not isinstance(item, str) or not item for item in raw_prompts)
        ):
            raise BoxError("invalid_request", "prompts must be a non-empty list of strings")
        prompts = list(raw_prompts)
        multi = True

    sampling_params = parameters.get("sampling_params")
    if sampling_params is None:
        sampling_dict: dict[str, Any] = {}
    elif isinstance(sampling_params, dict) and all(
        isinstance(key, str) and key for key in sampling_params
    ):
        sampling_dict = dict(sampling_params)
    else:
        raise BoxError("invalid_request", "sampling_params must be an object with string keys")

    raw_observe = parameters.get("observe_targets")
    if raw_observe is None:
        observe_targets: tuple[str, ...] = ()
    elif isinstance(raw_observe, list):
        observe_targets = tuple(
            f"{mod}:{target}"
            for mod, target in (parse_qualified_target(item) for item in raw_observe)
        )
    else:
        raise BoxError("invalid_request", "observe_targets must be a list of '<module>:<target>'")

    return name, {
        "prompts": prompts,
        "multi": multi,
        "sampling_params": sampling_dict,
        "observe_targets": observe_targets,
        **http_options,
    }
