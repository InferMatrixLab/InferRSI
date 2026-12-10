"""Forksafe NPU guards for opt-in Ascend Zygote pre-importing.

Keeps ``torch.npu.is_initialized() == False`` while pre-importing heavy Python,
PyTorch, vLLM, and vLLM-Ascend foundation modules in a Zygote parent process so
subsequent ``os.fork()`` calls create clean child processes without duplicating
CANN/ACL contexts or triggering ``torch_npu`` bad-fork failures.

Design notes:
- All engine imports (``torch``) are lazy and loaded only inside functions so
  importing this module on CPU hosts pulls zero accelerator dependencies.
- Device properties are probed once inside an isolated short-lived subprocess
  (or via an injectable probe callback in tests) and served only while
  ``not torch.npu.is_initialized()``.
- Once a forked worker initializes NPU (or calls ``uninstall()``), every guarded
  entrypoint transparently forwards to the original ``torch.npu`` function.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

_PROBE_SCRIPT = """
import json, torch
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
count = int(torch.npu.device_count())
props = []
for idx in range(count):
    prop = torch.npu.get_device_properties(idx)
    item = {}
    for attr in dir(prop):
        if attr.startswith("_"):
            continue
        try:
            val = getattr(prop, attr)
        except Exception:
            continue
        if isinstance(val, (int, float, str, bool)):
            item[attr] = val
        elif attr == "uuid":
            item[attr] = str(val)
    item["device_name"] = str(torch.npu.get_device_name(idx))
    props.append(item)
print(json.dumps({"count": count, "props": props}))
""".strip()


class ProbedNpuProperties(SimpleNamespace):
    """Lightweight stand-in for ``_NPUDeviceProperties`` before NPU init."""

    def __repr__(self) -> str:
        return f"ProbedNpuProperties({self.__dict__!r})"


@dataclass(frozen=True)
class NpuProbeResult:
    """Device facts gathered by an isolated probe subprocess."""

    count: int
    props: tuple[dict[str, Any], ...]

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> NpuProbeResult:
        raw_count = data.get("count", 0)
        if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 0:
            raise ValueError(f"invalid probed NPU device count: {raw_count!r}")
        raw_props = data.get("props", ())
        if not isinstance(raw_props, (list, tuple)):
            raise ValueError("probed NPU props must be a sequence")
        cleaned: list[dict[str, Any]] = []
        for entry in raw_props:
            if not isinstance(entry, Mapping):
                raise ValueError("each probed NPU property entry must be a mapping")
            cleaned.append(dict(entry))
        return cls(count=raw_count, props=tuple(cleaned))


@dataclass
class ForksafeGuardHandle:
    """Tracks installed forksafe guards and allows deterministic restoration."""

    installed: bool
    reason: str
    count: int = 0
    device_0_name: str | None = None
    cube_core_num: int | None = None
    vector_core_num: int | None = None
    counts: dict[str, int] = field(
        default_factory=lambda: {
            "device_count": 0,
            "current_device": 0,
            "get_device_properties": 0,
            "get_device_name": 0,
            "fallback": 0,
        }
    )
    _targets: tuple[Any, ...] = field(default=(), repr=False)

    def uninstall(self) -> None:
        """Restore original ``torch.npu`` callables if patched by this handle."""
        if not self.installed:
            return
        for mod in self._targets:
            for attr in (
                "device_count",
                "current_device",
                "get_device_properties",
                "get_device_name",
            ):
                fn = getattr(mod, attr, None)
                if (
                    fn is not None
                    and getattr(fn, "_inferrsi_forksafe", False)
                    and hasattr(fn, "__wrapped__")
                ):
                    setattr(mod, attr, fn.__wrapped__)
            utils_mod = getattr(mod, "utils", None)
            if utils_mod is not None:
                fn = getattr(utils_mod, "current_device", None)
                if (
                    fn is not None
                    and getattr(fn, "_inferrsi_forksafe", False)
                    and hasattr(fn, "__wrapped__")
                ):
                    utils_mod.current_device = fn.__wrapped__
        self.installed = False

    def summary(self) -> dict[str, Any]:
        return {
            "installed": self.installed,
            "reason": self.reason,
            "count": self.count,
            "device_0_name": self.device_0_name,
            "cube_core_num": self.cube_core_num,
            "vector_core_num": self.vector_core_num,
            "guard_counts": dict(self.counts),
        }


def probe_npu_properties(
    env: Mapping[str, str] | None = None,
    *,
    timeout_s: float = 45.0,
    python_executable: str | None = None,
) -> NpuProbeResult:
    """Probe visible NPU device properties in an isolated short-lived subprocess."""
    run_env = dict(os.environ if env is None else env)
    run_env.setdefault("OMP_NUM_THREADS", "1")
    run_env.setdefault("OPENBLAS_NUM_THREADS", "1")
    proc = subprocess.run(
        [python_executable or sys.executable, "-c", _PROBE_SCRIPT],
        env=run_env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                continue
            if isinstance(parsed, dict) and "count" in parsed and "props" in parsed:
                return NpuProbeResult.from_mapping(parsed)
    raise RuntimeError(
        "Failed to parse NPU property probe JSON from helper subprocess"
    )


def _resolve_device_index(device: Any, count: int) -> int | None:
    if device is None or device == "npu":
        return 0 if count > 0 else None
    if isinstance(device, int) and not isinstance(device, bool):
        return device if 0 <= device < count else None
    if isinstance(device, str):
        if device.startswith("npu:") and device.count(":") == 1:
            suffix = device.split(":", 1)[1]
            if suffix.isdigit():
                idx = int(suffix)
                return idx if 0 <= idx < count else None
        return None
    if getattr(device, "type", None) in ("npu", "privateuseone"):
        idx = 0 if device.index is None else int(device.index)
        return idx if 0 <= idx < count else None
    return None


def _load_npu_modules() -> tuple[Any, Any]:
    import torch

    npu_mod = getattr(torch, "npu", None)
    torch_npu_mod = sys.modules.get("torch_npu")
    if npu_mod is None:
        raise RuntimeError("torch.npu is unavailable; cannot install forksafe NPU guards")
    return npu_mod, torch_npu_mod


def is_npu_initialized(npu_module: Any = None) -> bool:
    """Return True if the NPU runtime reports initialized; False if unavailable."""
    if npu_module is None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return False
        npu_module = getattr(torch_mod, "npu", None)
        if npu_module is None:
            return False
    check = getattr(npu_module, "is_initialized", None)
    return bool(check()) if callable(check) else False


def assert_npu_uninitialized(context: str = "", *, npu_module: Any = None) -> None:
    """Fail closed if CANN/NPU context was initialized in a Zygote parent."""
    if is_npu_initialized(npu_module):
        suffix = f" ({context})" if context else ""
        raise RuntimeError(f"NPU runtime initialized before fork{suffix}")


def install_forksafe_npu_guards(
    probed: NpuProbeResult | Mapping[str, Any] | None = None,
    *,
    probe_fn: Callable[[], NpuProbeResult | Mapping[str, Any]] | None = None,
    npu_module: Any = None,
    torch_npu_module: Any = None,
) -> ForksafeGuardHandle:
    """Install forksafe guards on ``torch.npu`` before heavy Zygote pre-imports."""
    os.environ["PYTORCH_HAL_BASED_NPU_CHECK"] = "1"

    if probed is None:
        raw = probe_fn() if probe_fn is not None else probe_npu_properties()
    else:
        raw = probed
    result = raw if isinstance(raw, NpuProbeResult) else NpuProbeResult.from_mapping(raw)

    if npu_module is None:
        npu_module, torch_npu_module = _load_npu_modules()

    assert_npu_uninitialized("before install_forksafe_npu_guards", npu_module=npu_module)

    prop_objs = tuple(ProbedNpuProperties(**item) for item in result.props)
    if result.count <= 0 or not prop_objs:
        return ForksafeGuardHandle(
            installed=False,
            reason="no_visible_npu_devices",
            count=result.count,
        )

    targets: list[Any] = [npu_module]
    alt_npu = getattr(torch_npu_module, "npu", None) if torch_npu_module is not None else None
    if alt_npu is not None and alt_npu is not npu_module:
        targets.append(alt_npu)

    orig_count = getattr(npu_module, "device_count", None)
    orig_cur = npu_module.current_device
    orig_props = npu_module.get_device_properties
    orig_name = npu_module.get_device_name
    if getattr(orig_cur, "_inferrsi_forksafe", False):
        return ForksafeGuardHandle(
            installed=False,
            reason="already_installed",
            count=result.count,
            device_0_name=str(result.props[0].get("device_name", "")),
        )

    handle = ForksafeGuardHandle(
        installed=True,
        reason="installed",
        count=result.count,
        device_0_name=str(result.props[0].get("device_name", "")),
        cube_core_num=result.props[0].get("cube_core_num"),
        vector_core_num=result.props[0].get("vector_core_num"),
        _targets=tuple(targets),
    )
    counts = handle.counts

    if callable(orig_count):

        @functools.wraps(orig_count)
        def safe_device_count() -> int:
            if not is_npu_initialized(npu_module):
                counts["device_count"] += 1
                return result.count
            return int(orig_count())

        safe_device_count._inferrsi_forksafe = True  # type: ignore[attr-defined]
    else:
        safe_device_count = None

    @functools.wraps(orig_cur)
    def safe_current_device() -> int:
        if not is_npu_initialized(npu_module):
            counts["current_device"] += 1
            return 0
        return int(orig_cur())

    @functools.wraps(orig_props)
    def safe_get_device_properties(device: Any = None) -> Any:
        if not is_npu_initialized(npu_module):
            idx = _resolve_device_index(device, len(prop_objs))
            if idx is not None:
                counts["get_device_properties"] += 1
                return prop_objs[idx]
            counts["fallback"] += 1
        return orig_props(device)

    @functools.wraps(orig_name)
    def safe_get_device_name(device: Any = None) -> str:
        if not is_npu_initialized(npu_module):
            idx = _resolve_device_index(device, len(prop_objs))
            if idx is not None:
                counts["get_device_name"] += 1
                return str(getattr(prop_objs[idx], "device_name", ""))
            counts["fallback"] += 1
        return str(orig_name(device))

    for fn in (safe_current_device, safe_get_device_properties, safe_get_device_name):
        fn._inferrsi_forksafe = True  # type: ignore[attr-defined]

    for mod in targets:
        if safe_device_count is not None and hasattr(mod, "device_count"):
            mod.device_count = safe_device_count
        mod.current_device = safe_current_device
        mod.get_device_properties = safe_get_device_properties
        mod.get_device_name = safe_get_device_name
        utils_mod = getattr(mod, "utils", None)
        if utils_mod is not None and hasattr(utils_mod, "current_device"):
            utils_mod.current_device = safe_current_device

    return handle
