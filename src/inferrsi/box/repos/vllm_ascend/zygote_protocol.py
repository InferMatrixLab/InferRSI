"""Pure-stdlib protocol, layered preload policy, and fail-closed router for Ascend Zygote.

Contains zero dynamic imports so Harness/Apps/Box callers can import routing,
policy, and AF_UNIX RPC helpers cleanly under the repository static import gate.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Keep worker modules (e.g. ``vllm_ascend.worker.worker``) out of the API-server
# Zygote base preload: importing ``vllm_ascend.worker.worker`` transitively loads
# ``vllm_ascend.ops.*``, ``vllm_ascend.attention.*``, and ``vllm_ascend.quantization.*``
# into ``preloaded_modules``/``preloaded_files`` (forcing unexpected cold fallbacks on
# hot-zone edits), while Box spawns fresh workers via ``VLLM_WORKER_MULTIPROC_METHOD=spawn``.
DEFAULT_FROZEN_BASE_MODULES: tuple[str, ...] = (
    "torch",
    "torch_npu",
    "vllm",
    "vllm.entrypoints.cli.main",
    "vllm.entrypoints.cli.serve",
    "vllm.entrypoints.openai.api_server",
    "vllm.v1.engine.async_llm",
    "vllm.v1.engine.core",
    "vllm.v1.executor.multiproc_executor",
    "vllm_ascend",
    "vllm_ascend.platform",
)

DEFAULT_HOT_ZONE_PREFIXES: tuple[str, ...] = (
    "vllm_ascend.models.",
    "vllm_ascend.ops.",
    "vllm_ascend.attention.",
    "vllm_ascend.quantization.",
)

MAX_RPC_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class ZygotePreloadPolicy:
    """Layered pre-import policy separating frozen base from candidate hot zones."""

    base_modules: tuple[str, ...] = DEFAULT_FROZEN_BASE_MODULES
    excluded_prefixes: tuple[str, ...] = DEFAULT_HOT_ZONE_PREFIXES
    enable_forksafe_npu: bool = True

    def is_excluded(self, module_name: str) -> bool:
        for prefix in self.excluded_prefixes:
            normalized = prefix.rstrip(".")
            if module_name == normalized or module_name.startswith(normalized + "."):
                return True
        return False

    def validate(self) -> None:
        for mod in self.base_modules:
            if not isinstance(mod, str) or not mod.strip():
                raise ValueError(f"invalid base module name: {mod!r}")
            if self.is_excluded(mod):
                raise ValueError(
                    f"base module {mod!r} conflicts with excluded hot-zone prefixes"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_modules": list(self.base_modules),
            "excluded_prefixes": list(self.excluded_prefixes),
            "enable_forksafe_npu": self.enable_forksafe_npu,
        }


@dataclass(frozen=True)
class RouteDecision:
    """Structured fail-closed launch routing decision."""

    mode: str  # "zygote" | "cold"
    reason: str
    overlap_files: tuple[str, ...] = ()
    overlap_modules: tuple[str, ...] = ()
    unidentifiable_files: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "reason": self.reason,
            "overlap_files": list(self.overlap_files),
            "overlap_modules": list(self.overlap_modules),
            "unidentifiable_files": list(self.unidentifiable_files),
        }


def _canonical_path(raw: str | os.PathLike[str], base: Path | None = None) -> Path | None:
    if not isinstance(raw, (str, os.PathLike)):
        return None
    text = os.fspath(raw)
    if not isinstance(text, str) or not text or "\x00" in text:
        return None
    candidate = Path(text)
    if not candidate.is_absolute():
        if base is None:
            return None
        candidate = base / candidate
    try:
        return candidate.resolve(strict=True)
    except OSError:
        return None


def _infer_dotted_modules(rel_path: Path) -> tuple[str, ...]:
    """Infer candidate dotted module names from a relative Python file path."""
    if rel_path.suffix != ".py":
        return ()
    parts = list(rel_path.with_suffix("").parts)
    if not parts:
        return ()
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return ()
    candidates: list[str] = []
    # Match both direct package layout (pkg/mod.py) and src layout (src/pkg/mod.py).
    for start in range(len(parts)):
        slice_parts = parts[start:]
        if all(part.isidentifier() for part in slice_parts):
            candidates.append(".".join(slice_parts))
        if start == 0 and parts[0] not in ("src", "lib", "python"):
            break
    return tuple(dict.fromkeys(candidates))


def snapshot_loaded_modules() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Capture canonical resolved files and module names currently in ``sys.modules``."""
    files: set[str] = set()
    names: set[str] = set()
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        names.add(name)
        mod_file = getattr(mod, "__file__", None)
        if isinstance(mod_file, str) and mod_file:
            resolved = _canonical_path(mod_file)
            if resolved is not None:
                files.add(str(resolved))
    return tuple(sorted(files)), tuple(sorted(names))


def decide_launch_route(
    changed_files: Sequence[str | os.PathLike[str]] | None,
    preloaded_files: Collection[str],
    *,
    preloaded_modules: Collection[str] = (),
    changed_modules: Sequence[str] | None = None,
    parent_root: Path | None = None,
    candidate_root: Path | None = None,
    cold_only_files: Collection[str] = (),
    zygote_healthy: bool = True,
    fenced: bool = False,
) -> RouteDecision:
    """Fail-closed router deciding ``zygote`` vs ``cold`` without ``importlib.reload``.

    Rules:
    - Unhealthy/fenced Zygote -> ``cold``.
    - ``changed_files is None`` (unknown changes) -> ``cold``. Pass an explicit
      empty sequence ``()`` for a verified zero-edit parent launch.
    - Any unresolvable / missing / relative-without-root path in
      ``changed_files`` -> ``cold`` (``unidentifiable_changed_files``).
    - Direct path intersection, worktree-mapped ``parent_root`` intersection, or
      inferred/explicit module intersection with ``preloaded_files`` /
      ``preloaded_modules`` -> ``cold``.
    """
    if fenced or not zygote_healthy:
        return RouteDecision(
            mode="cold",
            reason="zygote_fenced" if fenced else "zygote_unavailable",
        )
    if changed_files is None:
        return RouteDecision(mode="cold", reason="changed_files_unspecified")

    resolved_parent: Path | None = None
    if parent_root is not None:
        resolved_parent = _canonical_path(parent_root)
        if resolved_parent is None:
            return RouteDecision(
                mode="cold",
                reason="unidentifiable_parent_root",
                unidentifiable_files=(str(parent_root),),
            )

    resolved_candidate: Path | None = None
    if candidate_root is not None:
        resolved_candidate = _canonical_path(candidate_root)
        if resolved_candidate is None:
            return RouteDecision(
                mode="cold",
                reason="unidentifiable_candidate_root",
                unidentifiable_files=(str(candidate_root),),
            )

    preloaded_file_set = set(preloaded_files)
    preloaded_mod_set = set(preloaded_modules)
    cold_only_set = set(cold_only_files)

    overlap_files: list[str] = []
    overlap_modules: list[str] = []
    unidentifiable: list[str] = []

    if changed_modules is not None:
        for mod_name in changed_modules:
            if not isinstance(mod_name, str) or not mod_name.strip():
                unidentifiable.append(repr(mod_name))
                continue
            if mod_name in preloaded_mod_set:
                overlap_modules.append(mod_name)

    for entry in changed_files:
        resolved = _canonical_path(entry, base=resolved_candidate)
        if resolved is None:
            unidentifiable.append(str(entry))
            continue
        canon = str(resolved)
        if canon in cold_only_set:
            overlap_files.append(canon)
            continue
        if canon in preloaded_file_set:
            overlap_files.append(canon)
            continue
        if resolved_candidate is not None:
            try:
                rel = resolved.relative_to(resolved_candidate)
            except ValueError:
                rel = None
            if rel is not None:
                if resolved_parent is not None:
                    mapped = _canonical_path(resolved_parent / rel)
                    if mapped is not None and str(mapped) in preloaded_file_set:
                        overlap_files.append(canon)
                        continue
                for inferred in _infer_dotted_modules(rel):
                    if inferred in preloaded_mod_set:
                        overlap_modules.append(inferred)
                        break

    if unidentifiable:
        return RouteDecision(
            mode="cold",
            reason="unidentifiable_changed_files",
            overlap_files=tuple(sorted(set(overlap_files))),
            overlap_modules=tuple(sorted(set(overlap_modules))),
            unidentifiable_files=tuple(unidentifiable),
        )
    if overlap_files:
        return RouteDecision(
            mode="cold",
            reason="preloaded_file_overlap",
            overlap_files=tuple(sorted(set(overlap_files))),
            overlap_modules=tuple(sorted(set(overlap_modules))),
        )
    if overlap_modules:
        return RouteDecision(
            mode="cold",
            reason="preloaded_module_overlap",
            overlap_modules=tuple(sorted(set(overlap_modules))),
        )
    return RouteDecision(mode="zygote", reason="disjoint_from_preloaded")


def send_frame(conn: socket.socket, payload: Mapping[str, Any]) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_RPC_BYTES:
        raise ValueError("Zygote RPC payload exceeds limit")
    conn.sendall(struct.pack("!I", len(raw)) + raw)


def recv_frame(conn: socket.socket) -> dict[str, Any]:
    hdr = b""
    while len(hdr) < 4:
        chunk = conn.recv(4 - len(hdr))
        if not chunk:
            raise EOFError("Zygote connection closed while reading frame header")
        hdr += chunk
    (length,) = struct.unpack("!I", hdr)
    if length <= 0 or length > MAX_RPC_BYTES:
        raise ValueError(f"Invalid Zygote RPC frame length: {length}")
    buf = bytearray()
    while len(buf) < length:
        chunk = conn.recv(min(65536, length - len(buf)))
        if not chunk:
            raise EOFError("Zygote connection closed while reading frame body")
        buf.extend(chunk)
    parsed = json.loads(bytes(buf).decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Zygote RPC frame must decode to a JSON object")
    return parsed


def zygote_rpc(
    sock_path: str | os.PathLike[str],
    request: Mapping[str, Any],
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Send one framed JSON RPC to an ``AscendZygoteServer`` and return its reply."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout_s)
        conn.connect(os.fspath(sock_path))
        send_frame(conn, request)
        return recv_frame(conn)
