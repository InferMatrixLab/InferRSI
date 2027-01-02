# SPDX-License-Identifier: Apache-2.0
"""Iterative evaluation protocol for Qwen4-35B-A3B 1P1D Decode throughput. No device imports."""

import argparse
import ast
import difflib
import hashlib
import json
import math
import os
import re
import runpy
import statistics
import subprocess
import sys
import tempfile
import urllib.parse
from collections import Counter
from pathlib import Path

ALLOWED_SCOPE = "vllm_ascend/"
ALLOWED_SCOPE_PREFIXES = ("vllm_ascend/", "csrc/", "cmake/")
ALLOWED_SCOPE_FILES = frozenset({"CMakeLists.txt"})
NATIVE_BUILD_PREFIXES = ("csrc/", "cmake/")
NATIVE_BUILD_FILES = frozenset({"CMakeLists.txt"})
DISALLOWED_PREFIXES = (
    "csrc/build/",
    "csrc/build_cache/",
    "csrc/build_out/",
    "csrc/output/",
    "csrc/third_party/",
)
DISALLOWED_SUFFIXES = (".pyc", ".pyo", ".so", ".o", ".a", ".egg-info", ".run")
NATIVE_BUILD_FAILED_EXIT_CODE = 3
CANDIDATE_CODE_ERROR_EXIT_CODE = 3
CLEANUP_FAILURE_EXIT_CODE = 86
STATIC_FAILURE_REASONS = frozenset(
    {
        "invalid_patch_encoding",
        "patch_scope_violation",
        "patch_apply_failed",
        "patch_syntax_error",
    }
)
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SESSION_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_BUILD_INFRA_ERROR_RE = re.compile(
    r"No space left on device|Cannot find CMake executable|Permission denied|"
    r"PermissionError|FileNotFoundError|ModuleNotFoundError|ImportError|"
    r"Could not determine chip type automatically|ascendc_kernel_cmake does not exist|"
    r"Failed to locate torch path|Retrieve torch version.*failed|"
    r"No CMAKE_[A-Z0-9_]*COMPILER could be found|"
    r"The CMAKE_[A-Z0-9_]*COMPILER:|is not a full path to an existing compiler tool|"
    r"is not able to compile a simple test program|Tell CMake where to find the compiler|"
    r"CMAKE_MAKE_PROGRAM is not set|"
    r"Could not find (?:CMAKE_|Ninja|Make|Python|Torch|CANN|Ascend)|"
    r"fatal: unable to access|Could not resolve host|"
    r"No such file or directory:\s*['\"][^'\"]+['\"]|"
    r":\s*(?:cmake|ninja|make|g\+\+|gcc|clang\+\+|clang|bisheng|ccec|ld):"
    r"\s*(?:command )?not found|"
    r"MemoryError|OutOfMemoryError|Cannot allocate memory|std::bad_alloc|\bKilled\b",
    re.IGNORECASE,
)
_BUILD_CPP_OR_LINK_ERROR_RE = re.compile(
    r"(?:^|[\s'\"])(?:<vllm-ascend>/)?csrc/[^\s:]+:\d+(?::\d+)?:\s*(?:fatal\s+)?error:|"
    r"(?:undefined reference to|multiple definition of|ld(?:\.[a-z0-9_+-]+)?:\s*error:)",
    re.MULTILINE,
)
_BUILD_CMAKE_ERROR_RE = re.compile(
    r"CMake Error at (?:<vllm-ascend>/)?(CMakeLists\.txt|cmake/[^\s:]+|csrc/[^\s:]+):\d+",
    re.MULTILINE,
)
_MAX_BUILD_LOG_BYTES = 256 * 1024
_TRACKED_METRIC_KEYS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "external_prefix_cache_queries_total",
    "external_prefix_cache_hits_total",
    "spec_decode_num_drafts_total",
    "spec_decode_num_accepted_tokens_total",
    "num_preemptions_total",
)
_PREFILL_REQUIRED_METRICS = ("prompt_tokens_total", "generation_tokens_total")
_DECODE_REQUIRED_METRICS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "external_prefix_cache_hits_total",
)


class PatchScopeError(ValueError):
    pass


class PatchApplyError(ValueError):
    pass


class PatchSyntaxError(ValueError):
    pass


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_tree_hashes(root: Path, prefix: str = "") -> dict[str, str]:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected regular directory: {root}")
    hashes: dict[str, str] = {}
    for current, dirs, files in os.walk(root):
        dirs.sort()
        for name in dirs:
            if (Path(current) / name).is_symlink():
                raise ValueError(f"Symbolic link not permitted: {Path(current) / name}")
        for name in sorted(files):
            path = Path(current) / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected regular file: {path}")
            rel = path.relative_to(root).as_posix()
            key = f"{prefix}{rel}" if prefix else rel
            hashes[key] = sha_file(path)
    return hashes


def read_patch(path: Path, *, baseline_bytes: bytes | None = None) -> bytes:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Candidate must be a regular file")
    raw = path.read_bytes()
    if baseline_bytes is not None and raw == baseline_bytes:
        return b""
    try:
        patch = ast.literal_eval(raw.decode("utf-8"))
        if isinstance(patch, str) and (not patch or patch.startswith("diff --git ")):
            return patch.encode("utf-8")
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        pass
    raise ValueError("Expected a Git patch encoded as one string literal")


def candidate_failure_result(candidate: Path, reason: str) -> dict:
    return {
        "status": "candidate_failure",
        "verdict": "FAIL",
        "reason": reason,
        "candidate_sha256": sha_file(candidate),
        "eligible": False,
        "score": None,
    }


def _is_allowed_patch_path(rel: str) -> bool:
    return rel in ALLOWED_SCOPE_FILES or rel.startswith(ALLOWED_SCOPE_PREFIXES)


def _is_native_build_path(rel: str) -> bool:
    return rel in NATIVE_BUILD_FILES or rel.startswith(NATIVE_BUILD_PREFIXES)


def _has_disallowed_path(rel: str) -> bool:
    parts = Path(rel).parts
    if any(part == ".." or part.endswith(".egg-info") for part in parts):
        return True
    if any(rel.startswith(prefix) for prefix in DISALLOWED_PREFIXES):
        return True
    return rel.endswith(DISALLOWED_SUFFIXES)


def _is_native_artifact_rel(rel: str) -> bool:
    return rel.endswith(".so") or (
        "/cann_ops_custom/" in f"/{rel}" and rel.endswith((".o", ".om"))
    )


def _is_build_infrastructure_error(log_text: str) -> bool:
    return bool(_BUILD_INFRA_ERROR_RE.search(log_text))


def _is_attributable_native_build_failure(
    log_text: str, *, changed_files: tuple[str, ...] = ()
) -> bool:
    if _BUILD_INFRA_ERROR_RE.search(log_text):
        return False
    if _BUILD_CPP_OR_LINK_ERROR_RE.search(log_text):
        return True
    cmake_edited = any(
        rel == "CMakeLists.txt" or rel.startswith("cmake/") for rel in changed_files
    )
    csrc_edited = any(rel.startswith("csrc/") for rel in changed_files)
    for match in _BUILD_CMAKE_ERROR_RE.finditer(log_text):
        rel = match.group(1)
        if rel.startswith("csrc/") and (csrc_edited or not changed_files):
            return True
        if (rel == "CMakeLists.txt" or rel.startswith("cmake/")) and (
            cmake_edited or not changed_files
        ):
            return True
    return False


def _validate_built_artifacts_manifest(manifest: object, expected_digest: object) -> None:
    if (
        not isinstance(manifest, dict)
        or not manifest
        or not isinstance(expected_digest, str)
        or not _HEX64_RE.fullmatch(expected_digest)
    ):
        raise ValueError("Native AscendC C++ patch lacks verified rebuild receipt")
    normalized: dict[str, str] = {}
    for rel, digest in manifest.items():
        if (
            not isinstance(rel, str)
            or not rel.startswith(ALLOWED_SCOPE)
            or rel.startswith("/")
            or "\\" in rel
            or any(_is_skipped_build_part(part) or not part for part in Path(rel).parts)
            or not isinstance(digest, str)
            or not _HEX64_RE.fullmatch(digest)
        ):
            raise ValueError("Invalid built_artifacts manifest entry in checkout receipt")
        normalized[rel] = digest
    if not any(_is_native_artifact_rel(rel) for rel in normalized):
        raise ValueError("Native build manifest contains no compiled extension artifacts")
    recomputed = sha_bytes(
        json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    if recomputed != expected_digest:
        raise ValueError("built_artifacts_sha256 disagrees with built_artifacts manifest")


def _nonnegative(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    )


def _validate_metrics_snapshot(
    snapshot: object,
    *,
    expected_port: int | None = None,
    required_metrics: tuple[str, ...] = (),
) -> dict:
    if not isinstance(snapshot, dict):
        raise ValueError("Missing Prometheus /metrics snapshot")
    url = snapshot.get("metrics_url")
    digest = snapshot.get("metrics_sha256")
    counters = snapshot.get("counters")
    present_raw = snapshot.get("present_metrics")
    if not isinstance(url, str) or not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
        raise ValueError("Invalid /metrics snapshot URL or digest")
    parsed = urllib.parse.urlsplit(url)
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is None and parsed.scheme in {"http", "https"}:
        port = 443 if parsed.scheme == "https" else 80
    if parsed.path != "/metrics" or port is None:
        raise ValueError("Metrics snapshot URL must target /metrics with a valid port")
    if expected_port is not None and port != expected_port:
        raise ValueError("Metrics snapshot port does not match service identity role port")
    if not isinstance(counters, dict):
        raise ValueError("Missing counters in /metrics snapshot")
    if not isinstance(present_raw, list) or not all(isinstance(k, str) for k in present_raw):
        raise ValueError("Missing present_metrics list in /metrics snapshot")
    present_set = set(present_raw)
    missing = [key for key in required_metrics if key not in present_set]
    if missing:
        raise ValueError(
            "Missing required Prometheus counter(s) in /metrics snapshot: "
            + ", ".join(f"vllm:{k}" for k in missing)
        )
    out: dict[str, float] = {}
    for key in _TRACKED_METRIC_KEYS:
        val = counters.get(key)
        if not _nonnegative(val):
            raise ValueError(f"Invalid counter {key} in /metrics snapshot")
        out[key] = float(val)
    return {
        "metrics_url": url,
        "metrics_sha256": digest,
        "counters": out,
        "present_metrics": sorted(present_set),
    }


def _recompute_and_verify_pd_metrics(
    pd_metrics: object,
    *,
    records: list[dict],
    min_external_kv_hit_ratio: float,
    prefill_port: int | None = None,
    decode_port: int | None = None,
) -> dict:
    if not isinstance(pd_metrics, dict):
        raise ValueError("Missing pd_metrics evidence")
    prefill = pd_metrics.get("prefill")
    decode = pd_metrics.get("decode")
    if not isinstance(prefill, dict) or not isinstance(decode, dict):
        raise ValueError("Missing prefill/decode sections in pd_metrics")
    p_before = _validate_metrics_snapshot(
        prefill.get("before"),
        expected_port=prefill_port,
        required_metrics=_PREFILL_REQUIRED_METRICS,
    )
    p_after = _validate_metrics_snapshot(
        prefill.get("after"),
        expected_port=prefill_port,
        required_metrics=_PREFILL_REQUIRED_METRICS,
    )
    d_before = _validate_metrics_snapshot(
        decode.get("before"),
        expected_port=decode_port,
        required_metrics=_DECODE_REQUIRED_METRICS,
    )
    d_after = _validate_metrics_snapshot(
        decode.get("after"),
        expected_port=decode_port,
        required_metrics=_DECODE_REQUIRED_METRICS,
    )

    def _delta(before: dict, after: dict, key: str) -> float:
        diff = after["counters"][key] - before["counters"][key]
        if diff < -1e-6:
            raise ValueError(f"Negative /metrics delta for {key}")
        return max(0.0, diff)

    def _optional_decode_delta(key: str) -> float | None:
        if key not in d_before["present_metrics"] or key not in d_after["present_metrics"]:
            return None
        return _delta(d_before, d_after, key)

    p_prompt = _delta(p_before, p_after, "prompt_tokens_total")
    p_gen = _delta(p_before, p_after, "generation_tokens_total")
    d_prompt = _delta(d_before, d_after, "prompt_tokens_total")
    d_gen = _delta(d_before, d_after, "generation_tokens_total")
    d_ext_hits = _delta(d_before, d_after, "external_prefix_cache_hits_total")
    d_ext_queries = _optional_decode_delta("external_prefix_cache_queries_total")
    d_drafts = _optional_decode_delta("spec_decode_num_drafts_total")
    d_accepted = _optional_decode_delta("spec_decode_num_accepted_tokens_total")
    d_preempt = _optional_decode_delta("num_preemptions_total")

    total_in = sum(int(r["usage"]["prompt_tokens"]) for r in records)
    total_out = sum(int(r["usage"]["completion_tokens"]) for r in records)
    n_reqs = len(records)

    if p_prompt < max(1.0, 0.90 * total_in - n_reqs):
        raise ValueError("1P1D diagnostic Prefill prompt_tokens delta below expected floor")
    if p_gen > n_reqs * 4:
        raise ValueError("1P1D diagnostic Prefill generation_tokens delta exceeds handoff limit")
    if d_gen < max(1.0, 0.95 * total_out):
        raise ValueError("1P1D diagnostic Decode generation_tokens delta below expected floor")
    if d_prompt < max(1.0, 0.90 * total_in):
        raise ValueError("1P1D diagnostic Decode prompt_tokens delta below expected floor")
    ext_hit_ratio = d_ext_hits / max(1.0, d_prompt)
    if ext_hit_ratio < min_external_kv_hit_ratio:
        raise ValueError("1P1D diagnostic Decode external KV hit ratio below threshold")

    return {
        "prefill_prompt_tokens": p_prompt,
        "prefill_generation_tokens": p_gen,
        "decode_prompt_tokens": d_prompt,
        "decode_generation_tokens": d_gen,
        "decode_external_kv_hits": d_ext_hits,
        "decode_external_kv_queries": d_ext_queries,
        "external_kv_hit_ratio": ext_hit_ratio,
        "decode_mtp_accepted_per_draft": (
            d_accepted / d_drafts
            if d_drafts is not None and d_drafts > 0 and d_accepted is not None
            else None
        ),
        "decode_preemptions": d_preempt,
    }


def _extract_build_diagnostic(log_text: str) -> str:
    lines = [line.strip() for line in log_text.splitlines() if line.strip()]
    error_lines = [
        line
        for line in lines
        if re.search(
            r"\berror:|\bfatal error:|CMake Error|undefined reference|FAILED:|"
            r"CalledProcessError|RuntimeError|SyntaxError",
            line,
            re.IGNORECASE,
        )
    ]
    selected = error_lines[-6:] if error_lines else lines[-6:]
    summary = " | ".join(selected) if selected else "Native AscendC C++ build failed"
    return summary[:512]


def checkout_and_patch(repo: Path, commit: str, patch: bytes, engine: Path) -> tuple[str, str]:
    if not _GIT_SHA_RE.fullmatch(commit):
        raise ValueError("Invalid pinned commit SHA")
    clone = subprocess.run(
        ["git", "clone", "-q", "--shared", "--no-checkout", "--", str(repo), str(engine)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if clone.returncode != 0:
        raise RuntimeError(f"git clone failed: {clone.stderr.strip()}")

    def git(*args: str, data: bytes | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=engine,
            input=data,
            capture_output=True,
            timeout=120,
            check=False,
        )

    co = git("checkout", "--quiet", "--detach", commit)
    if co.returncode != 0:
        raise RuntimeError(f"git checkout failed: {co.stderr.decode('utf-8', 'replace').strip()}")

    if patch:
        applied = git("apply", "--index", "--whitespace=nowarn", "-", data=patch)
        if applied.returncode != 0:
            detail = applied.stderr.decode("utf-8", "replace").strip()
            raise PatchApplyError(f"git apply failed: {detail}")
        raw_names = git("diff", "--cached", "--no-renames", "--name-only", "-z")
        if raw_names.returncode != 0:
            raise RuntimeError("git diff --cached failed")
        names = [os.fsdecode(item) for item in raw_names.stdout.split(b"\0") if item]
        if not names:
            raise PatchApplyError("Non-empty patch produced no staged file changes")
        for rel in names:
            if not _is_allowed_patch_path(rel) or _has_disallowed_path(rel):
                raise PatchScopeError(
                    "Patch modifies path outside allowed scope "
                    f"(vllm_ascend/, csrc/, cmake/, CMakeLists.txt): {rel}"
                )
        staged = git("diff", "--cached", "--no-renames", "--raw", "-z")
        if staged.returncode != 0:
            raise RuntimeError("git diff --cached --raw failed")
        tokens = staged.stdout.split(b"\0")
        idx = 0
        while idx + 1 < len(tokens):
            meta = os.fsdecode(tokens[idx])
            rel = os.fsdecode(tokens[idx + 1])
            idx += 2
            if not meta.startswith(":"):
                continue
            fields = meta[1:].split()
            if len(fields) >= 2 and ("120000" in fields[:2] or "160000" in fields[:2]):
                raise PatchScopeError(f"Symlinks and submodules are not permitted: {rel}")
        for rel in names:
            target = engine / rel
            if target.is_symlink():
                raise PatchScopeError(f"Symlinks are not permitted: {rel}")
            if target.is_file() and rel.endswith(".py"):
                try:
                    ast.parse(target.read_bytes(), filename=rel)
                except (SyntaxError, ValueError) as exc:
                    raise PatchSyntaxError(f"Python syntax error in {rel}: {exc}") from exc

    tree_proc = git("write-tree")
    status_proc = git("status", "--short")
    if tree_proc.returncode != 0 or status_proc.returncode != 0:
        raise RuntimeError("Failed to read git checkout state")
    tree = tree_proc.stdout.decode("utf-8").strip()
    status = status_proc.stdout.decode("utf-8").strip()
    if not _GIT_SHA_RE.fullmatch(tree):
        raise RuntimeError("Unexpected git write-tree output")
    if bool(patch) != bool(status):
        raise PatchApplyError("Checkout dirty status disagrees with submitted patch")
    return tree, status


def _is_skipped_build_part(part: str) -> bool:
    return part in {"..", "__pycache__"} or part.endswith((".pyc", ".pyo", ".egg-info"))


def _resolve_in_scope_build_file(entry: Path, scope_root: Path, rel: str) -> Path:
    if entry.is_symlink():
        try:
            target = entry.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Dangling symlink in staged prebuilt artifact: {rel}") from exc
        if not target.is_relative_to(scope_root) or not target.is_file():
            raise ValueError(f"Out-of-scope symlink in staged prebuilt artifact: {rel}")
        return target
    if not entry.is_file():
        raise ValueError(f"Unsupported staged prebuilt artifact entry: {rel}")
    return entry


def _session_attestation_digest(
    launch_session_id: str,
    prefill_pid: int,
    decode_pid: int,
    proxy_pid: int,
    proxy_port: int,
    prefill_port: int,
    decode_port: int,
    challenge: str,
) -> str:
    return sha_bytes(
        (
            f"{launch_session_id}:{prefill_pid}:{decode_pid}:{proxy_pid}:"
            f"{proxy_port}:{prefill_port}:{decode_port}:{challenge}"
        ).encode("utf-8")
    )


def _validate_session_attestation(
    record: object,
    *,
    expected_session_id: str | None = None,
    expected_pids: dict[str, int] | None = None,
    expected_ports: dict[str, int] | None = None,
    not_before_utc: str | None = None,
) -> dict:
    if not isinstance(record, dict):
        raise ValueError("Missing live 1P1D launch session attestation record")
    if record.get("all_alive") is not True:
        raise ValueError("Launch session attestation reports not all 1P1D processes are alive")
    session_id = record.get("launch_session_id")
    if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
        raise ValueError("Session attestation missing valid launch_session_id")
    pids = record.get("launch_pids")
    if not isinstance(pids, dict):
        raise ValueError("Session attestation missing launch_pids")
    validated_pids: dict[str, int] = {}
    for role in ("prefill", "decode", "proxy"):
        pid = pids.get(role)
        if type(pid) is not int or pid <= 0:
            raise ValueError(f"Session attestation missing positive {role} pid")
        validated_pids[role] = pid
    ports: dict[str, int] = {}
    for key in ("proxy_port", "prefill_port", "decode_port"):
        port = record.get(key)
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"Session attestation missing valid {key}")
        ports[key] = port
    challenge = record.get("challenge")
    if (
        not isinstance(challenge, str)
        or not 8 <= len(challenge) <= 128
        or any(ch.isspace() for ch in challenge)
    ):
        raise ValueError("Session attestation missing valid challenge")
    observed_utc = record.get("observed_utc")
    if not isinstance(observed_utc, str) or not _UTC_RE.fullmatch(observed_utc):
        raise ValueError("Session attestation missing valid observed_utc")
    expected_digest = _session_attestation_digest(
        session_id,
        validated_pids["prefill"],
        validated_pids["decode"],
        validated_pids["proxy"],
        ports["proxy_port"],
        ports["prefill_port"],
        ports["decode_port"],
        challenge,
    )
    if record.get("attestation_sha256") != expected_digest:
        raise ValueError("Session attestation digest mismatch")
    if expected_session_id is not None and session_id != expected_session_id:
        raise ValueError("Session attestation launch_session_id does not match service identity")
    if expected_pids is not None and validated_pids != expected_pids:
        raise ValueError("Session attestation launch_pids do not match service identity")
    if expected_ports is not None and ports != expected_ports:
        raise ValueError("Session attestation ports do not match service identity")
    if not_before_utc is not None and observed_utc < not_before_utc:
        raise ValueError("Session attestation predates launch readiness or prior probe")
    return {
        "launch_session_id": session_id,
        "launch_pids": validated_pids,
        "proxy_port": ports["proxy_port"],
        "prefill_port": ports["prefill_port"],
        "decode_port": ports["decode_port"],
        "challenge": challenge,
        "observed_utc": observed_utc,
        "attestation_sha256": expected_digest,
    }


def _parse_decode_rt_devices(cand_ident: dict) -> list[int]:
    env_ov = cand_ident.get("decode_env_overrides")
    raw = env_ov.get("ASCEND_RT_VISIBLE_DEVICES") if isinstance(env_ov, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Candidate identity missing decode ASCEND_RT_VISIBLE_DEVICES")
    ids: list[int] = []
    for token in raw.split(","):
        tok = token.strip()
        if not tok.isdigit():
            raise ValueError(f"Invalid decode ASCEND_RT_VISIBLE_DEVICES entry: {tok!r}")
        ids.append(int(tok))
    expected_count = cand_ident.get("decode_devices")
    if (
        type(expected_count) is not int
        or len(ids) != expected_count
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Decode ASCEND_RT_VISIBLE_DEVICES disagrees with decode_devices count")
    return ids


def _hash_third_party_manifest(repo: Path) -> str:
    src_root = Path(repo).resolve() / "csrc" / "third_party"
    manifest: dict[str, str] = {}
    if src_root.exists() or src_root.is_symlink():
        if src_root.is_symlink() or not src_root.is_dir():
            raise ValueError("csrc/third_party in --repo must be a regular directory")
        resolved_src = src_root.resolve()
        for current, dirs, files in os.walk(resolved_src, followlinks=False):
            dirs.sort()
            cur_path = Path(current)
            for dname in dirs:
                dpath = cur_path / dname
                if dpath.is_symlink():
                    raise ValueError(
                        f"Directory symlink not permitted in csrc/third_party: "
                        f"{dpath.relative_to(resolved_src).as_posix()}"
                    )
            for fname in sorted(files):
                fpath = cur_path / fname
                rel = fpath.relative_to(resolved_src).as_posix()
                real_file = _resolve_in_scope_build_file(
                    fpath, resolved_src, f"csrc/third_party/{rel}"
                )
                manifest[f"csrc/third_party/{rel}"] = sha_file(real_file)
    return sha_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _hash_gitignored_build_artifacts(repo: Path) -> str:
    repo = Path(repo).resolve()
    scope_root = (repo / "vllm_ascend").resolve()
    proc = subprocess.run(
        ["git", "-C", str(repo), "status", "--ignored", "--porcelain", "-z", "--", "vllm_ascend"],
        capture_output=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git status --ignored failed: {proc.stderr.decode('utf-8', 'replace').strip()}"
        )
    manifest: dict[str, str] = {}
    for raw_entry in proc.stdout.split(b"\0"):
        if not raw_entry.startswith(b"!! "):
            continue
        rel = os.fsdecode(raw_entry[3:]).rstrip("/")
        if not rel.startswith(ALLOWED_SCOPE):
            continue
        if any(_is_skipped_build_part(part) for part in Path(rel).parts):
            continue
        src = repo / rel
        if not (src.exists() or src.is_symlink()):
            continue
        if src.is_symlink():
            manifest[rel] = sha_file(_resolve_in_scope_build_file(src, scope_root, rel))
        elif src.is_dir():
            for current, dirs, files in os.walk(src, followlinks=False):
                dirs[:] = sorted(d for d in dirs if not _is_skipped_build_part(d))
                cur_path = Path(current)
                for dname in dirs:
                    dpath = cur_path / dname
                    if dpath.is_symlink():
                        drel = dpath.relative_to(repo).as_posix()
                        raise ValueError(
                            f"Directory symlink not permitted in staged prebuilt artifacts: {drel}"
                        )
                for fname in sorted(files):
                    if _is_skipped_build_part(fname):
                        continue
                    fpath = cur_path / fname
                    frel = fpath.relative_to(repo).as_posix()
                    manifest[frel] = sha_file(
                        _resolve_in_scope_build_file(fpath, scope_root, frel)
                    )
        elif src.is_file():
            manifest[rel] = sha_file(src)
    return sha_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _validate_patch_offline(repo: Path, commit: str, patch: bytes) -> tuple[str, str]:
    tree, status, _ = _validate_patch_offline_with_files(repo, commit, patch)
    return tree, status


def _validate_patch_offline_with_files(
    repo: Path, commit: str, patch: bytes
) -> tuple[str, str, tuple[str, ...]]:
    with tempfile.TemporaryDirectory(prefix="inferrsi-pd-patch-") as tmp:
        engine = Path(tmp) / "engine"
        tree, status = checkout_and_patch(repo, commit, patch, engine)
        if not patch:
            return tree, status, ()
        raw_names = subprocess.run(
            ["git", "diff", "--cached", "--no-renames", "--name-only", "-z"],
            cwd=engine,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if raw_names.returncode != 0:
            raise RuntimeError("git diff --cached failed")
        names = tuple(os.fsdecode(item) for item in raw_names.stdout.split(b"\0") if item)
        return tree, status, names


def _positive(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _run_benchmark_cli(args: list[str], *, timeout: float = 60.0) -> tuple[int, dict, str]:
    entry = Path(__file__).resolve().with_name("benchmark.py")
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(entry), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
    )
    payload: dict = {}
    if proc.stdout.strip():
        payload = json.loads(proc.stdout)
    return proc.returncode, payload, proc.stderr.strip()


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared", required=True, type=Path)
    cli.add_argument("--repo", required=True, type=Path)
    cli.add_argument("--model-path", required=True, type=Path)
    cli.add_argument("--reference-trial", required=True, type=Path)
    cli.add_argument("--reference-identity", required=True, type=Path)
    cli.add_argument("--box-reference-trial", default=None, type=Path)
    cli.add_argument("--box-reference-identity", default=None, type=Path)
    cli.add_argument("--host", default="127.0.0.1")
    cli.add_argument("--proxy-port", type=int, default=0)
    cli.add_argument("--prefill-port", type=int, default=0)
    cli.add_argument("--decode-port", type=int, default=0)
    cli.add_argument("--prefill-kv-port", type=int, default=0)
    cli.add_argument("--decode-kv-port", type=int, default=0)
    cli.add_argument("--proxy-workers", type=int, default=None)
    cli.add_argument("--local-ip", default="127.0.0.1")
    cli.add_argument("--nic-name", default=None)
    cli.add_argument("--comm-res-path", default=None)
    cli.add_argument("--prefill-devices", default=None)
    cli.add_argument("--decode-devices", default=None)
    cli.add_argument("--tokenizer-path", type=Path, default=None)
    cli.add_argument("--max-model-len", type=int, default=None)
    cli.add_argument("--prefill-extra-serve-arg", action="append", default=[])
    cli.add_argument("--decode-extra-serve-arg", action="append", default=[])
    cli.add_argument("--ready-timeout-seconds", type=float, default=1800.0)
    cli.add_argument("--collect-timeout-seconds", type=float, default=600.0)
    cli.add_argument("--build-timeout-seconds", type=float, default=1800.0)
    return cli


def validate_arguments(arguments: list[str]) -> dict:
    args = parser().parse_args(arguments)
    prepared = args.prepared.resolve(strict=True)
    repo = args.repo.resolve(strict=True)
    model_path = args.model_path.resolve(strict=True)
    ref_trial = args.reference_trial.resolve(strict=True)
    ref_identity = args.reference_identity.resolve(strict=True)
    if (args.box_reference_trial is None) != (args.box_reference_identity is None):
        raise ValueError(
            "Both --box-reference-trial and --box-reference-identity must be provided together"
        )
    box_ref_trial = (
        args.box_reference_trial.resolve(strict=True) if args.box_reference_trial else None
    )
    box_ref_identity = (
        args.box_reference_identity.resolve(strict=True)
        if args.box_reference_identity
        else None
    )
    tokenizer_path = args.tokenizer_path.resolve(strict=True) if args.tokenizer_path else None

    if not prepared.is_dir() or prepared.is_symlink():
        raise ValueError("--prepared must be a regular directory")
    if not repo.is_dir():
        raise ValueError("--repo must be an existing vllm-ascend git repository directory")
    if not model_path.is_dir():
        raise ValueError("--model-path must be an existing local checkpoint directory")
    if not ref_trial.is_dir() or ref_trial.is_symlink():
        raise ValueError("--reference-trial must be a regular directory")
    if not ref_identity.is_file() or ref_identity.is_symlink():
        raise ValueError("--reference-identity must be a regular file")
    if box_ref_trial is not None and (not box_ref_trial.is_dir() or box_ref_trial.is_symlink()):
        raise ValueError("--box-reference-trial must be a regular directory")
    if box_ref_identity is not None and (
        not box_ref_identity.is_file() or box_ref_identity.is_symlink()
    ):
        raise ValueError("--box-reference-identity must be a regular file")
    if tokenizer_path is not None and not tokenizer_path.is_dir():
        raise ValueError("--tokenizer-path must be a directory")

    port_values = [
        args.proxy_port,
        args.prefill_port,
        args.decode_port,
        args.prefill_kv_port,
        args.decode_kv_port,
    ]
    for port in port_values:
        if port != 0 and not (1 <= port <= 65535):
            raise ValueError("1P1D ports must be 0 or in 1..65535")
    explicit_ports = [p for p in port_values if p != 0]
    if len(set(explicit_ports)) != len(explicit_ports):
        raise ValueError("Explicit 1P1D ports must be pairwise distinct")
    if (
        not _positive(args.ready_timeout_seconds)
        or not _positive(args.collect_timeout_seconds)
        or not _positive(args.build_timeout_seconds)
    ):
        raise ValueError("Timeout settings must be positive finite numbers")

    task_dir = Path(__file__).resolve().parent
    for name in (
        "task.json",
        "workload.jsonl",
        "baseline.py",
        "model-assets.json",
        "sources.json",
        "TASK.md",
        "LICENSE",
        "benchmark.py",
        "optimization.py",
    ):
        if sha_file(prepared / name) != sha_file(task_dir / name):
            raise ValueError(f"Prepared {name} does not match the packaged task bundle")

    prepared_files = _collect_tree_hashes(prepared)
    policy = json.loads((prepared / "policy.json").read_bytes())
    commit = policy["baseline_vllm_ascend_commit"]

    rev = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", f"{commit}^{{commit}}"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if rev.returncode != 0 or rev.stdout.strip() != commit:
        raise ValueError(f"--repo does not contain pinned commit {commit}")

    manifest = json.loads((prepared / "model-assets.json").read_bytes())
    for entry in manifest["files"]:
        asset = model_path / entry["path"]
        if not asset.is_file() or asset.stat().st_size != entry["bytes"]:
            raise ValueError(f"Missing or wrong-size local model asset: {entry['path']}")

    rc, verified, stderr = _run_benchmark_cli(
        [
            "verify-baseline",
            "--prepared",
            str(prepared),
            "--trial",
            str(ref_trial),
            "--identity",
            str(ref_identity),
        ]
    )
    if rc != 0 or verified.get("status") != "verified":
        detail = verified.get("reason") or stderr or "baseline verification failed"
        raise ValueError(f"Invalid baseline reference: {detail}")
    if verified.get("proxy_mode") != "external_script":
        raise ValueError(
            "--reference-identity must use external_script proxy for cold fallback and final"
        )

    box_reference_files: dict[str, str] | None = None
    if box_ref_trial is not None and box_ref_identity is not None:
        box_rc, box_verified, box_stderr = _run_benchmark_cli(
            [
                "verify-baseline",
                "--prepared",
                str(prepared),
                "--trial",
                str(box_ref_trial),
                "--identity",
                str(box_ref_identity),
            ]
        )
        if box_rc != 0 or box_verified.get("status") != "verified":
            detail = box_verified.get("reason") or box_stderr or "Box baseline verification failed"
            raise ValueError(f"Invalid Box baseline reference: {detail}")
        if (
            box_verified.get("proxy_mode") != "box_pd_proxy"
            or box_verified.get("service_lifetime") != "box"
        ):
            raise ValueError(
                "--box-reference-identity must use box_pd_proxy with service_lifetime='box'"
            )
        cold_ident = json.loads(ref_identity.read_bytes())
        box_ident = json.loads(box_ref_identity.read_bytes())

        def _parity_env_map(raw: object) -> dict[str, str]:
            if not isinstance(raw, dict):
                return {}
            return {
                str(k): str(v) for k, v in raw.items() if str(k) != "ASCEND_RT_VISIBLE_DEVICES"
            }

        if (
            box_verified["policy_sha256"] != verified["policy_sha256"]
            or box_verified["model"] != verified["model"]
            or box_verified["source_tree_sha256"] != verified["source_tree_sha256"]
            or box_verified["proxy_script_sha256"] != verified["proxy_script_sha256"]
            or box_verified.get("resolved_max_model_len") != verified.get("resolved_max_model_len")
            or _normalize_serve_args_for_parity(box_ident.get("prefill_serve_args") or [])
            != _normalize_serve_args_for_parity(cold_ident.get("prefill_serve_args") or [])
            or _normalize_serve_args_for_parity(box_ident.get("decode_serve_args") or [])
            != _normalize_serve_args_for_parity(cold_ident.get("decode_serve_args") or [])
            or _parity_env_map(box_ident.get("prefill_env_overrides"))
            != _parity_env_map(cold_ident.get("prefill_env_overrides"))
            or _parity_env_map(box_ident.get("decode_env_overrides"))
            != _parity_env_map(cold_ident.get("decode_env_overrides"))
        ):
            raise ValueError(
                "Box baseline reference must match the cold baseline policy, source, and flags"
            )
        box_reference_files = {
            "baseline-identity.json": sha_file(box_ref_identity),
            **_collect_tree_hashes(box_ref_trial, prefix="baseline/"),
        }

    proxy_workers = (
        verified["proxy_workers"] if args.proxy_workers is None else int(args.proxy_workers)
    )
    if proxy_workers != verified["proxy_workers"]:
        raise ValueError("--proxy-workers must match the verified baseline identity")

    if args.max_model_len is not None and verified.get("resolved_max_model_len") != {
        "prefill": args.max_model_len,
        "decode": args.max_model_len,
    }:
        raise ValueError("--max-model-len must match the verified baseline identity")

    staged_artifacts_sha = _hash_gitignored_build_artifacts(repo)
    third_party_sha = _hash_third_party_manifest(repo)
    reference_files = {
        "baseline-identity.json": sha_file(ref_identity),
        **_collect_tree_hashes(ref_trial, prefix="baseline/"),
    }
    task_spec = json.loads((prepared / "task.json").read_bytes())
    profile_spec = task_spec["hardware_profiles"][policy["profile"]]
    decode_args = profile_spec["decode"]["serve_args"]
    has_decode_profiler = False
    if "--profiler-config" in decode_args:
        idx = decode_args.index("--profiler-config") + 1
        if idx < len(decode_args):
            prof_cfg = json.loads(decode_args[idx])
            has_decode_profiler = (
                isinstance(prof_cfg, dict)
                and prof_cfg.get("profiler") == "torch"
                and prof_cfg.get("torch_profiler_dir") == "{trace_dir}"
            )
    profile_fields = (
        {
            "decode_profile": "pd-decode-span-v1",
            "decode_device_count": int(profile_spec["decode_devices"]),
        }
        if has_decode_profiler
        else {}
    )
    box_ineligible = (
        policy["profile"] != "a2-box"
        or bool(args.prefill_extra_serve_arg)
        or bool(args.decode_extra_serve_arg)
        or args.host != "127.0.0.1"
        or args.local_ip != "127.0.0.1"
        or bool(args.nic_name)
        or bool(args.comm_res_path)
        or any(
            p != 0
            for p in (
                args.proxy_port,
                args.prefill_port,
                args.decode_port,
                args.prefill_kv_port,
                args.decode_kv_port,
            )
        )
    )
    box_ineligible_reason: str | None = None
    if box_ineligible:
        box_ineligible_reason = "prepare an a2-box baseline with standard 1P1D serving flags"
    elif box_reference_files is None:
        box_ineligible_reason = "missing_box_proxy_baseline"
    return {
        "task_id": policy["task_id"],
        **({"box_ineligible_reason": box_ineligible_reason} if box_ineligible_reason else {}),
        **profile_fields,
        "baseline_vllm_ascend_commit": commit,
        "prepared": str(prepared),
        "repo": str(repo),
        "model_path": str(model_path),
        "reference_trial": str(ref_trial),
        "reference_identity": str(ref_identity),
        **(
            {
                "box_reference_trial": str(box_ref_trial),
                "box_reference_identity": str(box_ref_identity),
                "box_reference_files": box_reference_files,
            }
            if box_reference_files is not None
            else {}
        ),
        "host": args.host,
        "proxy_port": args.proxy_port,
        "prefill_port": args.prefill_port,
        "decode_port": args.decode_port,
        "prefill_kv_port": args.prefill_kv_port,
        "decode_kv_port": args.decode_kv_port,
        "proxy_workers": proxy_workers,
        "local_ip": args.local_ip,
        "nic_name": args.nic_name,
        "comm_res_path": args.comm_res_path,
        "prefill_devices": args.prefill_devices,
        "decode_devices": args.decode_devices,
        "tokenizer_path": str(tokenizer_path) if tokenizer_path is not None else None,
        "max_model_len": args.max_model_len,
        "prefill_extra_serve_args": list(args.prefill_extra_serve_arg),
        "decode_extra_serve_args": list(args.decode_extra_serve_arg),
        "ready_timeout_seconds": float(args.ready_timeout_seconds),
        "collect_timeout_seconds": float(args.collect_timeout_seconds),
        "build_timeout_seconds": float(args.build_timeout_seconds),
        "prepared_files": prepared_files,
        "reference_files": reference_files,
        "staged_artifacts_sha256": staged_artifacts_sha,
        "third_party_sha256": third_party_sha,
    }


def arguments(candidate: Path, output: Path, settings: dict) -> list[str]:
    argv = [
        "evaluate",
        "--candidate",
        str(candidate),
        "--output-dir",
        str(output),
        "--prepared",
        settings["prepared"],
        "--repo",
        settings["repo"],
        "--model-path",
        settings["model_path"],
        "--reference-trial",
        settings["reference_trial"],
        "--reference-identity",
        settings["reference_identity"],
        "--host",
        settings["host"],
        "--proxy-port",
        str(settings["proxy_port"]),
        "--prefill-port",
        str(settings["prefill_port"]),
        "--decode-port",
        str(settings["decode_port"]),
        "--prefill-kv-port",
        str(settings["prefill_kv_port"]),
        "--decode-kv-port",
        str(settings["decode_kv_port"]),
        "--proxy-workers",
        str(settings["proxy_workers"]),
        "--local-ip",
        settings["local_ip"],
        "--ready-timeout-seconds",
        str(settings["ready_timeout_seconds"]),
        "--collect-timeout-seconds",
        str(settings["collect_timeout_seconds"]),
    ]
    if settings.get("box_reference_trial") and settings.get("box_reference_identity"):
        argv.extend(
            [
                "--box-reference-trial",
                str(settings["box_reference_trial"]),
                "--box-reference-identity",
                str(settings["box_reference_identity"]),
            ]
        )
    if settings.get("build_timeout_seconds") is not None:
        argv.extend(["--build-timeout-seconds", str(settings["build_timeout_seconds"])])
    if settings.get("third_party_sha256"):
        argv.extend(["--expected-third-party-sha256", str(settings["third_party_sha256"])])
    for flag, key in (
        ("--nic-name", "nic_name"),
        ("--comm-res-path", "comm_res_path"),
        ("--prefill-devices", "prefill_devices"),
        ("--decode-devices", "decode_devices"),
        ("--tokenizer-path", "tokenizer_path"),
    ):
        if settings.get(key):
            argv.extend([flag, str(settings[key])])
    if settings.get("max_model_len") is not None:
        argv.extend(["--max-model-len", str(settings["max_model_len"])])
    for extra in settings.get("prefill_extra_serve_args", []):
        argv.append(f"--prefill-extra-serve-arg={extra}")
    for extra in settings.get("decode_extra_serve_args", []):
        argv.append(f"--decode-extra-serve-arg={extra}")
    return argv


def _exceeds_regression_limit(value_ms: float, limit_ms: float) -> bool:
    # Replay uses the same half-nanosecond ceiling as the standalone evaluator.
    return value_ms > limit_ms and (
        value_ms - limit_ms >= 0.5e-6
        or not math.isclose(value_ms, limit_ms, rel_tol=1e-12, abs_tol=0.0)
    )


def _quality_passed(assess_report: dict, policy: dict) -> bool:
    gates = policy["gates"]
    cases = assess_report.get("cases")
    quality = assess_report.get("quality")
    if (
        assess_report.get("verdict") not in {"PASS", "FAIL"}
        or not isinstance(cases, list)
        or len(cases) != len(policy["concurrencies"])
        or not isinstance(quality, dict)
        or not isinstance(quality.get("candidate"), dict)
    ):
        return False
    cand_q = quality["candidate"]
    clean_stop = cand_q.get("clean_stop_count")
    req_count = cand_q.get("request_count")
    if (
        type(clean_stop) is not int
        or type(req_count) is not int
        or req_count <= 0
        or clean_stop != req_count
    ):
        return False
    if cand_q["needle_recall"] < gates["min_needle_recall"]:
        return False
    if cand_q["max_repetition_ratio"] > gates["max_repetition_ratio"]:
        return False
    for case in cases:
        bm = case["baseline"]
        cm = case["candidate"]
        if cm["max_repetition_ratio"] > gates["max_repetition_ratio"]:
            return False
        tpot_limit = bm["tpot_median_ms"] * (1.0 + gates["max_tpot_regression_pct"] / 100.0)
        if not _positive(cm["tpot_median_ms"]) or _exceeds_regression_limit(
            cm["tpot_median_ms"], tpot_limit
        ):
            return False
        max_tpot_p95 = gates.get("max_tpot_p95_ms")
        if max_tpot_p95 is not None and cm["tpot_p95_ms"] > max_tpot_p95:
            return False
        ttft_limit = bm["ttft_p95_ms"] * (1.0 + gates["max_ttft_regression_pct"] / 100.0)
        if _exceeds_regression_limit(cm["ttft_p95_ms"], ttft_limit):
            return False
    return True


def build_iterative_result(
    *,
    policy: dict,
    assess_report: dict,
    candidate: Path,
    patch: bytes,
    checkout_tree: str,
) -> dict:
    if assess_report.get("verdict") not in {"PASS", "FAIL"}:
        raise ValueError(
            "Offline assessment returned INCONCLUSIVE: "
            + "; ".join(assess_report.get("reasons") or ["unknown error"])
        )
    cases = assess_report["cases"]
    if not cases or len(cases) != len(policy["concurrencies"]):
        raise ValueError("Incomplete concurrency cases in offline assessment")
    raw_speedup = math.exp(
        statistics.mean(math.log(float(c["observed_speedup"])) for c in cases)
    )
    if not _positive(raw_speedup):
        raise ValueError("Non-positive observed speedup")
    quality_ok = _quality_passed(assess_report, policy)
    changed = bool(patch)
    speedup = raw_speedup if changed else 1.0
    target_met = bool(quality_ok and changed and assess_report["verdict"] == "PASS")
    return {
        "schema_version": 1,
        "task_id": policy["task_id"],
        "policy_sha256": assess_report["policy_sha256"],
        "baseline_vllm_ascend_commit": policy["baseline_vllm_ascend_commit"],
        "candidate_sha256": sha_file(candidate),
        "patch_sha256": sha_bytes(patch),
        "checkout_tree": checkout_tree,
        "raw_speedup": raw_speedup,
        "speedup": speedup,
        "quality_passed": quality_ok,
        "target_met": target_met,
        "verdict": "PASS" if target_met else "FAIL",
        "assess_verdict": assess_report["verdict"],
        "assess_reasons": list(assess_report["reasons"]),
        "quality": assess_report["quality"],
        "cases": cases,
    }


def _normalize_serve_args_for_parity(serve_args: list[str]) -> list[str]:
    normalized: list[str] = []
    idx = 0
    while idx < len(serve_args):
        token = str(serve_args[idx])
        if token == "--kv-transfer-config" and idx + 1 < len(serve_args):
            payload = json.loads(str(serve_args[idx + 1]))
            if isinstance(payload, dict):
                payload = dict(payload)
                payload.pop("kv_port", None)
                canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True)
                normalized.extend(["--kv-transfer-config", canonical])
            else:
                normalized.extend([token, str(serve_args[idx + 1])])
            idx += 2
            continue
        if token.startswith("--kv-transfer-config="):
            raw = token.split("=", 1)[1]
            payload = json.loads(raw)
            if isinstance(payload, dict):
                payload = dict(payload)
                payload.pop("kv_port", None)
                canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True)
                normalized.extend(["--kv-transfer-config", canonical])
            else:
                normalized.append(token)
            idx += 1
            continue
        normalized.append(token)
        idx += 1
    return normalized


def _check_inputs(
    output: Path, candidate: Path, settings: dict, *, use_box_reference: bool = False
) -> bytes:
    if use_box_reference:
        expected_ref = settings.get("box_reference_files")
        if not isinstance(expected_ref, dict):
            raise ValueError("Box baseline reference was not frozen for this session")
    else:
        expected_ref = settings["reference_files"]
    observed_ref = {
        "baseline-identity.json": sha_file(output / "baseline-identity.json"),
        **_collect_tree_hashes(output / "baseline", prefix="baseline/"),
    }
    if observed_ref != expected_ref:
        raise ValueError("Baseline reference changed after freeze")
    baseline_bytes = (Path(settings["prepared"]) / "baseline.py").read_bytes()
    patch = read_patch(candidate, baseline_bytes=baseline_bytes)
    if (output / "engine.patch").read_bytes() != patch:
        raise ValueError("Recorded engine.patch disagrees with submitted candidate")
    return patch


def _verify_diagnostic_profile(
    output: Path,
    *,
    prepared: Path,
    policy: dict,
    base_ident: dict,
    cand_ident: dict,
    cand_ident_sha: str,
) -> dict:
    if (output / "result.json").exists() or (output / "candidate/result.json").exists():
        raise ValueError("Diagnostic profile must not produce scored result artifacts")
    profile_path = output / "candidate" / "profile.json"
    if not profile_path.is_file() or profile_path.is_symlink():
        raise ValueError("Missing candidate/profile.json for diagnostic profile")
    doc = json.loads(profile_path.read_bytes())
    expected_conc = min(int(policy["concurrencies"][0]), 16)
    expected_out = max(2, min(32, int(policy["target_output_tokens"])))
    if (
        doc.get("schema_version") != 1
        or doc.get("phase") != "profile"
        or doc.get("formal_evidence") is not False
        or doc.get("status") != "profiled"
        or doc.get("policy_sha256") != sha_file(prepared / "policy.json")
        or doc.get("service_identity_sha256") != cand_ident_sha
        or doc.get("profile") != policy["profile"]
        or doc.get("decode_devices") != cand_ident.get("decode_devices")
        or doc.get("concurrency") != expected_conc
        or doc.get("target_output_tokens") != expected_out
    ):
        raise ValueError("Invalid Decode diagnostic profile metadata")
    if cand_ident.get("proxy_script_sha256") != base_ident.get("proxy_script_sha256"):
        raise ValueError("Diagnostic PD proxy script hash differs from baseline")
    continuity = doc.get("session_continuity")
    if not isinstance(continuity, dict):
        raise ValueError("Diagnostic profile lacks session_continuity evidence")
    expected_session_id = cand_ident.get("launch_session_id")
    expected_pids = cand_ident.get("launch_pids")
    expected_ready_utc = cand_ident.get("ready_at_utc")
    expected_ports = {
        "proxy_port": cand_ident.get("proxy_port"),
        "prefill_port": cand_ident.get("prefill_port"),
        "decode_port": cand_ident.get("decode_port"),
    }
    if (
        not isinstance(expected_session_id, str)
        or not _SESSION_ID_RE.fullmatch(expected_session_id)
        or not isinstance(expected_pids, dict)
        or not isinstance(expected_ready_utc, str)
        or not _UTC_RE.fullmatch(expected_ready_utc)
        or any(type(v) is not int or not 1 <= v <= 65535 for v in expected_ports.values())
    ):
        raise ValueError("Candidate identity missing valid live session attestation fields")
    validated_cand_pids: dict[str, int] = {}
    for role in ("prefill", "decode", "proxy"):
        pid = expected_pids.get(role)
        if type(pid) is not int or pid <= 0:
            raise ValueError(f"Candidate identity missing positive {role} pid")
        validated_cand_pids[role] = pid
    before_att = _validate_session_attestation(
        continuity.get("before"),
        expected_session_id=expected_session_id,
        expected_pids=validated_cand_pids,
        expected_ports=expected_ports,
        not_before_utc=expected_ready_utc,
    )
    after_att = _validate_session_attestation(
        continuity.get("after"),
        expected_session_id=expected_session_id,
        expected_pids=validated_cand_pids,
        expected_ports=expected_ports,
        not_before_utc=before_att["observed_utc"],
    )
    if after_att["challenge"] == before_att["challenge"]:
        raise ValueError("Diagnostic session_continuity before/after challenges must be distinct")
    if (
        _normalize_serve_args_for_parity(cand_ident["prefill_serve_args"])
        != _normalize_serve_args_for_parity(base_ident["prefill_serve_args"])
        or _normalize_serve_args_for_parity(cand_ident["decode_serve_args"])
        != _normalize_serve_args_for_parity(base_ident["decode_serve_args"])
        or "--profiler-config" not in cand_ident["decode_serve_args"]
    ):
        raise ValueError("Diagnostic serving arguments differ from baseline parity")
    requests = doc.get("requests")
    if not isinstance(requests, list) or len(requests) != expected_conc:
        raise ValueError("Diagnostic profile request count mismatch")
    for req in requests:
        if (
            not isinstance(req, dict)
            or req.get("phase") != "profile"
            or req.get("success") is not True
            or req.get("finish_reason") != "length"
            or type(req.get("cached_tokens")) is not int
            or req["cached_tokens"] > policy["max_cached_prefix_tokens"]
            or not isinstance(req.get("usage"), dict)
            or abs(req["usage"]["prompt_tokens"] - policy["target_prompt_tokens"])
            > policy["prompt_token_tolerance"]
            or abs(req["usage"]["completion_tokens"] - expected_out)
            > policy["output_token_tolerance"]
            or type(req.get("dispatch_ns")) is not int
            or type(req.get("first_token_ns")) is not int
            or type(req.get("last_token_ns")) is not int
            or not (req["dispatch_ns"] < req["first_token_ns"] <= req["last_token_ns"])
        ):
            raise ValueError("Invalid request record in Decode diagnostic profile")
    window = doc.get("window")
    decode_start_ns = min(r["first_token_ns"] for r in requests)
    decode_end_ns = max(r["last_token_ns"] for r in requests)
    if (
        not isinstance(window, dict)
        or window.get("start_ns") != decode_start_ns
        or window.get("end_ns") != decode_end_ns
        or doc.get("decode_start_ns") != decode_start_ns
        or doc.get("decode_end_ns") != decode_end_ns
        or decode_end_ns <= decode_start_ns
        or type(window.get("epoch_offset_ns")) is not int
        or type(window.get("offset_range_ns")) is not int
        or not 0 <= window["offset_range_ns"] <= 20_000_000
    ):
        raise ValueError("Invalid Decode profile timing window")
    pd_summary = doc.get("pd_summary")
    expected_pd = _recompute_and_verify_pd_metrics(
        doc.get("pd_metrics"),
        records=requests,
        min_external_kv_hit_ratio=float(policy["min_external_kv_hit_ratio"]),
        prefill_port=cand_ident.get("prefill_port"),
        decode_port=cand_ident.get("decode_port"),
    )
    if not isinstance(pd_summary, dict) or set(pd_summary.keys()) != set(expected_pd.keys()):
        raise ValueError("Decode diagnostic pd_summary disagrees with recomputed pd_metrics")
    for key, expected_val in expected_pd.items():
        observed_val = pd_summary.get(key)
        if expected_val is None:
            if observed_val is not None:
                raise ValueError(f"Decode diagnostic pd_summary mismatch on {key}")
        elif (
            not isinstance(observed_val, (int, float))
            or isinstance(observed_val, bool)
            or not math.isclose(
                float(observed_val), float(expected_val), rel_tol=1e-9, abs_tol=1e-9
            )
        ):
            raise ValueError(f"Decode diagnostic pd_summary mismatch on {key}")
    decode_rt_devices = _parse_decode_rt_devices(cand_ident)
    return {
        "status": "profiled",
        "decode_devices": int(cand_ident["decode_devices"]),
        "decode_rt_devices": decode_rt_devices,
        "window": window,
    }


def _verify_pd_graph_workers(evidence, workers):
    expected_keys = {
        f"{w['side']}/workers/rank0:{w['rank']}": w for w in workers
    }
    decode_shapes = {}
    for stage in ("install", "evaluation_reset", "check", "uninstall", "idle_reset"):
        event = evidence[stage]
        phase = "observed" if stage == "check" else "committed"
        participants = event["details"]["participants"]
        if (
            event["code"] != "ok"
            or event["phase"] != phase
            or not event["transaction_id"]
            or set(participants) != set(expected_keys)
        ):
            raise ValueError("Box PD patch transaction or worker group did not settle")
        for key, expected in expected_keys.items():
            worker = participants[key]
            if (
                worker.get("rank") != expected["rank"]
                or worker.get("pid") != expected["pid"]
                or worker.get("side") != expected["side"]
            ):
                raise ValueError("Box PD participant differs from serving worker")
            if stage in ("install", "uninstall") and worker.get("abstain") is True:
                continue
            if (
                worker.get("code") != "ok"
                or worker.get("phase") != phase
                or any(worker.get(k) != event[k] for k in ("operation_id", "transaction_id"))
            ):
                raise ValueError("Box PD participant differs from settled operation")
            if stage not in ("install", "uninstall"):
                continue
            if expected["side"] == "prefill":
                if worker.get("graphs") is not None:
                    raise ValueError("Eager PD Prefill worker cannot report graphs")
                continue
            graphs = worker.get("graphs")
            if not isinstance(graphs, dict):
                raise ValueError("Missing PD Decode worker graph recapture receipt")
            buckets = {"target": graphs, **(graphs.get("managed_graphs") or {})}
            if (
                (stage == "install" and (
                    graphs.get("release_old") is not True
                    or graphs.get("freed_graphs_count", 0) <= 0
                ))
                or set(buckets) != {"target", "speculator_prefill", "speculator_decode"}
                or any(
                    not g.get("captured_sizes") or g.get("eager_sizes")
                    for g in buckets.values()
                )
            ):
                raise ValueError("Incomplete PD Decode target or MTP graph recapture")
            for name, group in buckets.items():
                sizes = group["captured_sizes"]
                if decode_shapes.setdefault(name, sizes) != sizes:
                    raise ValueError("Inconsistent PD Decode graph sizes across ranks or rollback")


def _has_valid_captured_replays(chk_row, inst_row) -> bool:
    buckets = chk_row.get("replay_buckets") if isinstance(chk_row, dict) else None
    graphs = inst_row.get("graphs") if isinstance(inst_row, dict) else None
    captured_sizes = graphs.get("captured_sizes") if isinstance(graphs, dict) else None
    if (
        not isinstance(buckets, dict)
        or not buckets
        or not isinstance(captured_sizes, list)
        or not captured_sizes
        or any(type(size) is not int or size <= 0 for size in captured_sizes)
    ):
        return False
    allowed = {str(size) for size in captured_sizes}
    return all(
        isinstance(bucket, str)
        and bucket in allowed
        and type(count) is int
        and count > 0
        for bucket, count in buckets.items()
    )


def _rank_witness_zero(chk_row, key: str, *, required: bool = True) -> bool:
    if not isinstance(chk_row, dict):
        return False
    rank_witnesses = chk_row.get("witnesses")
    if rank_witnesses is None:
        return not required
    if not isinstance(rank_witnesses, dict):
        return False
    if key not in rank_witnesses:
        return not required
    count = rank_witnesses[key]
    return type(count) is int and count == 0


def _pd_target_witness_proved(key: str, witness, evidence: dict, workers: list[dict]) -> bool:
    if not isinstance(witness, dict):
        return False
    if witness.get("hit") is True and witness.get("policy_satisfied") is True:
        return True
    if (
        witness.get("hit") is not False
        or type(witness.get("calls")) is not int
        or witness["calls"] != 0
        or witness.get("policy_satisfied") is not True
        or witness.get("graph_capture_proved") is not True
        or witness.get("witness_uneven", False) is not False
    ):
        return False
    install_parts = ((evidence.get("install") or {}).get("details") or {}).get("participants")
    check_parts = ((evidence.get("check") or {}).get("details") or {}).get("participants")
    if not isinstance(install_parts, dict) or not isinstance(check_parts, dict):
        return False
    decode_labels = [
        f"decode/workers/rank0:{w['rank']}" for w in workers if w.get("side") == "decode"
    ]
    prefill_labels = [
        f"prefill/workers/rank0:{w['rank']}" for w in workers if w.get("side") == "prefill"
    ]
    if not decode_labels:
        return False
    is_triton = "compiled_cache_entries" in witness or "triton_launches" in witness
    if is_triton and not (
        type(witness.get("compiled_cache_entries")) is int
        and witness["compiled_cache_entries"] > 0
    ):
        return False
    for label in decode_labels:
        inst_row = install_parts.get(label)
        chk_row = check_parts.get(label)
        if not isinstance(inst_row, dict) or not isinstance(chk_row, dict):
            return False
        graphs = inst_row.get("graphs")
        recorded = graphs.get("recorded_capture_calls") if isinstance(graphs, dict) else None
        if not (
            isinstance(recorded, dict)
            and type(recorded.get(key)) is int
            and recorded[key] > 0
            and _has_valid_captured_replays(chk_row, inst_row)
            and _rank_witness_zero(chk_row, key, required=True)
        ):
            return False
        graph_triton = graphs.get("triton") if isinstance(graphs, dict) else None
        top_triton = inst_row.get("triton")
        chk_triton = chk_row.get("triton_witnesses")
        rank_triton = (
            is_triton
            or (isinstance(top_triton, dict) and key in top_triton)
            or (isinstance(graph_triton, dict) and key in graph_triton)
            or (isinstance(chk_triton, dict) and key in chk_triton)
        )
        if rank_triton:
            g_entry = graph_triton.get(key) if isinstance(graph_triton, dict) else None
            c_entry = chk_triton.get(key) if isinstance(chk_triton, dict) else None
            if not (
                isinstance(g_entry, dict)
                and type(g_entry.get("triton_launches")) is int
                and g_entry["triton_launches"] > 0
                and type(g_entry.get("compiled_cache_entries")) is int
                and g_entry["compiled_cache_entries"] > 0
                and isinstance(c_entry, dict)
                and type(c_entry.get("compiled_cache_entries")) is int
                and c_entry["compiled_cache_entries"] > 0
            ):
                return False
    mod_name = key.partition(":")[0]
    for label in prefill_labels:
        chk_row = check_parts.get(label)
        inst_row = install_parts.get(label)
        loaded_on_prefill = isinstance(inst_row, dict) and mod_name in (
            inst_row.get("source_hashes") or {}
        )
        if not _rank_witness_zero(chk_row, key, required=loaded_on_prefill):
            return False
    return True


def _verify_box(
    output: Path,
    proof: object,
    receipt: dict,
    candidate: Path,
    identity: dict,
    policy: dict,
    tree: str,
    *,
    diagnostic: bool = False,
) -> None:
    path = output / "box-receipt.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing box-receipt.json for schema_version=2 checkout receipt")
    if (
        not isinstance(proof, dict)
        or proof != json.loads(path.read_bytes())
        or proof.get("version") != 1
        or proof.get("adapter") != "ascend_pd_decode"
        or (
            proof.get("mode") not in {"hot_patch", "cold_restart"}
            and not (diagnostic and proof.get("mode") == "reference")
        )
        or proof.get("cleanup_verified") is not True
        or type(proof.get("pid")) is not int
        or proof["pid"] != (identity.get("launch_pids") or {}).get("prefill")
        or proof.get("candidate_sha256") != sha_file(candidate)
        or proof.get("tree") != tree
        or proof.get("commit") != policy["baseline_vllm_ascend_commit"]
        or identity.get("service_lifetime") != "box"
        or identity.get("proxy_mode") != "box_pd_proxy"
        or identity.get("proxy_workers") is not None
        or policy["profile"] != "a2-box"
        or "launcher_exit_code" in receipt
        or "cleanup_confirmed" in receipt
        or receipt.get("native_rebuild")
        or receipt.get("box_sha256") != sha_file(path)
    ):
        raise ValueError("1P1D Box proof does not bind the candidate, checkout, and service")
    routes = proof.get("routes")
    if (
        not isinstance(routes, list)
        or not 1 <= len(routes) <= 2
        or any(row.get("cleanup_verified") is not True for row in routes)
        or any(row.get("disposition") != "absent" or row.get("audit") for row in routes[:-1])
    ):
        raise ValueError("1P1D Box fallback repeated measurement or failed to retire")
    route = routes[-1]
    audit = route.get("audit") or {}
    if diagnostic:
        if audit.get("stage") != "profile-active":
            raise ValueError("Missing 1P1D Box profile stage audit")
        count = 1 + min(int(policy["concurrencies"][0]), 16)
    else:
        doc = json.loads((output / "candidate/result.json").read_bytes())
        count = (
            len(doc.get("warmups") or ())
            + len((doc.get("quality_probe") or {}).get("requests") or ())
            + sum(len(c.get("requests") or ()) for c in (doc.get("cohorts") or ()))
        )
    if (
        route.get("pid") != proof["pid"]
        or route.get("mode") != proof["mode"]
        or audit.get("verified") is not True
        or audit.get("requests_required") != count
        or not count
        or audit.get("completed_requests_delta") != count
        or proof.get("requests") != count
        or not audit.get("activation_id")
        or audit.get("metrics_delta") not in (None, count)
    ):
        raise ValueError("1P1D Box request window differs from the scored trial")
    workers = route.get("workers")
    if not isinstance(workers, list):
        raise ValueError("1P1D Box proof missing worker inventory")
    prefill_workers = [w for w in workers if w.get("side") == "prefill"]
    decode_workers = [w for w in workers if w.get("side") == "decode"]
    all_pids = [w.get("pid") for w in workers]
    if (
        len(workers) != identity["devices"]
        or len(prefill_workers) != identity["prefill_devices"]
        or len(decode_workers) != identity["decode_devices"]
        or {w.get("rank") for w in prefill_workers} != set(range(identity["prefill_devices"]))
        or {w.get("rank") for w in decode_workers} != set(range(identity["decode_devices"]))
        or len(set(all_pids)) != len(workers)
        or any(type(p) is not int or p <= 0 for p in all_pids)
        or any(
            w.get("prefix_cache_enabled") is not True or w.get("graphs_enabled") is not False
            for w in prefill_workers
        )
        or any(
            w.get("prefix_cache_enabled") is not False or w.get("graphs_enabled") is not True
            for w in decode_workers
        )
    ):
        raise ValueError("1P1D Box did not verify the Prefill/Decode worker group")
    evidence = route["evidence"]
    if diagnostic and proof["mode"] == "reference":
        if (
            route.get("disposition") != "idle_ready"
            or evidence.get("patch_id")
            or evidence["activation"]["revision"] != proof["commit"]
            or evidence["activation"]["identity"]["activation_id"] != audit["activation_id"]
            or evidence["source_before"] != evidence["source_after"]
            or evidence["handoff"]["patch_stack"] != []
        ):
            raise ValueError("1P1D Box profile did not restore the verified reference")
        return
    if proof["mode"] != "hot_patch":
        if (
            route.get("resident_reused")
            or route.get("disposition") != "absent"
            or evidence.get("cold_loaded") is not True
        ):
            raise ValueError("1P1D Box restart lacks independent launch and retirement evidence")
        return
    _verify_pd_graph_workers(evidence, workers)
    check = evidence["check"]["details"]
    witnesses = check["witnesses"]
    handoff = check.get("kv_handoff_witness")
    active = evidence["activation"]
    disabled = evidence["measurement_instrumentation"]
    expected_worker_pairs = {(w["side"], w["rank"], w["pid"]) for w in workers}
    observed_disabled_pairs = {(w["side"], w["rank"], w["pid"]) for w in disabled}
    if (
        route.get("disposition") != "idle_ready"
        or active["revision"] != tree
        or active["loaded_revision"] != proof["commit"]
        or active["identity"]["activation_id"] != audit["activation_id"]
        or active["modules"] != evidence["install"]["details"]["source_hashes"]
        or check.get("witness_policy") != "all_ranks"
        or not isinstance(handoff, list)
        or {h.get("tp_rank") for h in handoff} != set(range(identity["decode_devices"]))
        or any(
            h.get("failed") is not False or (h.get("bytes_transferred") or 0) <= 0
            for h in handoff
        )
        or not evidence.get("runtime_targets")
        or evidence["evaluation_reset"]["identity"] != active["identity"]
        or evidence["check"]["identity"] != active["identity"]
        or evidence["idle_reset"]["identity"] != evidence["handoff"]["identity"]
        or evidence["source_before"] != evidence["source_after"]
        or any(
            not _pd_target_witness_proved(
                f"{name}:{target}", witnesses.get(f"{name}:{target}"), evidence, workers
            )
            for name, targets in evidence["runtime_targets"].items()
            for target in targets
        )
        or len(disabled) != len(workers)
        or observed_disabled_pairs != expected_worker_pairs
        or any(
            w.get("enabled") is not False or w.get("identity") != active["identity"]
            for w in disabled
        )
        or evidence["handoff"]["retained"] is not False
        or evidence["handoff"]["revision"] != proof["commit"]
        or evidence["handoff"]["patch_stack"] != []
    ):
        raise ValueError("1P1D Box hot measurement lacks all-rank activation and rollback evidence")


def evaluate_measurement(
    output: Path,
    candidate: Path,
    settings: dict,
    *,
    proof: object = None,
    diagnostic: bool = False,
) -> dict:
    prepared = Path(settings["prepared"])
    if _collect_tree_hashes(prepared) != settings["prepared_files"]:
        raise ValueError("Prepared task files changed after freeze")

    if output.is_symlink() or not output.is_dir():
        raise ValueError("Measurement directory is missing or invalid")
    _collect_tree_hashes(output)

    base_ident_path = output / "baseline-identity.json"
    cand_ident_path = output / "candidate-identity.json"
    receipt_path = output / "checkout-receipt.json"
    patch_path = output / "engine.patch"
    for required in (base_ident_path, cand_ident_path, receipt_path, patch_path):
        if not required.is_file() or required.is_symlink():
            raise ValueError(f"Missing measurement artifact: {required.name}")

    receipt = json.loads(receipt_path.read_bytes())
    use_box_reference = receipt.get("schema_version") == 2 and (
        not diagnostic or "box_reference_files" in settings
    )
    patch = _check_inputs(output, candidate, settings, use_box_reference=use_box_reference)
    cand_ident_sha = sha_file(cand_ident_path)
    frozen_identity_shas = {settings["reference_files"]["baseline-identity.json"]}
    if isinstance(settings.get("box_reference_files"), dict):
        frozen_identity_shas.add(settings["box_reference_files"]["baseline-identity.json"])
    if cand_ident_sha in frozen_identity_shas:
        raise ValueError("The baseline identity cannot be reused for a candidate evaluation")

    policy = json.loads((prepared / "policy.json").read_bytes())
    commit = policy["baseline_vllm_ascend_commit"]
    expected_tree, expected_status, changed_files = _validate_patch_offline_with_files(
        Path(settings["repo"]), commit, patch
    )
    expected_native = any(_is_native_build_path(rel) for rel in changed_files)

    base_ident = json.loads(base_ident_path.read_bytes())
    cand_ident = json.loads(cand_ident_path.read_bytes())
    cand_src = cand_ident.get("vllm_ascend_source") or {}
    base_src = base_ident.get("vllm_ascend_source") or {}

    expected_staged = _hash_gitignored_build_artifacts(Path(settings["repo"]))
    if expected_staged != settings["staged_artifacts_sha256"]:
        raise ValueError("Staged prebuilt vllm_ascend artifacts in --repo changed after freeze")
    expected_third_party = _hash_third_party_manifest(Path(settings["repo"]))
    if expected_third_party != settings["third_party_sha256"]:
        raise ValueError("csrc/third_party native headers in --repo changed after freeze")

    if (
        receipt.get("schema_version") not in (1, 2)
        or receipt.get("commit") != commit
        or receipt.get("tree") != expected_tree
        or receipt.get("status") != expected_status
        or receipt.get("patch_sha256") != sha_bytes(patch)
        or receipt.get("staged_artifacts_sha256") != expected_staged
        or receipt.get("candidate_identity_sha256") != cand_ident_sha
        or receipt.get("source_tree_sha256") != cand_src.get("source_tree_sha256")
        or bool(receipt.get("diagnostic", False)) is not bool(diagnostic)
    ):
        raise ValueError("Checkout receipt does not match candidate patch or identity")
    build_log_path = output / "build.log"
    if receipt["schema_version"] == 2:
        if expected_native or build_log_path.exists() or build_log_path.is_symlink():
            raise ValueError("Native AscendC C++ patch cannot use schema_version=2 Box receipt")
        _verify_box(
            output,
            proof,
            receipt,
            candidate,
            cand_ident,
            policy,
            expected_tree,
            diagnostic=diagnostic,
        )
    else:
        if expected_native:
            if (
                receipt.get("native_rebuild") is not True
                or receipt.get("third_party_sha256") != expected_third_party
                or not build_log_path.is_file()
                or build_log_path.is_symlink()
                or build_log_path.stat().st_size > _MAX_BUILD_LOG_BYTES + 4096
                or receipt.get("build_log_sha256") != sha_file(build_log_path)
            ):
                raise ValueError("Native AscendC C++ patch lacks verified rebuild receipt")
            _validate_built_artifacts_manifest(
                receipt.get("built_artifacts"), receipt.get("built_artifacts_sha256")
            )
        else:
            if (
                receipt.get("native_rebuild")
                or "built_artifacts" in receipt
                or "built_artifacts_sha256" in receipt
                or "build_log_sha256" in receipt
                or "third_party_sha256" in receipt
                or build_log_path.exists()
                or build_log_path.is_symlink()
            ):
                raise ValueError("Non-native patch cannot carry native rebuild artifacts")
        if (
            cand_ident.get("service_lifetime") == "box"
            or (
                isinstance(proof, dict)
                and proof.get("mode") not in {"independent_final", "cold"}
            )
            or receipt.get("cleanup_confirmed") is not True
            or type(receipt.get("launcher_exit_code")) is not int
            or receipt.get("launcher_exit_code") != 0
        ):
            raise ValueError("Unconfirmed launcher cleanup; measurement is not promotable")

    if cand_src.get("git_head") != commit or cand_src.get("git_dirty") is not bool(patch):
        raise ValueError("Candidate vllm_ascend_source git state mismatches submitted patch")
    if bool(patch) and cand_src.get("source_tree_sha256") == base_src.get("source_tree_sha256"):
        raise ValueError("Non-empty patch did not change hashed vllm_ascend source tree")

    if diagnostic:
        return _verify_diagnostic_profile(
            output,
            prepared=prepared,
            policy=policy,
            base_ident=base_ident,
            cand_ident=cand_ident,
            cand_ident_sha=cand_ident_sha,
        )
    if (
        (output / "candidate" / "profile.json").exists()
        or (output / "candidate" / "profile.json").is_symlink()
    ):
        raise ValueError("Scored evaluation must not contain diagnostic profile artifacts")

    rc, assess_report, stderr = _run_benchmark_cli(
        [
            "assess",
            "--prepared",
            str(prepared),
            "--baseline",
            str(output / "baseline"),
            "--candidate",
            str(output / "candidate"),
            "--baseline-identity",
            str(base_ident_path),
            "--candidate-identity",
            str(cand_ident_path),
        ]
    )
    if rc not in (0, 1) or not assess_report:
        raise ValueError(f"Offline assessment failed (rc={rc}): {stderr}")

    return build_iterative_result(
        policy=policy,
        assess_report=assess_report,
        candidate=candidate,
        patch=patch,
        checkout_tree=expected_tree,
    )


def _reproduce_static_failure(candidate: Path, settings: dict) -> str | None:
    prepared = Path(settings["prepared"])
    baseline_bytes = (prepared / "baseline.py").read_bytes()
    try:
        patch = read_patch(candidate, baseline_bytes=baseline_bytes)
    except ValueError:
        return "invalid_patch_encoding"
    commit = settings["baseline_vllm_ascend_commit"]
    try:
        _validate_patch_offline(Path(settings["repo"]), commit, patch)
    except PatchScopeError:
        return "patch_scope_violation"
    except PatchApplyError:
        return "patch_apply_failed"
    except PatchSyntaxError:
        return "patch_syntax_error"
    return None


_EXCEPTION_RE = re.compile(r"\b(\w+(?:Error|Exception)):")
_DIAGNOSTIC_RE = re.compile(r"^(\w+Error) at (.+):(\d+)$")
_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+)')
_PROCESS_RE = re.compile(r"\(([A-Za-z_]\w* pid=\d+)\)")
_ACLNN_PARAM_RE = re.compile(r"\b(?:AclNN_Parameter_Error|Invalid_Argument\w*)\(")
_UNEXPECTED_KW_RE = re.compile(
    r"TypeError:\s+([A-Za-z_][\w.]*)\(\)\s+got an unexpected keyword argument '([A-Za-z_]\w*)'"
)
_MISSING_ARG_RE = re.compile(
    r"TypeError:\s+([A-Za-z_][\w.]*)\(\)\s+missing \d+ required "
    r"(positional|keyword-only) arguments?:\s+(.+)"
)
_POSITIONAL_ARITY_RE = re.compile(
    r"TypeError:\s+([A-Za-z_][\w.]*)\(\)\s+takes (?:from (\d+) to )?(\d+) "
    r"positional arguments? but (\d+) (?:was|were) given"
)
_QUOTED_ARG_RE = re.compile(r"'([A-Za-z_]\w*)'")
_NATIVE_ERROR_RE = re.compile(r"\b(?:ERROR|FATAL|CRITICAL)\b", re.I)
_NATIVE_FAILURE_RE = re.compile(
    r"\bout of memory\b|\bOOM\b|failed to allocate|allocation failed|device (?:lost|unavailable)|"
    r"no space left|permission denied|connection (?:lost|closed|refused|reset|aborted)|"
    r"\bACL_ERROR\w*\b|"
    r"\btimed out\b|\btimeout (?:occurred|exceeded|expired|reached|waiting)\b|"
    r"\b(?:HCCL|NCCL|driver)\b.{0,80}\b(?:failed|failure|timed out|timeout occurred)\b",
    re.I,
)
_INFRA_EXCEPTION_KINDS = frozenset(
    {"MemoryError", "OutOfMemoryError", "OSError", "TimeoutError", "PermissionError"}
)


def _parse_signature_type_error(message: str) -> tuple | None:
    if match := _UNEXPECTED_KW_RE.match(message):
        return ("unexpected_kw", match[1], match[2])
    if match := _MISSING_ARG_RE.match(message):
        names = tuple(_QUOTED_ARG_RE.findall(match[3]))
        if names:
            return ("missing_arg", match[1], match[2], names)
        return None
    if match := _POSITIONAL_ARITY_RE.match(message):
        hi = int(match[3])
        lo = int(match[2]) if match[2] is not None else hi
        return ("positional_arity", match[1], lo, hi, int(match[4]))
    return None


def _scan_phase_evidence(
    log: Path, offset: int, environment_error
) -> tuple[bool, list[tuple[str, int, str]], list[tuple]]:
    """Scan the entire failed phase, vetoing infra faults and recording extra candidate sites."""
    location = re.compile(rf'(?:.*/)?({re.escape(ALLOWED_SCOPE)}[\w./-]+\.py)')
    steps: dict[str, int] = {}
    sites: dict[str, tuple[tuple[str, int], int]] = {}
    extra_sites: set[tuple[str, int, str]] = set()
    sig_errors: set[tuple] = set()
    with log.open(encoding="utf-8", errors="replace") as stream:
        stream.seek(offset)
        for line in stream:
            if _NATIVE_ERROR_RE.search(line) and _NATIVE_FAILURE_RE.search(line):
                return False, [], []
            process = _PROCESS_RE.search(line)
            key = process[1] if process else ""
            step = steps.get(key, 0) + 1
            steps[key] = step
            if "Traceback (most recent call last)" in line:
                if process is None:
                    sites.clear()
                else:
                    sites.pop(key, None)
            if 'File "' in line:
                frame = _FRAME_RE.search(line)
                if not frame or len(frame[2]) > 8:
                    if process is None:
                        sites.clear()
                    else:
                        sites.pop(key, None)
                    continue
                path, row = frame.groups()
                if match := location.fullmatch(path):
                    sites[key] = ((match[1], int(row)), step)
                elif "/torch/nn/" in path or path.endswith("/torch/_ops.py"):
                    if key in sites:
                        sites[key] = (sites[key][0], step)
                else:
                    if process is None:
                        sites.clear()
                    else:
                        sites.pop(key, None)
                continue
            error = _EXCEPTION_RE.search(line)
            if not error:
                continue
            kind = error[1]
            message = line[error.start() :].strip()
            if kind in _INFRA_EXCEPTION_KINDS or environment_error(message):
                return False, [], []
            if sig := _parse_signature_type_error(message):
                sig_errors.add(sig)
            entry = sites.pop(key, None)
            if not entry:
                continue
            (site_path, site_row), frame_step = entry
            if (
                step - frame_step > 5
                or ".." in Path(site_path).parts
                or len(site_path) > 256
                or not site_row
            ):
                continue
            if (kind == "RuntimeError" and _ACLNN_PARAM_RE.search(message)) or (
                kind == "ValidationError"
            ):
                extra_sites.add((site_path, site_row, kind))
    return True, sorted(extra_sites), sorted(sig_errors)


_TRY_TYPES = tuple(t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None)
_MATCH_TYPE = getattr(ast, "Match", None)


def _compound_key(node: ast.stmt) -> tuple | None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return (type(node).__name__, node.name)
    if isinstance(node, (ast.If, ast.While)):
        return (type(node).__name__, ast.dump(node.test))
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return (type(node).__name__, ast.dump(node.target), ast.dump(node.iter))
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return (type(node).__name__, tuple(ast.dump(item) for item in node.items))
    if isinstance(node, _TRY_TYPES):
        return (type(node).__name__,)
    if _MATCH_TYPE is not None and isinstance(node, _MATCH_TYPE):
        return ("Match", ast.dump(node.subject))
    return None


def _compound_header_info(node: ast.stmt) -> tuple[int, int, str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        header_end = max(node.lineno, node.body[0].lineno - 1) if node.body else node.lineno
        start = min((d.lineno for d in node.decorator_list), default=node.lineno)
        decos = [ast.dump(d) for d in node.decorator_list]
        ret = ast.dump(node.returns) if node.returns else ""
        return start, header_end, f"def:{node.name}:{ast.dump(node.args)}:{decos}:{ret}"
    if isinstance(node, ast.ClassDef):
        header_end = max(node.lineno, node.body[0].lineno - 1) if node.body else node.lineno
        start = min((d.lineno for d in node.decorator_list), default=node.lineno)
        bases = [ast.dump(b) for b in node.bases]
        kws = [ast.dump(k) for k in node.keywords]
        decos = [ast.dump(d) for d in node.decorator_list]
        return start, header_end, f"class:{node.name}:{bases}:{kws}:{decos}"
    if isinstance(node, (ast.If, ast.While)):
        end = node.test.end_lineno or node.lineno
        return node.lineno, end, f"{type(node).__name__}:{ast.dump(node.test)}"
    if isinstance(node, (ast.For, ast.AsyncFor)):
        end = node.iter.end_lineno or node.lineno
        fp = f"{type(node).__name__}:{ast.dump(node.target)}:{ast.dump(node.iter)}"
        return node.lineno, end, fp
    if isinstance(node, (ast.With, ast.AsyncWith)):
        end = max((item.context_expr.end_lineno or node.lineno) for item in node.items)
        items = [ast.dump(item) for item in node.items]
        return node.lineno, end, f"{type(node).__name__}:{items}"
    if _MATCH_TYPE is not None and isinstance(node, _MATCH_TYPE):
        end = node.subject.end_lineno or node.lineno
        return node.lineno, end, f"Match:{ast.dump(node.subject)}"
    return node.lineno, node.lineno, type(node).__name__


def _compound_header_nodes(node: ast.stmt) -> tuple[ast.AST, ...]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        parts: list[ast.AST] = [node.args, *node.decorator_list]
        if node.returns is not None:
            parts.append(node.returns)
        return tuple(parts)
    if isinstance(node, ast.ClassDef):
        return tuple([*node.bases, *node.keywords, *node.decorator_list])
    if isinstance(node, (ast.If, ast.While)):
        return (node.test,)
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return (node.target, node.iter)
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return tuple(node.items)
    if _MATCH_TYPE is not None and isinstance(node, _MATCH_TYPE):
        return (node.subject,)
    return ()


def _split_if_chain(
    node: ast.If,
) -> tuple[list[tuple[ast.If, ast.expr, list[ast.stmt]]], list[ast.stmt]]:
    branches: list[tuple[ast.If, ast.expr, list[ast.stmt]]] = []
    cur: ast.If = node
    while True:
        branches.append((cur, cur.test, cur.body))
        if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
            cur = cur.orelse[0]
        else:
            return branches, cur.orelse


def _compare_if(
    base_node: ast.If,
    cand_node: ast.If,
    changed_ranges: list[tuple[int, int]],
    changed_stmts: list[tuple[int, int, tuple[ast.AST, ...], tuple[ast.AST, ...]]],
) -> None:
    b_branches, b_else = _split_if_chain(base_node)
    c_branches, c_else = _split_if_chain(cand_node)
    if len(b_branches) == len(c_branches) == 1:
        _, _, base_fp = _compound_header_info(base_node)
        start, end, cand_fp = _compound_header_info(cand_node)
        if cand_fp != base_fp:
            changed_ranges.append((start, end))
            changed_stmts.append(
                (start, end, _compound_header_nodes(cand_node), _compound_header_nodes(base_node))
            )
            if b_else and c_else:
                b_body_d = [ast.dump(s) for s in base_node.body]
                b_else_d = [ast.dump(s) for s in b_else]
                c_body_d = [ast.dump(s) for s in cand_node.body]
                c_else_d = [ast.dump(s) for s in c_else]
                if b_body_d == c_else_d or b_else_d == c_body_d:
                    _align_block(base_node.body, c_else, changed_ranges, changed_stmts)
                    _align_block(b_else, cand_node.body, changed_ranges, changed_stmts)
                    return
        _align_block(base_node.body, cand_node.body, changed_ranges, changed_stmts)
        _align_block(b_else, c_else, changed_ranges, changed_stmts)
        return

    b_keys = [ast.dump(test) for _, test, _ in b_branches]
    c_keys = [ast.dump(test) for _, test, _ in c_branches]
    b_counts = Counter(b_keys)
    c_counts = Counter(c_keys)
    b_unique = {k: i for i, k in enumerate(b_keys) if b_counts[k] == 1}
    paired_b: set[int] = set()
    paired_c: set[int] = set()
    for j, ckey in enumerate(c_keys):
        if c_counts[ckey] == 1 and ckey in b_unique:
            bi = b_unique[ckey]
            paired_b.add(bi)
            paired_c.add(j)
            _align_block(b_branches[bi][2], c_branches[j][2], changed_ranges, changed_stmts)
    rem_b = [b_branches[i] for i in range(len(b_branches)) if i not in paired_b]
    rem_c = [c_branches[j] for j in range(len(c_branches)) if j not in paired_c]
    if len(rem_b) == len(rem_c) == 1:
        b_if, _, b_body = rem_b[0]
        c_if, _, c_body = rem_c[0]
        start, end, _ = _compound_header_info(c_if)
        changed_ranges.append((start, end))
        changed_stmts.append(
            (start, end, _compound_header_nodes(c_if), _compound_header_nodes(b_if))
        )
        _align_block(b_body, c_body, changed_ranges, changed_stmts)
    elif not rem_b:
        base_stmt_dumps, base_header_fps = _stmt_fingerprints([base_node])
        for c_if, _, c_body in rem_c:
            start, end, header_fp = _compound_header_info(c_if)
            if header_fp not in base_header_fps:
                changed_ranges.append((start, end))
                changed_stmts.append((start, end, _compound_header_nodes(c_if), ()))
            for stmt in c_body:
                _record_new_stmt(
                    stmt, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
                )
    if b_else or not rem_b:
        _align_block(b_else, c_else, changed_ranges, changed_stmts)
    elif c_else:
        rem_stmt_dumps, rem_header_fps = _stmt_fingerprints(
            [s for _, _, body in rem_b for s in body]
        )
        for stmt in c_else:
            _record_new_stmt(stmt, rem_stmt_dumps, rem_header_fps, changed_ranges, changed_stmts)


def _compare_compound(
    base_node: ast.stmt,
    cand_node: ast.stmt,
    changed_ranges: list[tuple[int, int]],
    changed_stmts: list[tuple[int, int, tuple[ast.AST, ...], tuple[ast.AST, ...]]],
) -> None:
    if isinstance(base_node, ast.If) and isinstance(cand_node, ast.If):
        _compare_if(base_node, cand_node, changed_ranges, changed_stmts)
        return
    _, _, base_fp = _compound_header_info(base_node)
    start, end, cand_fp = _compound_header_info(cand_node)
    if cand_fp != base_fp:
        changed_ranges.append((start, end))
        changed_stmts.append(
            (start, end, _compound_header_nodes(cand_node), _compound_header_nodes(base_node))
        )
    if isinstance(base_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        _align_block(base_node.body, cand_node.body, changed_ranges, changed_stmts)
    elif isinstance(base_node, (ast.While, ast.For, ast.AsyncFor)):
        _align_block(base_node.body, cand_node.body, changed_ranges, changed_stmts)
        _align_block(base_node.orelse, cand_node.orelse, changed_ranges, changed_stmts)
    elif isinstance(base_node, (ast.With, ast.AsyncWith)):
        _align_block(base_node.body, cand_node.body, changed_ranges, changed_stmts)
    elif isinstance(base_node, _TRY_TYPES):
        _align_block(base_node.body, cand_node.body, changed_ranges, changed_stmts)
        _align_handlers(base_node.handlers, cand_node.handlers, changed_ranges, changed_stmts)
        _align_block(base_node.orelse, cand_node.orelse, changed_ranges, changed_stmts)
        _align_block(base_node.finalbody, cand_node.finalbody, changed_ranges, changed_stmts)
    elif _MATCH_TYPE is not None and isinstance(base_node, _MATCH_TYPE):
        _align_match_cases(base_node.cases, cand_node.cases, changed_ranges, changed_stmts)


def _stmt_fingerprints(stmts: list[ast.stmt]) -> tuple[set[str], set[str]]:
    stmt_dumps: set[str] = set()
    header_fps: set[str] = set()

    def walk_block(items: list[ast.stmt]) -> None:
        for node in items:
            stmt_dumps.add(ast.dump(node))
            if _compound_key(node) is not None:
                header_fps.add(_compound_header_info(node)[2])
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk_block(node.body)
            elif isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor)):
                walk_block(node.body)
                walk_block(node.orelse)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                walk_block(node.body)
            elif isinstance(node, _TRY_TYPES):
                walk_block(node.body)
                for handler in node.handlers:
                    htype = ast.dump(handler.type) if handler.type else ""
                    header_fps.add(f"Except:{htype}:{handler.name or ''}")
                    walk_block(handler.body)
                walk_block(node.orelse)
                walk_block(node.finalbody)
            elif _MATCH_TYPE is not None and isinstance(node, _MATCH_TYPE):
                for case in node.cases:
                    walk_block(case.body)

    walk_block(stmts)
    return stmt_dumps, header_fps


def _record_new_stmt(
    node: ast.stmt,
    base_stmt_dumps: set[str],
    base_header_fps: set[str],
    changed_ranges: list[tuple[int, int]],
    changed_stmts: list[tuple[int, int, tuple[ast.AST, ...], tuple[ast.AST, ...]]],
) -> None:
    if ast.dump(node) in base_stmt_dumps:
        return
    if _compound_key(node) is None:
        end = node.end_lineno or node.lineno
        changed_ranges.append((node.lineno, end))
        changed_stmts.append((node.lineno, end, (node,), ()))
        return
    start, end, header_fp = _compound_header_info(node)
    if header_fp not in base_header_fps:
        changed_ranges.append((start, end))
        header_nodes = _compound_header_nodes(node)
        if header_nodes:
            changed_stmts.append((start, end, header_nodes, ()))
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        for child in node.body:
            _record_new_stmt(
                child, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
            )
    elif isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor)):
        for child in node.body:
            _record_new_stmt(
                child, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
            )
        for child in node.orelse:
            _record_new_stmt(
                child, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
            )
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        for child in node.body:
            _record_new_stmt(
                child, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
            )
    elif isinstance(node, _TRY_TYPES):
        for child in node.body:
            _record_new_stmt(
                child, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
            )
        for handler in node.handlers:
            htype = ast.dump(handler.type) if handler.type else ""
            if f"Except:{htype}:{handler.name or ''}" not in base_header_fps:
                hend = (handler.type.end_lineno if handler.type else None) or handler.lineno
                changed_ranges.append((handler.lineno, hend))
            for child in handler.body:
                _record_new_stmt(
                    child, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
                )
        for child in node.orelse:
            _record_new_stmt(
                child, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
            )
        for child in node.finalbody:
            _record_new_stmt(
                child, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
            )
    elif _MATCH_TYPE is not None and isinstance(node, _MATCH_TYPE):
        for case in node.cases:
            for child in case.body:
                _record_new_stmt(
                    child, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
                )


def _align_handlers(
    base_handlers: list[ast.ExceptHandler],
    cand_handlers: list[ast.ExceptHandler],
    changed_ranges: list[tuple[int, int]],
    changed_stmts: list[tuple[int, int, tuple[ast.AST, ...], tuple[ast.AST, ...]]],
) -> None:
    def _hkey(handler: ast.ExceptHandler) -> tuple[str, str]:
        return (ast.dump(handler.type) if handler.type else "", handler.name or "")

    base_by_key = Counter(_hkey(h) for h in base_handlers)
    cand_by_key = Counter(_hkey(h) for h in cand_handlers)
    base_unique = {_hkey(h): i for i, h in enumerate(base_handlers) if base_by_key[_hkey(h)] == 1}
    paired_b: set[int] = set()
    paired_c: set[int] = set()
    for idx, ch in enumerate(cand_handlers):
        key = _hkey(ch)
        if cand_by_key[key] == 1 and key in base_unique:
            bi = base_unique[key]
            paired_b.add(bi)
            paired_c.add(idx)
            _align_block(base_handlers[bi].body, ch.body, changed_ranges, changed_stmts)
    rem_b = [h for i, h in enumerate(base_handlers) if i not in paired_b]
    rem_c = [h for i, h in enumerate(cand_handlers) if i not in paired_c]
    if len(rem_b) == len(rem_c) == 1:
        bh, ch = rem_b[0], rem_c[0]
        if _hkey(bh) != _hkey(ch):
            hend = (ch.type.end_lineno if ch.type else None) or ch.lineno
            changed_ranges.append((ch.lineno, hend))
        _align_block(bh.body, ch.body, changed_ranges, changed_stmts)
    elif not rem_b:
        base_stmt_dumps, base_header_fps = _stmt_fingerprints(
            [s for h in base_handlers for s in h.body]
        )
        for ch in rem_c:
            hend = (ch.type.end_lineno if ch.type else None) or ch.lineno
            changed_ranges.append((ch.lineno, hend))
            for stmt in ch.body:
                _record_new_stmt(
                    stmt, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
                )


def _align_match_cases(
    base_cases: list,
    cand_cases: list,
    changed_ranges: list[tuple[int, int]],
    changed_stmts: list[tuple[int, int, tuple[ast.AST, ...], tuple[ast.AST, ...]]],
) -> None:
    def _ckey(case) -> tuple[str, str]:
        return (ast.dump(case.pattern), ast.dump(case.guard) if case.guard else "")

    base_by_key = Counter(_ckey(c) for c in base_cases)
    cand_by_key = Counter(_ckey(c) for c in cand_cases)
    base_unique = {_ckey(c): i for i, c in enumerate(base_cases) if base_by_key[_ckey(c)] == 1}
    paired_b: set[int] = set()
    paired_c: set[int] = set()
    for idx, cc in enumerate(cand_cases):
        key = _ckey(cc)
        if cand_by_key[key] == 1 and key in base_unique:
            bi = base_unique[key]
            paired_b.add(bi)
            paired_c.add(idx)
            _align_block(base_cases[bi].body, cc.body, changed_ranges, changed_stmts)
    rem_b = [c for i, c in enumerate(base_cases) if i not in paired_b]
    rem_c = [c for i, c in enumerate(cand_cases) if i not in paired_c]
    if len(rem_b) == len(rem_c) == 1:
        _align_block(rem_b[0].body, rem_c[0].body, changed_ranges, changed_stmts)
    elif not rem_b:
        base_stmt_dumps, base_header_fps = _stmt_fingerprints(
            [s for c in base_cases for s in c.body]
        )
        for cc in rem_c:
            for stmt in cc.body:
                _record_new_stmt(
                    stmt, base_stmt_dumps, base_header_fps, changed_ranges, changed_stmts
                )


def _align_block(
    base_stmts: list[ast.stmt],
    cand_stmts: list[ast.stmt],
    changed_ranges: list[tuple[int, int]],
    changed_stmts: list[tuple[int, int, tuple[ast.AST, ...], tuple[ast.AST, ...]]],
) -> None:
    base_dumps = [ast.dump(s) for s in base_stmts]
    cand_dumps = [ast.dump(s) for s in cand_stmts]
    prefix = 0
    limit = min(len(base_dumps), len(cand_dumps))
    while prefix < limit and base_dumps[prefix] == cand_dumps[prefix]:
        prefix += 1
    b_end = len(base_dumps)
    c_end = len(cand_dumps)
    while b_end > prefix and c_end > prefix and base_dumps[b_end - 1] == cand_dumps[c_end - 1]:
        b_end -= 1
        c_end -= 1
    b_mid = base_stmts[prefix:b_end]
    c_mid = cand_stmts[prefix:c_end]
    if not c_mid:
        return
    b_mid_dumps = base_dumps[prefix:b_end]
    c_mid_dumps = cand_dumps[prefix:c_end]
    b_unmatched: list[ast.stmt] = []
    c_unmatched: list[ast.stmt] = []
    matcher = difflib.SequenceMatcher(None, b_mid_dumps, c_mid_dumps, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("delete", "replace"):
            b_unmatched.extend(b_mid[i1:i2])
        if tag in ("insert", "replace"):
            c_unmatched.extend(c_mid[j1:j2])
    if not c_unmatched:
        return

    b_all_stmt_dumps, b_all_header_fps = _stmt_fingerprints(b_unmatched)
    paired_b: set[int] = set()
    paired_c: set[int] = set()

    b_dump_indices: dict[str, list[int]] = {}
    for i, bnode in enumerate(b_unmatched):
        b_dump_indices.setdefault(ast.dump(bnode), []).append(i)
    for j, cnode in enumerate(c_unmatched):
        indices = b_dump_indices.get(ast.dump(cnode))
        if indices:
            bi = indices.pop(0)
            paired_b.add(bi)
            paired_c.add(j)

    b_key_counts = Counter(
        _compound_key(b_unmatched[i])
        for i in range(len(b_unmatched))
        if i not in paired_b and _compound_key(b_unmatched[i]) is not None
    )
    c_key_counts = Counter(
        _compound_key(c_unmatched[j])
        for j in range(len(c_unmatched))
        if j not in paired_c and _compound_key(c_unmatched[j]) is not None
    )
    b_unique = {
        _compound_key(b_unmatched[i]): i
        for i in range(len(b_unmatched))
        if i not in paired_b and b_key_counts.get(_compound_key(b_unmatched[i])) == 1
    }
    for j, cnode in enumerate(c_unmatched):
        if j in paired_c:
            continue
        ckey = _compound_key(cnode)
        if ckey is not None and c_key_counts.get(ckey) == 1 and ckey in b_unique:
            bi = b_unique[ckey]
            paired_b.add(bi)
            paired_c.add(j)
            _compare_compound(b_unmatched[bi], cnode, changed_ranges, changed_stmts)

    def_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    b_type_counts = Counter(
        type(b_unmatched[i])
        for i in range(len(b_unmatched))
        if i not in paired_b
        and _compound_key(b_unmatched[i]) is not None
        and not isinstance(b_unmatched[i], def_types)
    )
    c_type_counts = Counter(
        type(c_unmatched[j])
        for j in range(len(c_unmatched))
        if j not in paired_c
        and _compound_key(c_unmatched[j]) is not None
        and not isinstance(c_unmatched[j], def_types)
    )
    b_unique_type = {
        type(b_unmatched[i]): i
        for i in range(len(b_unmatched))
        if i not in paired_b
        and not isinstance(b_unmatched[i], def_types)
        and b_type_counts.get(type(b_unmatched[i])) == 1
    }
    for j, cnode in enumerate(c_unmatched):
        if j in paired_c or isinstance(cnode, def_types):
            continue
        ctype = type(cnode)
        if c_type_counts.get(ctype) == 1 and ctype in b_unique_type:
            bi = b_unique_type[ctype]
            paired_b.add(bi)
            paired_c.add(j)
            _compare_compound(b_unmatched[bi], cnode, changed_ranges, changed_stmts)

    rem_b = [b_unmatched[i] for i in range(len(b_unmatched)) if i not in paired_b]
    rem_c = [c_unmatched[j] for j in range(len(c_unmatched)) if j not in paired_c]
    rem_b_compound_types = {
        type(b)
        for b in rem_b
        if _compound_key(b) is not None and not isinstance(b, def_types)
    }
    rem_b_def_keys = {_compound_key(b) for b in rem_b if isinstance(b, def_types)}
    rem_b_leaf_nodes = tuple(b for b in rem_b if _compound_key(b) is None)
    for cnode in rem_c:
        if ast.dump(cnode) in b_all_stmt_dumps:
            continue
        ckey = _compound_key(cnode)
        if ckey is not None:
            if isinstance(cnode, def_types):
                if ckey in rem_b_def_keys:
                    continue
            elif type(cnode) in rem_b_compound_types:
                continue
            _record_new_stmt(
                cnode, b_all_stmt_dumps, b_all_header_fps, changed_ranges, changed_stmts
            )
            continue
        end = cnode.end_lineno or cnode.lineno
        changed_ranges.append((cnode.lineno, end))
        changed_stmts.append((cnode.lineno, end, (cnode,), rem_b_leaf_nodes))


def _changed_file_regions(
    engine: Path, path: str
) -> tuple[
    list[tuple[int, int]],
    list[tuple[int, int, tuple[ast.AST, ...], tuple[ast.AST, ...]]],
]:
    base_tree = ast.parse(_baseline_file_bytes(engine, path))
    cand_tree = ast.parse((engine / path).read_bytes())
    changed_ranges: list[tuple[int, int]] = []
    changed_stmts: list[tuple[int, int, tuple[ast.AST, ...], tuple[ast.AST, ...]]] = []
    if isinstance(base_tree, ast.Module) and isinstance(cand_tree, ast.Module):
        _align_block(base_tree.body, cand_tree.body, changed_ranges, changed_stmts)
    return changed_ranges, changed_stmts


def _scoped_functions(
    tree: ast.AST,
) -> list[tuple[tuple[str, ...], ast.FunctionDef | ast.AsyncFunctionDef]]:
    found: list[tuple[tuple[str, ...], ast.FunctionDef | ast.AsyncFunctionDef]] = []

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.append((scope, node))
            scope = (*scope, node.name)
        elif isinstance(node, ast.ClassDef):
            scope = (*scope, node.name)
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, ("<module>",))
    return found


def _baseline_file_bytes(engine: Path, path: str) -> bytes:
    try:
        return subprocess.check_output(
            ["git", "show", f"HEAD:{path}"], cwd=engine, stderr=subprocess.DEVNULL, timeout=30
        )
    except subprocess.CalledProcessError:
        return b""


def _edited_statement_changed(engine: Path, path: str, row: int) -> bool:
    changed_ranges, _ = _changed_file_regions(engine, path)
    return any(start <= row <= end for start, end in changed_ranges)


def _edited_call_site(engine: Path, path: str, row: int, added: dict) -> bool:
    _, changed_stmts = _changed_file_regions(engine, path)
    for stmt_start, stmt_end, cand_nodes, base_nodes in changed_stmts:
        if not (stmt_start <= row <= stmt_end):
            continue
        base_calls = Counter(
            ast.dump(n)
            for root in base_nodes
            for n in ast.walk(root)
            if isinstance(n, ast.Call)
        )
        cand_call_nodes = [
            n for root in cand_nodes for n in ast.walk(root) if isinstance(n, ast.Call)
        ]
        cand_calls = Counter(ast.dump(n) for n in cand_call_nodes)
        for call in cand_call_nodes:
            end = call.end_lineno or call.lineno
            if call.lineno != row:
                continue
            if not any((path, line_no) in added for line_no in range(call.lineno, end + 1)):
                continue
            if cand_calls[ast.dump(call)] > base_calls[ast.dump(call)]:
                return True
    return False


def _arg_spec(args: ast.arguments) -> dict:
    pos_all = [*args.posonlyargs, *args.args]
    min_pos = len(pos_all) - len(args.defaults)
    max_pos = None if args.vararg is not None else len(pos_all)
    return {
        "min_pos": min_pos,
        "max_pos": max_pos,
        "req_pos": {arg.arg for arg in pos_all[:min_pos]},
        "req_kw": {
            arg.arg
            for arg, default in zip(args.kwonlyargs, args.kw_defaults)
            if default is None
        },
        "kw_accepts": {arg.arg for arg in (*args.args, *args.kwonlyargs)},
        "has_kwarg": args.kwarg is not None,
    }


def _signature_causes_error(
    base_args: ast.arguments, cand_args: ast.arguments, sig_error: tuple
) -> bool:
    base = _arg_spec(base_args)
    cand = _arg_spec(cand_args)
    kind = sig_error[0]
    if kind == "unexpected_kw":
        arg = sig_error[2]
        base_accepted = base["has_kwarg"] or arg in base["kw_accepts"]
        cand_accepted = cand["has_kwarg"] or arg in cand["kw_accepts"]
        return base_accepted and not cand_accepted
    if kind == "missing_arg":
        arg_kind, names = sig_error[2], sig_error[3]
        bucket = "req_pos" if arg_kind == "positional" else "req_kw"
        return all(name in cand[bucket] and name not in base[bucket] for name in names)
    if kind == "positional_arity":
        lo, hi, given = sig_error[2], sig_error[3], sig_error[4]
        if cand["min_pos"] != lo or cand["max_pos"] != hi or given <= hi:
            return False
        return base["max_pos"] is None or base["max_pos"] >= given
    return False


def _edited_signature_site(
    engine: Path, changed_py: list[str], sig_error: tuple, added: dict
) -> tuple[str, int] | None:
    qual_parts = sig_error[1].split(".")
    func_name = qual_parts[-1]
    expected_scope = ("<module>", *qual_parts[:-1])
    for path in changed_py:
        base_matches = [
            fn
            for scope, fn in _scoped_functions(ast.parse(_baseline_file_bytes(engine, path)))
            if scope == expected_scope and fn.name == func_name
        ]
        if len(base_matches) != 1:
            continue
        base_fn = base_matches[0]
        cand_matches = [
            fn
            for scope, fn in _scoped_functions(ast.parse((engine / path).read_bytes()))
            if scope == expected_scope and fn.name == func_name
        ]
        if len(cand_matches) != 1:
            continue
        cand_fn = cand_matches[0]
        header_end = (
            max(cand_fn.lineno, cand_fn.body[0].lineno - 1) if cand_fn.body else cand_fn.lineno
        )
        if not any((path, line_no) in added for line_no in range(cand_fn.lineno, header_end + 1)):
            continue
        if _signature_causes_error(base_fn.args, cand_fn.args, sig_error):
            return path, cand_fn.lineno
    return None


def service_failure(output: Path, repo: Path | str, commit: str, log_offset: int) -> dict | None:
    """Attribute a 1P1D candidate service failure deterministically at run and replay time."""
    if type(log_offset) is not int or log_offset < 0:
        return None
    output_path = Path(output)
    if output_path.is_symlink() or not output_path.is_dir():
        return None
    server_log = output_path / "server.log"
    if server_log.is_symlink() or not server_log.is_file():
        return None
    patch_path = output_path / "engine.patch"
    if patch_path.is_symlink() or not patch_path.is_file():
        return None
    helper = Path(__file__).with_name("candidate_errors.py")
    if helper.is_file():
        loaded = runpy.run_path(str(helper))
        startup_failure = loaded["startup_failure"]
        candidate_diagnostic = loaded["candidate_diagnostic"]
    else:
        from inferrsi.benchmark.candidate_errors import candidate_diagnostic, startup_failure

    patch = patch_path.read_bytes()
    resolved_output = output_path.resolve()

    def refine_diagnostic(log, added, diagnostic, environment_error):
        clear, extra_sites, sig_errors = _scan_phase_evidence(log, log_offset, environment_error)
        if not clear:
            return None
        changed = {path for path, _ in added}
        direct_match = _DIAGNOSTIC_RE.fullmatch(diagnostic) if diagnostic else None
        observations = set()
        if not direct_match:
            candidate_diagnostic(
                log,
                ALLOWED_SCOPE,
                lambda path, row: added.get((path, row)),
                observations=observations,
                log_offset=log_offset,
            )
        candidates = sorted(
            {
                *((path, row, kind) for path, row, kind, _, _ in observations if path in changed),
                *(site for site in extra_sites if site[0] in changed),
            }
        )
        changed_py = sorted(
            path for path in changed if path.startswith(ALLOWED_SCOPE) and path.endswith(".py")
        )
        if not direct_match and not candidates and not (sig_errors and changed_py):
            return None
        with tempfile.TemporaryDirectory(prefix="inferrsi-pd-error-") as tmp:
            engine = Path(tmp) / "engine"
            checkout_and_patch(Path(repo), commit, patch, engine)
            if direct_match:
                diag_path, diag_row = direct_match[2], int(direct_match[3])
                if diag_path in changed and _edited_statement_changed(engine, diag_path, diag_row):
                    return diagnostic
            for path, row, kind in candidates:
                if _edited_call_site(engine, path, row, added):
                    return f"{kind} at {path}:{row}"
            for sig_error in sig_errors:
                matched = _edited_signature_site(engine, changed_py, sig_error, added)
                if matched is not None:
                    return f"TypeError at {matched[0]}:{matched[1]}"
        return None

    return startup_failure(
        resolved_output,
        patch,
        ALLOWED_SCOPE,
        ("server.log",),
        log_offset=log_offset,
        refine_diagnostic=refine_diagnostic,
    )


def assess(directory: Path, settings: dict, execution: dict) -> dict:
    output = Path(directory) / "measurement"
    result_path = output / "result.json"
    if not result_path.is_file() or result_path.is_symlink():
        reason = (
            "launcher_cleanup_failed"
            if execution.get("returncode") == CLEANUP_FAILURE_EXIT_CODE
            else "missing_or_failed_evaluation"
        )
        return {
            "status": "infrastructure_failure",
            "verdict": "INCONCLUSIVE",
            "reason": reason,
            "score": None,
        }

    prepared = Path(settings["prepared"])
    if _collect_tree_hashes(prepared) != settings["prepared_files"]:
        raise ValueError("Prepared task files changed after freeze")

    candidate = Path(directory) / "candidate.py"
    recorded = json.loads(result_path.read_bytes())

    if (
        execution.get("returncode") == NATIVE_BUILD_FAILED_EXIT_CODE
        and execution.get("status") == "failed"
        and recorded.get("status") == "candidate_failure"
        and recorded.get("reason") == "native_build_failed"
    ):
        files = _collect_tree_hashes(output, prefix="measurement/")
        build_log = output / "build.log"
        if (
            (output / "checkout-receipt.json").exists()
            or (output / "checkout-receipt.json").is_symlink()
            or (output / "server.log").exists()
            or (output / "server.log").is_symlink()
            or not build_log.is_file()
            or build_log.is_symlink()
        ):
            raise ValueError("Invalid native build failure evidence")
        patch = _check_inputs(output, candidate, settings)
        commit = settings["baseline_vllm_ascend_commit"]
        expected_tree, _, changed_files = _validate_patch_offline_with_files(
            Path(settings["repo"]), commit, patch
        )
        if not any(_is_native_build_path(rel) for rel in changed_files):
            raise ValueError("Native build failure requires an edited native source path")
        expected_third_party = _hash_third_party_manifest(Path(settings["repo"]))
        if expected_third_party != settings["third_party_sha256"]:
            raise ValueError("csrc/third_party native headers in --repo changed after freeze")
        rc = recorded.get("build_returncode")
        if type(rc) is not int or not 1 <= rc <= 125:
            raise ValueError("Invalid native build return code")
        if build_log.stat().st_size > _MAX_BUILD_LOG_BYTES + 4096:
            raise ValueError("Native build log exceeds bounded size limit")
        log_text = build_log.read_text(encoding="utf-8", errors="replace")
        if not _is_attributable_native_build_failure(log_text, changed_files=changed_files):
            raise ValueError(
                "Build error is not attributable to candidate native source "
                "and cannot be classified as candidate failure"
            )
        expected_payload = {
            **candidate_failure_result(candidate, "native_build_failed"),
            "diagnostic": _extract_build_diagnostic(log_text),
            "build_returncode": rc,
            "build_log_sha256": sha_file(build_log),
            "third_party_sha256": expected_third_party,
            "patch_sha256": sha_bytes(patch),
            "commit": commit,
            "tree": expected_tree,
        }
        if recorded != expected_payload:
            raise ValueError("Native build failure record disagrees with replay evidence")
        return {
            **candidate_failure_result(candidate, "native_build_failed"),
            "diagnostic": recorded["diagnostic"],
            "quality_passed": None,
            "evidence_files": files,
        }

    if (
        execution.get("returncode") == CANDIDATE_CODE_ERROR_EXIT_CODE
        and execution.get("status") == "failed"
    ):
        files = _collect_tree_hashes(output, prefix="measurement/")
        offset = recorded.get("log_offset", 0)
        server_log = output / "server.log"
        proof = execution.get("box_execution")
        if (
            (output / "checkout-receipt.json").exists()
            or (output / "checkout-receipt.json").is_symlink()
            or (output / "box-receipt.json").exists()
            or (output / "box-receipt.json").is_symlink()
            or (isinstance(proof, dict) and proof.get("cleanup_verified") is not True)
            or type(offset) is not int
            or offset < 0
            or not server_log.is_file()
            or server_log.is_symlink()
            or offset >= server_log.stat().st_size
        ):
            raise ValueError("Invalid candidate failure evidence")
        patch = _check_inputs(output, candidate, settings)
        if not patch:
            raise ValueError("Invalid candidate failure evidence")
        commit = settings["baseline_vllm_ascend_commit"]
        _validate_patch_offline(Path(settings["repo"]), commit, patch)
        expected = service_failure(output, settings["repo"], commit, offset)
        if not expected or recorded != expected:
            raise ValueError("Invalid candidate failure evidence")
        return {
            **candidate_failure_result(candidate, "candidate_code_error"),
            "diagnostic": recorded["diagnostic"],
            "quality_passed": None,
            "evidence_files": files,
        }

    if (
        recorded.get("status") == "candidate_failure"
        and recorded.get("reason") in STATIC_FAILURE_REASONS
    ):
        reason = recorded["reason"]
        if (
            recorded != candidate_failure_result(candidate, reason)
            or execution.get("status") != "failed"
            or execution.get("returncode") != 2
        ):
            raise ValueError("Invalid candidate failure record or process status mismatch")
        reproduced = _reproduce_static_failure(candidate, settings)
        if reproduced != reason:
            raise ValueError(
                f"Recorded failure {reason!r} disagrees with reproduced {reproduced!r}"
            )
        return {
            **recorded,
            "quality_passed": None,
            "evidence_files": {"measurement/result.json": sha_file(result_path)},
        }

    data = evaluate_measurement(
        output, candidate, settings, proof=execution.get("box_execution")
    )
    changed = data["patch_sha256"] != sha_bytes(b"")
    raw_speedup = recorded.get("raw_speedup")
    # Only the libm aggregate may drift; its two recorded copies must agree.
    speedup = raw_speedup if changed else data["speedup"]
    if (
        execution.get("returncode") != 0
        or execution.get("status") != "completed"
        or not _positive(raw_speedup)
        or not _positive(recorded.get("speedup"))
        or math.nextafter(data["raw_speedup"], raw_speedup) != raw_speedup
        or (changed and (speedup > 1.0) != (data["speedup"] > 1.0))
        or recorded != {**data, "raw_speedup": raw_speedup, "speedup": speedup}
    ):
        raise ValueError("Evaluation result or process status mismatch")

    evidence_files = _collect_tree_hashes(output, prefix="measurement/")
    quality_ok = data["quality_passed"]
    reason = (
        "quality_or_guardrail_rejected"
        if not quality_ok
        else "target_reached"
        if data["target_met"]
        else "no_change"
        if not changed
        else "target_not_reached"
    )
    return {
        **data,
        "raw_speedup": raw_speedup,
        "speedup": speedup,
        "status": "completed" if quality_ok else "candidate_failure",
        "reason": reason,
        "eligible": bool(quality_ok and speedup > 1.0 and changed),
        "score": speedup if quality_ok else None,
        "evidence_files": evidence_files,
    }
