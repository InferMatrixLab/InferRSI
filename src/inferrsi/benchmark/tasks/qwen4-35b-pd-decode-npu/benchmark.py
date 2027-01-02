# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B 1P1D disaggregated Decode throughput task: CLI, collector, and assessor.

All task evaluation and CLI logic stays in this file with standard-library imports only
at module load time; the HuggingFace tokenizer is imported lazily inside ``collect``.
"""

import argparse
import ast
import collections
import concurrent.futures
import hashlib
import http.client
import io
import json
import math
import os
import random
import re
import runpy
import secrets
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_IMAGE_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SESSION_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([0-9eE.+\-]+)$"
)
_REPETITION_UNIT_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")
_MIN_PERIODIC_CHARS = 96

TASK_FILES = (
    "task.json",
    "workload.jsonl",
    "baseline.py",
    "model-assets.json",
    "sources.json",
    "TASK.md",
    "LICENSE",
    "benchmark.py",
    "optimization.py",
)
_STAGED_ARTIFACTS_SCOPE = "vllm_ascend/"
_PATCH_ALLOWED_PREFIXES = ("vllm_ascend/", "csrc/", "cmake/")
_PATCH_ALLOWED_FILES = frozenset({"CMakeLists.txt"})
_NATIVE_BUILD_PREFIXES = ("csrc/", "cmake/")
_NATIVE_BUILD_FILES = frozenset({"CMakeLists.txt"})
_PATCH_DISALLOWED_PREFIXES = (
    "csrc/build/",
    "csrc/build_cache/",
    "csrc/build_out/",
    "csrc/output/",
    "csrc/third_party/",
)
_PATCH_DISALLOWED_SUFFIXES = (".pyc", ".pyo", ".so", ".o", ".a", ".egg-info", ".run")
_BUILD_SCRATCH_REL_DIRS = (
    "build",
    "csrc/build",
    "csrc/build_cache",
    "csrc/build_out",
    "csrc/output",
    "csrc/third_party",
    ".deps",
)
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
_BUILD_LOG_HEAD_BYTES = 64 * 1024
_BUILD_LOG_TAIL_BYTES = _MAX_BUILD_LOG_BYTES - _BUILD_LOG_HEAD_BYTES
NATIVE_BUILD_FAILED_EXIT_CODE = 3
CANDIDATE_CODE_ERROR_EXIT_CODE = 3
CLEANUP_FAILURE_EXIT_CODE = 86


class _CleanupFailureError(RuntimeError):
    pass


class _ServiceFailure(RuntimeError):
    def __init__(self, message: str, *, log_offset: int = 0):
        super().__init__(message)
        self.log_offset = log_offset


class _PidHandle:
    def __init__(self, pid: int):
        self.pid = int(pid)

    def poll(self):
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return 1
        except PermissionError:
            return None
        try:
            stat_text = Path(f"/proc/{self.pid}/stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen >= 0:
                state = stat_text[rparen + 2 :].split()[0]
                if state in ("Z", "X"):
                    return 1
        except (OSError, IndexError):
            pass
        return None

_EN_SECTORS = (
    "north-relay",
    "west-archive",
    "central-ledger",
    "east-telemetry",
    "south-mirror",
    "orbital-buffer",
    "coastal-node",
    "alpine-vault",
)
_EN_EVENTS = (
    "checksum alignment remained within nominal drift bounds across replicated shards",
    "scheduled compaction finished without queueing backlog or checksum retries",
    "thermal telemetry stayed steady during sustained batch ingest verification",
    "cold storage manifest verification matched the signed hourly ledger digest",
    "ingress window rebalancing preserved tail latency within calibrated margins",
    "diagnostic heartbeat confirmed consistent epoch counters across peer links",
)
_ZH_SECTORS = (
    "华北中继节点",
    "西部归档集群",
    "中心账本分片",
    "华东遥测网关",
    "南部镜像库",
    "高空缓存阵列",
    "沿海同步站",
    "高原冷备仓",
)
_ZH_EVENTS = (
    "副本分片校验和保持在标称漂移阈值内未触发重传",
    "定时压缩归档按期完成且队列积压为零",
    "持续批量写入阶段设备温控与带宽曲线保持平稳",
    "冷存清单核验结果与整点签名摘要完全一致",
    "入口流量窗口再均衡使尾延迟稳定在基线区间",
    "链路心跳巡检确认对等节点的纪元计数连续无跳变",
)
_TRACKED_METRIC_KEYS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "external_prefix_cache_queries_total",
    "external_prefix_cache_hits_total",
    "spec_decode_num_drafts_total",
    "spec_decode_num_accepted_tokens_total",
    "num_preemptions_total",
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def positive(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and (
        math.isfinite(value) and value > 0
    )


def nonnegative(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and (
        math.isfinite(value) and value >= 0
    )


def _exceeds_regression_limit(value_ms: float, limit_ms: float) -> bool:
    # A percentage-derived limit can round just below equality. Cap the relative
    # tolerance at half a clock tick so even a long TTFT cannot hide a 1 ns overrun.
    return value_ms > limit_ms and (
        value_ms - limit_ms >= 0.5e-6
        or not math.isclose(value_ms, limit_ms, rel_tol=1e-12, abs_tol=0.0)
    )


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def _periodic_repetition_ratio(text: str) -> float:
    """Score the fraction after the first period, allowing a partial final copy."""
    size = len(text)
    if size < _MIN_PERIODIC_CHARS:
        return 0.0

    # The longest proper prefix that is also a suffix gives the shortest
    # period. Compute the prefix function in linear time, even for long runs.
    prefix = [0] * size
    for i in range(1, size):
        matched = prefix[i - 1]
        while matched and text[i] != text[matched]:
            matched = prefix[matched - 1]
        if text[i] == text[matched]:
            matched += 1
        prefix[i] = matched

    period = size - prefix[-1]
    return prefix[-1] / size if 2 * period < size else 0.0


def compute_repetition_ratio(text: str, ngram: int = 5) -> float:
    """Use character periodicity only when there are too few units for n-grams."""
    units = _REPETITION_UNIT_RE.findall(text.lower())
    if len(units) < ngram * 2:
        return _periodic_repetition_ratio(text)
    total = len(units) - ngram + 1
    unique = len({tuple(units[i : i + ngram]) for i in range(total)})
    return max(0.0, min(1.0, 1.0 - (unique / total)))


def task_root() -> Path:
    return Path(__file__).resolve().parent


def load_workload(path: Path) -> list[dict]:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("Workload cannot be empty")
    seen: set[str] = set()
    for row in rows:
        cid = row.get("id")
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError(f"Duplicate or invalid workload case id: {cid!r}")
        seen.add(cid)
        if row.get("language") not in {"en", "zh"}:
            raise ValueError(f"Unsupported workload language in {cid}")
        depth = row.get("needle_depth_fraction")
        if not isinstance(depth, (int, float)) or not 0.05 <= float(depth) <= 0.95:
            raise ValueError(f"Invalid needle_depth_fraction in {cid}")
        for key in (
            "prefix_salt",
            "needle_key",
            "needle_value",
            "quality_instruction",
            "decode_instruction",
        ):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Missing {key} in workload case {cid}")
        if type(row.get("seed")) is not int or type(row.get("quality_max_tokens")) is not int:
            raise ValueError(f"Invalid integer seed/quality_max_tokens in {cid}")
        if row["quality_max_tokens"] < 8:
            raise ValueError(f"quality_max_tokens too small in {cid}")
    return rows


def _validate_image_digest(image_digest: object) -> str:
    if not isinstance(image_digest, str) or not _IMAGE_DIGEST_RE.fullmatch(image_digest):
        raise ValueError("image_digest must be an immutable sha256:<64-hex> digest")
    return image_digest


def _validate_git_sha(commit: object) -> str:
    if not isinstance(commit, str) or not _GIT_SHA_RE.fullmatch(commit):
        raise ValueError("baseline_vllm_ascend_commit must be a 40-hex git commit SHA")
    return commit


def _resolve_final_max_model_len(serve_args: list[str]) -> int | None:
    resolved: int | None = None
    idx = 0
    while idx < len(serve_args):
        token = str(serve_args[idx])
        if token in {"--max-model-len", "--max_model_len"}:
            if idx + 1 >= len(serve_args):
                raise ValueError("Missing value after --max-model-len")
            raw = str(serve_args[idx + 1])
            if not raw.isdigit() or int(raw) < 128:
                raise ValueError(f"Invalid --max-model-len value: {raw!r}")
            resolved = int(raw)
            idx += 2
            continue
        if token.startswith(("--max-model-len=", "--max_model_len=")):
            raw = token.split("=", 1)[1]
            if not raw.isdigit() or int(raw) < 128:
                raise ValueError(f"Invalid --max-model-len value: {raw!r}")
            resolved = int(raw)
        idx += 1
    return resolved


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


def _validate_policy(policy: dict, task: dict) -> None:
    if policy.get("schema_version") != 1:
        raise ValueError("Unsupported policy schema_version")
    concurrencies = policy.get("concurrencies")
    if (
        not isinstance(concurrencies, list)
        or not concurrencies
        or any(type(c) is not int or c < 1 for c in concurrencies)
        or len(set(concurrencies)) != len(concurrencies)
    ):
        raise ValueError("Concurrencies must be distinct positive integers")
    req_per_conc = policy.get("requests_per_concurrency")
    if req_per_conc is not None and (
        type(req_per_conc) is not int or req_per_conc < max(concurrencies)
    ):
        raise ValueError("requests_per_concurrency must be >= max(concurrencies)")
    if type(policy.get("warmup_requests")) is not int or policy["warmup_requests"] < 1:
        raise ValueError("warmup_requests must be >= 1")
    if type(policy.get("warmup_output_tokens")) is not int or policy["warmup_output_tokens"] < 8:
        raise ValueError("warmup_output_tokens must be >= 8")
    target_in = policy.get("target_prompt_tokens")
    tol_in = policy.get("prompt_token_tolerance")
    if type(target_in) is not int or target_in < 128:
        raise ValueError("target_prompt_tokens must be an integer >= 128")
    if type(tol_in) is not int or tol_in < 1 or tol_in >= target_in:
        raise ValueError("prompt_token_tolerance must be in [1, target_prompt_tokens)")
    target_out = policy.get("target_output_tokens")
    tol_out = policy.get("output_token_tolerance")
    if type(target_out) is not int or target_out < 16:
        raise ValueError("target_output_tokens must be an integer >= 16")
    if type(tol_out) is not int or tol_out < 0 or tol_out >= target_out:
        raise ValueError("output_token_tolerance must be in [0, target_output_tokens)")
    max_cached = policy.get("max_cached_prefix_tokens")
    if type(max_cached) is not int or max_cached < 0:
        raise ValueError("max_cached_prefix_tokens must be a non-negative integer")
    min_ext = policy.get("min_external_kv_hit_ratio")
    if not nonnegative(min_ext) or float(min_ext) > 1.0 or float(min_ext) <= 0.0:
        raise ValueError("min_external_kv_hit_ratio must be in (0, 1]")
    if policy.get("tokenizer_mode") not in {"hf", "server", "whitespace"}:
        raise ValueError("tokenizer_mode must be 'hf', 'server', or 'whitespace'")
    profile = policy.get("profile")
    profiles = task.get("hardware_profiles", {})
    if profile not in profiles:
        raise ValueError(f"Unknown hardware profile: {profile!r}")
    if (
        profiles[profile].get("status") == "reserved_unverified"
        and not policy.get("allow_unverified_profile", False)
    ):
        raise ValueError(
            f"Hardware profile {profile!r} is reserved_unverified; "
            "pass --allow-unverified-profile to opt in for experimental bring-up"
        )
    _validate_image_digest(policy.get("image_digest"))
    _validate_git_sha(policy.get("baseline_vllm_ascend_commit"))
    gates = policy.get("gates")
    if not isinstance(gates, dict):
        raise ValueError("Missing gates block in policy")
    for key in ("min_improvement_pct", "max_tpot_regression_pct", "max_ttft_regression_pct"):
        if not nonnegative(gates.get(key)):
            raise ValueError(f"Gate {key} must be a finite non-negative number")
    max_tpot_p95 = gates.get("max_tpot_p95_ms")
    if max_tpot_p95 is not None and not positive(max_tpot_p95):
        raise ValueError("Gate max_tpot_p95_ms must be positive when provided")
    min_recall = gates.get("min_needle_recall")
    if not nonnegative(min_recall) or float(min_recall) > 1.0:
        raise ValueError("Gate min_needle_recall must be in [0.0, 1.0]")
    max_rep = gates.get("max_repetition_ratio")
    if not nonnegative(max_rep) or float(max_rep) > 1.0:
        raise ValueError("Gate max_repetition_ratio must be in [0.0, 1.0]")


def prepare(
    output: Path,
    *,
    concurrencies: list[int],
    requests_per_concurrency: int | None = None,
    warmup_requests: int = 4,
    warmup_output_tokens: int = 128,
    profile: str,
    image_digest: str,
    baseline_vllm_ascend_commit: str,
    target_prompt_tokens: int = 4096,
    prompt_token_tolerance: int = 256,
    target_output_tokens: int = 1024,
    output_token_tolerance: int = 16,
    max_cached_prefix_tokens: int = 64,
    min_external_kv_hit_ratio: float,
    tokenizer_mode: str = "hf",
    gates: dict,
    allow_unverified_profile: bool = False,
) -> dict:
    """Freeze the 1P1D task bundle, workload, pins, and explicit campaign gates."""
    source = task_root()
    task = read(source / "task.json")
    load_workload(source / "workload.jsonl")

    policy = {
        "schema_version": 1,
        "task_id": task["id"],
        "profile": profile,
        "allow_unverified_profile": bool(allow_unverified_profile),
        "image_digest": _validate_image_digest(image_digest),
        "baseline_vllm_ascend_commit": _validate_git_sha(baseline_vllm_ascend_commit),
        "concurrencies": list(concurrencies),
        "requests_per_concurrency": requests_per_concurrency,
        "warmup_requests": warmup_requests,
        "warmup_output_tokens": warmup_output_tokens,
        "target_prompt_tokens": target_prompt_tokens,
        "prompt_token_tolerance": prompt_token_tolerance,
        "target_output_tokens": target_output_tokens,
        "output_token_tolerance": output_token_tolerance,
        "max_cached_prefix_tokens": max_cached_prefix_tokens,
        "min_external_kv_hit_ratio": float(min_external_kv_hit_ratio),
        "tokenizer_mode": tokenizer_mode,
        "gates": {
            "min_improvement_pct": float(gates["min_improvement_pct"]),
            "max_tpot_regression_pct": float(gates["max_tpot_regression_pct"]),
            "max_tpot_p95_ms": (
                float(gates["max_tpot_p95_ms"])
                if gates.get("max_tpot_p95_ms") is not None
                else None
            ),
            "max_ttft_regression_pct": float(gates["max_ttft_regression_pct"]),
            "min_needle_recall": float(gates["min_needle_recall"]),
            "max_repetition_ratio": float(gates["max_repetition_ratio"]),
        },
        "task_sha256": sha((source / "task.json").read_bytes()),
        "workload_sha256": sha((source / "workload.jsonl").read_bytes()),
        "baseline_launcher_sha256": sha((source / "baseline.py").read_bytes()),
        "model_assets_sha256": sha((source / "model-assets.json").read_bytes()),
        "evaluator_sha256": sha((source / "benchmark.py").read_bytes()),
    }
    _validate_policy(policy, task)

    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    for name in TASK_FILES:
        (destination / name).write_bytes((source / name).read_bytes())
    write(destination / "policy.json", policy)
    return {
        "prepared": str(destination),
        "policy_sha256": sha((destination / "policy.json").read_bytes()),
    }


def load_prepared(directory: Path) -> tuple[dict, list[dict], str]:
    root = Path(directory)
    policy_path = root / "policy.json"
    policy = read(policy_path)
    task = read(root / "task.json")
    _validate_policy(policy, task)

    expected = {
        "task.json": policy["task_sha256"],
        "workload.jsonl": policy["workload_sha256"],
        "baseline.py": policy["baseline_launcher_sha256"],
        "model-assets.json": policy["model_assets_sha256"],
        "benchmark.py": policy["evaluator_sha256"],
    }
    for name, digest in expected.items():
        if sha((root / name).read_bytes()) != digest:
            raise ValueError(f"Prepared file {name} does not match frozen policy")
    workload = load_workload(root / "workload.jsonl")
    return policy, workload, sha(policy_path.read_bytes())


class _DeadlineConnection(http.client.HTTPConnection):
    def __init__(self, host, port=None, deadline=None, **kwargs):
        super().__init__(host, port=port, **kwargs)
        self._deadline = deadline

    def _remaining(self) -> float:
        remaining = self._deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("Request timed out")
        return remaining

    def connect(self):
        self.timeout = self._remaining()
        super().connect()

    def getresponse(self):
        if self.sock is not None:
            self.sock.settimeout(self._remaining())
        response = super().getresponse()
        raw_fp = response.fp
        deadline = self._deadline

        class _Bounded(io.RawIOBase):
            def readable(self):
                return True

            def readinto(self, buf):
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError("Request timed out")
                if hasattr(raw_fp, "raw") and hasattr(raw_fp.raw, "_sock"):
                    raw_fp.raw._sock.settimeout(remaining)
                chunk = (
                    raw_fp.read1(len(buf))
                    if hasattr(raw_fp, "read1")
                    else raw_fp.read(len(buf))
                )
                if not chunk:
                    return 0
                buf[: len(chunk)] = chunk
                return len(chunk)

            def close(self):
                raw_fp.close()
                super().close()

        response.fp = io.BufferedReader(_Bounded())
        return response


class _DeadlineHandler(urllib.request.HTTPHandler):
    def __init__(self, deadline: float):
        super().__init__()
        self._deadline = deadline

    def http_open(self, req):
        return self.do_open(_DeadlineConnection, req, deadline=self._deadline)


def _remaining(deadline: float) -> float:
    left = deadline - time.perf_counter()
    if left <= 0:
        raise TimeoutError("Request timed out")
    return left


def _opener_for_url(url: str, deadline: float) -> urllib.request.OpenerDirector:
    parsed = urllib.parse.urlsplit(url)
    handlers: list[urllib.request.BaseHandler] = []
    if parsed.hostname in {"127.0.0.1", "localhost", "::1"}:
        handlers.append(urllib.request.ProxyHandler({}))
    handlers.append(_DeadlineHandler(deadline))
    return urllib.request.build_opener(*handlers)


def _make_token_counter(
    *,
    mode: str,
    tokenizer_path: Path | None,
    endpoint: str,
    model: str,
    timeout: float,
):
    if mode == "whitespace":
        return lambda messages: sum(len(m["content"].split()) for m in messages) + 16

    if mode == "hf":
        if tokenizer_path is None:
            raise ValueError("--tokenizer-path is required when tokenizer_mode='hf'")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=True)

        def count_hf(messages: list[dict]) -> int:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return len(tokenizer.encode(rendered, add_special_tokens=False))

        return count_hf

    parsed = urllib.parse.urlsplit(endpoint)
    tokenize_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "/tokenize", "", ""))

    def count_server(messages: list[dict]) -> int:
        deadline = time.perf_counter() + min(timeout, 30.0)
        payload = json.dumps({"model": model, "messages": messages}).encode("utf-8")
        req = urllib.request.Request(
            tokenize_url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        opener = _opener_for_url(tokenize_url, deadline)
        with opener.open(req, timeout=_remaining(deadline)) as resp:
            if resp.status != 200:
                raise ValueError(f"/tokenize returned HTTP {resp.status}")
            body = json.loads(resp.read().decode("utf-8"))
        count = body.get("count")
        if type(count) is not int or count <= 0:
            raise ValueError("Invalid /tokenize response count")
        return count

    return count_server


def _filler_paragraph(language: str, rng: random.Random, index: int) -> str:
    if language == "zh":
        s1 = _ZH_SECTORS[rng.randrange(len(_ZH_SECTORS))]
        s2 = _ZH_SECTORS[rng.randrange(len(_ZH_SECTORS))]
        e1 = _ZH_EVENTS[rng.randrange(len(_ZH_EVENTS))]
        e2 = _ZH_EVENTS[rng.randrange(len(_ZH_EVENTS))]
        epoch = 40000 + index * 7 + rng.randrange(997)
        return (
            f"[日志-{index:05d}] 纪元 {epoch}：{s1} 向 {s2} 上报巡检摘要，"
            f"{e1}；同步复核阶段 {e2}，分片哈希尾号 {rng.randrange(100000, 999999)}。\n"
        )
    s1 = _EN_SECTORS[rng.randrange(len(_EN_SECTORS))]
    s2 = _EN_SECTORS[rng.randrange(len(_EN_SECTORS))]
    e1 = _EN_EVENTS[rng.randrange(len(_EN_EVENTS))]
    e2 = _EN_EVENTS[rng.randrange(len(_EN_EVENTS))]
    epoch = 40000 + index * 7 + rng.randrange(997)
    return (
        f"[Log-{index:05d}] Epoch {epoch}: {s1} forwarded telemetry to {s2}; "
        f"{e1}, while secondary audit confirmed that {e2} "
        f"(tag {rng.randrange(100000, 999999)}).\n"
    )


def _needle_sentence(row: dict) -> str:
    if row["language"] == "zh":
        return (
            f"[校验归档记录] 参考键 {row['needle_key']} 对应的唯一确认码为 "
            f"{row['needle_value']}，请勿混淆。\n"
        )
    return (
        f"[VERIFIED ARCHIVE RECORD] Reference key {row['needle_key']} is bound to "
        f"confirmation code {row['needle_value']} for exact retrieval.\n"
    )


def build_calibrated_prompt(
    row: dict,
    *,
    request_id: str,
    trial_nonce: str,
    target_tokens: int,
    tolerance: int,
    count_tokens_fn,
    include_needle: bool,
    instruction: str,
) -> tuple[list[dict], dict]:
    """Construct a deterministic prompt calibrated near target_tokens with a unique prefix."""
    prefix_nonce = f"{request_id}:{row['prefix_salt']}:{trial_nonce}"
    nonce_digest = sha(prefix_nonce.encode("utf-8"))
    header = (
        f"PREFIX_NONCE::{prefix_nonce}\n"
        f"SESSION_TAG::{nonce_digest[:24]}\n"
        f"CASE_ID::{row['id']}\n\n"
    )
    needle_block = _needle_sentence(row) if include_needle else ""
    footer = f"\n{instruction}\n"

    paragraph_cache: list[str] = []
    rng = random.Random(int(row["seed"]))

    def ensure_paragraphs(n: int) -> None:
        while len(paragraph_cache) < n:
            paragraph_cache.append(_filler_paragraph(row["language"], rng, len(paragraph_cache)))

    def render(n_paragraphs: int) -> tuple[list[dict], int]:
        ensure_paragraphs(n_paragraphs)
        if include_needle:
            needle_idx = max(
                1,
                min(
                    n_paragraphs - 2,
                    int(round(n_paragraphs * float(row["needle_depth_fraction"]))),
                ),
            )
            body = (
                "".join(paragraph_cache[:needle_idx])
                + needle_block
                + "".join(paragraph_cache[needle_idx:n_paragraphs])
            )
        else:
            needle_idx = -1
            body = "".join(paragraph_cache[:n_paragraphs])
        return [{"role": "user", "content": header + body + footer}], needle_idx

    probe_n = 16
    probe_msgs, _ = render(probe_n)
    probe_tokens = count_tokens_fn(probe_msgs)
    base_msgs, _ = render(4)
    base_tokens = count_tokens_fn(base_msgs)
    per_para = max(1.0, (probe_tokens - base_tokens) / float(probe_n - 4))
    est = max(6, int(round((target_tokens - base_tokens) / per_para)) + 4)

    lo = max(4, int(est * 0.5))
    hi = max(lo + 4, int(est * 1.5))
    while count_tokens_fn(render(hi)[0]) < target_tokens:
        lo = hi
        hi = int(hi * 1.6) + 8
    while lo > 4 and count_tokens_fn(render(lo)[0]) > target_tokens:
        hi = lo
        lo = max(4, lo // 2)

    best_n = lo
    best_diff = 10**9
    best_tokens = 0
    for _ in range(20):
        if lo > hi:
            break
        mid = (lo + hi) // 2
        toks = count_tokens_fn(render(mid)[0])
        diff = abs(toks - target_tokens)
        if diff < best_diff:
            best_n, best_diff, best_tokens = mid, diff, toks
        if diff <= max(8, tolerance // 8):
            break
        if toks < target_tokens:
            lo = mid + 1
        else:
            hi = mid - 1

    messages, needle_idx = render(best_n)
    if best_diff > tolerance:
        raise ValueError(
            f"Prompt calibration failed for {request_id}: got {best_tokens} tokens "
            f"(target {target_tokens} +/- {tolerance})"
        )
    content = messages[0]["content"]
    return messages, {
        "prefix_nonce": prefix_nonce,
        "prompt_head_preview": content[:120],
        "prompt_head_sha256": sha(content[:512].encode("utf-8")),
        "prompt_chars": len(content),
        "local_prompt_tokens": best_tokens,
        "paragraph_count": best_n,
        "needle_paragraph_index": needle_idx,
    }


def _extract_cached_tokens(usage: dict) -> int:
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached = details.get("cached_tokens")
        if type(cached) is int and cached >= 0:
            return cached
    raise ValueError(
        "Missing integer usage.prompt_tokens_details.cached_tokens "
        "(ensure --enable-prompt-tokens-details is enabled on vllm serve)"
    )


def _matches_needle(code: str, text: str) -> bool:
    """Match a complete ASCII code even when adjacent Chinese text has no spaces."""
    pattern = rf"(?<![A-Za-z0-9_-]){re.escape(code)}(?![A-Za-z0-9_-])"
    return re.search(pattern, text) is not None


def _request(
    endpoint: str,
    payload: dict,
    *,
    output: Path | None,
    request_id: str,
    case_row: dict,
    phase: str,
    prompt_meta: dict,
    policy: dict,
    timeout: float,
    expect_needle: bool,
    target_output_tokens: int | None,
    output_token_tolerance: int | None,
) -> dict:
    record: dict = {
        "id": request_id,
        "phase": phase,
        "case_id": case_row["id"],
        "language": case_row["language"],
        "needle_key": case_row["needle_key"],
        "needle_value": case_row["needle_value"],
        "expect_needle": bool(expect_needle),
        "prefix_nonce": prompt_meta["prefix_nonce"],
        "prompt_head_preview": prompt_meta["prompt_head_preview"],
        "prompt_head_sha256": prompt_meta["prompt_head_sha256"],
        "prompt_chars": prompt_meta["prompt_chars"],
        "local_prompt_tokens": prompt_meta["local_prompt_tokens"],
        "paragraph_count": prompt_meta["paragraph_count"],
        "needle_paragraph_index": prompt_meta["needle_paragraph_index"],
        "success": False,
        "needle_matched": False,
        "repetition_ratio": None,
        "dispatch_ns": None,
        "first_token_ns": None,
        "last_token_ns": None,
        "ttft_ms": None,
        "tpot_ms": None,
        "chunk_itl_median_ms": None,
        "chunk_itl_p99_ms": None,
        "e2e_ms": None,
        "chunk_count": 0,
        "finish_reason": None,
        "usage": None,
        "cached_tokens": None,
        "output_text": "",
        "reasoning_text": "",
        "output_sha256": sha(b""),
    }

    output_parts: list[str] = []
    reasoning_parts: list[str] = []
    token_timestamps_ns: list[int] = []
    usage: dict | None = None
    saw_done = False

    started_s = time.perf_counter()
    deadline = started_s + timeout
    dispatch_ns = time.perf_counter_ns()
    record["dispatch_ns"] = dispatch_ns

    try:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        opener = _opener_for_url(endpoint, deadline)
        with opener.open(req, timeout=_remaining(deadline)) as response:
            content_type = response.headers.get("Content-Type", "")
            if response.status != 200 or "text/event-stream" not in content_type:
                raise ValueError("A successful HTTP 200 text/event-stream SSE response is required")
            for raw in response:
                _remaining(deadline)
                line = raw.strip()
                if not line or line.startswith(b":"):
                    continue
                if not line.startswith(b"data:"):
                    continue
                data_bytes = line[5:].strip()
                if data_bytes == b"[DONE]":
                    saw_done = True
                    break
                event = json.loads(data_bytes.decode("utf-8"))
                if not isinstance(event, dict):
                    raise ValueError("SSE chunk must be a JSON object")
                if "error" in event:
                    raise ValueError("Server returned an SSE error event")
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                choices = event.get("choices") or []
                for choice in choices:
                    if not isinstance(choice, dict):
                        raise ValueError("SSE choice must be a JSON object")
                    index = choice.get("index", 0)
                    if type(index) is not int:
                        raise ValueError("SSE choice index must be an integer")
                    if index != 0:
                        continue
                    delta = choice.get("delta") or {}
                    text_piece = delta.get("content") or ""
                    reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if text_piece or reasoning_piece:
                        now_ns = time.perf_counter_ns()
                        if record["first_token_ns"] is None:
                            record["first_token_ns"] = now_ns
                        record["last_token_ns"] = now_ns
                        token_timestamps_ns.append(now_ns)
                        if text_piece:
                            output_parts.append(text_piece)
                        if reasoning_piece:
                            reasoning_parts.append(reasoning_piece)
                    reason = choice.get("finish_reason")
                    if reason is not None:
                        previous = record["finish_reason"]
                        if previous is not None and previous != reason:
                            raise ValueError(
                                f"Conflicting finish_reason: {previous!r} then {reason!r}"
                            )
                        record["finish_reason"] = reason
            _remaining(deadline)

        end_ns = time.perf_counter_ns()
        output_text = "".join(output_parts)
        reasoning_text = "".join(reasoning_parts)
        record["output_text"] = output_text
        record["reasoning_text"] = reasoning_text
        record["output_sha256"] = sha(output_text.encode("utf-8"))
        record["repetition_ratio"] = compute_repetition_ratio(output_text)
        record["chunk_count"] = len(token_timestamps_ns)
        record["e2e_ms"] = (end_ns - dispatch_ns) / 1e6

        if not saw_done:
            raise ValueError("Missing terminal SSE [DONE] sentinel")
        if record["first_token_ns"] is None or record["last_token_ns"] is None:
            raise ValueError("No non-empty token delta received")
        allowed_finish = {"stop", "length"} if expect_needle else {"length"}
        if record["finish_reason"] not in allowed_finish:
            raise ValueError(
                f"Expected finish_reason in {sorted(allowed_finish)}, "
                f"got {record['finish_reason']!r}"
            )
        if not expect_needle and not output_text.strip():
            raise ValueError("Decoded content output is empty")
        if not isinstance(usage, dict):
            raise ValueError("Missing usage object in SSE stream (include_usage=true required)")

        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if type(prompt_tokens) is not int or prompt_tokens <= 0:
            raise ValueError("Invalid usage.prompt_tokens")
        if type(completion_tokens) is not int or completion_tokens <= 0:
            raise ValueError("Invalid usage.completion_tokens")

        cached_tokens = _extract_cached_tokens(usage)
        record["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": usage.get("total_tokens", prompt_tokens + completion_tokens),
        }
        record["cached_tokens"] = cached_tokens

        target_in = policy["target_prompt_tokens"]
        tol_in = policy["prompt_token_tolerance"]
        if abs(prompt_tokens - target_in) > tol_in:
            raise ValueError(
                f"usage.prompt_tokens={prompt_tokens} outside {target_in} +/- {tol_in}"
            )
        if abs(prompt_tokens - prompt_meta["local_prompt_tokens"]) > tol_in:
            raise ValueError(
                f"Server prompt_tokens={prompt_tokens} diverged from local "
                f"{prompt_meta['local_prompt_tokens']}"
            )
        if cached_tokens > policy["max_cached_prefix_tokens"]:
            raise ValueError(
                f"Prefix cache hit detected: cached_tokens={cached_tokens} > "
                f"{policy['max_cached_prefix_tokens']}"
            )
        if target_output_tokens is not None and output_token_tolerance is not None:
            if abs(completion_tokens - target_output_tokens) > output_token_tolerance:
                raise ValueError(
                    f"usage.completion_tokens={completion_tokens} outside "
                    f"{target_output_tokens} +/- {output_token_tolerance}"
                )

        ttft_ms = (record["first_token_ns"] - dispatch_ns) / 1e6
        decode_ms = (record["last_token_ns"] - record["first_token_ns"]) / 1e6
        if not positive(ttft_ms) or ttft_ms > record["e2e_ms"]:
            raise ValueError("Invalid TTFT timing bounds")
        record["ttft_ms"] = ttft_ms
        record["tpot_ms"] = decode_ms / (completion_tokens - 1) if completion_tokens > 1 else 0.0
        if len(token_timestamps_ns) > 1:
            deltas_ms = [
                (token_timestamps_ns[i] - token_timestamps_ns[i - 1]) / 1e6
                for i in range(1, len(token_timestamps_ns))
            ]
            record["chunk_itl_median_ms"] = statistics.median(deltas_ms)
            record["chunk_itl_p99_ms"] = percentile(deltas_ms, 99.0)
        else:
            record["chunk_itl_median_ms"] = 0.0
            record["chunk_itl_p99_ms"] = 0.0

        record["needle_matched"] = (
            bool(expect_needle)
            and _quality_request_stopped_cleanly(record)
            and _matches_needle(case_row["needle_value"], output_text)
        )
        record["success"] = True
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as error:
        end_ns = time.perf_counter_ns()
        if record["e2e_ms"] is None:
            record["e2e_ms"] = (end_ns - dispatch_ns) / 1e6
        record["error"] = type(error).__name__
        record["error_detail"] = str(error)[:240]

    if output is not None:
        write(output / (request_id + ".json"), record)
    return record


def _quality_request_stopped_cleanly(row: dict) -> bool:
    output_text = row.get("output_text")
    return (
        row.get("finish_reason") == "stop"
        and isinstance(output_text, str)
        and bool(output_text.strip())
    )


def summarize_quality(records: list[dict]) -> dict | None:
    if not records or not all(r["success"] for r in records):
        return None
    matched = sum(1 for r in records if r["needle_matched"])
    reps = [float(r["repetition_ratio"]) for r in records]
    prompts = [int(r["usage"]["prompt_tokens"]) for r in records]
    cached = [int(r["cached_tokens"]) for r in records]
    return {
        "request_count": len(records),
        "needle_matched_count": matched,
        "needle_recall": matched / len(records),
        "max_repetition_ratio": max(reps),
        "prompt_tokens_min": min(prompts),
        "prompt_tokens_max": max(prompts),
        "cached_tokens_max": max(cached),
    }


def summarize_throughput_cohort(
    records: list[dict],
    wall_seconds: float,
    decode_devices: int,
    total_devices: int | None = None,
) -> dict | None:
    cluster_devices = decode_devices if total_devices is None else total_devices
    if (
        not records
        or not positive(wall_seconds)
        or decode_devices < 1
        or cluster_devices < 1
        or not all(r["success"] for r in records)
    ):
        return None
    first_ns = min(int(r["first_token_ns"]) for r in records)
    last_ns = max(int(r["last_token_ns"]) for r in records)
    decode_span_seconds = (last_ns - first_ns) / 1e9
    if not positive(decode_span_seconds):
        return None
    total_prompt_tokens = sum(int(r["usage"]["prompt_tokens"]) for r in records)
    total_completion_tokens = sum(int(r["usage"]["completion_tokens"]) for r in records)
    ttfts = [float(r["ttft_ms"]) for r in records]
    tpots = [float(r["tpot_ms"]) for r in records]
    itls = [float(r["chunk_itl_median_ms"]) for r in records]
    itl_p99s = [float(r.get("chunk_itl_p99_ms", r["chunk_itl_median_ms"])) for r in records]
    e2es = [float(r["e2e_ms"]) for r in records]
    reps = [float(r["repetition_ratio"]) for r in records]
    cached = [int(r["cached_tokens"]) for r in records]
    decode_tok_s = total_completion_tokens / decode_span_seconds
    wall_input_tok_s = total_prompt_tokens / wall_seconds
    wall_output_tok_s = total_completion_tokens / wall_seconds
    wall_total_tok_s = (total_prompt_tokens + total_completion_tokens) / wall_seconds
    tpot_p90 = percentile(tpots, 90.0)
    p90_interactivity = (1000.0 / tpot_p90) if positive(tpot_p90) else 0.0
    return {
        "request_count": len(records),
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "wall_seconds": wall_seconds,
        "decode_span_seconds": decode_span_seconds,
        "decode_output_tok_per_s": decode_tok_s,
        "decode_output_tok_per_s_per_decode_npu": decode_tok_s / float(decode_devices),
        "wall_input_tok_per_s": wall_input_tok_s,
        "wall_output_tok_per_s": wall_output_tok_s,
        "wall_total_tok_per_s": wall_total_tok_s,
        "input_tok_per_s_per_npu": wall_input_tok_s / float(cluster_devices),
        "output_tok_per_s_per_npu": wall_output_tok_s / float(cluster_devices),
        "total_tok_per_s_per_npu": wall_total_tok_s / float(cluster_devices),
        "tpot_median_ms": statistics.median(tpots),
        "tpot_p90_ms": tpot_p90,
        "tpot_p95_ms": percentile(tpots, 95.0),
        "p90_interactivity_tok_per_s": p90_interactivity,
        "ttft_median_ms": statistics.median(ttfts),
        "ttft_p95_ms": percentile(ttfts, 95.0),
        "chunk_itl_median_ms": statistics.median(itls),
        "chunk_itl_p99_ms": percentile(itl_p99s, 99.0),
        "e2e_median_ms": statistics.median(e2es),
        "e2e_p95_ms": percentile(e2es, 95.0),
        "max_repetition_ratio": max(reps),
        "cached_tokens_max": max(cached),
    }


_NPU_PRESENT_HEALTH_VALUES = frozenset({"ok", "warning", "alarm", "critical", "general"})
_NPU_SMI_ALL_HEALTH_VALUES = _NPU_PRESENT_HEALTH_VALUES | frozenset({"unknown"})
_NPU_SMI_IGNORED_NAMES = frozenset({"na", "n/a"})
_NPU_SMI_PCIE_BUS_ID_RE = re.compile(
    r"^[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]$"
)
_NPU_SMI_BUS_ID_RE = re.compile(
    r"^(?:[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]|NA|-)$"
)
_NPU_SMI_MEM_RATIO_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_FLOAT_TOKEN_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")


def _npu_smi_framed_cells(line: str) -> list[str] | None:
    """Split one pipe-framed ``npu-smi info`` row into stripped cells."""
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _npu_smi_is_process_header(cells: list[str]) -> bool:
    return len(cells) >= 2 and any(
        "process" in cell.casefold() or "pid" in cell.casefold() for cell in cells
    )


def _npu_smi_memory_total_mb(cell: str) -> int | None:
    totals = [int(match.group(2)) for match in _NPU_SMI_MEM_RATIO_RE.finditer(cell)]
    for total in reversed(totals):
        if total > 0:
            return total
    return None


def _parse_npu_smi_entries(stdout: str) -> tuple[list[dict], bool]:
    """Parse the framed top device/chip tables of local ``npu-smi info`` output."""
    device_header_has_chip = False
    chip_header_has_phy_id = False
    chip_header_single_col = False
    raw_entries: list[dict] = []
    current: dict | None = None

    for line in stdout.splitlines():
        cells = _npu_smi_framed_cells(line)
        if cells is None:
            continue
        if _npu_smi_is_process_header(cells):
            break
        if len(cells) != 3:
            current = None
            continue

        col0_tokens = [token.casefold() for token in cells[0].split()]
        col1_lower = cells[1].casefold()
        if col0_tokens and col0_tokens[0] == "npu" and "health" in col1_lower:
            device_header_has_chip = len(col0_tokens) >= 3 and col0_tokens[1] == "chip"
            current = None
            continue
        if col0_tokens and col0_tokens[0] == "chip" and "bus-id" in col1_lower:
            chip_header_has_phy_id = any(
                token.replace("-", "").replace("_", "") == "phyid"
                for token in col0_tokens[1:]
            )
            chip_header_single_col = len(col0_tokens) == 1
            current = None
            continue

        head = cells[0].split()
        col1 = " ".join(cells[1].split())
        col1_lower = col1.casefold()

        if len(head) >= 2 and head[0].isdigit() and col1_lower in _NPU_SMI_ALL_HEALTH_VALUES:
            if device_header_has_chip and len(head) >= 3 and head[1].isdigit():
                npu_id = head[0]
                row_chip_id: str | None = head[1]
                name = " ".join(head[2:])
            else:
                npu_id = head[0]
                row_chip_id = None
                name = " ".join(head[1:])
            if not name or name.casefold() in _NPU_SMI_IGNORED_NAMES:
                current = None
                continue
            current = {
                "npu_id": npu_id,
                "name": name,
                "health": col1.upper(),
                "row_chip_id": row_chip_id,
                "chips": [],
            }
            raw_entries.append(current)
            continue

        if current is not None and head and _NPU_SMI_BUS_ID_RE.match(col1):
            bus_id = col1 if _NPU_SMI_PCIE_BUS_ID_RE.match(col1) else None
            memory_total_mb = _npu_smi_memory_total_mb(cells[2])
            if len(head) == 1 and head[0].isdigit():
                current["chips"].append((head[0], None, bus_id, memory_total_mb))
            elif (
                len(head) == 2
                and head[0].isdigit()
                and (head[1].isdigit() or head[1].upper() == "NA")
            ):
                if (
                    chip_header_single_col
                    and not chip_header_has_phy_id
                    and head[0] == current["npu_id"]
                    and head[1].isdigit()
                ):
                    current["chips"].append((head[1], None, bus_id, memory_total_mb))
                else:
                    second = head[1] if head[1].isdigit() else None
                    current["chips"].append((head[0], second, bus_id, memory_total_mb))

    return raw_entries, chip_header_has_phy_id


def _expand_npu_smi_devices(
    raw_entries: list[dict], chip_header_has_phy_id: bool
) -> list[dict]:
    expanded: list[tuple[str, str, str | None, str, str, str | None, int | None]] = []
    for entry in raw_entries:
        if entry["chips"]:
            for chip_id, second_id, bus_id, memory_total_mb in entry["chips"]:
                expanded.append(
                    (
                        entry["npu_id"],
                        chip_id,
                        second_id,
                        entry["name"],
                        entry["health"],
                        bus_id,
                        memory_total_mb,
                    )
                )
        else:
            expanded.append(
                (
                    entry["npu_id"],
                    entry["row_chip_id"] or "0",
                    None,
                    entry["name"],
                    entry["health"],
                    None,
                    None,
                )
            )

    npu_counts: dict[str, int] = {}
    for npu_id, *_rest in expanded:
        npu_counts[npu_id] = npu_counts.get(npu_id, 0) + 1
    has_multi_chip = any(count > 1 for count in npu_counts.values())

    second_ids = [item[2] for item in expanded]
    distinct_second_ids = (
        bool(expanded)
        and all(item is not None for item in second_ids)
        and len(set(second_ids)) == len(expanded)
    )
    if has_multi_chip and not (chip_header_has_phy_id and distinct_second_ids):
        raise ValueError(
            "Multi-chip npu-smi output lacks unambiguous physical device IDs (Phy-ID); "
            "refusing row-index fallback"
        )

    source_keys = [(item[0], item[1]) for item in expanded]
    if len(set(source_keys)) != len(expanded):
        raise ValueError(
            "Conflicting duplicate (NPU, Chip) source keys in npu-smi output; "
            "device identity mapping must be one-to-one"
        )

    records: list[dict] = []
    seen_ids: set[str] = set()
    for npu_id, chip_id, second_id, name, health, bus_id, memory_total_mb in expanded:
        if chip_header_has_phy_id and second_id is not None:
            device_id = second_id
        else:
            device_id = npu_id
        if device_id in seen_ids:
            raise ValueError(
                "Duplicate Ascend physical device IDs in npu-smi output; "
                "device identity mapping must be one-to-one"
            )
        seen_ids.add(device_id)
        records.append(
            {
                "id": device_id,
                "name": name,
                "health": health,
                "npu_id": npu_id,
                "chip_id": chip_id,
                "bus_id": bus_id,
                "memory_total_mb": memory_total_mb,
            }
        )
    return records


def parse_npu_smi_device_to_board_map(stdout: str) -> dict[int, int]:
    """Map physical device ID (Phy-ID) -> physical NPU board ID from ``npu-smi info``.

    The task bundle owns this parser (standard-library only) so it never imports
    ``inferrsi.apps``. Raises ``ValueError`` when multi-chip output lacks explicit,
    unambiguous ``Phy-ID`` entries or contains duplicate device identities.
    """
    raw_entries, chip_header_has_phy_id = _parse_npu_smi_entries(stdout)
    devices = _expand_npu_smi_devices(raw_entries, chip_header_has_phy_id)
    mapping: dict[int, int] = {}
    for item in devices:
        health = str(item.get("health", "")).casefold()
        if health not in _NPU_PRESENT_HEALTH_VALUES:
            continue
        dev_str = str(item.get("id", ""))
        board_str = str(item.get("npu_id", ""))
        if not (dev_str.isdigit() and board_str.isdigit()):
            raise ValueError("Non-integer Ascend device or board ID in npu-smi output")
        mapping[int(dev_str)] = int(board_str)
    return mapping


def _parse_visible_device_ids(raw: object) -> list[int] | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    devices: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            return None
        if "-" in tok:
            bounds = tok.split("-", 1)
            if not (bounds[0].isdigit() and bounds[1].isdigit()):
                return None
            lo, hi = int(bounds[0]), int(bounds[1])
            if hi < lo:
                return None
            rng = range(lo, hi + 1)
        elif tok.isdigit():
            rng = (int(tok),)
        else:
            return None
        for dev in rng:
            if dev in seen:
                return None
            seen.add(dev)
            devices.append(dev)
    return devices or None


_ACL_LOGIC_TO_PHY_PROBE = """
import ctypes
import json
import sys

expected = int(sys.argv[1])
lib = ctypes.CDLL("libascendcl.so")
lib.aclInit.argtypes = [ctypes.c_void_p]
lib.aclInit.restype = ctypes.c_int
lib.aclrtGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
lib.aclrtGetDeviceCount.restype = ctypes.c_int
if lib.aclInit(None) != 0:
    raise SystemExit(2)
out = {}
try:
    count = ctypes.c_uint32(0)
    if lib.aclrtGetDeviceCount(ctypes.byref(count)) != 0 or count.value != expected:
        raise SystemExit(3)
    # This API's parameter is the visible/user index (renumbered from 0), not
    # the host-level value written in ASCEND_RT_VISIBLE_DEVICES.
    fn = getattr(lib, "aclrtGetPhyDevIdByUserDevId", None)
    if fn is None:
        fn = lib.aclrtGetPhyDevIdByLogicDevId
    fn.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    fn.restype = ctypes.c_int
    for index in range(count.value):
        phy = ctypes.c_int32(-1)
        rc = fn(index, ctypes.byref(phy))
        if rc != 0 or phy.value < 0:
            raise SystemExit(4)
        out[str(index)] = int(phy.value)
finally:
    lib.aclFinalize()
json.dump(out, sys.stdout)
"""


def _probe_role_logical_to_phy_map(
    verified_ident: dict, role: str
) -> tuple[dict[int, int] | None, str | None]:
    """Resolve one role's visible *logical* IDs to physical chip IDs via ACL.

    ``ASCEND_RT_VISIBLE_DEVICES`` uses CANN logical device IDs; ``npu-smi``
    reports physical ``Phy-ID`` values. Production collects therefore probe the
    mapping in a short-lived child with the same role environment instead of
    assuming the two number spaces coincide.
    """
    env = verified_ident.get(f"{role}_env_overrides") or {}
    logical_ids = _parse_visible_device_ids(env.get("ASCEND_RT_VISIBLE_DEVICES"))
    if not logical_ids:
        return None, "unbound_pd_visible_devices"
    probe_env = dict(os.environ)
    # The collector may itself carry a visibility variable; never let it shadow
    # the role's explicit env overrides in the probe child.
    probe_env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    probe_env.pop("ASCEND_VISIBLE_DEVICES", None)
    probe_env.update({str(k): str(v) for k, v in env.items()})
    probe_env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(i) for i in logical_ids)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _ACL_LOGIC_TO_PHY_PROBE, str(len(logical_ids))],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
            env=probe_env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, "acl_logical_to_phy_probe_unavailable"
    if proc.returncode != 0:
        return None, "acl_logical_to_phy_probe_failed"
    try:
        raw = json.loads(proc.stdout.strip())
    except (TypeError, ValueError):
        return None, "acl_logical_to_phy_probe_invalid_output"
    if not isinstance(raw, dict) or set(raw) != {
        str(i) for i in range(len(logical_ids))
    }:
        return None, "acl_logical_to_phy_probe_invalid_output"
    mapping: dict[int, int] = {}
    for index, env_value in enumerate(logical_ids):
        physical = raw[str(index)]
        if type(physical) is not int or physical < 0:
            return None, "acl_logical_to_phy_probe_invalid_output"
        mapping[env_value] = physical
    return mapping, None


def _logical_to_phy_detail(
    verified_ident: dict, maps: dict[str, dict[int, int]] | None
) -> dict[str, list[dict[str, int]]] | None:
    """Retain the visible-index -> env value -> Phy-ID triple for the receipt."""
    if maps is None:
        return None
    detail: dict[str, list[dict[str, int]]] = {}
    for role in ("prefill", "decode"):
        env = verified_ident.get(f"{role}_env_overrides") or {}
        logical_ids = _parse_visible_device_ids(env.get("ASCEND_RT_VISIBLE_DEVICES")) or []
        role_map = maps.get(role) or {}
        detail[role] = [
            {"visible_index": index, "env_value": env_value, "phy_id": role_map[env_value]}
            for index, env_value in enumerate(logical_ids)
        ]
    return detail


def _probe_role_logical_to_phy_maps(
    verified_ident: dict,
) -> tuple[dict[str, dict[int, int]] | None, str | None]:
    maps: dict[str, dict[int, int]] = {}
    for role in ("prefill", "decode"):
        role_map, reason = _probe_role_logical_to_phy_map(verified_ident, role)
        if role_map is None:
            return None, reason
        maps[role] = role_map
    return maps, None


def _coerce_role_phy_map(value: object) -> dict[int, int] | None:
    """Normalize a JSON receipt's per-role ``{logical: physical}`` map."""
    if not isinstance(value, dict):
        return None
    out: dict[int, int] = {}
    for key, physical in value.items():
        try:
            logical = int(key)
        except (TypeError, ValueError):
            return None
        if type(physical) is not int or physical < 0 or logical in out:
            return None
        out[logical] = physical
    return out


def _is_local_service_host(bind_host: str | None, endpoint_host: str | None) -> bool:
    local_names = {"127.0.0.1", "localhost", "::1", "0.0.0.0", "::"}
    for name in (socket.gethostname(), socket.getfqdn()):
        if name:
            local_names.add(name.lower())
    if not bind_host or bind_host.lower() not in local_names:
        return False
    if endpoint_host is not None and endpoint_host.lower() not in local_names:
        return False
    return True


def resolve_bound_pd_npu_boards(
    verified_ident: dict,
    *,
    endpoint_host: str | None,
    npu_smi_stdout: str | None,
    collector_env: dict[str, str] | None = None,
    require_local_host: bool = True,
    logical_to_phy: dict[str, dict[int, int]] | None = None,
) -> tuple[list[int] | None, str | None]:
    """Prove the exact physical NPU board set covering both bound P and D roles.

    ``ASCEND_RT_VISIBLE_DEVICES`` values are CANN logical IDs, not the physical
    Phy-IDs printed by ``npu-smi``.  A collection-time per-role logical->physical
    map is required; numeric equality alone is never trusted.
    """
    if require_local_host and not _is_local_service_host(
        verified_ident.get("bind_host"), endpoint_host
    ):
        return None, "non_local_service_host"
    p_env = verified_ident.get("prefill_env_overrides") or {}
    d_env = verified_ident.get("decode_env_overrides") or {}
    c_env = os.environ if collector_env is None else collector_env
    for env_map in (p_env, d_env, c_env):
        if isinstance(env_map, dict) and str(env_map.get("ASCEND_VISIBLE_DEVICES", "")).strip():
            return None, "ambiguous_ascend_visible_devices_remap"
    p_devs = _parse_visible_device_ids(p_env.get("ASCEND_RT_VISIBLE_DEVICES"))
    d_devs = _parse_visible_device_ids(d_env.get("ASCEND_RT_VISIBLE_DEVICES"))
    exp_p = int(verified_ident.get("prefill_devices") or 0)
    exp_d = int(verified_ident.get("decode_devices") or 0)
    if (
        p_devs is None
        or d_devs is None
        or len(p_devs) != exp_p
        or len(d_devs) != exp_d
    ):
        return None, "unbound_pd_visible_devices"
    if logical_to_phy is None:
        return None, "logical_to_phy_mapping_unavailable"
    p_map = _coerce_role_phy_map(logical_to_phy.get("prefill"))
    d_map = _coerce_role_phy_map(logical_to_phy.get("decode"))
    if p_map is None or d_map is None:
        return None, "logical_to_phy_mapping_invalid"
    if set(p_map) != set(p_devs) or set(d_map) != set(d_devs):
        return None, "logical_to_phy_mapping_incomplete"
    p_phy = [p_map[dev] for dev in p_devs]
    d_phy = [d_map[dev] for dev in d_devs]
    if not set(p_phy).isdisjoint(set(d_phy)):
        return None, "pd_physical_device_overlap"
    if not npu_smi_stdout:
        return None, "npu_smi_topology_unavailable"
    try:
        dev_to_board = parse_npu_smi_device_to_board_map(npu_smi_stdout)
    except ImportError:
        return None, "ascend_topology_parser_unavailable"
    except ValueError:
        return None, "npu_smi_phy_id_mapping_ambiguous"
    if not dev_to_board:
        return None, "npu_smi_topology_unavailable"
    bound_devs = p_phy + d_phy
    if any(dev not in dev_to_board for dev in bound_devs):
        return None, "bound_pd_device_not_present_in_npu_smi"
    expected_boards = sorted({dev_to_board[dev] for dev in bound_devs})
    return expected_boards, None


def _probe_local_npu_smi_topology() -> str | None:
    """Return local ``npu-smi info`` output, or ``None`` when unavailable/timed out."""
    try:
        proc = subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def expected_pd_npu_ids_for_identity(
    verified_ident: dict,
    *,
    npu_smi_stdout: str | None = None,
    logical_to_phy: dict[str, dict[int, int]] | None = None,
) -> list[int] | None:
    """Resolve the physical P+D board set implied by a verified launch identity.

    The identity records each role's ``ASCEND_RT_VISIBLE_DEVICES`` *logical*
    IDs.  A logical-to-physical mapping (ACL runtime probe) is required before
    those IDs can be joined to the physical ``Phy-ID`` table from ``npu-smi``;
    without it the result is ``None`` so cluster power efficiency fails closed.
    """
    if npu_smi_stdout is None:
        npu_smi_stdout = _probe_local_npu_smi_topology()
    if logical_to_phy is None:
        logical_to_phy, _mapping_reason = _probe_role_logical_to_phy_maps(verified_ident)
    boards, _reason = resolve_bound_pd_npu_boards(
        verified_ident,
        endpoint_host=verified_ident.get("bind_host"),
        npu_smi_stdout=npu_smi_stdout,
        logical_to_phy=logical_to_phy,
    )
    return boards


def _power_topology_receipt_stdout(document: dict) -> tuple[str | None, str | None]:
    """Read the collection-time npu-smi topology receipt bound to identity and trial."""
    receipt = document.get("power_topology_receipt")
    if not isinstance(receipt, dict):
        return None, "power_topology_receipt_missing"
    if receipt.get("identity_sha256") != document.get("service_identity_sha256"):
        return None, "power_topology_receipt_identity_mismatch"
    if receipt.get("trial_nonce") != document.get("trial_nonce"):
        return None, "power_topology_receipt_trial_mismatch"
    stdout = receipt.get("npu_smi_stdout")
    if not isinstance(stdout, str) or not stdout.strip():
        return None, "power_topology_receipt_missing"
    digest = receipt.get("npu_smi_stdout_sha256")
    if not isinstance(digest, str) or digest != hashlib.sha256(
        stdout.encode("utf-8")
    ).hexdigest():
        return None, "power_topology_receipt_digest_mismatch"
    return stdout, None


def _power_topology_receipt_logical_to_phy(
    document: dict,
) -> tuple[dict | None, str | None]:
    """Read the collection-time logical-to-physical mapping from the receipt."""
    receipt = document.get("power_topology_receipt")
    if not isinstance(receipt, dict):
        return None, "power_topology_receipt_missing"
    mapping = receipt.get("logical_to_phy")
    if not isinstance(mapping, dict):
        return None, "power_topology_receipt_logical_to_phy_missing"
    return mapping, None


def _expected_pd_npu_ids_from_power_receipt(
    verified_ident: dict, document: dict
) -> tuple[list[int] | None, str | None]:
    """Derive the P+D board set offline from the collection-time topology receipt."""
    stdout, reason = _power_topology_receipt_stdout(document)
    if stdout is None:
        return None, reason
    mapping, reason = _power_topology_receipt_logical_to_phy(document)
    if mapping is None:
        return None, reason
    return resolve_bound_pd_npu_boards(
        verified_ident,
        endpoint_host=verified_ident.get("bind_host"),
        npu_smi_stdout=stdout,
        collector_env={},
        require_local_host=False,
        logical_to_phy=mapping,
    )


def parse_npu_smi_power_w(stdout: str, npu_ids: list[int] | None = None) -> float | None:
    """Sum physical NPU board power (watts) from ``npu-smi info`` output.

    When ``npu_ids`` is explicitly provided, every requested physical NPU ID
    must be present in the sample; partial readings return ``None`` so
    missing boards are never divided against full cluster throughput.
    """
    target = set(npu_ids) if npu_ids is not None else None
    per_npu: dict[int, float] = {}
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        cells = [cell.strip() for cell in line[1:-1].split("|")]
        if len(cells) >= 3 and "process id" in cells[1].casefold():
            break
        if len(cells) != 3:
            continue
        head = cells[0].split()
        health = " ".join(cells[1].split()).casefold()
        metrics = cells[2].split()
        if (
            len(head) < 2
            or not head[0].isdigit()
            or health not in _NPU_PRESENT_HEALTH_VALUES
            or not metrics
            or not _FLOAT_TOKEN_RE.match(metrics[0])
        ):
            continue
        npu_id = int(head[0])
        if target is not None and npu_id not in target:
            continue
        watts = float(metrics[0])
        if npu_id not in per_npu:
            per_npu[npu_id] = watts
    if not per_npu:
        return None
    if target is not None and set(per_npu) != target:
        return None
    return sum(per_npu.values())


class _NpuPowerSampler:
    """Opt-in background ``npu-smi info`` power sampler for energy-efficiency telemetry."""

    def __init__(
        self,
        npu_ids: list[int] | None = None,
        interval_s: float = 0.5,
        *,
        expected_pd_npu_ids: list[int] | None = None,
        coverage_unavailable_reason: str | None = None,
    ) -> None:
        self._requested_npu_ids = list(npu_ids) if npu_ids is not None else None
        self._expected_pd_npu_ids = (
            sorted(set(expected_pd_npu_ids)) if expected_pd_npu_ids is not None else None
        )
        self._coverage_verified = False
        self._coverage_reason: str | None = None
        if self._expected_pd_npu_ids is None:
            self._sample_npu_ids = self._requested_npu_ids
            self._coverage_reason = coverage_unavailable_reason or "unproven_pd_board_coverage"
        elif self._requested_npu_ids is None:
            self._sample_npu_ids = list(self._expected_pd_npu_ids)
            self._coverage_verified = True
        elif set(self._requested_npu_ids) == set(self._expected_pd_npu_ids):
            self._sample_npu_ids = list(self._expected_pd_npu_ids)
            self._coverage_verified = True
        else:
            self._sample_npu_ids = list(self._requested_npu_ids)
            self._coverage_reason = "power_npu_ids_mismatch_bound_pd_boards"
        self._interval_s = max(0.1, float(interval_s))
        self._samples_w: list[float] = []
        self._dropped_samples: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> float | None:
        try:
            proc = subprocess.run(
                ["npu-smi", "info"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode != 0:
                return None
            return parse_npu_smi_power_w(proc.stdout, self._sample_npu_ids)
        except (OSError, subprocess.TimeoutExpired):
            return None

    def _run(self) -> None:
        while not self._stop.is_set():
            val = self._poll_once()
            if val is not None and positive(val):
                self._samples_w.append(val)
            else:
                self._dropped_samples += 1
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def summarize(
        self,
        decode_tok_per_s: float,
        *,
        wall_input_tok_per_s: float = 0.0,
        wall_output_tok_per_s: float = 0.0,
        wall_total_tok_per_s: float = 0.0,
    ) -> dict:
        if not self._samples_w:
            reason = (
                "incomplete_requested_npu_ids_or_npu_smi_failed"
                if self._sample_npu_ids is not None
                else "no_valid_npu_power_samples"
            )
            return {
                "available": False,
                "cluster_efficiency_available": False,
                "npu_ids": self._sample_npu_ids,
                "expected_pd_npu_ids": self._expected_pd_npu_ids,
                "samples": 0,
                "dropped_samples": self._dropped_samples,
                "unavailable_reason": self._coverage_reason or reason,
            }
        avg_w = statistics.mean(self._samples_w)
        peak_w = max(self._samples_w)
        if not self._coverage_verified or not positive(wall_output_tok_per_s):
            return {
                "available": False,
                "cluster_efficiency_available": False,
                "npu_ids": self._sample_npu_ids,
                "expected_pd_npu_ids": self._expected_pd_npu_ids,
                "samples": len(self._samples_w),
                "dropped_samples": self._dropped_samples,
                "measured_avg_power_w": avg_w,
                "measured_peak_power_w": peak_w,
                "j_per_tok": None,
                "tok_per_mw": None,
                "input_tok_per_mw": None,
                "output_tok_per_mw": None,
                "total_tok_per_mw": None,
                "unavailable_reason": (
                    self._coverage_reason
                    or (
                        "wall_output_rate_unavailable"
                        if not positive(wall_output_tok_per_s)
                        else "unproven_pd_board_coverage"
                    )
                ),
            }
        # Energy and throughput share the cohort wall window (the same window that the
        # power sampler spans). Do not divide wall-window watts by decode-span tokens.
        j_per_tok = avg_w / wall_output_tok_per_s
        tok_per_mw = wall_output_tok_per_s * 1e6 / avg_w
        return {
            "available": True,
            "cluster_efficiency_available": True,
            "npu_ids": self._sample_npu_ids,
            "expected_pd_npu_ids": self._expected_pd_npu_ids,
            "samples": len(self._samples_w),
            "dropped_samples": self._dropped_samples,
            "avg_power_w": avg_w,
            "peak_power_w": peak_w,
            "j_per_tok": j_per_tok,
            "tok_per_mw": tok_per_mw,
            "input_tok_per_mw": (wall_input_tok_per_s * 1e6 / avg_w) if positive(avg_w) else None,
            "output_tok_per_mw": (wall_output_tok_per_s * 1e6 / avg_w) if positive(avg_w) else None,
            "total_tok_per_mw": (wall_total_tok_per_s * 1e6 / avg_w) if positive(avg_w) else None,
        }

    def stop_and_summarize(
        self,
        decode_tok_per_s: float,
        *,
        wall_input_tok_per_s: float = 0.0,
        wall_output_tok_per_s: float = 0.0,
        wall_total_tok_per_s: float = 0.0,
    ) -> dict:
        self.stop()
        return self.summarize(
            decode_tok_per_s,
            wall_input_tok_per_s=wall_input_tok_per_s,
            wall_output_tok_per_s=wall_output_tok_per_s,
            wall_total_tok_per_s=wall_total_tok_per_s,
        )


def _endpoint_port(parsed: urllib.parse.SplitResult) -> int | None:
    if parsed.port is not None:
        return parsed.port
    if parsed.scheme == "http":
        return 80
    if parsed.scheme == "https":
        return 443
    return None


def _hosts_compatible(endpoint_host: str | None, bind_host: str) -> bool:
    if not endpoint_host:
        return False
    loopback = {"127.0.0.1", "localhost", "::1"}
    if bind_host in {"0.0.0.0", "::"}:
        return True
    if bind_host in loopback and endpoint_host in loopback:
        return True
    return endpoint_host == bind_host


def _probe_host(bind_host: str) -> str:
    return "127.0.0.1" if bind_host in {"0.0.0.0", "::", ""} else bind_host


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def _validate_healthcheck_record(
    record: object,
    *,
    expected_scheme: str | None = None,
    expected_host: str | None = None,
    expected_port: int | None = None,
) -> dict:
    if not isinstance(record, dict):
        raise ValueError("Missing live proxy /healthcheck readiness record")
    if record.get("http_status") != 200 or record.get("status") != "ok":
        raise ValueError("Proxy /healthcheck record does not verify status='ok'")
    prefill_n = record.get("prefill_instances")
    decode_n = record.get("decode_instances")
    if type(prefill_n) is not int or prefill_n < 1 or type(decode_n) is not int or decode_n < 1:
        raise ValueError("Proxy /healthcheck must confirm >= 1 prefill and >= 1 decode instance")
    digest = record.get("healthcheck_response_sha256")
    if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
        raise ValueError("Proxy /healthcheck record missing valid healthcheck_response_sha256")
    hc_url = record.get("healthcheck_url")
    if not isinstance(hc_url, str) or not hc_url:
        raise ValueError("Proxy /healthcheck record missing healthcheck_url")
    parsed = urllib.parse.urlsplit(hc_url)
    port = _endpoint_port(parsed)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.path != "/healthcheck"
        or port is None
    ):
        raise ValueError(
            "Proxy /healthcheck healthcheck_url must target /healthcheck with a valid host and port"
        )
    if expected_scheme is not None and parsed.scheme != expected_scheme:
        raise ValueError("Proxy /healthcheck scheme does not match /v1/models")
    if expected_host is not None and parsed.hostname != expected_host:
        raise ValueError("Proxy /healthcheck host does not match /v1/models")
    if expected_port is not None and port != expected_port:
        raise ValueError("Proxy /healthcheck port does not match service identity proxy port")
    return {
        "healthcheck_url": hc_url,
        "http_status": 200,
        "status": "ok",
        "prefill_instances": prefill_n,
        "decode_instances": decode_n,
        "healthcheck_response_sha256": digest,
    }


def _validate_readiness_record(
    record: object,
    *,
    expected_model: str,
    expected_port: int | None = None,
    expected_bind_host: str | None = None,
    require_healthcheck: bool = False,
) -> dict:
    if not isinstance(record, dict):
        raise ValueError("Missing live /v1/models readiness record")
    if record.get("http_status") != 200 or record.get("served_model_id") != expected_model:
        raise ValueError("Readiness record does not verify expected served model")
    digest = record.get("models_response_sha256")
    if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
        raise ValueError("Readiness record missing valid models_response_sha256")
    models_url = record.get("models_url")
    if not isinstance(models_url, str) or not models_url:
        raise ValueError("Readiness record missing models_url")
    parsed = urllib.parse.urlsplit(models_url)
    port = _endpoint_port(parsed)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.path != "/v1/models"
        or port is None
    ):
        raise ValueError(
            "Readiness record models_url must target /v1/models with a valid host and port"
        )
    if expected_port is not None and port != expected_port:
        raise ValueError("Readiness record port does not match service identity port")
    if expected_bind_host is not None and not _hosts_compatible(
        parsed.hostname, expected_bind_host
    ):
        raise ValueError("Readiness record host mismatches launch identity bind_host")
    max_len = record.get("reported_max_model_len")
    if max_len is not None and (type(max_len) is not int or max_len < 128):
        raise ValueError("Invalid reported_max_model_len in readiness record")
    validated: dict = {
        "models_url": models_url,
        "http_status": 200,
        "served_model_id": expected_model,
        "reported_max_model_len": max_len,
        "models_response_sha256": digest,
    }
    if require_healthcheck:
        validated["healthcheck"] = _validate_healthcheck_record(
            record.get("healthcheck"),
            expected_scheme=parsed.scheme,
            expected_host=parsed.hostname,
            expected_port=expected_port or port,
        )
    return validated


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
    return sha(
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
    expected_challenge: str | None = None,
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
    digest = record.get("attestation_sha256")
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
    if digest != expected_digest:
        raise ValueError("Session attestation digest mismatch")
    if expected_session_id is not None and session_id != expected_session_id:
        raise ValueError("Session attestation launch_session_id does not match service identity")
    if expected_pids is not None and validated_pids != expected_pids:
        raise ValueError("Session attestation launch_pids do not match service identity")
    if expected_ports is not None and ports != expected_ports:
        raise ValueError("Session attestation ports do not match service identity")
    if expected_challenge is not None and challenge != expected_challenge:
        raise ValueError("Session attestation challenge mismatch")
    if not_before_utc is not None and observed_utc < not_before_utc:
        raise ValueError("Session attestation predates launch readiness or prior probe")
    return {
        "launch_session_id": session_id,
        "launch_pids": validated_pids,
        "bind_host": str(record.get("bind_host", "")),
        "proxy_port": ports["proxy_port"],
        "prefill_port": ports["prefill_port"],
        "decode_port": ports["decode_port"],
        "all_alive": True,
        "challenge": challenge,
        "observed_utc": observed_utc,
        "attestation_sha256": digest,
    }


def _attest_live_session(
    verified_ident: dict,
    *,
    timeout: float,
    not_before_utc: str | None = None,
) -> dict:
    challenge = secrets.token_hex(12)
    base_url = verified_ident["session_attestation_url"]
    parsed = urllib.parse.urlsplit(base_url)
    query = urllib.parse.urlencode({"challenge": challenge})
    url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, ""))
    deadline = time.perf_counter() + min(timeout, 30.0)
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    opener = _opener_for_url(url, deadline)
    try:
        with opener.open(req, timeout=_remaining(deadline)) as resp:
            if resp.status != 200:
                raise ValueError(f"Session attestation endpoint returned HTTP {resp.status}")
            raw = resp.read()
    except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
        raise ValueError(
            "Live 1P1D session attestation unreachable; one or more role processes exited"
        ) from error
    payload = json.loads(raw.decode("utf-8"))
    return _validate_session_attestation(
        payload,
        expected_session_id=verified_ident["launch_session_id"],
        expected_pids=verified_ident["launch_pids"],
        expected_ports={
            "proxy_port": verified_ident["proxy_port"],
            "prefill_port": verified_ident["prefill_port"],
            "decode_port": verified_ident["decode_port"],
        },
        expected_challenge=challenge,
        not_before_utc=not_before_utc or verified_ident["ready_at_utc"],
    )


def _probe_models_endpoint(models_url: str, expected_model: str, timeout: float) -> dict:
    parsed = urllib.parse.urlsplit(models_url)
    deadline = time.perf_counter() + min(timeout, 30.0)
    req = urllib.request.Request(models_url, headers={"Accept": "application/json"})
    opener = _opener_for_url(models_url, deadline)
    with opener.open(req, timeout=_remaining(deadline)) as resp:
        if resp.status != 200:
            raise ValueError(f"{models_url} returned HTTP {resp.status}")
        raw = resp.read()
    payload = json.loads(raw.decode("utf-8"))
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"Invalid /v1/models payload from {models_url}")
    for entry in entries:
        if isinstance(entry, dict) and entry.get("id") == expected_model:
            max_len = entry.get("max_model_len")
            return _validate_readiness_record(
                {
                    "models_url": models_url,
                    "http_status": 200,
                    "served_model_id": expected_model,
                    "reported_max_model_len": max_len if type(max_len) is int else None,
                    "models_response_sha256": sha(raw),
                },
                expected_model=expected_model,
                expected_port=_endpoint_port(parsed),
            )
    raise ValueError(f"Expected model {expected_model!r} not served by {models_url}")


def _probe_proxy_healthcheck(healthcheck_url: str, timeout: float) -> dict:
    parsed = urllib.parse.urlsplit(healthcheck_url)
    deadline = time.perf_counter() + min(timeout, 30.0)
    req = urllib.request.Request(healthcheck_url, headers={"Accept": "application/json"})
    opener = _opener_for_url(healthcheck_url, deadline)
    with opener.open(req, timeout=_remaining(deadline)) as resp:
        if resp.status != 200:
            raise ValueError(f"{healthcheck_url} returned HTTP {resp.status}")
        raw = resp.read()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid /healthcheck payload from {healthcheck_url}")
    return _validate_healthcheck_record(
        {
            "healthcheck_url": healthcheck_url,
            "http_status": 200,
            "status": payload.get("status"),
            "prefill_instances": payload.get("prefill_instances"),
            "decode_instances": payload.get("decode_instances"),
            "healthcheck_response_sha256": sha(raw),
        },
        expected_port=_endpoint_port(parsed),
    )


_PREFILL_REQUIRED_METRICS = ("prompt_tokens_total", "generation_tokens_total")
_DECODE_REQUIRED_METRICS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "external_prefix_cache_hits_total",
)


def parse_vllm_metrics_with_presence(raw_text: str) -> tuple[dict[str, float], list[str]]:
    totals = {key: 0.0 for key in _TRACKED_METRIC_KEYS}
    present: set[str] = set()
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(stripped)
        if not match:
            continue
        metric_name = match.group(1)
        value = float(match.group(3))
        if not math.isfinite(value):
            continue
        for key in _TRACKED_METRIC_KEYS:
            if metric_name == f"vllm:{key}":
                totals[key] += value
                present.add(key)
    return totals, sorted(present)


def parse_vllm_metrics(raw_text: str) -> dict[str, float]:
    totals, _ = parse_vllm_metrics_with_presence(raw_text)
    return totals


def _scrape_role_metrics(metrics_url: str, timeout: float) -> dict:
    deadline = time.perf_counter() + min(timeout, 30.0)
    req = urllib.request.Request(metrics_url, headers={"Accept": "text/plain"})
    opener = _opener_for_url(metrics_url, deadline)
    with opener.open(req, timeout=_remaining(deadline)) as resp:
        if resp.status != 200:
            raise ValueError(f"Metrics endpoint {metrics_url} returned HTTP {resp.status}")
        raw = resp.read()
    counters, present = parse_vllm_metrics_with_presence(raw.decode("utf-8", errors="replace"))
    return {
        "metrics_url": metrics_url,
        "metrics_sha256": sha(raw),
        "counters": counters,
        "present_metrics": present,
    }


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
    port = _endpoint_port(parsed)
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
        if not nonnegative(val):
            raise ValueError(f"Invalid counter {key} in /metrics snapshot")
        out[key] = float(val)
    return {
        "metrics_url": url,
        "metrics_sha256": digest,
        "counters": out,
        "present_metrics": sorted(present_set),
    }


def _compute_and_verify_pd_metrics(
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
        # The parser zero-fills absent counters. Check each optional Decode
        # counter independently so a missing sample cannot hide a reset of
        # another counter.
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
        raise ValueError(
            f"1P1D bypass suspected: Prefill prompt_tokens delta {p_prompt:.0f} "
            f"below expected floor for {total_in} prompt tokens"
        )
    if p_gen > n_reqs * 4:
        raise ValueError(
            f"1P1D bypass suspected: Prefill generation_tokens delta {p_gen:.0f} "
            f"exceeds handoff limit {n_reqs * 4} for {n_reqs} requests"
        )
    if d_gen < max(1.0, 0.95 * total_out):
        raise ValueError(
            f"1P1D bypass suspected: Decode generation_tokens delta {d_gen:.0f} "
            f"below expected floor for {total_out} output tokens"
        )
    if d_prompt < max(1.0, 0.90 * total_in):
        raise ValueError(
            f"1P1D bypass suspected: Decode prompt_tokens delta {d_prompt:.0f} "
            f"below expected floor for {total_in} prompt tokens"
        )
    ext_hit_ratio = d_ext_hits / max(1.0, d_prompt)
    if ext_hit_ratio < min_external_kv_hit_ratio:
        raise ValueError(
            f"1P1D KV transfer check failed: Decode external KV hit ratio "
            f"{ext_hit_ratio:.3f} < {min_external_kv_hit_ratio:.3f}"
        )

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


def _parity_env(env_overrides: object) -> dict[str, str]:
    if not isinstance(env_overrides, dict):
        raise ValueError("Service identity missing role env_overrides")
    return {
        str(k): str(v)
        for k, v in env_overrides.items()
        if k != "ASCEND_RT_VISIBLE_DEVICES"
    }


def _verify_identity(
    path: Path,
    policy: dict,
    profile_spec: dict,
    expected_model: str,
) -> dict:
    raw_bytes = Path(path).read_bytes()
    ident = json.loads(raw_bytes.decode("utf-8"))
    if ident.get("launch_mode") != "live":
        raise ValueError(
            f"Service identity launch_mode must be 'live', got {ident.get('launch_mode')!r} "
            "(dry-run plans cannot be used for collect or assess)"
        )
    launch_session_id = ident.get("launch_session_id")
    if not isinstance(launch_session_id, str) or not _SESSION_ID_RE.fullmatch(launch_session_id):
        raise ValueError("Service identity missing valid 32-hex launch_session_id")
    pids = ident.get("launch_pids")
    if not isinstance(pids, dict):
        raise ValueError("Service identity missing live launch_pids")
    validated_pids: dict[str, int] = {}
    for role in ("prefill", "decode", "proxy"):
        pid = pids.get(role)
        if type(pid) is not int or pid <= 0:
            raise ValueError(f"Service identity missing positive live {role} pid")
        validated_pids[role] = pid
    started_utc = ident.get("launch_started_utc")
    ready_utc = ident.get("ready_at_utc")
    if (
        not isinstance(started_utc, str)
        or not _UTC_RE.fullmatch(started_utc)
        or not isinstance(ready_utc, str)
        or not _UTC_RE.fullmatch(ready_utc)
        or ready_utc < started_utc
    ):
        raise ValueError("Service identity missing live launch_started_utc / ready_at_utc")
    bind_host = ident.get("bind_host")
    if not isinstance(bind_host, str) or not bind_host.strip():
        raise ValueError("Service identity missing valid bind_host")
    ports: dict[str, int] = {}
    for key in ("proxy_port", "prefill_port", "decode_port", "prefill_kv_port", "decode_kv_port"):
        port = ident.get(key)
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"Service identity missing valid {key}")
        ports[key] = port
    if len(set(ports.values())) != len(ports):
        raise ValueError("Service identity 1P1D ports must be distinct")

    session_url = ident.get("session_attestation_url")
    if not isinstance(session_url, str) or not session_url:
        raise ValueError("Service identity missing session_attestation_url")
    parsed_session = urllib.parse.urlsplit(session_url)
    if (
        parsed_session.scheme not in {"http", "https"}
        or parsed_session.path != "/session"
        or _endpoint_port(parsed_session) is None
        or not _hosts_compatible(parsed_session.hostname, bind_host)
    ):
        raise ValueError("Service identity has invalid session_attestation_url")

    readiness_block = ident.get("readiness")
    if not isinstance(readiness_block, dict):
        raise ValueError("Service identity missing 1P1D readiness block")
    readiness = {
        "prefill": _validate_readiness_record(
            readiness_block.get("prefill"),
            expected_model=expected_model,
            expected_port=ports["prefill_port"],
            expected_bind_host=bind_host,
        ),
        "decode": _validate_readiness_record(
            readiness_block.get("decode"),
            expected_model=expected_model,
            expected_port=ports["decode_port"],
            expected_bind_host=bind_host,
        ),
        "proxy": _validate_readiness_record(
            readiness_block.get("proxy"),
            expected_model=expected_model,
            expected_port=ports["proxy_port"],
            expected_bind_host=bind_host,
            require_healthcheck=True,
        ),
    }

    if (
        ident.get("task_sha256") != policy["task_sha256"]
        or ident.get("launcher_sha256") != policy["baseline_launcher_sha256"]
        or ident.get("profile") != policy["profile"]
    ):
        raise ValueError("Service identity does not match frozen prepared task/profile/launcher")
    if ident.get("served_model_name") != expected_model:
        raise ValueError("Service identity served_model_name does not match collected model")
    if (
        ident.get("devices") != int(profile_spec["devices"])
        or ident.get("prefill_devices") != int(profile_spec["prefill_devices"])
        or ident.get("decode_devices") != int(profile_spec["decode_devices"])
    ):
        raise ValueError("Service identity device counts do not match frozen 1P1D profile")
    if ident.get("image_digest") != policy["image_digest"]:
        raise ValueError("Service identity image_digest does not match frozen policy")
    allow_unverified = bool(policy.get("allow_unverified_profile", False))
    if bool(ident.get("allow_unverified_profile", False)) != allow_unverified:
        raise ValueError("Service identity allow_unverified_profile mismatches frozen policy")

    prefill_args = ident.get("prefill_serve_args")
    decode_args = ident.get("decode_serve_args")
    if not isinstance(prefill_args, list) or not isinstance(decode_args, list):
        raise ValueError("Service identity missing prefill_serve_args / decode_serve_args")
    verified_limit = profile_spec.get("verified_max_model_len")
    resolved_lens: dict[str, int | None] = {}
    for role, r_args in (("prefill", prefill_args), ("decode", decode_args)):
        r_len = _resolve_final_max_model_len(r_args)
        resolved_lens[role] = r_len
        if (
            r_len is not None
            and readiness[role]["reported_max_model_len"] is not None
            and readiness[role]["reported_max_model_len"] != r_len
        ):
            raise ValueError(
                f"Readiness {role} reported_max_model_len does not match resolved_max_model_len"
            )
        if (
            verified_limit is not None
            and r_len is not None
            and r_len > int(verified_limit)
            and not allow_unverified
        ):
            raise ValueError(f"Service identity {role}_serve_args exceeds configured max_model_len")

    source = ident.get("vllm_ascend_source")
    if (
        not isinstance(source, dict)
        or not isinstance(source.get("source_tree_sha256"), str)
        or not _HEX64_RE.fullmatch(source["source_tree_sha256"])
    ):
        raise ValueError("Service identity missing valid vllm_ascend_source digest")
    proxy_sha = ident.get("proxy_script_sha256")
    if not isinstance(proxy_sha, str) or not _HEX64_RE.fullmatch(proxy_sha):
        raise ValueError("Service identity missing valid proxy_script_sha256")

    service_lifetime = ident.get("service_lifetime")
    proxy_mode = ident.get("proxy_mode")
    if proxy_mode is None:
        if service_lifetime == "box":
            raise ValueError("Box service identity must declare proxy_mode='box_pd_proxy'")
        proxy_mode = "external_script"
    if proxy_mode not in {"external_script", "box_pd_proxy"}:
        raise ValueError(f"Unsupported service identity proxy_mode: {proxy_mode!r}")
    if proxy_mode == "external_script":
        if service_lifetime == "box":
            raise ValueError("Box service identity cannot declare proxy_mode='external_script'")
        proxy_workers = ident.get("proxy_workers")
        if type(proxy_workers) is not int or proxy_workers < 1:
            raise ValueError("External proxy identity requires positive integer proxy_workers")
        if (
            ident.get("box_proxy_sha256") is not None
            or ident.get("proxy_concurrency_model") is not None
        ):
            raise ValueError("External proxy identity cannot carry box_pd_proxy fields")
        proxy_implementation = (
            ident.get("proxy_implementation")
            or ident.get("proxy_script_relpath")
            or "external_script"
        )
        if not isinstance(proxy_implementation, str) or not proxy_implementation.strip():
            raise ValueError("Service identity missing valid proxy_implementation")
        box_proxy_sha256 = None
        proxy_concurrency_model = None
    else:
        if service_lifetime != "box":
            raise ValueError("box_pd_proxy identity requires service_lifetime='box'")
        if ident.get("proxy_workers") is not None:
            raise ValueError("box_pd_proxy identity must set proxy_workers to null")
        proxy_workers = None
        proxy_implementation = ident.get("proxy_implementation")
        box_proxy_sha256 = ident.get("box_proxy_sha256")
        proxy_concurrency_model = ident.get("proxy_concurrency_model")
        if not isinstance(proxy_implementation, str) or not proxy_implementation.strip():
            raise ValueError("box_pd_proxy identity missing valid proxy_implementation")
        if not isinstance(box_proxy_sha256, str) or not _HEX64_RE.fullmatch(box_proxy_sha256):
            raise ValueError("box_pd_proxy identity missing valid box_proxy_sha256")
        if not isinstance(proxy_concurrency_model, str) or not proxy_concurrency_model.strip():
            raise ValueError("box_pd_proxy identity missing valid proxy_concurrency_model")

    return {
        "identity_sha256": sha(raw_bytes),
        "launch_mode": ident["launch_mode"],
        "launch_session_id": launch_session_id,
        "session_attestation_url": session_url,
        "launch_pids": validated_pids,
        "launch_started_utc": started_utc,
        "ready_at_utc": ready_utc,
        "bind_host": bind_host,
        **ports,
        "readiness": readiness,
        "profile": ident["profile"],
        "devices": ident["devices"],
        "prefill_devices": ident["prefill_devices"],
        "decode_devices": ident["decode_devices"],
        "image_digest": ident["image_digest"],
        "resolved_max_model_len": resolved_lens,
        "served_model_name": ident["served_model_name"],
        "model_source": ident.get("model_source"),
        "vllm_ascend_source": source,
        "service_lifetime": service_lifetime,
        "proxy_mode": proxy_mode,
        "proxy_implementation": proxy_implementation,
        "box_proxy_sha256": box_proxy_sha256,
        "proxy_concurrency_model": proxy_concurrency_model,
        "proxy_script_sha256": proxy_sha,
        "proxy_workers": proxy_workers,
        "model_assets": ident.get("model_assets"),
        "prefill_serve_args": prefill_args,
        "decode_serve_args": decode_args,
        "parity_prefill_args": _normalize_serve_args_for_parity(prefill_args),
        "parity_decode_args": _normalize_serve_args_for_parity(decode_args),
        "parity_prefill_env": _parity_env(ident.get("prefill_env_overrides")),
        "parity_decode_env": _parity_env(ident.get("decode_env_overrides")),
        "prefill_env_overrides": dict(ident.get("prefill_env_overrides") or {}),
        "decode_env_overrides": dict(ident.get("decode_env_overrides") or {}),
    }


def _clock_offset() -> tuple[int, int]:
    """Bracket the epoch offset of the process-wide monotonic clock."""
    left = time.perf_counter_ns()
    epoch = time.time_ns()
    right = time.perf_counter_ns()
    return epoch - right, epoch - left


def _post_profile_control(url: str, timeout: float) -> None:
    deadline = time.perf_counter() + timeout
    req = urllib.request.Request(url, data=b"", method="POST")
    opener = _opener_for_url(url, deadline)
    with opener.open(req, timeout=_remaining(deadline)) as response:
        if not 200 <= response.status < 300:
            raise ValueError(f"Profiler endpoint {url} returned HTTP {response.status}")
        response.read()


def collect(
    prepared: Path,
    output: Path,
    *,
    endpoint: str,
    model: str,
    timeout: float,
    service_identity: Path,
    tokenizer_path: Path | None = None,
    trial_nonce: str | None = None,
    sample_npu_power: bool = False,
    power_npu_ids: list[int] | None = None,
    diagnostic_profile: bool = False,
    profile_capture=None,
) -> dict:
    """Collect 1P1D Decode throughput, quality probe, and P/D /metrics from a live 1P1D stack."""
    if not positive(timeout):
        raise ValueError("Request timeout must be positive and finite")
    policy, workload, policy_hash = load_prepared(prepared)
    task_spec = read(Path(prepared) / "task.json")
    profile_spec = task_spec["hardware_profiles"][policy["profile"]]
    verified_ident = _verify_identity(Path(service_identity), policy, profile_spec, model)

    parsed_endpoint = urllib.parse.urlsplit(endpoint)
    ep_port = _endpoint_port(parsed_endpoint)
    if ep_port != verified_ident["proxy_port"] or not _hosts_compatible(
        parsed_endpoint.hostname, verified_ident["bind_host"]
    ):
        raise ValueError("Collection endpoint host/port does not match live 1P1D proxy identity")

    session_before = _attest_live_session(verified_ident, timeout=timeout)
    probe = _url_host(_probe_host(verified_ident["bind_host"]))
    proxy_models_url = urllib.parse.urlunsplit(
        (parsed_endpoint.scheme, parsed_endpoint.netloc, "/v1/models", "", "")
    )
    proxy_healthcheck_url = urllib.parse.urlunsplit(
        (parsed_endpoint.scheme, parsed_endpoint.netloc, "/healthcheck", "", "")
    )
    prefill_models_url = f"http://{probe}:{verified_ident['prefill_port']}/v1/models"
    decode_models_url = f"http://{probe}:{verified_ident['decode_port']}/v1/models"
    prefill_metrics_url = f"http://{probe}:{verified_ident['prefill_port']}/metrics"
    decode_metrics_url = f"http://{probe}:{verified_ident['decode_port']}/metrics"

    proxy_ep = _probe_models_endpoint(proxy_models_url, model, timeout)
    proxy_ep["healthcheck"] = _probe_proxy_healthcheck(proxy_healthcheck_url, timeout)
    endpoint_readiness = {
        "proxy": proxy_ep,
        "prefill": _probe_models_endpoint(prefill_models_url, model, timeout),
        "decode": _probe_models_endpoint(decode_models_url, model, timeout),
    }
    for role in ("proxy", "prefill", "decode"):
        launch_max = verified_ident["readiness"][role]["reported_max_model_len"]
        if (
            launch_max is not None
            and endpoint_readiness[role]["reported_max_model_len"] != launch_max
        ):
            raise ValueError(
                f"Live {role} /v1/models max_model_len mismatches launch readiness receipt"
            )

    nonce = trial_nonce or f"t-{os.urandom(8).hex()}"
    counter = _make_token_counter(
        mode=policy["tokenizer_mode"],
        tokenizer_path=tokenizer_path,
        endpoint=endpoint,
        model=model,
        timeout=timeout,
    )

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    document: dict = {
        "schema_version": 1,
        "policy_sha256": policy_hash,
        # A packaged collector can run against an older, self-consistent plan.
        "collector_sha256": sha(Path(__file__).read_bytes()),
        "service_identity_sha256": verified_ident["identity_sha256"],
        "endpoint_readiness": endpoint_readiness,
        "session_continuity": {"before": session_before, "after": None},
        "profile": policy["profile"],
        "decode_devices": verified_ident["decode_devices"],
        "tokenizer_mode": policy["tokenizer_mode"],
        "model": model,
        "trial_nonce": nonce,
        "warmups": [],
        "quality_probe": None,
        "cohorts": [],
        "status": "running",
    }

    def _build_payload(
        row: dict,
        request_id: str,
        *,
        include_needle: bool,
        max_tokens: int,
        ignore_eos: bool,
    ) -> tuple[dict, dict]:
        instruction = row["quality_instruction"] if include_needle else row["decode_instruction"]
        messages, meta = build_calibrated_prompt(
            row,
            request_id=request_id,
            trial_nonce=nonce,
            target_tokens=policy["target_prompt_tokens"],
            tolerance=policy["prompt_token_tolerance"],
            count_tokens_fn=counter,
            include_needle=include_needle,
            instruction=instruction,
        )
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": row["temperature"],
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "ignore_eos": bool(ignore_eos),
            "seed": row["seed"],
            "chat_template_kwargs": {"enable_thinking": bool(row.get("enable_thinking", False))},
        }
        return payload, meta

    if diagnostic_profile:
        if "--profiler-config" not in verified_ident["decode_serve_args"]:
            raise ValueError("Decode profile requires --profiler-config in decode_serve_args")
        warm_row = workload[0]
        warm_tokens = max(2, min(16, int(policy["warmup_output_tokens"])))
        warm_payload, warm_meta = _build_payload(
            warm_row,
            "pw0",
            include_needle=False,
            max_tokens=warm_tokens,
            ignore_eos=True,
        )
        warm_rec = _request(
            endpoint,
            warm_payload,
            output=None,
            request_id="pw0",
            case_row=warm_row,
            phase="warmup",
            prompt_meta=warm_meta,
            policy=policy,
            timeout=timeout,
            expect_needle=False,
            target_output_tokens=warm_tokens,
            output_token_tolerance=policy["output_token_tolerance"],
        )
        if not warm_rec["success"]:
            return {"status": "request_failure", "error": warm_rec.get("error_detail")}

        diag_concurrency = min(int(policy["concurrencies"][0]), 16)
        diag_output_tokens = max(2, min(32, int(policy["target_output_tokens"])))
        diag_specs = []
        for index in range(diag_concurrency):
            row = workload[index % len(workload)]
            request_id = f"p-c{diag_concurrency}-r{index}"
            payload, meta = _build_payload(
                row,
                request_id,
                include_needle=False,
                max_tokens=diag_output_tokens,
                ignore_eos=True,
            )
            diag_specs.append((request_id, row, payload, meta))

        p_before = _scrape_role_metrics(prefill_metrics_url, timeout)
        d_before = _scrape_role_metrics(decode_metrics_url, timeout)
        diag_records: list[dict] = []
        if profile_capture is not None:
            with profile_capture:
                started_ns = time.perf_counter_ns()
                before_offset = _clock_offset()
                with concurrent.futures.ThreadPoolExecutor(max_workers=diag_concurrency) as pool:
                    futures = [
                        pool.submit(
                            _request,
                            endpoint,
                            payload,
                            output=None,
                            request_id=request_id,
                            case_row=row,
                            phase="profile",
                            prompt_meta=meta,
                            policy=policy,
                            timeout=timeout,
                            expect_needle=False,
                            target_output_tokens=diag_output_tokens,
                            output_token_tolerance=policy["output_token_tolerance"],
                        )
                        for request_id, row, payload, meta in diag_specs
                    ]
                    diag_records = [f.result() for f in futures]
                after_offset = _clock_offset()
                stopped_ns = time.perf_counter_ns()
        else:
            decode_base = f"http://{probe}:{verified_ident['decode_port']}"
            _post_profile_control(f"{decode_base}/start_profile", timeout)
            primary_exc = None
            try:
                started_ns = time.perf_counter_ns()
                before_offset = _clock_offset()
                with concurrent.futures.ThreadPoolExecutor(max_workers=diag_concurrency) as pool:
                    futures = [
                        pool.submit(
                            _request,
                            endpoint,
                            payload,
                            output=None,
                            request_id=request_id,
                            case_row=row,
                            phase="profile",
                            prompt_meta=meta,
                            policy=policy,
                            timeout=timeout,
                            expect_needle=False,
                            target_output_tokens=diag_output_tokens,
                            output_token_tolerance=policy["output_token_tolerance"],
                        )
                        for request_id, row, payload, meta in diag_specs
                    ]
                    diag_records = [f.result() for f in futures]
                after_offset = _clock_offset()
                stopped_ns = time.perf_counter_ns()
            except BaseException as exc:
                primary_exc = exc
                raise
            finally:
                try:
                    _post_profile_control(f"{decode_base}/stop_profile", timeout)
                except Exception:
                    if primary_exc is None:
                        raise

        if not all(r["success"] for r in diag_records):
            return {"status": "request_failure"}
        p_after = _scrape_role_metrics(prefill_metrics_url, timeout)
        d_after = _scrape_role_metrics(decode_metrics_url, timeout)
        pd_raw = {
            "prefill": {"before": p_before, "after": p_after},
            "decode": {"before": d_before, "after": d_after},
        }
        pd_summary = _compute_and_verify_pd_metrics(
            pd_raw,
            records=diag_records,
            min_external_kv_hit_ratio=policy["min_external_kv_hit_ratio"],
            prefill_port=verified_ident["prefill_port"],
            decode_port=verified_ident["decode_port"],
        )
        before_mid = (before_offset[0] + before_offset[1]) // 2
        after_mid = (after_offset[0] + after_offset[1]) // 2
        drift_ns = abs(after_mid - before_mid)
        offset_range_ns = max(before_offset[1], after_offset[1]) - min(
            before_offset[0], after_offset[0]
        )
        dispatch_ns = min(r["dispatch_ns"] for r in diag_records)
        decode_start_ns = min(r["first_token_ns"] for r in diag_records)
        decode_end_ns = max(r["last_token_ns"] for r in diag_records)
        if (
            drift_ns > 10_000_000
            or not 0 <= offset_range_ns <= 20_000_000
            or any(type(v) is not int for v in (dispatch_ns, decode_start_ns, decode_end_ns))
            or not started_ns <= dispatch_ns < decode_start_ns < decode_end_ns <= stopped_ns
        ):
            raise ValueError("Missing or unaligned Decode profile window")
        session_after = _attest_live_session(
            verified_ident,
            timeout=timeout,
            not_before_utc=session_before["observed_utc"],
        )
        if session_after["challenge"] == session_before["challenge"]:
            raise ValueError("Duplicate profile session continuity challenge")
        profile_doc = {
            "schema_version": 1,
            "phase": "profile",
            "formal_evidence": False,
            "policy_sha256": policy_hash,
            "service_identity_sha256": verified_ident["identity_sha256"],
            "endpoint_readiness": endpoint_readiness,
            "session_continuity": {"before": session_before, "after": session_after},
            "profile": policy["profile"],
            "decode_devices": verified_ident["decode_devices"],
            "concurrency": diag_concurrency,
            "target_output_tokens": diag_output_tokens,
            "dispatch_ns": dispatch_ns,
            "decode_start_ns": decode_start_ns,
            "decode_end_ns": decode_end_ns,
            "window": {
                "start_ns": decode_start_ns,
                "end_ns": decode_end_ns,
                "epoch_offset_ns": (before_mid + after_mid) // 2,
                "offset_range_ns": offset_range_ns,
            },
            "requests": diag_records,
            "pd_metrics": pd_raw,
            "pd_summary": pd_summary,
            "status": "profiled",
        }
        write(output / "profile.json", profile_doc)
        return {"status": "profiled"}

    write(output / "result.json", document)

    warmup_specs = []
    for index in range(policy["warmup_requests"]):
        row = workload[index % len(workload)]
        request_id = f"w{index}"
        payload, meta = _build_payload(
            row,
            request_id,
            include_needle=False,
            max_tokens=policy["warmup_output_tokens"],
            ignore_eos=True,
        )
        warmup_specs.append((request_id, row, payload, meta))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(warmup_specs)) as pool:
        futures = [
            pool.submit(
                _request,
                endpoint,
                payload,
                output=output,
                request_id=request_id,
                case_row=row,
                phase="warmup",
                prompt_meta=meta,
                policy=policy,
                timeout=timeout,
                expect_needle=False,
                target_output_tokens=policy["warmup_output_tokens"],
                output_token_tolerance=policy["output_token_tolerance"],
            )
            for request_id, row, payload, meta in warmup_specs
        ]
        document["warmups"] = [f.result() for f in futures]
    write(output / "result.json", document)
    if not all(r["success"] for r in document["warmups"]):
        document["status"] = "request_failure"
        write(output / "result.json", document)
        return document

    quality_specs = []
    for index, row in enumerate(workload):
        request_id = f"q{index}"
        payload, meta = _build_payload(
            row,
            request_id,
            include_needle=True,
            max_tokens=row["quality_max_tokens"],
            ignore_eos=False,
        )
        quality_specs.append((request_id, row, payload, meta))
    q_p_before = _scrape_role_metrics(prefill_metrics_url, timeout)
    q_d_before = _scrape_role_metrics(decode_metrics_url, timeout)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(quality_specs)) as pool:
        futures = [
            pool.submit(
                _request,
                endpoint,
                payload,
                output=output,
                request_id=request_id,
                case_row=row,
                phase="quality",
                prompt_meta=meta,
                policy=policy,
                timeout=timeout,
                expect_needle=True,
                target_output_tokens=None,
                output_token_tolerance=None,
            )
            for request_id, row, payload, meta in quality_specs
        ]
        q_records = [f.result() for f in futures]
    q_p_after = _scrape_role_metrics(prefill_metrics_url, timeout)
    q_d_after = _scrape_role_metrics(decode_metrics_url, timeout)
    q_pd_raw = {
        "prefill": {"before": q_p_before, "after": q_p_after},
        "decode": {"before": q_d_before, "after": q_d_after},
    }
    q_metrics = summarize_quality(q_records)
    try:
        q_pd_summary = (
            _compute_and_verify_pd_metrics(
                q_pd_raw,
                records=q_records,
                min_external_kv_hit_ratio=policy["min_external_kv_hit_ratio"],
                prefill_port=verified_ident["prefill_port"],
                decode_port=verified_ident["decode_port"],
            )
            if q_metrics is not None
            else None
        )
    except ValueError as error:
        document["quality_probe"] = {
            "requests": q_records,
            "metrics": q_metrics,
            "pd_metrics": q_pd_raw,
            "pd_summary": None,
        }
        document["status"] = "anti_bypass_failure"
        document["error_detail"] = str(error)[:240]
        write(output / "result.json", document)
        raise
    document["quality_probe"] = {
        "requests": q_records,
        "metrics": q_metrics,
        "pd_metrics": q_pd_raw,
        "pd_summary": q_pd_summary,
    }
    write(output / "result.json", document)
    if q_metrics is None:
        document["status"] = "request_failure"
        write(output / "result.json", document)
        return document

    expected_pd_boards: list[int] | None = None
    power_coverage_reason: str | None = None
    if sample_npu_power:
        topo_stdout = _probe_local_npu_smi_topology()
        logical_to_phy, mapping_reason = _probe_role_logical_to_phy_maps(verified_ident)
        expected_pd_boards, power_coverage_reason = resolve_bound_pd_npu_boards(
            verified_ident,
            endpoint_host=parsed_endpoint.hostname,
            npu_smi_stdout=topo_stdout,
            logical_to_phy=logical_to_phy,
        )
        if power_coverage_reason is None and mapping_reason is not None:
            power_coverage_reason = mapping_reason
        document["power_topology_receipt"] = {
            "identity_sha256": verified_ident["identity_sha256"],
            "trial_nonce": nonce,
            "npu_smi_stdout": topo_stdout,
            "npu_smi_stdout_sha256": (
                hashlib.sha256(topo_stdout.encode("utf-8")).hexdigest()
                if topo_stdout
                else None
            ),
            "logical_to_phy": logical_to_phy,
            "logical_to_phy_detail": _logical_to_phy_detail(
                verified_ident, logical_to_phy
            ),
            "logical_to_phy_source": (
                "aclrtGetPhyDevIdByLogicDevId" if logical_to_phy is not None else None
            ),
            "logical_to_phy_reason": mapping_reason,
            "expected_pd_npu_ids": expected_pd_boards,
            "coverage_reason": power_coverage_reason,
        }

    for concurrency in policy["concurrencies"]:
        n_reqs = policy["requests_per_concurrency"] or concurrency
        cohort_specs = []
        for index in range(n_reqs):
            row = workload[index % len(workload)]
            request_id = f"c{concurrency}-r{index}"
            payload, meta = _build_payload(
                row,
                request_id,
                include_needle=False,
                max_tokens=policy["target_output_tokens"],
                ignore_eos=True,
            )
            cohort_specs.append((request_id, row, payload, meta))

        c_p_before = _scrape_role_metrics(prefill_metrics_url, timeout)
        c_d_before = _scrape_role_metrics(decode_metrics_url, timeout)
        power_sampler = (
            _NpuPowerSampler(
                power_npu_ids,
                expected_pd_npu_ids=expected_pd_boards,
                coverage_unavailable_reason=power_coverage_reason,
            )
            if sample_npu_power
            else None
        )
        if power_sampler is not None:
            power_sampler.start()
        started = time.perf_counter()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [
                    pool.submit(
                        _request,
                        endpoint,
                        payload,
                        output=None,  # Persist the cohort after the measurement window.
                        request_id=request_id,
                        case_row=row,
                        phase="throughput",
                        prompt_meta=meta,
                        policy=policy,
                        timeout=timeout,
                        expect_needle=False,
                        target_output_tokens=policy["target_output_tokens"],
                        output_token_tolerance=policy["output_token_tolerance"],
                    )
                    for request_id, row, payload, meta in cohort_specs
                ]
                c_records = [f.result() for f in futures]
        finally:
            wall_seconds = time.perf_counter() - started
            if power_sampler is not None:
                power_sampler.stop()
        try:
            c_p_after = _scrape_role_metrics(prefill_metrics_url, timeout)
            c_d_after = _scrape_role_metrics(decode_metrics_url, timeout)
        finally:
            # Keep completed requests even if the final scrape fails. Synchronous
            # writes here propagate I/O errors before we report a successful trial.
            for record in c_records:
                write(output / (record["id"] + ".json"), record)
        c_pd_raw = {
            "prefill": {"before": c_p_before, "after": c_p_after},
            "decode": {"before": c_d_before, "after": c_d_after},
        }
        total_devices = (
            int(verified_ident["prefill_devices"]) + int(verified_ident["decode_devices"])
        )
        c_metrics = summarize_throughput_cohort(
            c_records, wall_seconds, verified_ident["decode_devices"], total_devices
        )
        c_power = (
            power_sampler.summarize(
                c_metrics["decode_output_tok_per_s"] if c_metrics is not None else 0.0,
                wall_input_tok_per_s=(
                    c_metrics["wall_input_tok_per_s"] if c_metrics is not None else 0.0
                ),
                wall_output_tok_per_s=(
                    c_metrics["wall_output_tok_per_s"] if c_metrics is not None else 0.0
                ),
                wall_total_tok_per_s=(
                    c_metrics["wall_total_tok_per_s"] if c_metrics is not None else 0.0
                ),
            )
            if power_sampler is not None
            else None
        )
        try:
            c_pd_summary = (
                _compute_and_verify_pd_metrics(
                    c_pd_raw,
                    records=c_records,
                    min_external_kv_hit_ratio=policy["min_external_kv_hit_ratio"],
                    prefill_port=verified_ident["prefill_port"],
                    decode_port=verified_ident["decode_port"],
                )
                if c_metrics is not None
                else None
            )
        except ValueError as error:
            document["cohorts"].append(
                {
                    "concurrency": concurrency,
                    "request_count": n_reqs,
                    "wall_seconds": wall_seconds,
                    "requests": c_records,
                    "metrics": c_metrics,
                    "pd_metrics": c_pd_raw,
                    "pd_summary": None,
                }
            )
            document["status"] = "anti_bypass_failure"
            document["error_detail"] = str(error)[:240]
            write(output / "result.json", document)
            raise
        cohort = {
            "concurrency": concurrency,
            "request_count": n_reqs,
            "wall_seconds": wall_seconds,
            "requests": c_records,
            "metrics": c_metrics,
            "pd_metrics": c_pd_raw,
            "pd_summary": c_pd_summary,
        }
        if c_power is not None:
            cohort["power_metrics"] = c_power
        document["cohorts"].append(cohort)
        write(output / "result.json", document)
        if c_metrics is None:
            document["status"] = "request_failure"
            write(output / "result.json", document)
            return document

    try:
        session_after = _attest_live_session(
            verified_ident,
            timeout=timeout,
            not_before_utc=session_before["observed_utc"],
        )
        if session_after["challenge"] == session_before["challenge"]:
            raise ValueError("Duplicate session continuity challenge")
    except ValueError as error:
        document["status"] = "session_continuity_failure"
        document["session_continuity_error"] = str(error)[:240]
        write(output / "result.json", document)
        raise

    document["session_continuity"]["after"] = session_after
    document["status"] = "collected"
    write(output / "result.json", document)
    return document


def _verify_request_row(
    row: dict,
    *,
    root: Path,
    spec: dict,
    trial_nonce: str,
    phase_name: str,
    expect_needle: bool,
    target_output_tokens: int | None,
    output_token_tolerance: int | None,
    policy: dict,
    seen_nonces: set[str],
    seen_head_hashes: set[str],
) -> None:
    disk_row = read(root / (row["id"] + ".json"))
    if disk_row != row:
        raise ValueError(f"Retained per-request JSON mismatch: {row['id']}")
    expected_nonce = f"{row['id']}:{spec['prefix_salt']}:{trial_nonce}"
    if (
        not row["success"]
        or row["phase"] != phase_name
        or row["case_id"] != spec["id"]
        or row["needle_key"] != spec["needle_key"]
        or row["needle_value"] != spec["needle_value"]
        or bool(row["expect_needle"]) is not bool(expect_needle)
        or row["prefix_nonce"] != expected_nonce
    ):
        raise ValueError(f"Failed request or tampered case binding: {row['id']}")
    if (
        row["prefix_nonce"] in seen_nonces
        or row["prompt_head_sha256"] in seen_head_hashes
        or not str(row["prompt_head_preview"]).startswith(f"PREFIX_NONCE::{expected_nonce}\n")
    ):
        raise ValueError(f"Duplicate or invalid unique prefix nonce: {row['id']}")
    seen_nonces.add(row["prefix_nonce"])
    seen_head_hashes.add(row["prompt_head_sha256"])

    usage = row["usage"]
    if (
        not isinstance(usage, dict)
        or type(usage.get("prompt_tokens")) is not int
        or type(usage.get("completion_tokens")) is not int
        or usage["completion_tokens"] <= 0
    ):
        raise ValueError(f"Missing or invalid usage evidence: {row['id']}")
    prompt_tokens = usage["prompt_tokens"]
    completion_tokens = usage["completion_tokens"]
    local_tokens = row["local_prompt_tokens"]
    target_in = policy["target_prompt_tokens"]
    tol_in = policy["prompt_token_tolerance"]
    if (
        type(local_tokens) is not int
        or abs(prompt_tokens - target_in) > tol_in
        or abs(local_tokens - target_in) > tol_in
        or abs(prompt_tokens - local_tokens) > tol_in
    ):
        raise ValueError(f"Prompt token length out of bounds: {row['id']}")
    if target_output_tokens is not None and output_token_tolerance is not None:
        if abs(completion_tokens - target_output_tokens) > output_token_tolerance:
            raise ValueError(f"Completion token length out of bounds: {row['id']}")

    cached = row.get("cached_tokens")
    if type(cached) is not int or cached < 0 or cached > policy["max_cached_prefix_tokens"]:
        raise ValueError(f"Missing or out-of-bounds cached_tokens: {row['id']}")

    output_text = row["output_text"]
    reasoning_text = row.get("reasoning_text")
    allowed_finish = {"stop", "length"} if expect_needle else {"length"}
    if (
        not isinstance(output_text, str)
        or (reasoning_text is not None and not isinstance(reasoning_text, str))
        or (not expect_needle and not output_text.strip())
        or (expect_needle and output_text == "" and not reasoning_text)
        or sha(output_text.encode("utf-8")) != row["output_sha256"]
        or row["finish_reason"] not in allowed_finish
    ):
        raise ValueError(f"Invalid output or finish_reason: {row['id']}")

    recomputed_rep = compute_repetition_ratio(output_text)
    if (
        not nonnegative(row.get("repetition_ratio"))
        or abs(recomputed_rep - row["repetition_ratio"]) > 1e-6
    ):
        raise ValueError(f"Inconsistent repetition_ratio: {row['id']}")

    recomputed_needle = (
        bool(expect_needle)
        and _quality_request_stopped_cleanly(row)
        and _matches_needle(spec["needle_value"], output_text)
    )
    if row["needle_matched"] is not recomputed_needle:
        raise ValueError(f"Inconsistent needle_matched flag: {row['id']}")

    if expect_needle:
        expected_needle_idx = max(
            1,
            min(
                row["paragraph_count"] - 2,
                int(round(row["paragraph_count"] * float(spec["needle_depth_fraction"]))),
            ),
        )
        if abs(int(row["needle_paragraph_index"]) - expected_needle_idx) > 2:
            raise ValueError(f"Needle placement drifted: {row['id']}")

    dispatch_ns = row["dispatch_ns"]
    first_ns = row["first_token_ns"]
    last_ns = row["last_token_ns"]
    if (
        type(dispatch_ns) is not int
        or type(first_ns) is not int
        or type(last_ns) is not int
        or not (dispatch_ns < first_ns <= last_ns)
        or not positive(row["ttft_ms"])
        or not positive(row["e2e_ms"])
        or row["ttft_ms"] > row["e2e_ms"]
        or not nonnegative(row["tpot_ms"])
        or not nonnegative(row["chunk_itl_median_ms"])
        or row["chunk_count"] < 1
    ):
        raise ValueError(f"Inconsistent timing evidence: {row['id']}")
    expected_ttft = (first_ns - dispatch_ns) / 1e6
    if abs(expected_ttft - row["ttft_ms"]) > 1e-6:
        raise ValueError(f"TTFT arithmetic mismatch: {row['id']}")
    expected_tpot = (
        ((last_ns - first_ns) / 1e6) / (completion_tokens - 1) if completion_tokens > 1 else 0.0
    )
    if abs(expected_tpot - row["tpot_ms"]) > 1e-6:
        raise ValueError(f"TPOT arithmetic mismatch: {row['id']}")


def _verify_board_id_list(value: object, *, field: str, conc: int) -> list[int] | None:
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or any(type(item) is not int or item < 0 for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"Invalid power_metrics.{field} at C={conc}")
    return value


def _withhold_unverified_power_metrics(power: dict, *, conc: int) -> dict:
    """Downgrade unverifiable power metrics without invalidating the trial."""
    samples = power.get("samples")
    dropped = power.get("dropped_samples", 0)
    if type(samples) is not int or samples < 0 or type(dropped) is not int or dropped < 0:
        raise ValueError(f"Invalid power_metrics sample counts at C={conc}")
    withheld = {
        "available": False,
        "cluster_efficiency_available": False,
        "npu_ids": power.get("npu_ids"),
        "expected_pd_npu_ids": power.get("expected_pd_npu_ids"),
        "samples": samples,
        "dropped_samples": dropped,
        "j_per_tok": None,
        "tok_per_mw": None,
        "input_tok_per_mw": None,
        "output_tok_per_mw": None,
        "total_tok_per_mw": None,
        "unavailable_reason": "identity_power_topology_receipt_unavailable",
    }
    if samples > 0:
        avg_w = power.get("avg_power_w")
        peak_w = power.get("peak_power_w")
        if not positive(avg_w) or not positive(peak_w) or float(peak_w) + 1e-9 < float(avg_w):
            raise ValueError(f"Invalid avg_power_w/peak_power_w in power_metrics at C={conc}")
        withheld["measured_avg_power_w"] = float(avg_w)
        withheld["measured_peak_power_w"] = float(peak_w)
    return withheld


def _verify_power_metrics(
    power: object,
    metrics: dict,
    *,
    conc: int,
    expected_pd_npu_ids: list[int] | None = None,
) -> dict:
    if not isinstance(power, dict):
        raise ValueError(f"power_metrics must be an object at C={conc}")
    avail = power.get("available")
    cluster_avail = power.get("cluster_efficiency_available")
    if type(avail) is not bool or type(cluster_avail) is not bool or avail != cluster_avail:
        raise ValueError(f"Inconsistent power_metrics availability flags at C={conc}")
    samples = power.get("samples")
    dropped = power.get("dropped_samples", 0)
    if type(samples) is not int or samples < 0 or type(dropped) is not int or dropped < 0:
        raise ValueError(f"Invalid power_metrics sample counts at C={conc}")
    npu_ids = _verify_board_id_list(power.get("npu_ids"), field="npu_ids", conc=conc)
    exp_ids = _verify_board_id_list(
        power.get("expected_pd_npu_ids"), field="expected_pd_npu_ids", conc=conc
    )
    expected_ids = (
        sorted(set(expected_pd_npu_ids)) if expected_pd_npu_ids is not None else None
    )
    if exp_ids and expected_ids is not None and set(exp_ids) != set(expected_ids):
        raise ValueError(
            "power_metrics.expected_pd_npu_ids does not match the verified launch identity "
            f"P+D board set at C={conc}"
        )
    if avail and expected_ids is None:
        return _withhold_unverified_power_metrics(power, conc=conc)
    if avail:
        if samples < 1 or not npu_ids or not exp_ids or set(npu_ids) != set(expected_ids):
            raise ValueError(f"Available power_metrics lacks verified P+D board set at C={conc}")
        avg_w = power.get("avg_power_w")
        peak_w = power.get("peak_power_w")
        if not positive(avg_w) or not positive(peak_w) or float(peak_w) + 1e-9 < float(avg_w):
            raise ValueError(f"Invalid avg_power_w/peak_power_w in power_metrics at C={conc}")
        wall_in = float(metrics["wall_input_tok_per_s"])
        wall_out = float(metrics["wall_output_tok_per_s"])
        wall_tot = float(metrics["wall_total_tok_per_s"])
        if not positive(wall_out):
            raise ValueError(f"Available power_metrics lacks wall output rate at C={conc}")
        expected = {
            "j_per_tok": float(avg_w) / wall_out,
            "tok_per_mw": wall_out * 1e6 / float(avg_w),
            "input_tok_per_mw": wall_in * 1e6 / float(avg_w),
            "output_tok_per_mw": wall_out * 1e6 / float(avg_w),
            "total_tok_per_mw": wall_tot * 1e6 / float(avg_w),
        }
        for key, exp_val in expected.items():
            obs = power.get(key)
            if exp_val is None:
                if obs is not None:
                    raise ValueError(f"Unexpected power_metrics.{key} at C={conc}")
            elif not nonnegative(obs) or not math.isclose(
                float(obs), exp_val, rel_tol=1e-6, abs_tol=1e-9
            ):
                raise ValueError(f"power_metrics.{key} arithmetic mismatch at C={conc}")
        return power

    reason = power.get("unavailable_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"Unavailable power_metrics missing unavailable_reason at C={conc}")
    for key in (
        "avg_power_w",
        "peak_power_w",
        "j_per_tok",
        "tok_per_mw",
        "input_tok_per_mw",
        "output_tok_per_mw",
        "total_tok_per_mw",
    ):
        if power.get(key) is not None:
            raise ValueError(f"Unavailable power_metrics must not publish {key} at C={conc}")
    if samples > 0:
        m_avg = power.get("measured_avg_power_w")
        m_peak = power.get("measured_peak_power_w")
        if not positive(m_avg) or not positive(m_peak) or float(m_peak) + 1e-9 < float(m_avg):
            raise ValueError(f"Invalid measured power bounds in power_metrics at C={conc}")
    return power


def _verify_trial(
    directory: Path,
    policy: dict,
    workload: list[dict],
    policy_hash: str,
    decode_devices: int,
    total_devices: int | None = None,
    *,
    expected_pd_npu_ids: list[int] | None = None,
    verified_identity: dict | None = None,
) -> dict:
    root = Path(directory)
    document = read(root / "result.json")
    if verified_identity is not None:
        expected_pd_npu_ids, _receipt_reason = _expected_pd_npu_ids_from_power_receipt(
            verified_identity, document
        )
    if (
        document.get("policy_sha256") != policy_hash
        or document.get("status") != "collected"
        or document.get("profile") != policy["profile"]
        or document.get("tokenizer_mode") != policy["tokenizer_mode"]
        or document.get("decode_devices") != decode_devices
    ):
        raise ValueError("Trial is incomplete or belongs to another prepared evaluation")
    if [c["concurrency"] for c in document["cohorts"]] != policy["concurrencies"]:
        raise ValueError("Missing, reordered, or duplicated concurrency cohort")

    trial_nonce = document.get("trial_nonce")
    if not isinstance(trial_nonce, str) or not trial_nonce.strip():
        raise ValueError("Missing trial_nonce")
    identity_digest = document.get("service_identity_sha256")
    if not isinstance(identity_digest, str) or not _HEX64_RE.fullmatch(identity_digest):
        raise ValueError("Missing or invalid service_identity_sha256")

    ep_ready = document.get("endpoint_readiness")
    if not isinstance(ep_ready, dict):
        raise ValueError("Missing endpoint_readiness block")
    model_name = str(document.get("model", ""))
    for role in ("proxy", "prefill", "decode"):
        _validate_readiness_record(
            ep_ready.get(role),
            expected_model=model_name,
            require_healthcheck=(role == "proxy"),
        )

    continuity = document.get("session_continuity")
    if not isinstance(continuity, dict):
        raise ValueError("Missing session_continuity evidence")
    before_att = _validate_session_attestation(continuity.get("before"))
    after_att = _validate_session_attestation(
        continuity.get("after"),
        expected_session_id=before_att["launch_session_id"],
        expected_pids=before_att["launch_pids"],
        expected_ports={
            "proxy_port": before_att["proxy_port"],
            "prefill_port": before_att["prefill_port"],
            "decode_port": before_att["decode_port"],
        },
        not_before_utc=before_att["observed_utc"],
    )
    if after_att["challenge"] == before_att["challenge"]:
        raise ValueError("session_continuity before/after challenges must be distinct")

    seen_nonces: set[str] = set()
    seen_head_hashes: set[str] = set()

    warmups = document.get("warmups")
    if not isinstance(warmups, list) or [r["id"] for r in warmups] != [
        f"w{i}" for i in range(policy["warmup_requests"])
    ]:
        raise ValueError("Missing, duplicated, or reordered warmup requests")
    for idx, row in enumerate(warmups):
        _verify_request_row(
            row,
            root=root,
            spec=workload[idx % len(workload)],
            trial_nonce=trial_nonce,
            phase_name="warmup",
            expect_needle=False,
            target_output_tokens=policy["warmup_output_tokens"],
            output_token_tolerance=policy["output_token_tolerance"],
            policy=policy,
            seen_nonces=seen_nonces,
            seen_head_hashes=seen_head_hashes,
        )

    q_probe = document.get("quality_probe")
    if not isinstance(q_probe, dict):
        raise ValueError("Missing quality_probe evidence")
    q_rows = q_probe.get("requests")
    if not isinstance(q_rows, list) or [r["id"] for r in q_rows] != [
        f"q{i}" for i in range(len(workload))
    ]:
        raise ValueError("Missing, duplicated, or reordered quality_probe requests")
    for idx, row in enumerate(q_rows):
        _verify_request_row(
            row,
            root=root,
            spec=workload[idx],
            trial_nonce=trial_nonce,
            phase_name="quality",
            expect_needle=True,
            target_output_tokens=None,
            output_token_tolerance=None,
            policy=policy,
            seen_nonces=seen_nonces,
            seen_head_hashes=seen_head_hashes,
        )
    if summarize_quality(q_rows) != q_probe.get("metrics"):
        raise ValueError("Quality probe metrics do not match retained requests")

    for cohort in document["cohorts"]:
        conc = cohort["concurrency"]
        expected_n = policy["requests_per_concurrency"] or conc
        c_rows = cohort.get("requests")
        if not isinstance(c_rows, list) or [r["id"] for r in c_rows] != [
            f"c{conc}-r{i}" for i in range(expected_n)
        ]:
            raise ValueError(f"Missing, duplicated, or reordered requests at concurrency {conc}")
        for idx, row in enumerate(c_rows):
            _verify_request_row(
                row,
                root=root,
                spec=workload[idx % len(workload)],
                trial_nonce=trial_nonce,
                phase_name="throughput",
                expect_needle=False,
                target_output_tokens=policy["target_output_tokens"],
                output_token_tolerance=policy["output_token_tolerance"],
                policy=policy,
                seen_nonces=seen_nonces,
                seen_head_hashes=seen_head_hashes,
            )
        recomputed = summarize_throughput_cohort(
            c_rows, cohort["wall_seconds"], decode_devices, total_devices
        )
        if recomputed is None or recomputed != cohort.get("metrics"):
            raise ValueError(f"Cohort metrics mismatch at concurrency {conc}")
        if float(cohort["wall_seconds"]) + 1e-6 < float(recomputed["decode_span_seconds"]):
            raise ValueError(f"Cohort wall_seconds is shorter than decode_span at C={conc}")
        if cohort.get("power_metrics") is not None:
            cohort["power_metrics"] = _verify_power_metrics(
                cohort["power_metrics"],
                recomputed,
                conc=conc,
                expected_pd_npu_ids=expected_pd_npu_ids,
            )
    return document


_OPTIONAL_PD_SUMMARY_KEYS = frozenset(
    {
        "decode_external_kv_queries",
        "decode_mtp_accepted_per_draft",
        "decode_preemptions",
    }
)


def _verify_pd_history(document: dict, ident: dict, min_external_kv_hit_ratio: float) -> None:
    """Replay one launch in collection order, starting after warmup."""
    previous = None
    previous_name = "quality"
    probe = _probe_host(ident["bind_host"]).casefold()
    for phase in (document["quality_probe"], *document["cohorts"]):
        name = "quality" if previous is None else f"C={phase['concurrency']}"
        metrics = phase.get("pd_metrics")
        try:
            summary = _compute_and_verify_pd_metrics(
                metrics,
                records=phase["requests"],
                min_external_kv_hit_ratio=min_external_kv_hit_ratio,
                prefill_port=ident["prefill_port"],
                decode_port=ident["decode_port"],
            )
        except (ValueError, OverflowError) as error:
            raise ValueError(f"{name}: {error}") from error

        for role, required in (
            ("prefill", _PREFILL_REQUIRED_METRICS),
            ("decode", _DECODE_REQUIRED_METRICS),
        ):
            pair = metrics[role]
            models = urllib.parse.urlsplit(document["endpoint_readiness"][role]["models_url"])
            for side in ("before", "after"):
                url = urllib.parse.urlsplit(pair[side]["metrics_url"])
                if (
                    url.scheme != "http"
                    or url.scheme != models.scheme
                    or url.hostname != models.hostname
                    or not url.hostname
                    or url.hostname.casefold() != probe
                    or url.username is not None
                    or url.query
                    or url.fragment
                ):
                    raise ValueError(
                        f"{name}: {role} {side} metrics_url mismatches /metrics endpoint"
                    )

            if previous is not None:
                end = previous[role]["after"]["counters"]
                start = pair["before"]["counters"]
                for key in required:
                    if start[key] < end[key]:
                        raise ValueError(
                            f"{previous_name} -> {name}: {role} {key} decreased between phases"
                        )

        retained = phase.get("pd_summary")
        if not isinstance(retained, dict):
            raise ValueError(f"{name}: missing or invalid pd_summary")
        for key, expected in summary.items():
            value = retained.get(key)
            if key in _OPTIONAL_PD_SUMMARY_KEYS and expected is None:
                matches = key in retained and value is None
            else:
                matches = (
                    type(value) in (float, int) and value == expected and math.isfinite(expected)
                )
            if not matches:
                raise ValueError(f"{name}: inconsistent pd_summary.{key}")
        previous, previous_name = metrics, name


def _aggregate_arm(
    documents: list[dict], decode_devices: int, total_devices: int | None = None
) -> tuple[dict, dict[int, dict]]:
    cluster_devices = decode_devices if total_devices is None else total_devices
    q_rows = [r for doc in documents for r in doc["quality_probe"]["requests"]]
    quality_agg = summarize_quality(q_rows)
    if quality_agg is not None:
        quality_agg = {
            **quality_agg,
            "clean_stop_count": sum(1 for r in q_rows if _quality_request_stopped_cleanly(r)),
        }

    by_conc_rows: dict[int, list[dict]] = {}
    by_conc_tok_s: dict[int, list[float]] = {}
    by_conc_wall_in_tok_s: dict[int, list[float]] = {}
    by_conc_wall_tok_s: dict[int, list[float]] = {}
    by_conc_wall_tot_tok_s: dict[int, list[float]] = {}
    by_conc_power: dict[int, list[dict]] = {}
    for doc in documents:
        for cohort in doc["cohorts"]:
            conc = cohort["concurrency"]
            by_conc_rows.setdefault(conc, []).extend(cohort["requests"])
            m = cohort["metrics"]
            by_conc_tok_s.setdefault(conc, []).append(float(m["decode_output_tok_per_s"]))
            wall_out = float(m["wall_output_tok_per_s"])
            wall_in = float(
                m.get("wall_input_tok_per_s", m["total_prompt_tokens"] / m["wall_seconds"])
            )
            wall_tot = float(m.get("wall_total_tok_per_s", wall_in + wall_out))
            by_conc_wall_in_tok_s.setdefault(conc, []).append(wall_in)
            by_conc_wall_tok_s.setdefault(conc, []).append(wall_out)
            by_conc_wall_tot_tok_s.setdefault(conc, []).append(wall_tot)
            if isinstance(cohort.get("power_metrics"), dict):
                by_conc_power.setdefault(conc, []).append(cohort["power_metrics"])

    cohorts_agg: dict[int, dict] = {}
    for conc, rows in sorted(by_conc_rows.items()):
        med_tok_s = statistics.median(by_conc_tok_s[conc])
        med_wall_in = statistics.median(by_conc_wall_in_tok_s[conc])
        med_wall_tok_s = statistics.median(by_conc_wall_tok_s[conc])
        med_wall_tot = statistics.median(by_conc_wall_tot_tok_s[conc])
        ttfts = [float(r["ttft_ms"]) for r in rows]
        tpots = [float(r["tpot_ms"]) for r in rows]
        itls = [float(r["chunk_itl_median_ms"]) for r in rows]
        itl_p99s = [float(r.get("chunk_itl_p99_ms", r["chunk_itl_median_ms"])) for r in rows]
        e2es = [float(r["e2e_ms"]) for r in rows]
        reps = [float(r["repetition_ratio"]) for r in rows]
        cached = [int(r["cached_tokens"]) for r in rows]
        tpot_p90 = percentile(tpots, 90.0)
        entry: dict = {
            "trial_count": len(documents),
            "request_count": len(rows),
            "decode_output_tok_per_s": med_tok_s,
            "decode_output_tok_per_s_per_decode_npu": med_tok_s / float(decode_devices),
            "wall_input_tok_per_s": med_wall_in,
            "wall_output_tok_per_s": med_wall_tok_s,
            "wall_total_tok_per_s": med_wall_tot,
            "input_tok_per_s_per_npu": med_wall_in / float(cluster_devices),
            "output_tok_per_s_per_npu": med_wall_tok_s / float(cluster_devices),
            "total_tok_per_s_per_npu": med_wall_tot / float(cluster_devices),
            "tpot_median_ms": statistics.median(tpots),
            "tpot_p90_ms": tpot_p90,
            "tpot_p95_ms": percentile(tpots, 95.0),
            "p90_interactivity_tok_per_s": (1000.0 / tpot_p90) if positive(tpot_p90) else 0.0,
            "ttft_median_ms": statistics.median(ttfts),
            "ttft_p95_ms": percentile(ttfts, 95.0),
            "chunk_itl_median_ms": statistics.median(itls),
            "chunk_itl_p99_ms": percentile(itl_p99s, 99.0),
            "e2e_median_ms": statistics.median(e2es),
            "e2e_p95_ms": percentile(e2es, 95.0),
            "max_repetition_ratio": max(reps),
            "cached_tokens_max": max(cached),
        }
        p_rows = by_conc_power.get(conc, [])
        if p_rows and len(p_rows) == len(documents):
            valid_rows = [
                p
                for p in p_rows
                if p.get("available", True)
                and p.get("cluster_efficiency_available", True)
                and p.get("avg_power_w") is not None
            ]
            if len(valid_rows) == len(documents):
                avg_w = statistics.median(float(p["avg_power_w"]) for p in valid_rows)
                entry["power_metrics"] = {
                    "available": True,
                    "cluster_efficiency_available": True,
                    "avg_power_w": avg_w,
                    "peak_power_w": max(float(p["peak_power_w"]) for p in valid_rows),
                    "j_per_tok": (avg_w / med_wall_tok_s) if positive(med_wall_tok_s) else None,
                    "tok_per_mw": (
                        (med_wall_tok_s * 1e6 / avg_w) if positive(avg_w) else None
                    ),
                    "input_tok_per_mw": (med_wall_in * 1e6 / avg_w) if positive(avg_w) else None,
                    "output_tok_per_mw": (
                        (med_wall_tok_s * 1e6 / avg_w) if positive(avg_w) else None
                    ),
                    "total_tok_per_mw": (med_wall_tot * 1e6 / avg_w) if positive(avg_w) else None,
                }
            else:
                reasons = sorted(
                    {
                        str(p.get("unavailable_reason", "missing_power_samples"))
                        for p in p_rows
                        if not (
                            p.get("available", True)
                            and p.get("cluster_efficiency_available", True)
                            and p.get("avg_power_w") is not None
                        )
                    }
                )
                unavail_entry: dict = {
                    "available": False,
                    "cluster_efficiency_available": False,
                    "j_per_tok": None,
                    "tok_per_mw": None,
                    "input_tok_per_mw": None,
                    "output_tok_per_mw": None,
                    "total_tok_per_mw": None,
                    "unavailable_reason": ",".join(reasons),
                }
                measured = [
                    float(p["measured_avg_power_w"])
                    for p in p_rows
                    if p.get("measured_avg_power_w") is not None
                ]
                if len(measured) == len(documents):
                    unavail_entry["measured_avg_power_w"] = statistics.median(measured)
                entry["power_metrics"] = unavail_entry
        cohorts_agg[conc] = entry
    return quality_agg, cohorts_agg


def _normalize_paths(value: Path | list[Path] | None) -> list[Path]:
    if value is None:
        return []
    return [Path(value)] if isinstance(value, (str, Path)) else [Path(p) for p in value]


def assess(
    prepared: Path,
    baseline: Path | list[Path],
    candidate: Path | list[Path],
    *,
    baseline_identity: Path | list[Path] | None = None,
    candidate_identity: Path | list[Path] | None = None,
) -> dict:
    """Assess retained 1P1D Decode throughput trials offline without network or NPU access."""
    base_dirs = _normalize_paths(baseline)
    cand_dirs = _normalize_paths(candidate)
    base_ident_paths = _normalize_paths(baseline_identity)
    cand_ident_paths = _normalize_paths(candidate_identity)
    result: dict = {
        "scope": (
            "retained 1P1D Decode output throughput, TPOT/TTFT latency, P/D /metrics "
            "anti-bypass verification, and deterministic Needle quality probe"
        ),
        "verdict": "INCONCLUSIVE",
        "reasons": [],
        "speedup": None,
        "policy_sha256": None,
        "quality": None,
        "cases": [],
    }
    try:
        policy, workload, policy_hash = load_prepared(prepared)
        result["policy_sha256"] = policy_hash
        if not base_dirs or len(base_dirs) != len(cand_dirs):
            raise ValueError("Equal non-empty lists of baseline and candidate trials are required")
        if len(base_ident_paths) != len(base_dirs) or len(cand_ident_paths) != len(cand_dirs):
            raise ValueError(
                "One 1P1D service identity file per baseline and candidate trial is required"
            )

        task_spec = read(Path(prepared) / "task.json")
        profile_spec = task_spec["hardware_profiles"][policy["profile"]]
        decode_devices = int(profile_spec["decode_devices"])
        total_devices = int(profile_spec["prefill_devices"]) + decode_devices

        expected_model = profile_spec["served_model_name"]
        base_idents = [
            _verify_identity(p, policy, profile_spec, expected_model)
            for p in base_ident_paths
        ]
        cand_idents = [
            _verify_identity(p, policy, profile_spec, expected_model)
            for p in cand_ident_paths
        ]
        base_docs = [
            _verify_trial(
                d,
                policy,
                workload,
                policy_hash,
                decode_devices,
                total_devices,
                verified_identity=ident,
            )
            for d, ident in zip(base_dirs, base_idents)
        ]
        cand_docs = [
            _verify_trial(
                d,
                policy,
                workload,
                policy_hash,
                decode_devices,
                total_devices,
                verified_identity=ident,
            )
            for d, ident in zip(cand_dirs, cand_idents)
        ]

        models = {d["model"] for d in base_docs + cand_docs}
        if len(models) != 1:
            raise ValueError("Served model identities differ across trials")
        all_nonces = [d["trial_nonce"] for d in base_docs + cand_docs]
        if len(set(all_nonces)) != len(all_nonces):
            raise ValueError("Duplicate trial_nonce across compared trials")

        single_model = next(iter(models))
        if single_model != expected_model:
            raise ValueError("Trial model does not match hardware profile served_model_name")

        def _bind_trial_to_identity(arm_name: str, idx: int, doc: dict, ident: dict) -> None:
            if doc["service_identity_sha256"] != ident["identity_sha256"]:
                raise ValueError(f"{arm_name} trial {idx} does not match its launch identity")
            if doc["model"] != ident["served_model_name"]:
                raise ValueError(f"{arm_name} trial {idx} model does not match launch identity")
            for role, port_key in (
                ("proxy", "proxy_port"),
                ("prefill", "prefill_port"),
                ("decode", "decode_port"),
            ):
                ep_ready = _validate_readiness_record(
                    doc["endpoint_readiness"][role],
                    expected_model=single_model,
                    expected_port=ident[port_key],
                    expected_bind_host=ident["bind_host"],
                    require_healthcheck=(role == "proxy"),
                )
                if not _hosts_compatible(
                    urllib.parse.urlsplit(ep_ready["models_url"]).hostname, ident["bind_host"]
                ):
                    raise ValueError(
                        f"{arm_name} trial {idx} {role} host mismatches launch identity bind_host"
                    )
                launch_max = ident["readiness"][role]["reported_max_model_len"]
                if launch_max is not None and ep_ready["reported_max_model_len"] != launch_max:
                    raise ValueError(
                        f"{arm_name} trial {idx} {role} max_model_len mismatches launch readiness"
                    )
            expected_ports = {
                "proxy_port": ident["proxy_port"],
                "prefill_port": ident["prefill_port"],
                "decode_port": ident["decode_port"],
            }
            before_att = _validate_session_attestation(
                doc["session_continuity"]["before"],
                expected_session_id=ident["launch_session_id"],
                expected_pids=ident["launch_pids"],
                expected_ports=expected_ports,
                not_before_utc=ident["ready_at_utc"],
            )
            _validate_session_attestation(
                doc["session_continuity"]["after"],
                expected_session_id=ident["launch_session_id"],
                expected_pids=ident["launch_pids"],
                expected_ports=expected_ports,
                not_before_utc=before_att["observed_utc"],
            )
            try:
                _verify_pd_history(doc, ident, policy["min_external_kv_hit_ratio"])
            except ValueError as error:
                raise ValueError(f"{arm_name} trial {idx}: {error}") from error

        for idx, (doc, ident) in enumerate(zip(base_docs, base_idents)):
            _bind_trial_to_identity("Baseline", idx, doc, ident)
            src = ident["vllm_ascend_source"]
            if (
                src.get("git_head") != policy["baseline_vllm_ascend_commit"]
                or src.get("git_dirty") is not False
            ):
                raise ValueError(
                    f"Baseline trial {idx} does not match pinned clean baseline_vllm_ascend_commit"
                )
        for idx, (doc, ident) in enumerate(zip(cand_docs, cand_idents)):
            _bind_trial_to_identity("Candidate", idx, doc, ident)

        all_sessions = [i["launch_session_id"] for i in base_idents + cand_idents]
        if len(set(all_sessions)) != len(all_sessions):
            raise ValueError(
                "Duplicate launch_session_id across trials; each trial requires a fresh 1P1D launch"
            )

        if len({i["vllm_ascend_source"]["source_tree_sha256"] for i in base_idents}) != 1:
            raise ValueError("Baseline trials used differing vllm-ascend source trees")
        if len({i["vllm_ascend_source"]["source_tree_sha256"] for i in cand_idents}) != 1:
            raise ValueError("Candidate trials used differing vllm-ascend source trees")
        if len({i["proxy_script_sha256"] for i in base_idents}) != 1:
            raise ValueError("Baseline trials used differing PD proxy scripts")
        if len({i["proxy_script_sha256"] for i in cand_idents}) != 1:
            raise ValueError("Candidate trials used differing PD proxy scripts")

        ref = base_idents[0]
        for ident in base_idents[1:] + cand_idents:
            if ident["parity_prefill_args"] != ref["parity_prefill_args"]:
                raise ValueError("Baseline and candidate prefill_serve_args differ across launches")
            if ident["parity_decode_args"] != ref["parity_decode_args"]:
                raise ValueError("Baseline and candidate decode_serve_args differ across launches")
            if ident["parity_prefill_env"] != ref["parity_prefill_env"]:
                raise ValueError(
                    "Baseline and candidate prefill_env_overrides differ across launches"
                )
            if ident["parity_decode_env"] != ref["parity_decode_env"]:
                raise ValueError(
                    "Baseline and candidate decode_env_overrides differ across launches"
                )
            if ident["proxy_mode"] != ref["proxy_mode"]:
                raise ValueError(
                    "Baseline and candidate proxy_mode differ across launches "
                    "(cannot compare external_script against box_pd_proxy)"
                )
            if ident["proxy_implementation"] != ref["proxy_implementation"]:
                raise ValueError(
                    "Baseline and candidate proxy_implementation differ across launches"
                )
            if ident["proxy_script_sha256"] != ref["proxy_script_sha256"]:
                raise ValueError("Baseline and candidate PD proxy scripts differ across launches")
            if ref["proxy_mode"] == "external_script":
                if ident["proxy_workers"] != ref["proxy_workers"]:
                    raise ValueError("Baseline and candidate proxy_workers differ across launches")
            else:
                if ident["box_proxy_sha256"] != ref["box_proxy_sha256"]:
                    raise ValueError(
                        "Baseline and candidate box_proxy_sha256 differ across launches"
                    )
                if ident["proxy_concurrency_model"] != ref["proxy_concurrency_model"]:
                    raise ValueError(
                        "Baseline and candidate proxy_concurrency_model differ across launches"
                    )

        expected_manifest = read(Path(prepared) / "model-assets.json")
        expected_asset_count = len(expected_manifest["files"])
        expected_assets = {
            "mode": "full",
            "model": expected_manifest["model"],
            "revision": expected_manifest["revision"],
            "verified_files": expected_asset_count,
            "hashed_files": expected_asset_count,
        }
        for ident in base_idents + cand_idents:
            if ident.get("model_source") != "local_directory":
                raise ValueError(
                    "Full local model-asset verification is required "
                    "(model_source must be local_directory)"
                )
            assets = ident.get("model_assets")
            if not isinstance(assets, dict):
                raise ValueError("Service identity missing model_assets verification record")
            observed_assets = {
                "mode": assets.get("mode"),
                "model": assets.get("model"),
                "revision": assets.get("revision"),
                "verified_files": assets.get("verified_files"),
                "hashed_files": assets.get("hashed_files"),
            }
            if observed_assets != expected_assets:
                raise ValueError(
                    "Service identity model_assets must verify all pinned manifest files "
                    "with mode='full' and match across baseline and candidate launches"
                )

        strip_keys = {
            "parity_prefill_args",
            "parity_decode_args",
            "parity_prefill_env",
            "parity_decode_env",
        }
        result["baseline_identities"] = [
            {k: v for k, v in ident.items() if k not in strip_keys} for ident in base_idents
        ]
        result["candidate_identities"] = [
            {k: v for k, v in ident.items() if k not in strip_keys} for ident in cand_idents
        ]
        result["baseline_identity"] = result["baseline_identities"][0]
        result["candidate_identity"] = result["candidate_identities"][0]

        if (
            policy.get("allow_unverified_profile")
            or profile_spec.get("status") != "default_profile"
        ):
            raise ValueError(
                "Unverified hardware profile or context override opt-in cannot yield a PASS verdict"
            )

        base_quality, base_cohorts = _aggregate_arm(base_docs, decode_devices, total_devices)
        cand_quality, cand_cohorts = _aggregate_arm(cand_docs, decode_devices, total_devices)
        result["quality"] = {"baseline": base_quality, "candidate": cand_quality}
        gates = policy["gates"]

        if base_quality["clean_stop_count"] < base_quality["request_count"]:
            raise ValueError(
                "Baseline quality probe did not finish cleanly with finish_reason='stop' "
                "and non-empty content"
            )
        if base_quality["needle_recall"] < gates["min_needle_recall"]:
            raise ValueError(
                f"Baseline failed quality probe Needle recall gate: "
                f"{base_quality['needle_recall']:.3f} < {gates['min_needle_recall']:.3f}"
            )
        if base_quality["max_repetition_ratio"] > gates["max_repetition_ratio"]:
            raise ValueError(
                f"Baseline failed quality probe repetition gate: "
                f"{base_quality['max_repetition_ratio']:.3f} > {gates['max_repetition_ratio']:.3f}"
            )
        for conc in policy["concurrencies"]:
            bm = base_cohorts[conc]
            if not positive(bm["decode_output_tok_per_s"]):
                raise ValueError(f"Baseline Decode throughput must be positive at C={conc}")
            if not positive(bm["tpot_median_ms"]):
                raise ValueError(f"Baseline Decode TPOT must be positive at C={conc}")
            if not positive(bm["ttft_p95_ms"]):
                raise ValueError(f"Baseline TTFT P95 must be positive at C={conc}")
            if bm["max_repetition_ratio"] > gates["max_repetition_ratio"]:
                raise ValueError(
                    f"Baseline failed repetition gate at C={conc}: "
                    f"{bm['max_repetition_ratio']:.3f} > {gates['max_repetition_ratio']:.3f}"
                )

        failed: list[str] = []
        if cand_quality["clean_stop_count"] < cand_quality["request_count"]:
            failed.append(
                "Candidate quality probe did not finish cleanly with finish_reason='stop' "
                f"and non-empty content ({cand_quality['clean_stop_count']}/"
                f"{cand_quality['request_count']})"
            )
        if cand_quality["needle_recall"] < gates["min_needle_recall"]:
            failed.append(
                f"Candidate quality probe Needle recall gate failed: "
                f"{cand_quality['needle_recall']:.3f} < {gates['min_needle_recall']:.3f}"
            )
        if cand_quality["max_repetition_ratio"] > gates["max_repetition_ratio"]:
            failed.append(
                f"Candidate quality probe repetition gate failed: "
                f"{cand_quality['max_repetition_ratio']:.3f} > {gates['max_repetition_ratio']:.3f}"
            )

        for conc in policy["concurrencies"]:
            bm = base_cohorts[conc]
            cm = cand_cohorts[conc]
            speedup = cm["decode_output_tok_per_s"] / bm["decode_output_tok_per_s"]
            gain_pct = (speedup - 1.0) * 100.0
            result["cases"].append(
                {
                    "concurrency": conc,
                    "baseline": bm,
                    "candidate": cm,
                    "observed_speedup": speedup,
                    "throughput_improvement_pct": gain_pct,
                }
            )
            if cm["max_repetition_ratio"] > gates["max_repetition_ratio"]:
                failed.append(
                    f"Candidate output repetition gate failed at C={conc}: "
                    f"{cm['max_repetition_ratio']:.3f} > {gates['max_repetition_ratio']:.3f}"
                )
            # Subtracting 1 from the throughput ratio loses precision near equality.
            # Allow rounding in percentage points only at the target, never at zero.
            minimum = gates["min_improvement_pct"]
            if gain_pct <= 0:
                failed.append(
                    f"Decode throughput gain gate failed at C={conc}: "
                    f"throughput did not improve (gain {gain_pct:.12g}%, minimum {minimum:.15g}%)"
                )
            elif gain_pct < minimum and not math.isclose(
                gain_pct, minimum, rel_tol=0.0, abs_tol=1e-12
            ):
                failed.append(
                    f"Decode throughput gain gate failed at C={conc}: "
                    f"{gain_pct:.15g}% gain, {minimum:.15g}% required "
                    f"(short by {minimum - gain_pct:.3g} percentage points)"
                )
            tpot_limit = bm["tpot_median_ms"] * (1.0 + gates["max_tpot_regression_pct"] / 100.0)
            if not positive(cm["tpot_median_ms"]):
                failed.append(f"Candidate Decode TPOT must be positive at C={conc}")
            elif _exceeds_regression_limit(cm["tpot_median_ms"], tpot_limit):
                failed.append(
                    f"Decode TPOT regression gate failed at C={conc}: "
                    f"observed {cm['tpot_median_ms']:.15g} ms, "
                    f"limit {tpot_limit:.15g} ms exceeded by "
                    f"{cm['tpot_median_ms'] - tpot_limit:.6g} ms"
                )
            max_tpot_p95 = gates["max_tpot_p95_ms"]
            if max_tpot_p95 is not None and cm["tpot_p95_ms"] > max_tpot_p95:
                failed.append(
                    f"Decode TPOT P95 SLO failed at C={conc}: "
                    f"{cm['tpot_p95_ms']:.2f} ms > {gates['max_tpot_p95_ms']:.2f} ms"
                )
            ttft_limit = bm["ttft_p95_ms"] * (1.0 + gates["max_ttft_regression_pct"] / 100.0)
            if _exceeds_regression_limit(cm["ttft_p95_ms"], ttft_limit):
                failed.append(
                    f"TTFT P95 regression gate failed at C={conc}: "
                    f"observed {cm['ttft_p95_ms']:.15g} ms, "
                    f"limit {ttft_limit:.15g} ms exceeded by "
                    f"{cm['ttft_p95_ms'] - ttft_limit:.6g} ms"
                )

        result.update(verdict="FAIL" if failed else "PASS", reasons=failed)
        if not failed:
            result["speedup"] = math.exp(
                statistics.mean(math.log(c["observed_speedup"]) for c in result["cases"])
            )
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        result["reasons"].append(f"{type(error).__name__}: {error}")
    return result


class _PatchScopeError(ValueError):
    pass


class _PatchApplyError(ValueError):
    pass


class _PatchSyntaxError(ValueError):
    pass


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_patch_file(path: Path, *, baseline_bytes: bytes | None = None) -> bytes:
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


def _candidate_failure_payload(candidate: Path, reason: str) -> dict:
    return {
        "status": "candidate_failure",
        "verdict": "FAIL",
        "reason": reason,
        "candidate_sha256": _sha_file(candidate),
        "eligible": False,
        "score": None,
    }


def _is_allowed_patch_path(rel: str) -> bool:
    return rel in _PATCH_ALLOWED_FILES or rel.startswith(_PATCH_ALLOWED_PREFIXES)


def _is_native_build_path(rel: str) -> bool:
    return rel in _NATIVE_BUILD_FILES or rel.startswith(_NATIVE_BUILD_PREFIXES)


def _has_disallowed_patch_path(rel: str) -> bool:
    parts = Path(rel).parts
    if any(part == ".." or part.endswith(".egg-info") for part in parts):
        return True
    if any(rel.startswith(prefix) for prefix in _PATCH_DISALLOWED_PREFIXES):
        return True
    return rel.endswith(_PATCH_DISALLOWED_SUFFIXES)


def _changed_patch_files(engine: Path) -> tuple[str, ...]:
    raw_names = subprocess.run(
        ["git", "diff", "--cached", "--no-renames", "--name-only", "-z"],
        cwd=engine,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if raw_names.returncode != 0:
        raise RuntimeError("git diff --cached failed")
    return tuple(os.fsdecode(item) for item in raw_names.stdout.split(b"\0") if item)


def _checkout_and_patch(repo: Path, commit: str, patch: bytes, engine: Path) -> tuple[str, str]:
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
            raise _PatchApplyError(f"git apply failed: {detail}")
        raw_names = git("diff", "--cached", "--no-renames", "--name-only", "-z")
        if raw_names.returncode != 0:
            raise RuntimeError("git diff --cached failed")
        names = [os.fsdecode(item) for item in raw_names.stdout.split(b"\0") if item]
        if not names:
            raise _PatchApplyError("Non-empty patch produced no staged file changes")
        for rel in names:
            if not _is_allowed_patch_path(rel) or _has_disallowed_patch_path(rel):
                raise _PatchScopeError(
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
                raise _PatchScopeError(f"Symlinks and submodules are not permitted: {rel}")
        for rel in names:
            target = engine / rel
            if target.is_symlink():
                raise _PatchScopeError(f"Symlinks are not permitted: {rel}")
            if target.is_file() and rel.endswith(".py"):
                try:
                    ast.parse(target.read_bytes(), filename=rel)
                except (SyntaxError, ValueError) as exc:
                    raise _PatchSyntaxError(f"Python syntax error in {rel}: {exc}") from exc

    tree_proc = git("write-tree")
    status_proc = git("status", "--short")
    if tree_proc.returncode != 0 or status_proc.returncode != 0:
        raise RuntimeError("Failed to read git checkout state")
    tree = tree_proc.stdout.decode("utf-8").strip()
    status = status_proc.stdout.decode("utf-8").strip()
    if not _GIT_SHA_RE.fullmatch(tree):
        raise RuntimeError("Unexpected git write-tree output")
    if bool(patch) != bool(status):
        raise _PatchApplyError("Checkout dirty status disagrees with submitted patch")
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


def _discover_gitignored_build_files(repo: Path) -> dict[str, Path]:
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
    discovered: dict[str, Path] = {}
    for raw_entry in proc.stdout.split(b"\0"):
        if not raw_entry.startswith(b"!! "):
            continue
        rel = os.fsdecode(raw_entry[3:]).rstrip("/")
        if not rel.startswith(_STAGED_ARTIFACTS_SCOPE):
            continue
        if any(_is_skipped_build_part(part) for part in Path(rel).parts):
            continue
        src = repo / rel
        if not (src.exists() or src.is_symlink()):
            continue
        if src.is_symlink():
            discovered[rel] = _resolve_in_scope_build_file(src, scope_root, rel)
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
                    discovered[frel] = _resolve_in_scope_build_file(fpath, scope_root, frel)
        elif src.is_file():
            discovered[rel] = src
    return dict(sorted(discovered.items()))


def _escape_gitignore_literal(rel: str) -> str:
    if "\n" in rel or "\r" in rel:
        raise ValueError(f"Unsupported newline in staged prebuilt artifact path: {rel!r}")
    escaped = (
        rel.replace("\\", "\\\\")
        .replace("*", "\\*")
        .replace("?", "\\?")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )
    return "/" + escaped


def _hash_staged_paths(root: Path, rels: tuple[str, ...]) -> str:
    manifest: dict[str, str] = {}
    for rel in sorted(rels):
        path = root / rel
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Staged prebuilt artifact missing or non-regular: {rel}")
        manifest[rel] = _sha_file(path)
    return sha(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _hash_gitignored_build_artifacts(repo: Path) -> str:
    discovered = _discover_gitignored_build_files(repo)
    manifest = {rel: _sha_file(path) for rel, path in discovered.items()}
    return sha(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _stage_gitignored_build_artifacts(repo: Path, engine: Path) -> tuple[str, tuple[str, ...]]:
    discovered = _discover_gitignored_build_files(repo)
    staged_rels = tuple(sorted(discovered.keys()))
    manifest: dict[str, str] = {}
    for rel in staged_rels:
        src = discovered[rel]
        dst = engine / rel
        if dst.exists() or dst.is_symlink():
            raise ValueError(f"Checkout path collides with staged prebuilt artifact: {rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest[rel] = _sha_file(dst)
    if staged_rels:
        _append_git_excludes(engine, staged_rels)
    digest = sha(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest, staged_rels


def _append_git_excludes(engine: Path, rels: tuple[str, ...]) -> None:
    exclude_path = engine / ".git" / "info" / "exclude"
    exclude_path.parent.mkdir(parents=True, exist_ok=True)
    existing = exclude_path.read_text(encoding="utf-8") if exclude_path.is_file() else ""
    existing_lines = set(existing.splitlines())
    new_lines = [
        _escape_gitignore_literal(rel)
        for rel in rels
        if _escape_gitignore_literal(rel) not in existing_lines
    ]
    if not new_lines:
        return
    prefix = "" if (not existing or existing.endswith("\n")) else "\n"
    exclude_path.write_text(
        existing + prefix + "".join(f"{line}\n" for line in new_lines),
        encoding="utf-8",
    )


def _stage_optional_third_party(
    repo: Path, engine: Path, *, expected_sha256: str | None = None
) -> str:
    src_root = Path(repo).resolve() / "csrc" / "third_party"
    manifest: dict[str, str] = {}
    if src_root.exists() or src_root.is_symlink():
        if src_root.is_symlink() or not src_root.is_dir():
            raise ValueError("csrc/third_party in --repo must be a regular directory")
        resolved_src = src_root.resolve()
        dst_root = engine / "csrc" / "third_party"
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
                target = dst_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(real_file, target)
                manifest[f"csrc/third_party/{rel}"] = _sha_file(target)
    digest = sha(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    if expected_sha256 is not None and digest != expected_sha256:
        raise RuntimeError(
            "Staged csrc/third_party native headers drifted from frozen third_party_sha256"
        )
    return digest


def _rmtree_writable(path: Path) -> None:
    if not (path.exists() or path.is_symlink()):
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
        return

    def _on_exc(func, target, _exc):
        try:
            os.chmod(target, 0o700)
            os.chmod(os.path.dirname(target), 0o700)
        except OSError:
            pass
        func(target)

    shutil.rmtree(path, onerror=_on_exc)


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


class _BoundedLogCapture:
    """Streaming head+tail byte cap so runaway builds never exhaust RAM or disk."""

    def __init__(
        self,
        *,
        head_limit: int = _BUILD_LOG_HEAD_BYTES,
        tail_limit: int = _BUILD_LOG_TAIL_BYTES,
    ) -> None:
        self._head_limit = head_limit
        self._tail_limit = tail_limit
        self._head = bytearray()
        self._tail: collections.deque[bytes] = collections.deque()
        self._tail_size = 0
        self.omitted_bytes = 0

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        if len(self._head) < self._head_limit:
            take = min(len(chunk), self._head_limit - len(self._head))
            self._head.extend(chunk[:take])
            chunk = chunk[take:]
        if not chunk:
            return
        if len(chunk) >= self._tail_limit:
            self.omitted_bytes += self._tail_size + (len(chunk) - self._tail_limit)
            self._tail.clear()
            self._tail.append(chunk[-self._tail_limit :])
            self._tail_size = self._tail_limit
            return
        self._tail.append(chunk)
        self._tail_size += len(chunk)
        while self._tail_size > self._tail_limit:
            overflow = self._tail_size - self._tail_limit
            oldest = self._tail[0]
            if len(oldest) <= overflow:
                self._tail.popleft()
                self._tail_size -= len(oldest)
                self.omitted_bytes += len(oldest)
            else:
                self._tail[0] = oldest[overflow:]
                self._tail_size -= overflow
                self.omitted_bytes += overflow

    def render_text(self) -> str:
        head_text = bytes(self._head).decode("utf-8", errors="replace")
        if not self._tail and self.omitted_bytes == 0:
            return head_text
        tail_text = b"".join(self._tail).decode("utf-8", errors="replace")
        if self.omitted_bytes == 0:
            return head_text + tail_text
        marker = f"\n[... build output truncated: omitted {self.omitted_bytes} bytes ...]\n"
        return head_text + marker + tail_text


def _stage_non_native_helper_artifacts(
    repo: Path, engine: Path, *, existing_rels: set[str]
) -> None:
    discovered = _discover_gitignored_build_files(repo)
    added: list[str] = []
    for rel, src in discovered.items():
        if rel in existing_rels or _is_native_artifact_rel(rel):
            continue
        dst = engine / rel
        if dst.exists() or dst.is_symlink():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        added.append(rel)
    if added:
        _append_git_excludes(engine, tuple(sorted(added)))


def _sanitize_build_log(raw_text: str, *, engine: Path, scratch: Path, repo: Path) -> str:
    sanitized = raw_text
    for root, token in (
        (str(engine.resolve()), "<vllm-ascend>"),
        (str(engine), "<vllm-ascend>"),
        (str(scratch.resolve()), "<scratch>"),
        (str(scratch), "<scratch>"),
        (str(repo.resolve()), "<repo>"),
        (str(repo), "<repo>"),
    ):
        if root:
            sanitized = sanitized.replace(root, token)
    return sanitized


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


def _ascend_hal_devlib_dir(env: dict[str, str]) -> str | None:
    roots = []
    for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = env.get(key)
        if val:
            roots.append(Path(val))
    roots.append(Path("/usr/local/Ascend"))
    for root in roots:
        if not root.is_dir():
            continue
        for candidate in root.glob("**/devlib/libascend_hal.so"):
            if candidate.is_file():
                return str(candidate.parent)
    return None


def _reap_build_process(proc: subprocess.Popen) -> None:
    pgid = proc.pid
    use_pgroup = os.name == "posix" and pgid != os.getpgrp()
    if proc.poll() is None:
        if use_pgroup:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                pass
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
    if proc.poll() is None or (use_pgroup and _pgroup_exists(pgid)):
        if use_pgroup:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        deadline = time.monotonic() + 5.0
        while use_pgroup and _pgroup_exists(pgid) and time.monotonic() < deadline:
            time.sleep(0.05)


def _materialize_built_artifacts(engine: Path) -> tuple[str, dict[str, str]]:
    discovered = _discover_gitignored_build_files(engine)
    rels = tuple(sorted(discovered.keys()))
    manifest: dict[str, str] = {}
    for rel in rels:
        path = engine / rel
        resolved = discovered[rel]
        if path.is_symlink():
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            shutil.copy2(resolved, tmp)
            path.unlink()
            tmp.rename(path)
        manifest[rel] = _sha_file(path)
    if rels:
        _append_git_excludes(engine, rels)
    digest = sha(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest, manifest


def _build_native_extensions(
    repo: Path,
    engine: Path,
    *,
    scratch: Path,
    build_log_path: Path,
    timeout_seconds: float,
    expected_third_party_sha256: str | None = None,
    changed_files: tuple[str, ...] = (),
) -> tuple[int, str | None, dict[str, str] | None, str | None, str]:
    setup_py = engine / "setup.py"
    if setup_py.is_symlink() or not setup_py.is_file():
        raise RuntimeError("Native AscendC C++ rebuild requires a regular setup.py in --repo")
    if _discover_gitignored_build_files(engine):
        raise RuntimeError(
            "Clean native build checkout unexpectedly contains pre-existing build artifacts"
        )
    third_party_sha = _stage_optional_third_party(
        repo, engine, expected_sha256=expected_third_party_sha256
    )
    gitconfig = scratch / "build-gitconfig"
    gitconfig.write_text("", encoding="utf-8")
    build_env = {
        **os.environ,
        "COMPILE_CUSTOM_KERNELS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_CONFIG_GLOBAL": str(gitconfig),
    }
    hal_dir = _ascend_hal_devlib_dir(build_env)
    if hal_dir:
        existing_ld = build_env.get("LD_LIBRARY_PATH", "")
        if hal_dir not in existing_ld.split(os.pathsep):
            build_env["LD_LIBRARY_PATH"] = (
                f"{existing_ld}{os.pathsep}{hal_dir}" if existing_ld else hal_dir
            )

    capture = _BoundedLogCapture()
    popen_kwargs = {"start_new_session": True} if os.name == "posix" else {}
    proc = subprocess.Popen(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=engine,
        env=build_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        **popen_kwargs,
    )

    def _drain_stdout() -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    break
                capture.feed(chunk)
        except OSError:
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()
    try:
        rc = proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        _reap_build_process(proc)
        reader.join(timeout=5.0)
        sanitized = _sanitize_build_log(
            capture.render_text(), engine=engine, scratch=scratch, repo=repo
        )
        build_log_path.write_text(sanitized, encoding="utf-8")
        raise TimeoutError(
            f"Native AscendC C++ build timed out after {timeout_seconds}s"
        ) from exc
    except BaseException:
        _reap_build_process(proc)
        reader.join(timeout=5.0)
        raise
    finally:
        _reap_build_process(proc)
        reader.join(timeout=5.0)

    sanitized = _sanitize_build_log(
        capture.render_text(), engine=engine, scratch=scratch, repo=repo
    )
    build_log_path.write_text(sanitized, encoding="utf-8")

    for rel_dir in _BUILD_SCRATCH_REL_DIRS:
        _rmtree_writable(engine / rel_dir)

    if rc != 0:
        if rc < 0 or rc > 125:
            raise RuntimeError(
                f"Native AscendC C++ build terminated abnormally (rc={rc}); see {build_log_path}"
            )
        if not _is_attributable_native_build_failure(sanitized, changed_files=changed_files):
            raise RuntimeError(
                f"Native AscendC C++ build failed due to infrastructure or unattributed "
                f"toolchain error (rc={rc}); see {build_log_path}"
            )
        return rc, None, None, _extract_build_diagnostic(sanitized), third_party_sha

    built_sha, built_manifest = _materialize_built_artifacts(engine)
    if not built_manifest or not any(
        _is_native_artifact_rel(rel) for rel in built_manifest
    ):
        raise RuntimeError(
            "Native AscendC C++ build succeeded but produced no compiled extensions "
            "under vllm_ascend/"
        )
    return 0, built_sha, built_manifest, None, third_party_sha


def _copy_regular_tree(src: Path, dst: Path) -> None:
    src = Path(src)
    dst = Path(dst)
    if src.is_symlink() or not src.is_dir():
        raise ValueError(f"Expected regular directory: {src}")
    dst.mkdir(parents=True, exist_ok=False)
    for current, dirs, files in os.walk(src):
        dirs.sort()
        cur_path = Path(current)
        for name in dirs:
            entry = cur_path / name
            if entry.is_symlink():
                raise ValueError(f"Symbolic link not permitted: {entry}")
            (dst / entry.relative_to(src)).mkdir(parents=True, exist_ok=True)
        for name in sorted(files):
            entry = cur_path / name
            if entry.is_symlink() or not entry.is_file():
                raise ValueError(f"Expected regular file: {entry}")
            target = dst / entry.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(entry, target)


def _pick_distinct_ports(bind_host: str, requested: dict[str, int]) -> dict[str, int]:
    probe = _probe_host(bind_host)
    family = socket.AF_INET6 if ":" in probe else socket.AF_INET
    resolved = dict(requested)
    used = {p for p in resolved.values() if p != 0}
    if len(used) != sum(1 for p in resolved.values() if p != 0):
        raise ValueError("Explicit 1P1D ports must be pairwise distinct")
    held: list[socket.socket] = []
    try:
        for key, port in list(resolved.items()):
            if port != 0:
                continue
            for _ in range(64):
                sock = socket.socket(family, socket.SOCK_STREAM)
                sock.bind((probe, 0))
                candidate_port = int(sock.getsockname()[1])
                if candidate_port not in used:
                    used.add(candidate_port)
                    resolved[key] = candidate_port
                    held.append(sock)
                    break
                sock.close()
            if resolved[key] == 0:
                raise RuntimeError(f"Failed to allocate distinct free port for {key}")
    finally:
        for sock in held:
            try:
                sock.close()
            except OSError:
                pass
    return resolved


def _pgroup_exists(pgid: int, *, proc_root: Path = Path("/proc")) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if not proc_root.is_dir():
        return True
    target = str(pgid)
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError:
                return True
            except OSError:
                continue
            rparen = stat_text.rfind(")")
            if rparen < 0:
                continue
            fields = stat_text[rparen + 2 :].split()
            if len(fields) >= 3 and fields[2] == target and fields[0] not in {"Z", "X"}:
                return True
        return False
    except OSError:
        return True


def _reap_stray_pgroup(pgid: int) -> None:
    if os.name != "posix" or pgid <= 0 or pgid == os.getpgrp():
        return
    for signum, wait_s in ((signal.SIGTERM, 1.0), (signal.SIGKILL, 1.0)):
        if not _pgroup_exists(pgid):
            return
        try:
            os.killpg(pgid, signum)
        except OSError:
            pass
        deadline = time.monotonic() + wait_s
        while _pgroup_exists(pgid) and time.monotonic() < deadline:
            time.sleep(0.05)


def _stop_launcher_process(
    proc: subprocess.Popen,
    timeout: float = 75.0,
    *,
    serving_pgids: tuple[int, ...] = (),
    require_zero_exit: bool = True,
) -> int:
    use_pgroup = os.name == "posix" and proc.pid != os.getpgrp()
    pgid = proc.pid
    if proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=max(0.5, timeout))
        except subprocess.TimeoutExpired:
            pass
    if use_pgroup and _pgroup_exists(pgid):
        try:
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + 5.0
        while _pgroup_exists(pgid) and time.monotonic() < deadline:
            time.sleep(0.05)
    if proc.poll() is None or (use_pgroup and _pgroup_exists(pgid)):
        if use_pgroup:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        deadline = time.monotonic() + 5.0
        while use_pgroup and _pgroup_exists(pgid) and time.monotonic() < deadline:
            time.sleep(0.05)

    stray_serving: list[int] = []
    if os.name == "posix":
        for spgid in dict.fromkeys(int(p) for p in serving_pgids if isinstance(p, int) and p > 0):
            if spgid != os.getpgrp() and _pgroup_exists(spgid):
                stray_serving.append(spgid)
                _reap_stray_pgroup(spgid)

    if proc.poll() is None or (use_pgroup and _pgroup_exists(pgid)):
        raise _CleanupFailureError(
            f"Failed to confirm cleanup of 1P1D launcher process group {pgid}"
        )
    if stray_serving:
        raise _CleanupFailureError(
            f"1P1D serving process groups survived launcher exit: {stray_serving}"
        )
    rc = int(proc.returncode)
    if rc == CLEANUP_FAILURE_EXIT_CODE:
        raise _CleanupFailureError(
            "1P1D launcher reported unconfirmed process-group cleanup "
            f"(exit {CLEANUP_FAILURE_EXIT_CODE})"
        )
    if require_zero_exit and rc != 0:
        raise _CleanupFailureError(
            f"1P1D launcher exited without confirming orderly cleanup (exit {rc})"
        )
    return rc


def verify_baseline(prepared: Path, trial: Path, identity: Path) -> dict:
    """Verify one retained clean 1P1D baseline trial and launch identity offline."""
    policy, workload, policy_hash = load_prepared(prepared)
    task_spec = read(Path(prepared) / "task.json")
    profile_spec = task_spec["hardware_profiles"][policy["profile"]]
    if policy.get("allow_unverified_profile") or profile_spec.get("status") != "default_profile":
        raise ValueError("Unverified hardware profile cannot serve as an iterative baseline")

    decode_devices = int(profile_spec["decode_devices"])
    total_devices = int(profile_spec["prefill_devices"]) + decode_devices
    ident = _verify_identity(
        Path(identity), policy, profile_spec, profile_spec["served_model_name"]
    )
    doc = _verify_trial(
        Path(trial),
        policy,
        workload,
        policy_hash,
        decode_devices,
        total_devices,
        verified_identity=ident,
    )
    if doc["service_identity_sha256"] != ident["identity_sha256"]:
        raise ValueError("Baseline trial does not match its launch identity")
    if doc["model"] != ident["served_model_name"]:
        raise ValueError("Baseline trial model does not match launch identity")
    for role, port_key in (
        ("proxy", "proxy_port"),
        ("prefill", "prefill_port"),
        ("decode", "decode_port"),
    ):
        ep_ready = _validate_readiness_record(
            doc["endpoint_readiness"][role],
            expected_model=doc["model"],
            expected_port=ident[port_key],
            expected_bind_host=ident["bind_host"],
            require_healthcheck=(role == "proxy"),
        )
        if not _hosts_compatible(
            urllib.parse.urlsplit(ep_ready["models_url"]).hostname, ident["bind_host"]
        ):
            raise ValueError(f"Baseline {role} host mismatches launch identity bind_host")
        launch_max = ident["readiness"][role]["reported_max_model_len"]
        if launch_max is not None and ep_ready["reported_max_model_len"] != launch_max:
            raise ValueError(f"Baseline {role} max_model_len mismatches launch readiness")
    expected_ports = {
        "proxy_port": ident["proxy_port"],
        "prefill_port": ident["prefill_port"],
        "decode_port": ident["decode_port"],
    }
    before_att = _validate_session_attestation(
        doc["session_continuity"]["before"],
        expected_session_id=ident["launch_session_id"],
        expected_pids=ident["launch_pids"],
        expected_ports=expected_ports,
        not_before_utc=ident["ready_at_utc"],
    )
    _validate_session_attestation(
        doc["session_continuity"]["after"],
        expected_session_id=ident["launch_session_id"],
        expected_pids=ident["launch_pids"],
        expected_ports=expected_ports,
        not_before_utc=before_att["observed_utc"],
    )
    _verify_pd_history(doc, ident, policy["min_external_kv_hit_ratio"])

    src = ident["vllm_ascend_source"]
    if (
        src.get("git_head") != policy["baseline_vllm_ascend_commit"]
        or src.get("git_dirty") is not False
    ):
        raise ValueError("Baseline launch does not match pinned clean baseline_vllm_ascend_commit")

    expected_manifest = read(Path(prepared) / "model-assets.json")
    expected_count = len(expected_manifest["files"])
    expected_assets = {
        "mode": "full",
        "model": expected_manifest["model"],
        "revision": expected_manifest["revision"],
        "verified_files": expected_count,
        "hashed_files": expected_count,
    }
    if ident.get("model_source") != "local_directory":
        raise ValueError("Baseline model_source must be local_directory")
    assets = ident.get("model_assets")
    if not isinstance(assets, dict) or {
        k: assets.get(k) for k in expected_assets
    } != expected_assets:
        raise ValueError("Baseline model_assets must verify all manifest files with mode='full'")

    base_quality, base_cohorts = _aggregate_arm([doc], decode_devices)
    gates = policy["gates"]
    if base_quality["clean_stop_count"] < base_quality["request_count"]:
        raise ValueError(
            "Baseline quality probe did not finish cleanly with finish_reason='stop' "
            "and non-empty content"
        )
    if base_quality["needle_recall"] < gates["min_needle_recall"]:
        raise ValueError("Baseline failed quality probe Needle recall gate")
    if base_quality["max_repetition_ratio"] > gates["max_repetition_ratio"]:
        raise ValueError("Baseline failed quality probe repetition gate")
    for conc in policy["concurrencies"]:
        bm = base_cohorts[conc]
        if not positive(bm["decode_output_tok_per_s"]):
            raise ValueError(f"Baseline Decode throughput must be positive at C={conc}")
        if not positive(bm["tpot_median_ms"]):
            raise ValueError(f"Baseline Decode TPOT must be positive at C={conc}")
        if not positive(bm["ttft_p95_ms"]):
            raise ValueError(f"Baseline TTFT P95 must be positive at C={conc}")
        if bm["max_repetition_ratio"] > gates["max_repetition_ratio"]:
            raise ValueError(f"Baseline failed repetition gate at C={conc}")

    return {
        "status": "verified",
        "task_id": policy["task_id"],
        "policy_sha256": policy_hash,
        "model": doc["model"],
        "service_lifetime": ident["service_lifetime"],
        "proxy_mode": ident["proxy_mode"],
        "proxy_implementation": ident["proxy_implementation"],
        "box_proxy_sha256": ident["box_proxy_sha256"],
        "proxy_concurrency_model": ident["proxy_concurrency_model"],
        "proxy_workers": ident["proxy_workers"],
        "resolved_max_model_len": ident.get("resolved_max_model_len"),
        "source_tree_sha256": src["source_tree_sha256"],
        "proxy_script_sha256": ident["proxy_script_sha256"],
        "quality": base_quality,
        "cases": {str(c): base_cohorts[c] for c in policy["concurrencies"]},
    }


def _iterative_quality_passed(assess_report: dict, policy: dict) -> bool:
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
        if not positive(cm["tpot_median_ms"]) or _exceeds_regression_limit(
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


def _rewrite_serve_args_kv_port(serve_args: list[str], kv_port: int) -> list[str]:
    updated: list[str] = []
    idx = 0
    while idx < len(serve_args):
        token = str(serve_args[idx])
        if token == "--kv-transfer-config" and idx + 1 < len(serve_args):
            payload = json.loads(str(serve_args[idx + 1]))
            if isinstance(payload, dict):
                payload = dict(payload, kv_port=int(kv_port))
                canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True)
                updated.extend(["--kv-transfer-config", canonical])
            else:
                updated.extend([token, str(serve_args[idx + 1])])
            idx += 2
            continue
        updated.append(token)
        idx += 1
    return updated


def _measure_box(
    box,
    prepared: Path,
    repo: Path,
    engine: Path,
    model_path: Path,
    output: Path,
    *,
    reference_identity: Path,
    tree: str,
    proxy_workers: int,
    prefill_devices: str | None,
    decode_devices: str | None,
    tokenizer_path: Path | None,
    max_model_len: int | None,
    collect_timeout_seconds: float,
    diagnostic_profile: bool = False,
) -> tuple[Path, None] | None:
    """Run the same 1P1D SSE collector, P/D /metrics checks, and 3-PID attestation on Box."""
    policy, workload, _ = load_prepared(prepared)
    if policy["profile"] != "a2-box":
        raise ValueError("1P1D Box requires the a2-box profile")
    commit = policy["baseline_vllm_ascend_commit"]
    launcher = runpy.run_path(str(prepared / "baseline.py"))
    reference = read(reference_identity)

    def prepare_parent(path: Path):
        if path.is_symlink():
            raise ValueError("Invalid Box base path")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
                fresh = Path(scratch) / "clean"
                _checkout_and_patch(repo, commit, b"", fresh)
                _stage_gitignored_build_artifacts(repo, fresh)
                fresh.rename(path)
        if launcher["hash_source_tree"](path) != reference["vllm_ascend_source"]:
            raise ValueError("Box parent differs from the measured clean source")
        if _hash_gitignored_build_artifacts(path) != _hash_gitignored_build_artifacts(repo):
            raise ValueError("Box parent build artifacts changed")

    host = "127.0.0.1"
    ports = _pick_distinct_ports(
        host,
        {
            "proxy_port": 0,
            "prefill_port": 0,
            "decode_port": 0,
            "prefill_kv_port": 0,
            "decode_kv_port": 0,
        },
    )
    commands, envs, identity = launcher["build_launch_spec"](
        task_root=prepared,
        model_path=str(model_path),
        host=host,
        proxy_port=ports["proxy_port"],
        prefill_port=ports["prefill_port"],
        decode_port=ports["decode_port"],
        prefill_kv_port=ports["prefill_kv_port"],
        decode_kv_port=ports["decode_kv_port"],
        profile_name=policy["profile"],
        vllm_ascend_dir=engine,
        verify_mode="full",
        allow_remote_model=False,
        prefill_extra_serve_args=[],
        decode_extra_serve_args=[],
        base_env=dict(os.environ),
        image_digest=policy["image_digest"],
        proxy_workers=proxy_workers,
        local_ip="127.0.0.1",
        prefill_devices=prefill_devices,
        decode_devices=decode_devices,
        max_model_len=max_model_len,
    )
    if (
        _normalize_serve_args_for_parity(identity["prefill_serve_args"])
        != _normalize_serve_args_for_parity(reference["prefill_serve_args"])
        or _normalize_serve_args_for_parity(identity["decode_serve_args"])
        != _normalize_serve_args_for_parity(reference["decode_serve_args"])
    ):
        raise ValueError("1P1D Box serving arguments differ from the clean baseline")
    cand_identity_path = output / "candidate-identity.json"
    profiling = diagnostic_profile or getattr(box, "profiling", False)
    if profiling:
        requests = 1 + min(int(policy["concurrencies"][0]), 16)
    else:
        requests = (
            int(policy["warmup_requests"])
            + len(workload)
            + sum(int(policy["requests_per_concurrency"] or c) for c in policy["concurrencies"])
        )
    with box.open(
        commands=commands,
        envs=envs,
        identity=identity,
        parent=prepare_parent,
        engine=engine,
        tree=tree,
        commit=commit,
        requests=requests,
        service_failure=_ServiceFailure,
    ) as live:
        if live is None:
            return None
        proxy_url = live["endpoint"]
        side_urls = live.get("pd_side_urls") or {}
        pd_pids = live.get("pd_pids") or {}
        pd_proxy = live.get("pd_proxy") or {}
        pd_kv_ports = live.get("pd_kv_ports") or {}
        prefill_url = side_urls.get("prefill")
        decode_url = side_urls.get("decode")
        if not prefill_url or not decode_url:
            raise ValueError("1P1D Box missing read-only Prefill/Decode observer endpoints")
        if (
            not isinstance(pd_proxy, dict)
            or pd_proxy.get("mode") != "box_pd_proxy"
            or not isinstance(pd_proxy.get("implementation"), str)
            or not pd_proxy["implementation"].strip()
            or not isinstance(pd_proxy.get("sha256"), str)
            or not _HEX64_RE.fullmatch(pd_proxy["sha256"])
            or not isinstance(pd_proxy.get("concurrency_model"), str)
            or not pd_proxy["concurrency_model"].strip()
        ):
            raise ValueError("1P1D Box missing verified box_pd_proxy provenance metadata")
        if "prefill" in pd_kv_ports and "decode" in pd_kv_ports:
            p_kv = int(pd_kv_ports["prefill"])
            d_kv = int(pd_kv_ports["decode"])
            identity["prefill_kv_port"] = p_kv
            identity["decode_kv_port"] = d_kv
            identity["prefill_serve_args"] = _rewrite_serve_args_kv_port(
                identity["prefill_serve_args"], p_kv
            )
            identity["decode_serve_args"] = _rewrite_serve_args_kv_port(
                identity["decode_serve_args"], d_kv
            )
        parsed_proxy = urllib.parse.urlsplit(proxy_url)
        parsed_prefill = urllib.parse.urlsplit(prefill_url)
        parsed_decode = urllib.parse.urlsplit(decode_url)
        for parsed in (parsed_proxy, parsed_prefill, parsed_decode):
            if parsed.hostname != host or not parsed.port or parsed.scheme != "http":
                raise ValueError("Expected managed loopback 1P1D endpoints")
        model = identity["served_model_name"]
        prefill_ready = launcher["probe_models_endpoint"](
            prefill_url + "/v1/models", model, timeout=10.0
        )
        decode_ready = launcher["probe_models_endpoint"](
            decode_url + "/v1/models", model, timeout=10.0
        )
        proxy_models = launcher["probe_models_endpoint"](
            proxy_url + "/v1/models", model, timeout=10.0
        )
        proxy_health = launcher["probe_proxy_healthcheck"](
            proxy_url + "/healthcheck", timeout=10.0
        )
        procs = {role: _PidHandle(pd_pids[role]) for role in ("prefill", "decode", "proxy")}
        if (
            prefill_ready is None
            or decode_ready is None
            or proxy_models is None
            or proxy_health is None
            or any(proc.poll() is not None for proc in procs.values())
        ):
            raise _ServiceFailure("1P1D Box service left its verified inference window")
        session_id = secrets.token_hex(16)
        server, thread, attestation = launcher["_start_session_attestation_server"](
            bind_host=host,
            probe_host=host,
            proxy_port=parsed_proxy.port,
            prefill_port=parsed_prefill.port,
            decode_port=parsed_decode.port,
            launch_session_id=session_id,
            procs=procs,
        )
        try:
            identity.update(
                launch_mode="live",
                proxy_port=parsed_proxy.port,
                prefill_port=parsed_prefill.port,
                decode_port=parsed_decode.port,
                launch_session_id=session_id,
                launch_pids={role: procs[role].pid for role in ("prefill", "decode", "proxy")},
                session_attestation_url=attestation,
                launch_started_utc=live["started_utc"],
                ready_at_utc=launcher["_utc_now"](),
                readiness={
                    "prefill": prefill_ready,
                    "decode": decode_ready,
                    "proxy": {**proxy_models, "healthcheck": proxy_health},
                },
                service_lifetime="box",
                proxy_mode="box_pd_proxy",
                proxy_implementation=pd_proxy["implementation"],
                box_proxy_sha256=pd_proxy["sha256"],
                proxy_concurrency_model=pd_proxy["concurrency_model"],
                proxy_workers=None,
            )
            launcher["_write_json_atomic_new"](cand_identity_path, identity)
            collected = collect(
                prepared,
                output / "candidate",
                endpoint=proxy_url + "/v1/chat/completions",
                model=model,
                timeout=collect_timeout_seconds,
                service_identity=cand_identity_path,
                tokenizer_path=tokenizer_path or model_path,
                diagnostic_profile=profiling,
                profile_capture=live.get("profile_capture") if profiling else None,
            )
            expected_status = "profiled" if profiling else "collected"
            if collected.get("status") != expected_status:
                if collected.get("status") == "request_failure":
                    raise _ServiceFailure("Candidate failed a managed 1P1D request")
                raise RuntimeError("Managed 1P1D collection did not complete")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)
    write(output / "box-receipt.json", live["receipt"])
    return cand_identity_path, None


def evaluate(
    *,
    candidate: Path,
    output: Path,
    prepared: Path,
    repo: Path,
    model_path: Path,
    reference_trial: Path,
    reference_identity: Path,
    box_reference_trial: Path | None = None,
    box_reference_identity: Path | None = None,
    host: str = "127.0.0.1",
    proxy_port: int = 0,
    prefill_port: int = 0,
    decode_port: int = 0,
    prefill_kv_port: int = 0,
    decode_kv_port: int = 0,
    proxy_workers: int | None = None,
    local_ip: str = "127.0.0.1",
    nic_name: str | None = None,
    comm_res_path: str | None = None,
    prefill_devices: str | None = None,
    decode_devices: str | None = None,
    tokenizer_path: Path | None = None,
    max_model_len: int | None = None,
    prefill_extra_serve_args: list[str] | None = None,
    decode_extra_serve_args: list[str] | None = None,
    ready_timeout_seconds: float = 1800.0,
    collect_timeout_seconds: float = 600.0,
    build_timeout_seconds: float = 1800.0,
    expected_third_party_sha256: str | None = None,
    diagnostic_profile: bool = False,
    profile_trace_dir: Path | None = None,
) -> tuple[int, dict]:
    """Evaluate one encoded cumulative vllm-ascend patch against a 1P1D baseline."""
    box = globals().get("task_box")
    box_profiling = box is not None and bool(getattr(box, "profiling", False))
    if diagnostic_profile != (profile_trace_dir is not None) and not (
        diagnostic_profile and box_profiling
    ):
        raise ValueError("--diagnostic-profile and --profile-trace-dir must be provided together")
    if not positive(build_timeout_seconds):
        raise ValueError("build_timeout_seconds must be positive and finite")
    if expected_third_party_sha256 is not None and not _HEX64_RE.fullmatch(
        expected_third_party_sha256
    ):
        raise ValueError("expected_third_party_sha256 must be a 64-hex SHA-256 digest")
    prepared = Path(prepared).resolve(strict=True)
    repo = Path(repo).resolve(strict=True)
    model_path = Path(model_path).resolve(strict=True)
    reference_trial = Path(reference_trial).resolve(strict=True)
    reference_identity = Path(reference_identity).resolve(strict=True)
    if (box_reference_trial is None) != (box_reference_identity is None):
        raise ValueError(
            "--box-reference-trial and --box-reference-identity must be provided together"
        )
    if box_reference_trial is not None and box_reference_identity is not None:
        box_reference_trial = Path(box_reference_trial).resolve(strict=True)
        box_reference_identity = Path(box_reference_identity).resolve(strict=True)
    candidate = Path(candidate).resolve(strict=True)
    output = Path(output).resolve()

    policy, _, _ = load_prepared(prepared)
    verified = verify_baseline(prepared, reference_trial, reference_identity)
    if verified.get("proxy_mode") != "external_script":
        raise ValueError("--reference-identity must use external_script proxy")
    if box_reference_trial is not None and box_reference_identity is not None:
        box_verified = verify_baseline(prepared, box_reference_trial, box_reference_identity)
        if (
            box_verified.get("proxy_mode") != "box_pd_proxy"
            or box_verified.get("service_lifetime") != "box"
        ):
            raise ValueError(
                "--box-reference-identity must use box_pd_proxy with service_lifetime='box'"
            )
    task_spec = read(prepared / "task.json")
    profile_spec = task_spec["hardware_profiles"][policy["profile"]]
    resolved_proxy_workers = (
        verified["proxy_workers"] if proxy_workers is None else int(proxy_workers)
    )

    output.mkdir(parents=True, exist_ok=False)
    baseline_bytes = (prepared / "baseline.py").read_bytes()

    def _reject(reason: str, message: str) -> tuple[int, dict]:
        payload = _candidate_failure_payload(candidate, reason)
        if not diagnostic_profile:
            write(output / "result.json", payload)
        print(message, file=sys.stderr)
        return 2, payload

    try:
        patch = _read_patch_file(candidate, baseline_bytes=baseline_bytes)
    except ValueError as exc:
        return _reject("invalid_patch_encoding", str(exc))

    commit = policy["baseline_vllm_ascend_commit"]
    with tempfile.TemporaryDirectory(prefix="qwen4-pd-eval-") as scratch:
        scratch_path = Path(scratch)
        engine = scratch_path / "vllm-ascend"
        try:
            tree, status = _checkout_and_patch(repo, commit, patch, engine)
        except _PatchScopeError as exc:
            return _reject("patch_scope_violation", str(exc))
        except _PatchApplyError as exc:
            return _reject("patch_apply_failed", str(exc))
        except _PatchSyntaxError as exc:
            return _reject("patch_syntax_error", str(exc))

        changed_files = _changed_patch_files(engine) if patch else ()
        needs_native_rebuild = any(_is_native_build_path(rel) for rel in changed_files)

        (output / "engine.patch").write_bytes(patch)

        built_artifacts_sha: str | None = None
        built_artifacts_manifest: dict[str, str] | None = None
        third_party_sha: str | None = None
        build_log_path = output / "build.log"
        if needs_native_rebuild:
            _copy_regular_tree(reference_trial, output / "baseline")
            shutil.copyfile(reference_identity, output / "baseline-identity.json")
            staged_artifacts_sha = _hash_gitignored_build_artifacts(repo)
            build_rc, rebuilt_sha, rebuilt_manifest, build_diag, tp_sha = _build_native_extensions(
                repo,
                engine,
                scratch=scratch_path,
                build_log_path=build_log_path,
                timeout_seconds=build_timeout_seconds,
                expected_third_party_sha256=expected_third_party_sha256,
                changed_files=changed_files,
            )
            third_party_sha = tp_sha
            if build_rc != 0:
                payload = {
                    **_candidate_failure_payload(candidate, "native_build_failed"),
                    "diagnostic": build_diag,
                    "build_returncode": build_rc,
                    "build_log_sha256": _sha_file(build_log_path),
                    "third_party_sha256": third_party_sha,
                    "patch_sha256": sha(patch),
                    "commit": commit,
                    "tree": tree,
                }
                if not diagnostic_profile:
                    write(output / "result.json", payload)
                print(
                    f"Native AscendC C++ build failed (rc={build_rc}): {build_diag}",
                    file=sys.stderr,
                )
                return NATIVE_BUILD_FAILED_EXIT_CODE, payload
            assert rebuilt_sha is not None and rebuilt_manifest is not None
            built_artifacts_sha = rebuilt_sha
            built_artifacts_manifest = rebuilt_manifest
            _stage_non_native_helper_artifacts(
                repo, engine, existing_rels=set(rebuilt_manifest.keys())
            )
            active_artifact_rels = tuple(sorted(_discover_gitignored_build_files(engine).keys()))
            active_artifacts_sha = _hash_staged_paths(engine, active_artifact_rels)

            pre_tree = subprocess.check_output(
                ["git", "write-tree"], cwd=engine, timeout=30
            ).decode("utf-8").strip()
            if pre_tree != tree:
                raise RuntimeError("Native build modified candidate vllm-ascend git index")
            pre_diff = subprocess.run(
                ["git", "diff", "--quiet"], cwd=engine, timeout=30, check=False
            )
            if pre_diff.returncode != 0:
                raise RuntimeError("Native build modified candidate vllm-ascend tracked files")
            pre_status = subprocess.check_output(
                ["git", "status", "--short"], cwd=engine, timeout=30
            ).decode("utf-8").strip()
            if pre_status != status:
                raise RuntimeError("Native build modified candidate vllm-ascend git status")
        else:
            staged_artifacts_sha, active_artifact_rels = _stage_gitignored_build_artifacts(
                repo, engine
            )
            active_artifacts_sha = staged_artifacts_sha

        initial_ignored_rels = tuple(sorted(_discover_gitignored_build_files(engine).keys()))

        measured = None
        if box is not None:
            if needs_native_rebuild:
                box.retire_for_cold(
                    reason="native_rebuild_required",
                    prefill_devices=prefill_devices,
                    decode_devices=decode_devices,
                )
            else:
                if not diagnostic_profile and (
                    box_reference_trial is None or box_reference_identity is None
                ):
                    raise ValueError(
                        "Scored Box evaluation requires --box-reference-trial and "
                        "--box-reference-identity with proxy_mode='box_pd_proxy'"
                    )
                try:
                    measured = _measure_box(
                        box,
                        prepared,
                        repo,
                        engine,
                        model_path,
                        output,
                        reference_identity=box_reference_identity or reference_identity,
                        tree=tree,
                        proxy_workers=resolved_proxy_workers,
                        prefill_devices=prefill_devices,
                        decode_devices=decode_devices,
                        tokenizer_path=tokenizer_path,
                        max_model_len=max_model_len,
                        collect_timeout_seconds=collect_timeout_seconds,
                        diagnostic_profile=diagnostic_profile,
                    )
                except _ServiceFailure:
                    if not diagnostic_profile and not (output / "baseline").exists():
                        _copy_regular_tree(reference_trial, output / "baseline")
                        shutil.copyfile(reference_identity, output / "baseline-identity.json")
                    raise

        if not (output / "baseline").exists():
            if (
                measured is not None
                and box_reference_trial is not None
                and box_reference_identity is not None
            ):
                _copy_regular_tree(box_reference_trial, output / "baseline")
                shutil.copyfile(box_reference_identity, output / "baseline-identity.json")
            else:
                _copy_regular_tree(reference_trial, output / "baseline")
                shutil.copyfile(reference_identity, output / "baseline-identity.json")

        dormant_trace_dir = None
        if measured is not None:
            cand_identity_path, launcher_rc = measured
        else:
            if diagnostic_profile and profile_trace_dir is None:
                raise ValueError(
                    "--diagnostic-profile and --profile-trace-dir must be provided together"
                )
            ports = _pick_distinct_ports(
                host,
                {
                    "proxy_port": proxy_port,
                    "prefill_port": prefill_port,
                    "decode_port": decode_port,
                    "prefill_kv_port": prefill_kv_port,
                    "decode_kv_port": decode_kv_port,
                },
            )
            cand_identity_path = output / "candidate-identity.json"
            has_decode_profiler = "--profiler-config" in profile_spec["decode"]["serve_args"]
            dormant_trace_dir = (
                scratch_path / "decode-traces"
                if (not diagnostic_profile and has_decode_profiler)
                else None
            )
            launch_cmd = [
                sys.executable,
                str((prepared / "baseline.py").resolve()),
                "--model-path",
                str(model_path),
                "--host",
                host,
                "--proxy-port",
                str(ports["proxy_port"]),
                "--prefill-port",
                str(ports["prefill_port"]),
                "--decode-port",
                str(ports["decode_port"]),
                "--prefill-kv-port",
                str(ports["prefill_kv_port"]),
                "--decode-kv-port",
                str(ports["decode_kv_port"]),
                "--proxy-workers",
                str(resolved_proxy_workers),
                "--local-ip",
                local_ip,
                "--profile",
                str(policy["profile"]),
                "--vllm-ascend-dir",
                str(engine),
                "--image-digest",
                str(policy["image_digest"]),
                "--identity-output",
                str(cand_identity_path),
                "--verify-assets",
                "full",
                "--ready-timeout-seconds",
                str(ready_timeout_seconds),
                "--watch-parent-stdin",
            ]
            if diagnostic_profile and profile_trace_dir is not None:
                launch_cmd.extend(["--decode-trace-dir", str(profile_trace_dir)])
            elif dormant_trace_dir is not None:
                launch_cmd.extend(["--decode-trace-dir", str(dormant_trace_dir)])
            if nic_name:
                launch_cmd.extend(["--nic-name", nic_name])
            if comm_res_path:
                launch_cmd.extend(["--comm-res-path", comm_res_path])
            if prefill_devices:
                launch_cmd.extend(["--prefill-devices", prefill_devices])
            if decode_devices:
                launch_cmd.extend(["--decode-devices", decode_devices])
            if max_model_len is not None:
                launch_cmd.extend(["--max-model-len", str(max_model_len)])
            for extra in prefill_extra_serve_args or []:
                launch_cmd.append(f"--prefill-extra-serve-arg={extra}")
            for extra in decode_extra_serve_args or []:
                launch_cmd.append(f"--decode-extra-serve-arg={extra}")

            popen_kwargs = {"start_new_session": True} if os.name == "posix" else {}
            vllm_cache = scratch_path / "vllm-cache"
            vllm_cache.mkdir(parents=True, exist_ok=True)
            launch_env = {
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "VLLM_CACHE_ROOT": str(vllm_cache),
            }
            log_path = output / "server.log"
            with log_path.open("wb") as log_stream:
                proc = subprocess.Popen(
                    launch_cmd,
                    env=launch_env,
                    stdin=subprocess.PIPE,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    **popen_kwargs,
                )
                serving_pgids: tuple[int, ...] = ()
                collected_ok = False
                try:
                    started = time.monotonic()
                    deadline = started + ready_timeout_seconds + 60.0
                    ready_ident = None
                    while time.monotonic() < deadline:
                        if cand_identity_path.is_file():
                            try:
                                ready_ident = json.loads(cand_identity_path.read_bytes())
                                break
                            except ValueError:
                                pass
                        if proc.poll() is not None:
                            raise _ServiceFailure(
                                f"Candidate 1P1D launcher exited before ready "
                                f"(rc={proc.returncode}); see {log_path}"
                            )
                        elapsed = time.monotonic() - started
                        time.sleep(0.1 if elapsed < 5.0 else 0.5)
                    if ready_ident is None:
                        raise TimeoutError("Timed out waiting for candidate 1P1D launch identity")
                    lpids = ready_ident.get("launch_pids")
                    if isinstance(lpids, dict):
                        serving_pgids = tuple(
                            int(v) for v in lpids.values() if isinstance(v, int) and v > 0
                        )

                    probe = _probe_host(host)
                    endpoint = (
                        f"http://{_url_host(probe)}:{ports['proxy_port']}/v1/chat/completions"
                    )
                    request_log_offset = os.fstat(log_stream.fileno()).st_size
                    collected = collect(
                        prepared,
                        output / "candidate",
                        endpoint=endpoint,
                        model=profile_spec["served_model_name"],
                        timeout=collect_timeout_seconds,
                        service_identity=cand_identity_path,
                        tokenizer_path=tokenizer_path or model_path,
                        diagnostic_profile=diagnostic_profile,
                    )
                    expected_status = "profiled" if diagnostic_profile else "collected"
                    if collected.get("status") != expected_status:
                        message = (
                            "Candidate 1P1D collection failed: "
                            + str(collected.get("error") or collected.get("status"))
                        )
                        if collected.get("status") == "request_failure":
                            raise _ServiceFailure(message, log_offset=request_log_offset)
                        raise RuntimeError(message)
                    collected_ok = True
                finally:
                    try:
                        launcher_rc = _stop_launcher_process(
                            proc,
                            serving_pgids=serving_pgids,
                            require_zero_exit=collected_ok,
                        )
                    finally:
                        if proc.stdin is not None:
                            try:
                                proc.stdin.close()
                            except OSError:
                                pass

        if dormant_trace_dir is not None and dormant_trace_dir.is_dir():
            if any(dormant_trace_dir.iterdir()):
                raise RuntimeError("Dormant Decode profiler wrote traces during scored evaluation")

        post_tree = subprocess.check_output(
            ["git", "write-tree"], cwd=engine, timeout=30
        ).decode("utf-8").strip()
        if post_tree != tree:
            raise RuntimeError("Candidate vllm-ascend git index changed during measurement")
        diff_check = subprocess.run(
            ["git", "diff", "--quiet"], cwd=engine, timeout=30, check=False
        )
        if diff_check.returncode != 0:
            raise RuntimeError("Candidate vllm-ascend working tree changed during measurement")
        post_status = subprocess.check_output(
            ["git", "status", "--short"], cwd=engine, timeout=30
        ).decode("utf-8").strip()
        if post_status != status:
            raise RuntimeError("Candidate vllm-ascend git status changed during measurement")
        if _hash_staged_paths(engine, active_artifact_rels) != active_artifacts_sha:
            raise RuntimeError("Staged vllm-ascend build artifacts changed during measurement")
        final_ignored_rels = tuple(sorted(_discover_gitignored_build_files(engine).keys()))
        if final_ignored_rels != initial_ignored_rels:
            raise RuntimeError(
                "Ignored vllm-ascend build artifact set changed during measurement"
            )

        cand_ident = read(cand_identity_path)
        receipt = {
            "schema_version": 2 if measured is not None else 1,
            "commit": commit,
            "tree": tree,
            "status": status,
            "patch_sha256": sha(patch),
            "staged_artifacts_sha256": staged_artifacts_sha,
            "source_tree_sha256": cand_ident["vllm_ascend_source"]["source_tree_sha256"],
            "candidate_identity_sha256": _sha_file(cand_identity_path),
            **(
                {"box_sha256": _sha_file(output / "box-receipt.json")}
                if measured is not None
                else {"cleanup_confirmed": True, "launcher_exit_code": launcher_rc}
            ),
        }
        if needs_native_rebuild:
            assert (
                built_artifacts_sha is not None
                and built_artifacts_manifest is not None
                and third_party_sha is not None
            )
            receipt["native_rebuild"] = True
            receipt["built_artifacts"] = built_artifacts_manifest
            receipt["built_artifacts_sha256"] = built_artifacts_sha
            receipt["build_log_sha256"] = _sha_file(build_log_path)
            receipt["third_party_sha256"] = third_party_sha
        if diagnostic_profile:
            receipt["diagnostic"] = True
        write(output / "checkout-receipt.json", receipt)

        if diagnostic_profile:
            return 0, {"status": "profiled", "formal_evidence": False}

        assess_report = assess(
            prepared,
            [output / "baseline"],
            [output / "candidate"],
            baseline_identity=[output / "baseline-identity.json"],
            candidate_identity=[cand_identity_path],
        )
        if assess_report["verdict"] not in {"PASS", "FAIL"}:
            raise RuntimeError(
                "Offline 1P1D assessment returned INCONCLUSIVE: "
                + "; ".join(assess_report.get("reasons") or ["unknown error"])
            )
        cases = assess_report["cases"]
        raw_speedup = math.exp(
            statistics.mean(math.log(float(c["observed_speedup"])) for c in cases)
        )
        quality_ok = _iterative_quality_passed(assess_report, policy)
        changed = bool(patch)
        speedup = raw_speedup if changed else 1.0
        target_met = bool(quality_ok and changed and assess_report["verdict"] == "PASS")
        result = {
            "schema_version": 1,
            "task_id": policy["task_id"],
            "policy_sha256": assess_report["policy_sha256"],
            "baseline_vllm_ascend_commit": commit,
            "candidate_sha256": _sha_file(candidate),
            "patch_sha256": sha(patch),
            "checkout_tree": tree,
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
        write(output / "result.json", result)
        return 0, result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    prep_cmd = commands.add_parser("prepare", help="Freeze 1P1D task files and explicit gates")
    prep_cmd.add_argument("--output-dir", type=Path, required=True)
    prep_cmd.add_argument("--profile", default="a2")
    prep_cmd.add_argument("--allow-unverified-profile", action="store_true")
    prep_cmd.add_argument("--image-digest", required=True)
    prep_cmd.add_argument("--baseline-vllm-ascend-commit", required=True)
    prep_cmd.add_argument("--concurrency", type=int, action="append", required=True)
    prep_cmd.add_argument("--requests-per-concurrency", type=int, default=None)
    prep_cmd.add_argument("--warmup-requests", type=int, default=4)
    prep_cmd.add_argument("--warmup-output-tokens", type=int, default=128)
    prep_cmd.add_argument("--target-prompt-tokens", type=int, default=4096)
    prep_cmd.add_argument("--prompt-token-tolerance", type=int, default=256)
    prep_cmd.add_argument("--target-output-tokens", type=int, default=1024)
    prep_cmd.add_argument("--output-token-tolerance", type=int, default=16)
    prep_cmd.add_argument("--max-cached-prefix-tokens", type=int, default=64)
    prep_cmd.add_argument("--min-external-kv-hit-ratio", type=float, required=True)
    prep_cmd.add_argument(
        "--tokenizer-mode", choices=("hf", "server", "whitespace"), default="hf"
    )
    prep_cmd.add_argument("--min-improvement-pct", type=float, required=True)
    prep_cmd.add_argument("--max-tpot-regression-pct", type=float, required=True)
    prep_cmd.add_argument("--max-tpot-p95-ms", type=float, default=None)
    prep_cmd.add_argument("--max-ttft-regression-pct", type=float, required=True)
    prep_cmd.add_argument("--min-needle-recall", type=float, required=True)
    prep_cmd.add_argument("--max-repetition-ratio", type=float, required=True)

    serve_cmd = commands.add_parser("serve", help="Launch 1P1D Prefill, Decode, and Proxy stack")
    serve_cmd.add_argument("--prepared", type=Path, required=True)
    serve_cmd.add_argument("--model-path", required=True)
    serve_cmd.add_argument("--vllm-ascend-dir", type=Path, required=True)
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--proxy-port", type=int, default=18510)
    serve_cmd.add_argument("--prefill-port", type=int, default=18511)
    serve_cmd.add_argument("--decode-port", type=int, default=18513)
    serve_cmd.add_argument("--prefill-kv-port", type=int, default=33610)
    serve_cmd.add_argument("--decode-kv-port", type=int, default=33630)
    serve_cmd.add_argument("--proxy-workers", type=int, default=2)
    serve_cmd.add_argument("--local-ip", default="127.0.0.1")
    serve_cmd.add_argument("--nic-name", default=None)
    serve_cmd.add_argument("--comm-res-path", default=None)
    serve_cmd.add_argument("--prefill-devices", default=None)
    serve_cmd.add_argument("--decode-devices", default=None)
    serve_cmd.add_argument("--identity-output", type=Path, required=True)
    serve_cmd.add_argument(
        "--verify-assets", choices=("metadata", "full", "none"), default="full"
    )
    serve_cmd.add_argument("--allow-remote-model", action="store_true")
    serve_cmd.add_argument("--max-model-len", type=int, default=None)
    serve_cmd.add_argument("--prefill-extra-serve-arg", action="append", default=[])
    serve_cmd.add_argument("--decode-extra-serve-arg", action="append", default=[])
    serve_cmd.add_argument("--ready-timeout-seconds", type=float, default=1800.0)
    serve_cmd.add_argument("--dry-run", action="store_true")

    collect_cmd = commands.add_parser(
        "collect", help="Collect 1P1D Decode throughput, quality probe, and P/D /metrics"
    )
    collect_cmd.add_argument("--prepared", type=Path, required=True)
    collect_cmd.add_argument("--service-identity", type=Path, required=True)
    collect_cmd.add_argument("--endpoint", required=True)
    collect_cmd.add_argument("--model", required=True)
    collect_cmd.add_argument("--tokenizer-path", type=Path, default=None)
    collect_cmd.add_argument("--timeout-seconds", type=float, default=600.0)
    collect_cmd.add_argument("--trial-nonce", default=None)
    collect_cmd.add_argument(
        "--sample-npu-power",
        action="store_true",
        help=(
            "Opt-in background npu-smi info power polling during throughput cohorts "
            "(J/tok, tok/MW)"
        ),
    )
    collect_cmd.add_argument(
        "--power-npu-ids",
        default=None,
        help="Optional comma-separated physical NPU IDs to sum for --sample-npu-power (e.g. 0,1)",
    )
    collect_cmd.add_argument("--output-dir", type=Path, required=True)

    assess_cmd = commands.add_parser("assess", help="Assess retained 1P1D baseline vs candidate")
    assess_cmd.add_argument("--prepared", type=Path, required=True)
    assess_cmd.add_argument("--baseline", type=Path, nargs="+", required=True)
    assess_cmd.add_argument("--candidate", type=Path, nargs="+", required=True)
    assess_cmd.add_argument("--baseline-identity", type=Path, nargs="+", required=True)
    assess_cmd.add_argument("--candidate-identity", type=Path, nargs="+", required=True)

    verify_cmd = commands.add_parser(
        "verify-baseline", help="Verify one retained clean 1P1D baseline trial and identity offline"
    )
    verify_cmd.add_argument("--prepared", type=Path, required=True)
    verify_cmd.add_argument("--trial", type=Path, required=True)
    verify_cmd.add_argument("--identity", type=Path, required=True)

    eval_cmd = commands.add_parser(
        "evaluate", help="Evaluate one encoded cumulative vllm_ascend patch against 1P1D baseline"
    )
    eval_cmd.add_argument("--candidate", type=Path, required=True)
    eval_cmd.add_argument("--output-dir", type=Path, required=True)
    eval_cmd.add_argument("--prepared", type=Path, required=True)
    eval_cmd.add_argument("--repo", type=Path, required=True)
    eval_cmd.add_argument("--model-path", type=Path, required=True)
    eval_cmd.add_argument("--reference-trial", type=Path, required=True)
    eval_cmd.add_argument("--reference-identity", type=Path, required=True)
    eval_cmd.add_argument("--box-reference-trial", type=Path, default=None)
    eval_cmd.add_argument("--box-reference-identity", type=Path, default=None)
    eval_cmd.add_argument("--host", default="127.0.0.1")
    eval_cmd.add_argument("--proxy-port", type=int, default=0)
    eval_cmd.add_argument("--prefill-port", type=int, default=0)
    eval_cmd.add_argument("--decode-port", type=int, default=0)
    eval_cmd.add_argument("--prefill-kv-port", type=int, default=0)
    eval_cmd.add_argument("--decode-kv-port", type=int, default=0)
    eval_cmd.add_argument("--proxy-workers", type=int, default=None)
    eval_cmd.add_argument("--local-ip", default="127.0.0.1")
    eval_cmd.add_argument("--nic-name", default=None)
    eval_cmd.add_argument("--comm-res-path", default=None)
    eval_cmd.add_argument("--prefill-devices", default=None)
    eval_cmd.add_argument("--decode-devices", default=None)
    eval_cmd.add_argument("--tokenizer-path", type=Path, default=None)
    eval_cmd.add_argument("--max-model-len", type=int, default=None)
    eval_cmd.add_argument("--prefill-extra-serve-arg", action="append", default=[])
    eval_cmd.add_argument("--decode-extra-serve-arg", action="append", default=[])
    eval_cmd.add_argument("--ready-timeout-seconds", type=float, default=1800.0)
    eval_cmd.add_argument("--collect-timeout-seconds", type=float, default=600.0)
    eval_cmd.add_argument("--build-timeout-seconds", type=float, default=1800.0)
    eval_cmd.add_argument("--expected-third-party-sha256", default=None)
    eval_cmd.add_argument("--diagnostic-profile", action="store_true")
    eval_cmd.add_argument("--profile-trace-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.action == "prepare":
        result = prepare(
            args.output_dir,
            concurrencies=args.concurrency,
            requests_per_concurrency=args.requests_per_concurrency,
            warmup_requests=args.warmup_requests,
            warmup_output_tokens=args.warmup_output_tokens,
            profile=args.profile,
            image_digest=args.image_digest,
            baseline_vllm_ascend_commit=args.baseline_vllm_ascend_commit,
            target_prompt_tokens=args.target_prompt_tokens,
            prompt_token_tolerance=args.prompt_token_tolerance,
            target_output_tokens=args.target_output_tokens,
            output_token_tolerance=args.output_token_tolerance,
            max_cached_prefix_tokens=args.max_cached_prefix_tokens,
            min_external_kv_hit_ratio=args.min_external_kv_hit_ratio,
            tokenizer_mode=args.tokenizer_mode,
            allow_unverified_profile=args.allow_unverified_profile,
            gates={
                "min_improvement_pct": args.min_improvement_pct,
                "max_tpot_regression_pct": args.max_tpot_regression_pct,
                "max_tpot_p95_ms": args.max_tpot_p95_ms,
                "max_ttft_regression_pct": args.max_ttft_regression_pct,
                "min_needle_recall": args.min_needle_recall,
                "max_repetition_ratio": args.max_repetition_ratio,
            },
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    if args.action == "serve":
        policy, _, _ = load_prepared(args.prepared)
        launcher = (Path(args.prepared) / "baseline.py").resolve()
        command = [
            sys.executable,
            str(launcher),
            "--model-path",
            args.model_path,
            "--host",
            args.host,
            "--proxy-port",
            str(args.proxy_port),
            "--prefill-port",
            str(args.prefill_port),
            "--decode-port",
            str(args.decode_port),
            "--prefill-kv-port",
            str(args.prefill_kv_port),
            "--decode-kv-port",
            str(args.decode_kv_port),
            "--proxy-workers",
            str(args.proxy_workers),
            "--local-ip",
            args.local_ip,
            "--profile",
            policy["profile"],
            "--vllm-ascend-dir",
            str(args.vllm_ascend_dir),
            "--image-digest",
            policy["image_digest"],
            "--identity-output",
            str(args.identity_output),
            "--verify-assets",
            args.verify_assets,
            "--ready-timeout-seconds",
            str(args.ready_timeout_seconds),
        ]
        if args.nic_name:
            command.extend(["--nic-name", args.nic_name])
        if args.comm_res_path:
            command.extend(["--comm-res-path", args.comm_res_path])
        if args.prefill_devices:
            command.extend(["--prefill-devices", args.prefill_devices])
        if args.decode_devices:
            command.extend(["--decode-devices", args.decode_devices])
        if args.max_model_len is not None:
            command.extend(["--max-model-len", str(args.max_model_len)])
        if policy.get("allow_unverified_profile"):
            command.append("--allow-unverified-profile")
        if args.allow_remote_model:
            command.append("--allow-remote-model")
        if args.dry_run:
            command.append("--dry-run")
        for extra in args.prefill_extra_serve_arg:
            command.append(f"--prefill-extra-serve-arg={extra}")
        for extra in args.decode_extra_serve_arg:
            command.append(f"--decode-extra-serve-arg={extra}")
        os.execv(sys.executable, command)

    if args.action == "verify-baseline":
        try:
            verified = verify_baseline(args.prepared, args.trial, args.identity)
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            print(
                json.dumps(
                    {"status": "invalid", "reason": f"{type(exc).__name__}: {exc}"},
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
            )
            return 2
        print(json.dumps(verified, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    if args.action == "evaluate":
        try:
            rc, payload = evaluate(
                candidate=args.candidate,
                output=args.output_dir,
                prepared=args.prepared,
                repo=args.repo,
                model_path=args.model_path,
                reference_trial=args.reference_trial,
                reference_identity=args.reference_identity,
                box_reference_trial=args.box_reference_trial,
                box_reference_identity=args.box_reference_identity,
                host=args.host,
                proxy_port=args.proxy_port,
                prefill_port=args.prefill_port,
                decode_port=args.decode_port,
                prefill_kv_port=args.prefill_kv_port,
                decode_kv_port=args.decode_kv_port,
                proxy_workers=args.proxy_workers,
                local_ip=args.local_ip,
                nic_name=args.nic_name,
                comm_res_path=args.comm_res_path,
                prefill_devices=args.prefill_devices,
                decode_devices=args.decode_devices,
                tokenizer_path=args.tokenizer_path,
                max_model_len=args.max_model_len,
                prefill_extra_serve_args=args.prefill_extra_serve_arg,
                decode_extra_serve_args=args.decode_extra_serve_arg,
                ready_timeout_seconds=args.ready_timeout_seconds,
                collect_timeout_seconds=args.collect_timeout_seconds,
                build_timeout_seconds=args.build_timeout_seconds,
                expected_third_party_sha256=args.expected_third_party_sha256,
                diagnostic_profile=args.diagnostic_profile,
                profile_trace_dir=args.profile_trace_dir,
            )
        except _CleanupFailureError as exc:
            print(str(exc), file=sys.stderr)
            return CLEANUP_FAILURE_EXIT_CODE
        except _ServiceFailure as exc:
            if args.diagnostic_profile or getattr(globals().get("task_box"), "profiling", False):
                raise
            output = args.output_dir.resolve()
            protocol = runpy.run_path(str(Path(__file__).with_name("optimization.py")))
            failure = protocol["service_failure"](
                output,
                args.repo,
                load_prepared(args.prepared)[0]["baseline_vllm_ascend_commit"],
                exc.log_offset,
            )
            if not failure:
                raise
            write(output / "result.json", failure)
            print(f"{exc}: {failure['diagnostic']}", file=sys.stderr)
            return CANDIDATE_CODE_ERROR_EXIT_CODE
        print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
        return rc

    if args.action == "collect":
        power_ids = (
            [int(tok.strip()) for tok in args.power_npu_ids.split(",") if tok.strip()]
            if args.power_npu_ids
            else None
        )
        result = collect(
            args.prepared,
            args.output_dir,
            endpoint=args.endpoint,
            model=args.model,
            timeout=args.timeout_seconds,
            service_identity=args.service_identity,
            tokenizer_path=args.tokenizer_path,
            trial_nonce=args.trial_nonce,
            sample_npu_power=args.sample_npu_power,
            power_npu_ids=power_ids,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if result["status"] == "collected" else 1

    verdict = assess(
        args.prepared,
        args.baseline,
        args.candidate,
        baseline_identity=args.baseline_identity,
        candidate_identity=args.candidate_identity,
    )
    print(json.dumps(verdict, ensure_ascii=False, indent=2, allow_nan=False))
    return {"PASS": 0, "FAIL": 1}.get(verdict["verdict"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
