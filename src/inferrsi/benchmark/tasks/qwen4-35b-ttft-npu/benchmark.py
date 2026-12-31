# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B 128K cold-prefill TTFT task: CLI, SSE collector and offline assessor.

All task evaluation and CLI logic stays in this file with standard-library imports only
at module load time; the HuggingFace tokenizer is imported lazily inside ``collect``.
"""

import argparse
import ast
import concurrent.futures
import hashlib
import http.client
import io
import ipaddress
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
_PATCH_ALLOWED_SCOPE = "vllm_ascend/"
_PATCH_DISALLOWED_SUFFIXES = (".pyc", ".pyo", ".so", ".o", ".a", ".egg-info")
CLEANUP_FAILURE_EXIT_CODE = 86


class _CleanupFailureError(RuntimeError):
    pass


class _ServiceFailure(RuntimeError):
    def __init__(self, message: str, *, log_offset: int = 0):
        super().__init__(message)
        self.log_offset = log_offset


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
    "沿海监测站",
    "高原冷备节点",
)
_ZH_EVENTS = (
    "多副本校验和对齐保持在标定漂移范围内，未触发重传",
    "例行压缩与索引归并按期完成，队列无积压",
    "持续批量写入校验期间温度与链路遥测读数平稳",
    "冷备清单核验结果与签名小时摘要完全一致",
    "入口窗口重平衡后长尾延迟保持在标定边界之内",
    "例行诊断心跳确认各对等链路纪元计数连续一致",
)
_NONCE_WORDS = (
    "amber",
    "birch",
    "cedar",
    "delta",
    "ember",
    "flint",
    "grove",
    "haven",
    "ivory",
    "juniper",
    "kelp",
    "linden",
    "maple",
    "nimbus",
    "ochre",
    "prism",
    "quartz",
    "ridge",
    "slate",
    "topaz",
    "umber",
    "vale",
    "willow",
    "zenith",
)


def task_resources() -> Path:
    return Path(__file__).resolve().parent


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path: Path, value: object) -> None:
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def positive(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def nonnegative(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * pct / 100.0
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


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


def prepare(
    output: Path,
    *,
    concurrencies: list[int],
    warmups: int,
    profile: str,
    image_digest: str,
    baseline_vllm_ascend_commit: str,
    target_prompt_tokens: int,
    prompt_token_tolerance: int,
    max_cached_prefix_tokens: int,
    tokenizer_mode: str,
    gates: dict[str, float],
    allow_unverified_profile: bool = False,
) -> dict:
    """Freeze task files, 128K workload specs, hardware profile, pins, and explicit gates."""
    if (
        not concurrencies
        or any(type(c) is not int or c < 1 for c in concurrencies)
        or len(set(concurrencies)) != len(concurrencies)
    ):
        raise ValueError("Concurrencies must be distinct positive integers")
    if type(warmups) is not int or warmups < 1:
        raise ValueError("At least one explicit warmup is required")
    if not isinstance(image_digest, str) or not _IMAGE_DIGEST_RE.fullmatch(image_digest):
        raise ValueError("image_digest must be an immutable sha256:<64-hex> digest")
    if not isinstance(baseline_vllm_ascend_commit, str) or not _GIT_SHA_RE.fullmatch(
        baseline_vllm_ascend_commit
    ):
        raise ValueError("baseline_vllm_ascend_commit must be a 40-hex git commit SHA")
    if type(target_prompt_tokens) is not int or target_prompt_tokens < 128:
        raise ValueError("target_prompt_tokens must be an integer >= 128")
    if type(prompt_token_tolerance) is not int or prompt_token_tolerance < 0:
        raise ValueError("prompt_token_tolerance must be a nonnegative integer")
    if type(max_cached_prefix_tokens) is not int or max_cached_prefix_tokens < 0:
        raise ValueError("max_cached_prefix_tokens must be a nonnegative integer")
    if tokenizer_mode not in {"hf", "server", "whitespace"}:
        raise ValueError("tokenizer_mode must be one of: hf, server, whitespace")
    required_gates = {
        "min_improvement_pct",
        "max_tpot_regression_pct",
        "min_needle_recall",
    }
    if set(gates) != required_gates or any(not nonnegative(v) for v in gates.values()):
        raise ValueError("All three finite nonnegative campaign gates are required")
    if not (0 < gates["min_needle_recall"] <= 1.0):
        raise ValueError("min_needle_recall must be in (0, 1]")

    task = read(task_resources() / "task.json")
    if profile not in task["hardware_profiles"]:
        raise ValueError(f"Unknown hardware profile: {profile!r}")
    profile_spec = task["hardware_profiles"][profile]
    if profile_spec.get("status") == "reserved_unverified" and not allow_unverified_profile:
        raise ValueError(
            f"Hardware profile {profile!r} is reserved_unverified; "
            "pass --allow-unverified-profile to opt in for experimental bring-up"
        )

    workload_bytes = (task_resources() / "workload.jsonl").read_bytes()
    request_count = len([line for line in workload_bytes.splitlines() if line.strip()])
    if max(concurrencies) > request_count:
        raise ValueError("Concurrency exceeds the number of requests in the workload")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in TASK_FILES:
        (output / name).write_bytes((task_resources() / name).read_bytes())

    policy = {
        "schema_version": 1,
        "task_id": task["id"],
        "task_sha256": sha((output / "task.json").read_bytes()),
        "workload_sha256": sha((output / "workload.jsonl").read_bytes()),
        "profile": profile,
        "profile_status": profile_spec.get("status"),
        "allow_unverified_profile": bool(allow_unverified_profile),
        "image_digest": image_digest,
        "baseline_vllm_ascend_commit": baseline_vllm_ascend_commit,
        "concurrencies": concurrencies,
        "warmups": warmups,
        "target_prompt_tokens": target_prompt_tokens,
        "prompt_token_tolerance": prompt_token_tolerance,
        "max_cached_prefix_tokens": max_cached_prefix_tokens,
        "tokenizer_mode": tokenizer_mode,
        "gates": {k: float(gates[k]) for k in sorted(gates)},
        "grader_sha256": sha(Path(__file__).read_bytes()),
        "baseline_launcher_sha256": sha((output / "baseline.py").read_bytes()),
        "runtime_sha256": {name: sha((output / name).read_bytes()) for name in TASK_FILES},
    }
    write(output / "policy.json", policy)
    return policy


def load_prepared(root: Path) -> tuple[dict, list[dict], str]:
    root = Path(root)
    policy = read(root / "policy.json")
    if (
        policy["grader_sha256"] != sha(Path(__file__).read_bytes())
        or policy["baseline_launcher_sha256"] != sha((root / "baseline.py").read_bytes())
    ):
        raise ValueError("Prepared grader or baseline launcher changed")
    for name, key in (("task.json", "task_sha256"), ("workload.jsonl", "workload_sha256")):
        if sha((root / name).read_bytes()) != policy[key]:
            raise ValueError("Prepared evaluation bytes changed")
    for name in TASK_FILES:
        if policy["runtime_sha256"][name] != sha((root / name).read_bytes()):
            raise ValueError("Prepared task runtime changed: " + name)
    workload = [
        json.loads(line)
        for line in (root / "workload.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return policy, workload, sha((root / "policy.json").read_bytes())


def _remaining(deadline: float) -> float:
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise TimeoutError("Request deadline exceeded")
    return remaining


class _DeadlineReader(io.RawIOBase):
    """Bound every socket read, including partial headers, SSE lines, and HTTP chunks."""

    def __init__(self, raw, sock, deadline: float):
        self.raw, self.sock, self.deadline = raw, sock, deadline

    def readable(self) -> bool:
        return True

    def readinto(self, buffer):
        self.sock.settimeout(_remaining(self.deadline))
        count = self.raw.readinto(buffer)
        _remaining(self.deadline)
        return count

    def close(self) -> None:
        try:
            self.raw.close()
        finally:
            super().close()


class _DeadlineHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    """Keep urllib routing and TLS verification; wrap the HTTP response stream."""

    def __init__(self, deadline: float):
        urllib.request.HTTPSHandler.__init__(self)
        self.deadline = deadline

    def do_open(self, connection_type, request, **kwargs):
        def response(sock, **options):
            result = http.client.HTTPResponse(sock, **options)
            result.fp = io.BufferedReader(
                _DeadlineReader(result.fp.detach(), sock, self.deadline)
            )
            return result

        def connection(host, **options):
            result = connection_type(host, **options)
            result.response_class = response
            return result

        request.timeout = _remaining(self.deadline)
        return super().do_open(connection, request, **kwargs)


def _derive_seed(seed: int, request_id: str, trial_nonce: str) -> int:
    digest = hashlib.sha256(f"{seed}:{request_id}:{trial_nonce}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _prefix_header(prefix_nonce: str, rng: random.Random) -> str:
    words = " ".join(rng.choice(_NONCE_WORDS) for _ in range(24))
    tag = f"{rng.getrandbits(64):016x}-{rng.getrandbits(64):016x}"
    return (
        f"PREFIX_NONCE::{prefix_nonce}\n"
        f"UNIQUE_TRACE_HEADER::{tag}::{words}\n"
        "The following archive contains independent telemetry records. "
        "Read carefully and answer the final question accurately.\n\n"
    )


def _filler_paragraph(language: str, index: int, rng: random.Random) -> str:
    checksum = f"{rng.getrandbits(32):08x}"
    epoch = 10000 + index
    metric = round(0.85 + rng.random() * 0.14, 4)
    if language == "zh":
        sector = _ZH_SECTORS[rng.randrange(len(_ZH_SECTORS))]
        event = _ZH_EVENTS[rng.randrange(len(_ZH_EVENTS))]
        return (
            f"条目-{index:05d} | 纪元={epoch} | 分区={sector} | 指标={metric:.4f} | "
            f"摘要={checksum}：{event}。\n"
        )
    sector = _EN_SECTORS[rng.randrange(len(_EN_SECTORS))]
    event = _EN_EVENTS[rng.randrange(len(_EN_EVENTS))]
    return (
        f"Entry-{index:05d} | epoch={epoch} | sector={sector} | score={metric:.4f} | "
        f"digest={checksum}: {event}.\n"
    )


def _needle_paragraph(row: dict) -> str:
    if row["language"] == "zh":
        return (
            f"[核验归档记录] 参考键 {row['needle_key']} 对应的确认码为 "
            f"{row['needle_value']}。请原样保留该确认码。\n"
        )
    return (
        f"[VERIFIED ARCHIVE RECORD] Reference key {row['needle_key']} is bound to "
        f"confirmation code {row['needle_value']}. Retain this exact code verbatim.\n"
    )


def _question_footer(row: dict) -> str:
    if row["language"] == "zh":
        return (
            f"\n问题：请严格根据上面的归档记录，回答参考键 {row['needle_key']} "
            "对应的准确确认码是什么？请用简短的一句话回答并原样给出该确认码。"
        )
    return (
        f"\nQuestion: Based strictly on the archive above, what is the exact confirmation "
        f"code bound to reference key {row['needle_key']}? Reply with one short sentence "
        "containing the exact confirmation code."
    )


def _render_user_prompt(
    row: dict,
    *,
    prefix_nonce: str,
    request_id: str,
    trial_nonce: str,
    paragraph_count: int,
) -> tuple[str, int]:
    rng = random.Random(_derive_seed(int(row["seed"]), request_id, trial_nonce))
    header = _prefix_header(prefix_nonce, rng)
    needle_idx = max(
        1,
        min(paragraph_count - 2, int(round(paragraph_count * float(row["needle_depth_fraction"])))),
    )
    parts = [header]
    needle_text = _needle_paragraph(row)
    for i in range(paragraph_count):
        if i == needle_idx:
            parts.append(needle_text)
        else:
            parts.append(_filler_paragraph(row["language"], i, rng))
    parts.append(_question_footer(row))
    return "".join(parts), needle_idx


def build_calibrated_prompt(
    row: dict,
    *,
    request_id: str,
    trial_nonce: str,
    target_tokens: int,
    tolerance: int,
    count_tokens_fn,
) -> tuple[list[dict], dict]:
    """Construct a deterministic prompt calibrated to target_tokens with unique leading nonce."""
    prefix_nonce = f"{request_id}:{row['prefix_salt']}:{trial_nonce}"
    enable_thinking = bool(row.get("enable_thinking", False))

    probe_count = 32
    probe_text, _ = _render_user_prompt(
        row,
        prefix_nonce=prefix_nonce,
        request_id=request_id,
        trial_nonce=trial_nonce,
        paragraph_count=probe_count,
    )
    probe_tokens = count_tokens_fn([{"role": "user", "content": probe_text}], enable_thinking)
    small_text, _ = _render_user_prompt(
        row,
        prefix_nonce=prefix_nonce,
        request_id=request_id,
        trial_nonce=trial_nonce,
        paragraph_count=4,
    )
    small_tokens = count_tokens_fn([{"role": "user", "content": small_text}], enable_thinking)
    tokens_per_para = max(1.0, (probe_tokens - small_tokens) / float(probe_count - 4))
    overhead = max(0.0, small_tokens - 4.0 * tokens_per_para)

    count = max(4, int(round((target_tokens - overhead) / tokens_per_para)))
    best_messages = None
    best_tokens = None
    best_count = count
    best_needle_idx = 1

    for _ in range(8):
        text, needle_idx = _render_user_prompt(
            row,
            prefix_nonce=prefix_nonce,
            request_id=request_id,
            trial_nonce=trial_nonce,
            paragraph_count=count,
        )
        messages = [{"role": "user", "content": text}]
        actual = int(count_tokens_fn(messages, enable_thinking))
        if best_tokens is None or abs(actual - target_tokens) < abs(best_tokens - target_tokens):
            best_messages = messages
            best_tokens = actual
            best_count = count
            best_needle_idx = needle_idx
        diff = target_tokens - actual
        if abs(diff) <= max(16, min(64, tolerance // 4 if tolerance >= 4 else tolerance)):
            break
        step = int(round(diff / tokens_per_para))
        if step == 0:
            step = 1 if diff > 0 else -1
        next_count = max(4, count + step)
        if next_count == count:
            break
        tokens_per_para = max(1.0, (actual - overhead) / float(count))
        count = next_count

    assert best_messages is not None and best_tokens is not None
    if abs(best_tokens - target_tokens) > tolerance:
        raise ValueError(
            f"Calibrated prompt length {best_tokens} outside target "
            f"{target_tokens} +/- {tolerance}"
        )

    user_text = best_messages[0]["content"]
    meta = {
        "prefix_nonce": prefix_nonce,
        "prompt_head_preview": user_text[:160],
        "prompt_head_sha256": sha(user_text[:256].encode("utf-8")),
        "prompt_chars": len(user_text),
        "local_prompt_tokens": best_tokens,
        "paragraph_count": best_count,
        "needle_paragraph_index": best_needle_idx,
    }
    return best_messages, meta


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    if host.lower().removesuffix(".") == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


def _opener_for_url(url: str, deadline: float) -> urllib.request.OpenerDirector:
    handlers: list[urllib.request.BaseHandler] = []
    if _is_loopback_host(urllib.parse.urlsplit(url).hostname):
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
        def count_whitespace(messages: list[dict], enable_thinking: bool) -> int:
            del enable_thinking
            text = " ".join(m["content"] for m in messages)
            return len(text.split()) + 16

        return count_whitespace

    if mode == "hf":
        if tokenizer_path is None or not tokenizer_path.is_dir():
            raise ValueError("--tokenizer-path local directory is required for tokenizer_mode=hf")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_path.resolve()),
            trust_remote_code=True,
            local_files_only=True,
        )

        def count_hf(messages: list[dict], enable_thinking: bool) -> int:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            return len(tokenizer.encode(rendered, add_special_tokens=False))

        return count_hf

    if mode == "server":
        parsed = urllib.parse.urlsplit(endpoint)
        tokenize_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "/tokenize", "", ""))

        def count_server(messages: list[dict], enable_thinking: bool) -> int:
            deadline = time.perf_counter() + min(timeout, 60.0)
            payload = {
                "model": model,
                "messages": messages,
                "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
            req = urllib.request.Request(
                tokenize_url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            opener = _opener_for_url(tokenize_url, deadline)
            with opener.open(req, timeout=_remaining(deadline)) as resp:
                if resp.status != 200:
                    raise ValueError(f"/tokenize returned status {resp.status}")
                body = json.loads(resp.read().decode("utf-8"))
            count = body.get("count")
            if type(count) is not int or count <= 0:
                raise ValueError("Invalid /tokenize count response")
            return count

        return count_server

    raise ValueError(f"Unsupported tokenizer mode: {mode!r}")


def _matches_needle(code: str, text: str) -> bool:
    """Match a complete ASCII code even when adjacent Chinese text has no spaces."""
    pattern = rf"(?<![A-Za-z0-9_-]){re.escape(code)}(?![A-Za-z0-9_-])"
    return re.search(pattern, text) is not None


def _extract_cached_tokens(usage: dict) -> int:
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict) or "cached_tokens" not in details:
        raise ValueError(
            "Missing usage.prompt_tokens_details.cached_tokens "
            "(launch vllm serve with --enable-prompt-tokens-details)"
        )
    value = details["cached_tokens"]
    if type(value) is not int or value < 0:
        raise ValueError("Invalid usage.prompt_tokens_details.cached_tokens")
    return value


def _check_completion_limit(count: int, limit: int, request_id: str) -> None:
    if count > limit:
        raise ValueError(
            f"usage.completion_tokens={count} exceeds max_tokens={limit} for {request_id}"
        )


def _request(
    endpoint: str,
    payload: dict,
    *,
    output: Path,
    request_id: str,
    case_row: dict,
    phase: str,
    prompt_meta: dict,
    policy: dict,
    timeout: float,
) -> dict:
    """Execute one OpenAI-compatible SSE streaming request with perf_counter_ns timing."""
    canonical_payload = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    record: dict = {
        "id": request_id,
        "case_id": case_row["id"],
        "phase": phase,
        "language": case_row["language"],
        "needle_position": case_row["needle_position"],
        "needle_depth_fraction": case_row["needle_depth_fraction"],
        "needle_key": case_row["needle_key"],
        "needle_value": case_row["needle_value"],
        "payload_sha256": sha(canonical_payload),
        **prompt_meta,
        "success": False,
        "finish_reason": None,
        "ttft_ms": None,
        "tpot_ms": None,
        "chunk_itl_median_ms": None,
        "e2e_ms": None,
        "dispatch_ns": None,
        "first_token_ns": None,
        "last_token_ns": None,
        "chunk_count": 0,
        "usage": None,
        "cached_tokens": None,
        "needle_matched": False,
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
                if saw_done:
                    raise ValueError("SSE data received after [DONE]")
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
        record["chunk_count"] = len(token_timestamps_ns)
        record["e2e_ms"] = (end_ns - dispatch_ns) / 1e6

        if not saw_done:
            raise ValueError("Missing terminal SSE [DONE] sentinel")
        if record["first_token_ns"] is None or record["last_token_ns"] is None:
            raise ValueError("No non-empty token delta received")
        if phase == "profile":
            if (payload["max_tokens"] != 1 or record["finish_reason"] not in ("length", "stop")
                    or len(token_timestamps_ns) != 1):
                raise ValueError("Expected one token in the diagnostic stream")
        elif record["finish_reason"] != "stop":
            raise ValueError(f"Expected finish_reason='stop', got {record['finish_reason']!r}")
        if not output_text.strip():
            raise ValueError("Decoded content output is empty")
        if not isinstance(usage, dict):
            raise ValueError("Missing usage object in SSE stream (include_usage=true required)")

        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if type(prompt_tokens) is not int or prompt_tokens <= 0:
            raise ValueError("Invalid usage.prompt_tokens")
        if type(completion_tokens) is not int or completion_tokens <= 0:
            raise ValueError("Invalid usage.completion_tokens")
        _check_completion_limit(
            completion_tokens, 1 if phase == "profile" else case_row["max_tokens"], request_id
        )

        cached_tokens = _extract_cached_tokens(usage)
        record["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": usage.get("total_tokens", prompt_tokens + completion_tokens),
        }
        record["cached_tokens"] = cached_tokens

        target = policy["target_prompt_tokens"]
        tol = policy["prompt_token_tolerance"]
        if abs(prompt_tokens - target) > tol:
            raise ValueError(
                f"usage.prompt_tokens={prompt_tokens} outside {target} +/- {tol}"
            )
        if abs(prompt_tokens - prompt_meta["local_prompt_tokens"]) > tol:
            raise ValueError(
                f"Server prompt_tokens={prompt_tokens} diverged from local "
                f"{prompt_meta['local_prompt_tokens']}"
            )
        if cached_tokens > policy["max_cached_prefix_tokens"]:
            raise ValueError(
                f"Prefix cache hit detected: cached_tokens={cached_tokens} > "
                f"{policy['max_cached_prefix_tokens']}"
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
        else:
            record["chunk_itl_median_ms"] = 0.0

        if phase != "profile":
            record["needle_matched"] = _matches_needle(case_row["needle_value"], output_text)
        record["success"] = True
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as error:
        end_ns = time.perf_counter_ns()
        if record["e2e_ms"] is None:
            record["e2e_ms"] = (end_ns - dispatch_ns) / 1e6
        record["error"] = type(error).__name__
        record["error_detail"] = str(error)[:240]

    write(output / (request_id + ".json"), record)
    return record


def summarize(records: list[dict], wall_seconds: float) -> dict | None:
    if not records or not positive(wall_seconds) or not all(r["success"] for r in records):
        return None
    ttfts = [float(r["ttft_ms"]) for r in records]
    tpots = [float(r["tpot_ms"]) for r in records]
    itls = [float(r["chunk_itl_median_ms"]) for r in records]
    e2es = [float(r["e2e_ms"]) for r in records]
    matched = sum(1 for r in records if r["needle_matched"])
    prompt_counts = [int(r["usage"]["prompt_tokens"]) for r in records]
    cached_values = [int(r["cached_tokens"]) for r in records]
    return {
        "ttft_median_ms": statistics.median(ttfts),
        "ttft_mean_ms": statistics.mean(ttfts),
        "ttft_p95_ms": percentile(ttfts, 95.0),
        "tpot_median_ms": statistics.median(tpots),
        "chunk_itl_median_ms": statistics.median(itls),
        "e2e_median_ms": statistics.median(e2es),
        "needle_matched_count": matched,
        "request_count": len(records),
        "needle_recall": matched / len(records),
        "prompt_tokens_min": min(prompt_counts),
        "prompt_tokens_max": max(prompt_counts),
        "cached_tokens_max": max(cached_values),
    }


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


def _validate_readiness_record(
    record: object,
    *,
    expected_model: str,
    expected_port: int | None = None,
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
    if parsed.path != "/v1/models" or port is None:
        raise ValueError("Readiness record models_url must target /v1/models with a valid port")
    if expected_port is not None and port != expected_port:
        raise ValueError("Readiness record port does not match service identity bind_port")
    max_len = record.get("reported_max_model_len")
    if max_len is not None and (type(max_len) is not int or max_len < 128):
        raise ValueError("Invalid reported_max_model_len in readiness record")
    return {
        "models_url": models_url,
        "http_status": 200,
        "served_model_id": expected_model,
        "reported_max_model_len": max_len,
        "models_response_sha256": digest,
    }


def _session_attestation_digest(
    launch_session_id: str, launch_pid: int, bind_port: int, challenge: str
) -> str:
    return sha(f"{launch_session_id}:{launch_pid}:{bind_port}:{challenge}".encode("utf-8"))


def _validate_session_attestation(
    record: object,
    *,
    expected_session_id: str | None = None,
    expected_pid: int | None = None,
    expected_port: int | None = None,
    expected_challenge: str | None = None,
    not_before_utc: str | None = None,
) -> dict:
    if not isinstance(record, dict):
        raise ValueError("Missing live launch session attestation record")
    if record.get("child_alive") is not True:
        raise ValueError("Launch session attestation reports child process is not alive")
    session_id = record.get("launch_session_id")
    if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
        raise ValueError("Session attestation missing valid launch_session_id")
    launch_pid = record.get("launch_pid")
    bind_port = record.get("bind_port")
    if (
        type(launch_pid) is not int
        or launch_pid <= 0
        or type(bind_port) is not int
        or not 1 <= bind_port <= 65535
    ):
        raise ValueError("Session attestation missing valid launch_pid / bind_port")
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
    expected_digest = _session_attestation_digest(session_id, launch_pid, bind_port, challenge)
    if digest != expected_digest:
        raise ValueError("Session attestation digest mismatch")
    if expected_session_id is not None and session_id != expected_session_id:
        raise ValueError("Session attestation launch_session_id does not match service identity")
    if expected_pid is not None and launch_pid != expected_pid:
        raise ValueError("Session attestation launch_pid does not match service identity")
    if expected_port is not None and bind_port != expected_port:
        raise ValueError("Session attestation bind_port does not match service identity")
    if expected_challenge is not None and challenge != expected_challenge:
        raise ValueError("Session attestation challenge mismatch")
    if not_before_utc is not None and observed_utc < not_before_utc:
        raise ValueError("Session attestation predates launch readiness or prior probe")
    return {
        "launch_session_id": session_id,
        "launch_pid": launch_pid,
        "bind_host": str(record.get("bind_host", "")),
        "bind_port": bind_port,
        "child_alive": True,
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
            "Live launch session attestation unreachable; service may have exited or restarted"
        ) from error
    payload = json.loads(raw.decode("utf-8"))
    return _validate_session_attestation(
        payload,
        expected_session_id=verified_ident["launch_session_id"],
        expected_pid=verified_ident["launch_pid"],
        expected_port=verified_ident["bind_port"],
        expected_challenge=challenge,
        not_before_utc=not_before_utc or verified_ident["ready_at_utc"],
    )


def _probe_models_endpoint(endpoint: str, expected_model: str, timeout: float) -> dict:
    parsed = urllib.parse.urlsplit(endpoint)
    models_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "/v1/models", "", ""))
    deadline = time.perf_counter() + min(timeout, 30.0)
    req = urllib.request.Request(models_url, headers={"Accept": "application/json"})
    opener = _opener_for_url(models_url, deadline)
    with opener.open(req, timeout=_remaining(deadline)) as resp:
        if resp.status != 200:
            raise ValueError(f"/v1/models returned HTTP {resp.status}")
        raw = resp.read()
    payload = json.loads(raw.decode("utf-8"))
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError("Invalid /v1/models payload")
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
    max_requests: int | None = None,
    profile_capture=None,
) -> dict:
    """Collect cold-prefill 128K SSE timing and Needle recall from a caller-managed service."""
    if not positive(timeout):
        raise ValueError("Request timeout must be positive and finite")
    if max_requests is not None and (type(max_requests) is not int or max_requests < 1):
        raise ValueError("max_requests must be a positive integer")
    policy, workload, policy_hash = load_prepared(prepared)
    selected_workload = workload[:max_requests] if max_requests is not None else workload
    if max(policy["concurrencies"]) > len(selected_workload):
        raise ValueError("Concurrency exceeds selected request count")

    task_spec = read(Path(prepared) / "task.json")
    profile_spec = task_spec["hardware_profiles"][policy["profile"]]
    verified_ident = _verify_identity(Path(service_identity), policy, profile_spec, model)

    parsed_endpoint = urllib.parse.urlsplit(endpoint)
    ep_port = _endpoint_port(parsed_endpoint)
    if ep_port != verified_ident["bind_port"] or not _hosts_compatible(
        parsed_endpoint.hostname, verified_ident["bind_host"]
    ):
        raise ValueError("Collection endpoint host/port does not match live service identity")
    session_before = _attest_live_session(verified_ident, timeout=timeout)
    endpoint_readiness = _probe_models_endpoint(endpoint, model, timeout)
    launch_max_len = verified_ident["readiness"]["reported_max_model_len"]
    if (
        launch_max_len is not None
        and endpoint_readiness["reported_max_model_len"] != launch_max_len
    ):
        raise ValueError("Live /v1/models max_model_len does not match launch readiness receipt")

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
        "service_identity_sha256": verified_ident["identity_sha256"],
        "endpoint_readiness": endpoint_readiness,
        "session_continuity": {"before": session_before, "after": None},
        "profile": policy["profile"],
        "tokenizer_mode": policy["tokenizer_mode"],
        "model": model,
        "trial_nonce": nonce,
        "selected_request_count": len(selected_workload),
        "cohorts": [],
        "status": "running",
    }

    def build_payload(row: dict, request_id: str) -> tuple[dict, dict]:
        messages, meta = build_calibrated_prompt(
            row,
            request_id=request_id,
            trial_nonce=nonce,
            target_tokens=policy["target_prompt_tokens"],
            tolerance=policy["prompt_token_tolerance"],
            count_tokens_fn=counter,
        )
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": row["temperature"],
            "top_p": 1.0,
            "max_tokens": row["max_tokens"],
            "seed": row["seed"],
            "chat_template_kwargs": {"enable_thinking": bool(row.get("enable_thinking", False))},
        }
        return payload, meta

    if profile_capture is not None:
        # Prepare the normal calibrated prompt before arming either worker.
        # This diagnostic never produces a trial or any quality / TPOT score.
        row = selected_workload[0]
        payload, meta = build_payload(row, "c1-r0")
        payload["max_tokens"] = 1
        with profile_capture:
            sample = _request(
                endpoint, payload, output=output, request_id="profile", case_row=row,
                phase="profile", prompt_meta=meta, policy=policy, timeout=timeout,
            )
        after = _attest_live_session(
            verified_ident, timeout=timeout, not_before_utc=session_before["observed_utc"],
        )
        if after["challenge"] == session_before["challenge"]:
            raise ValueError("Duplicate profile session challenge")
        return {"status": "profiled" if sample["success"] else "request_failure"}

    write(output / "result.json", document)
    for concurrency in policy["concurrencies"]:
        cohort: dict = {"concurrency": concurrency, "warmups": [], "requests": []}
        document["cohorts"].append(cohort)
        for index in range(policy["warmups"]):
            row = selected_workload[index % len(selected_workload)]
            request_id = f"c{concurrency}-w{index}"
            payload, meta = build_payload(row, request_id)
            rec = _request(
                endpoint,
                payload,
                output=output,
                request_id=request_id,
                case_row=row,
                phase="warmup",
                prompt_meta=meta,
                policy=policy,
                timeout=timeout,
            )
            cohort["warmups"].append(rec)
            if not rec["success"]:
                document["status"] = "request_failure"
                write(output / "result.json", document)
                return document

        prepared_requests = []
        for index, row in enumerate(selected_workload):
            request_id = f"c{concurrency}-r{index}"
            payload, meta = build_payload(row, request_id)
            prepared_requests.append((request_id, row, payload, meta))

        started = time.perf_counter()
        if concurrency == 1:
            cohort["requests"] = [
                _request(
                    endpoint,
                    payload,
                    output=output,
                    request_id=request_id,
                    case_row=row,
                    phase="measured",
                    prompt_meta=meta,
                    policy=policy,
                    timeout=timeout,
                )
                for request_id, row, payload, meta in prepared_requests
            ]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [
                    pool.submit(
                        _request,
                        endpoint,
                        payload,
                        output=output,
                        request_id=request_id,
                        case_row=row,
                        phase="measured",
                        prompt_meta=meta,
                        policy=policy,
                        timeout=timeout,
                    )
                    for request_id, row, payload, meta in prepared_requests
                ]
                cohort["requests"] = [future.result() for future in futures]
        cohort["wall_seconds"] = time.perf_counter() - started
        cohort["metrics"] = summarize(cohort["requests"], cohort["wall_seconds"])
        write(output / "result.json", document)
        if cohort["metrics"] is None:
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


def _verify_trial(directory: Path, policy: dict, workload: list[dict], policy_hash: str) -> dict:
    root = Path(directory)
    document = read(root / "result.json")
    if (
        document.get("policy_sha256") != policy_hash
        or document.get("status") != "collected"
        or document.get("profile") != policy["profile"]
        or document.get("tokenizer_mode") != policy["tokenizer_mode"]
    ):
        raise ValueError("Trial is incomplete or belongs to another prepared evaluation")
    if document.get("selected_request_count") != len(workload):
        raise ValueError("Partial workload trial cannot be used for full assessment")
    if [c["concurrency"] for c in document["cohorts"]] != policy["concurrencies"]:
        raise ValueError("Missing, reordered, or duplicated concurrency cohort")

    trial_nonce = document.get("trial_nonce")
    if not isinstance(trial_nonce, str) or not trial_nonce.strip():
        raise ValueError("Missing trial_nonce")
    identity_digest = document.get("service_identity_sha256")
    if not isinstance(identity_digest, str) or not _HEX64_RE.fullmatch(identity_digest):
        raise ValueError("Missing or invalid service_identity_sha256")
    _validate_readiness_record(
        document.get("endpoint_readiness"),
        expected_model=str(document.get("model", "")),
    )
    continuity = document.get("session_continuity")
    if not isinstance(continuity, dict):
        raise ValueError("Missing session_continuity evidence")
    before_att = _validate_session_attestation(continuity.get("before"))
    after_att = _validate_session_attestation(
        continuity.get("after"),
        expected_session_id=before_att["launch_session_id"],
        expected_pid=before_att["launch_pid"],
        expected_port=before_att["bind_port"],
        not_before_utc=before_att["observed_utc"],
    )
    if after_att["challenge"] == before_att["challenge"]:
        raise ValueError("session_continuity before/after challenges must be distinct")

    seen_nonces: set[str] = set()
    seen_head_hashes: set[str] = set()
    target = policy["target_prompt_tokens"]
    tol = policy["prompt_token_tolerance"]
    max_cached = policy["max_cached_prefix_tokens"]

    for cohort in document["cohorts"]:
        concurrency = cohort["concurrency"]
        for phase_key, phase_name, count, marker in (
            ("warmups", "warmup", policy["warmups"], "w"),
            ("requests", "measured", len(workload), "r"),
        ):
            rows = cohort[phase_key]
            expected_ids = [f"c{concurrency}-{marker}{i}" for i in range(count)]
            if [r["id"] for r in rows] != expected_ids:
                raise ValueError("Missing, duplicated, or reordered request")
            for index, row in enumerate(rows):
                spec = workload[index % len(workload)]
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
                    or row["prefix_nonce"] != expected_nonce
                ):
                    raise ValueError(f"Failed request or tampered case binding: {row['id']}")
                if (
                    row["prefix_nonce"] in seen_nonces
                    or row["prompt_head_sha256"] in seen_head_hashes
                    or not str(row["prompt_head_preview"]).startswith(
                        f"PREFIX_NONCE::{expected_nonce}\n"
                    )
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
                _check_completion_limit(usage["completion_tokens"], spec["max_tokens"], row["id"])
                prompt_tokens = usage["prompt_tokens"]
                local_tokens = row["local_prompt_tokens"]
                if (
                    type(local_tokens) is not int
                    or abs(prompt_tokens - target) > tol
                    or abs(local_tokens - target) > tol
                    or abs(prompt_tokens - local_tokens) > tol
                ):
                    raise ValueError(f"Prompt token length out of bounds: {row['id']}")

                cached = row.get("cached_tokens")
                if type(cached) is not int or cached < 0 or cached > max_cached:
                    raise ValueError(f"Missing or out-of-bounds cached_tokens: {row['id']}")

                output_text = row["output_text"]
                if (
                    not isinstance(output_text, str)
                    or not output_text.strip()
                    or sha(output_text.encode("utf-8")) != row["output_sha256"]
                    or row["finish_reason"] != "stop"
                ):
                    raise ValueError(f"Invalid output or finish_reason: {row['id']}")

                recomputed_needle = _matches_needle(spec["needle_value"], output_text)
                if row["needle_matched"] is not recomputed_needle:
                    raise ValueError(f"Inconsistent needle_matched flag: {row['id']}")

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
                    ((last_ns - first_ns) / 1e6) / (usage["completion_tokens"] - 1)
                    if usage["completion_tokens"] > 1
                    else 0.0
                )
                if abs(expected_tpot - row["tpot_ms"]) > 1e-6:
                    raise ValueError(f"TPOT arithmetic mismatch: {row['id']}")

        if (
            not positive(cohort["wall_seconds"])
            or summarize(cohort["requests"], cohort["wall_seconds"]) != cohort["metrics"]
        ):
            raise ValueError("Cohort metrics do not match retained requests")
    return document


def _aggregate_arm(documents: list[dict]) -> dict[int, dict]:
    by_conc: dict[int, list[dict]] = {}
    for doc in documents:
        for cohort in doc["cohorts"]:
            by_conc.setdefault(cohort["concurrency"], []).extend(cohort["requests"])
    aggregated: dict[int, dict] = {}
    for conc, rows in sorted(by_conc.items()):
        ttfts = [float(r["ttft_ms"]) for r in rows]
        tpots = [float(r["tpot_ms"]) for r in rows]
        itls = [float(r["chunk_itl_median_ms"]) for r in rows]
        e2es = [float(r["e2e_ms"]) for r in rows]
        matched = sum(1 for r in rows if r["needle_matched"])
        prompts = [int(r["usage"]["prompt_tokens"]) for r in rows]
        cached = [int(r["cached_tokens"]) for r in rows]
        aggregated[conc] = {
            "trial_count": len(documents),
            "request_count": len(rows),
            "ttft_median_ms": statistics.median(ttfts),
            "ttft_mean_ms": statistics.mean(ttfts),
            "ttft_p95_ms": percentile(ttfts, 95.0),
            "tpot_median_ms": statistics.median(tpots),
            "chunk_itl_median_ms": statistics.median(itls),
            "e2e_median_ms": statistics.median(e2es),
            "needle_matched_count": matched,
            "needle_recall": matched / len(rows),
            "prompt_tokens_min": min(prompts),
            "prompt_tokens_max": max(prompts),
            "cached_tokens_max": max(cached),
        }
    return aggregated


def _parity_env(env_overrides: object) -> dict[str, str]:
    if not isinstance(env_overrides, dict):
        raise ValueError("Service identity missing env_overrides")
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
    launch_pid = ident.get("launch_pid")
    if type(launch_pid) is not int or launch_pid <= 0:
        raise ValueError("Service identity missing positive live launch_pid")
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
    bind_port = ident.get("bind_port")
    if (
        not isinstance(bind_host, str)
        or not bind_host.strip()
        or type(bind_port) is not int
        or not 1 <= bind_port <= 65535
    ):
        raise ValueError("Service identity missing valid bind_host / bind_port")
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
    readiness = _validate_readiness_record(
        ident.get("readiness"),
        expected_model=expected_model,
        expected_port=bind_port,
    )
    if (
        ident.get("task_sha256") != policy["task_sha256"]
        or ident.get("launcher_sha256") != policy["baseline_launcher_sha256"]
        or ident.get("profile") != policy["profile"]
    ):
        raise ValueError("Service identity does not match frozen prepared task/profile/launcher")
    if ident.get("served_model_name") != expected_model:
        raise ValueError("Service identity served_model_name does not match collected model")
    if ident.get("devices") != int(profile_spec["devices"]):
        raise ValueError("Service identity device count does not match frozen profile")
    if ident.get("image_digest") != policy["image_digest"]:
        raise ValueError("Service identity image_digest does not match frozen policy")
    allow_unverified = bool(policy.get("allow_unverified_profile", False))
    if bool(ident.get("allow_unverified_profile", False)) != allow_unverified:
        raise ValueError("Service identity allow_unverified_profile mismatches frozen policy")
    serve_args = ident.get("serve_args")
    if not isinstance(serve_args, list):
        raise ValueError("Service identity missing serve_args")
    if "--no-enable-prefix-caching" not in serve_args:
        raise ValueError("Service identity must explicitly disable prefix caching")
    for arg in serve_args:
        option = str(arg).partition("=")[0].replace("_", "-")
        if option.startswith("--enable") and "--enable-prefix-caching".startswith(option):
            raise ValueError("Service identity overrides disabled prefix caching")
    resolved_max_len = _resolve_final_max_model_len(serve_args)
    if (
        resolved_max_len is not None
        and readiness["reported_max_model_len"] is not None
        and readiness["reported_max_model_len"] != resolved_max_len
    ):
        raise ValueError(
            "Readiness reported_max_model_len does not match identity resolved_max_model_len"
        )
    verified_limit = profile_spec.get("verified_max_model_len")
    if (
        verified_limit is not None
        and resolved_max_len is not None
        and resolved_max_len > int(verified_limit)
        and not allow_unverified
    ):
        raise ValueError("Service identity serve_args exceeds verified max_model_len")
    source = ident.get("vllm_ascend_source")
    if (
        not isinstance(source, dict)
        or not isinstance(source.get("source_tree_sha256"), str)
        or not _HEX64_RE.fullmatch(source["source_tree_sha256"])
    ):
        raise ValueError("Service identity missing valid vllm_ascend_source digest")
    parity_env = _parity_env(ident.get("env_overrides"))
    return {
        "identity_sha256": sha(raw_bytes),
        "launch_mode": ident["launch_mode"],
        "launch_session_id": launch_session_id,
        "session_attestation_url": session_url,
        "launch_pid": launch_pid,
        "launch_started_utc": started_utc,
        "ready_at_utc": ready_utc,
        "bind_host": bind_host,
        "bind_port": bind_port,
        "readiness": readiness,
        "profile": ident["profile"],
        "devices": ident["devices"],
        "image_digest": ident["image_digest"],
        "resolved_max_model_len": resolved_max_len,
        "served_model_name": ident["served_model_name"],
        "model_source": ident.get("model_source"),
        "vllm_ascend_source": source,
        "model_assets": ident.get("model_assets"),
        "serve_args": serve_args,
        "env_overrides": ident["env_overrides"],
        "parity_env": parity_env,
    }


def _normalize_paths(value: Path | list[Path] | None) -> list[Path]:
    if value is None:
        return []
    return [Path(value)] if isinstance(value, (str, Path)) else [Path(p) for p in value]


def _exceeds_tpot_limit(value: float, limit: float) -> bool:
    # Multiplying by the allowed regression can round the inclusive limit down.
    return value > limit and not math.isclose(value, limit, rel_tol=1e-12)


def assess(
    prepared: Path,
    baseline: Path | list[Path],
    candidate: Path | list[Path],
    *,
    baseline_identity: Path | list[Path] | None = None,
    candidate_identity: Path | list[Path] | None = None,
) -> dict:
    """Assess retained cold-prefill 128K SSE trials offline without network or NPU access."""
    base_dirs = _normalize_paths(baseline)
    cand_dirs = _normalize_paths(candidate)
    base_ident_paths = _normalize_paths(baseline_identity)
    cand_ident_paths = _normalize_paths(candidate_identity)
    result: dict = {
        "scope": (
            "retained C1 128K cold-prefill SSE timing, prompt length, cache bound, "
            "and Needle recall"
        ),
        "verdict": "INCONCLUSIVE",
        "reasons": [],
        "speedup": None,
        "policy_sha256": None,
        "cases": [],
    }
    try:
        policy, workload, policy_hash = load_prepared(prepared)
        result["policy_sha256"] = policy_hash
        if not base_dirs or len(base_dirs) != len(cand_dirs):
            raise ValueError("Equal non-empty lists of baseline and candidate trials are required")
        if len(base_ident_paths) != len(base_dirs) or len(cand_ident_paths) != len(cand_dirs):
            raise ValueError(
                "One service identity file per baseline and candidate trial is required"
            )

        base_docs = [_verify_trial(d, policy, workload, policy_hash) for d in base_dirs]
        cand_docs = [_verify_trial(d, policy, workload, policy_hash) for d in cand_dirs]

        models = {d["model"] for d in base_docs + cand_docs}
        if len(models) != 1:
            raise ValueError("Served model identities differ across trials")
        all_nonces = [d["trial_nonce"] for d in base_docs + cand_docs]
        if len(set(all_nonces)) != len(all_nonces):
            raise ValueError("Duplicate trial_nonce across compared trials")

        task_spec = read(Path(prepared) / "task.json")
        profile_spec = task_spec["hardware_profiles"][policy["profile"]]
        single_model = next(iter(models))

        base_idents = [
            _verify_identity(p, policy, profile_spec, single_model) for p in base_ident_paths
        ]
        cand_idents = [
            _verify_identity(p, policy, profile_spec, single_model) for p in cand_ident_paths
        ]
        for idx, (doc, ident) in enumerate(zip(base_docs, base_idents)):
            if doc["service_identity_sha256"] != ident["identity_sha256"]:
                raise ValueError(f"Baseline trial {idx} does not match its launch identity")
            ep_ready = _validate_readiness_record(
                doc["endpoint_readiness"],
                expected_model=single_model,
                expected_port=ident["bind_port"],
            )
            if not _hosts_compatible(
                urllib.parse.urlsplit(ep_ready["models_url"]).hostname, ident["bind_host"]
            ):
                raise ValueError(
                    f"Baseline trial {idx} endpoint host mismatches launch identity bind_host"
                )
            before_att = _validate_session_attestation(
                doc["session_continuity"]["before"],
                expected_session_id=ident["launch_session_id"],
                expected_pid=ident["launch_pid"],
                expected_port=ident["bind_port"],
                not_before_utc=ident["ready_at_utc"],
            )
            _validate_session_attestation(
                doc["session_continuity"]["after"],
                expected_session_id=ident["launch_session_id"],
                expected_pid=ident["launch_pid"],
                expected_port=ident["bind_port"],
                not_before_utc=before_att["observed_utc"],
            )
            launch_max = ident["readiness"]["reported_max_model_len"]
            if launch_max is not None and ep_ready["reported_max_model_len"] != launch_max:
                raise ValueError(
                    f"Baseline trial {idx} endpoint max_model_len mismatches launch readiness"
                )
            src = ident["vllm_ascend_source"]
            if (
                src.get("git_head") != policy["baseline_vllm_ascend_commit"]
                or src.get("git_dirty") is not False
            ):
                raise ValueError(
                    f"Baseline trial {idx} does not match pinned clean baseline_vllm_ascend_commit"
                )
        for idx, (doc, ident) in enumerate(zip(cand_docs, cand_idents)):
            if doc["service_identity_sha256"] != ident["identity_sha256"]:
                raise ValueError(f"Candidate trial {idx} does not match its launch identity")
            ep_ready = _validate_readiness_record(
                doc["endpoint_readiness"],
                expected_model=single_model,
                expected_port=ident["bind_port"],
            )
            if not _hosts_compatible(
                urllib.parse.urlsplit(ep_ready["models_url"]).hostname, ident["bind_host"]
            ):
                raise ValueError(
                    f"Candidate trial {idx} endpoint host mismatches launch identity bind_host"
                )
            before_att = _validate_session_attestation(
                doc["session_continuity"]["before"],
                expected_session_id=ident["launch_session_id"],
                expected_pid=ident["launch_pid"],
                expected_port=ident["bind_port"],
                not_before_utc=ident["ready_at_utc"],
            )
            _validate_session_attestation(
                doc["session_continuity"]["after"],
                expected_session_id=ident["launch_session_id"],
                expected_pid=ident["launch_pid"],
                expected_port=ident["bind_port"],
                not_before_utc=before_att["observed_utc"],
            )
            launch_max = ident["readiness"]["reported_max_model_len"]
            if launch_max is not None and ep_ready["reported_max_model_len"] != launch_max:
                raise ValueError(
                    f"Candidate trial {idx} endpoint max_model_len mismatches launch readiness"
                )

        all_sessions = [i["launch_session_id"] for i in base_idents + cand_idents]
        if len(set(all_sessions)) != len(all_sessions):
            raise ValueError(
                "Duplicate launch_session_id across trials; each trial requires a fresh process"
            )

        if len({i["vllm_ascend_source"]["source_tree_sha256"] for i in base_idents}) != 1:
            raise ValueError("Baseline trials used differing vllm-ascend source trees")
        if len({i["vllm_ascend_source"]["source_tree_sha256"] for i in cand_idents}) != 1:
            raise ValueError("Candidate trials used differing vllm-ascend source trees")

        ref_args = base_idents[0]["serve_args"]
        ref_env = base_idents[0]["parity_env"]
        for ident in base_idents[1:] + cand_idents:
            if ident["serve_args"] != ref_args:
                raise ValueError("Baseline and candidate serve_args differ across launches")
            if ident["parity_env"] != ref_env:
                raise ValueError("Baseline and candidate env_overrides differ across launches")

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

        result["baseline_identities"] = [
            {k: v for k, v in ident.items() if k != "parity_env"} for ident in base_idents
        ]
        result["candidate_identities"] = [
            {k: v for k, v in ident.items() if k != "parity_env"} for ident in cand_idents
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

        base_agg = _aggregate_arm(base_docs)
        cand_agg = _aggregate_arm(cand_docs)
        gates = policy["gates"]

        for conc in policy["concurrencies"]:
            if base_agg[conc]["needle_recall"] < gates["min_needle_recall"]:
                raise ValueError(
                    f"Baseline failed Needle recall gate at concurrency {conc}: "
                    f"{base_agg[conc]['needle_recall']:.3f} < {gates['min_needle_recall']:.3f}"
                )
            if not positive(base_agg[conc]["tpot_median_ms"]):
                raise ValueError(
                    f"Baseline decode TPOT must be positive at concurrency {conc} "
                    "to evaluate the decode regression gate"
                )

        failed: list[str] = []
        for conc in policy["concurrencies"]:
            bm = base_agg[conc]
            cm = cand_agg[conc]
            speedup = bm["ttft_median_ms"] / cm["ttft_median_ms"]
            gain_pct = (1.0 - cm["ttft_median_ms"] / bm["ttft_median_ms"]) * 100.0
            result["cases"].append(
                {
                    "concurrency": conc,
                    "baseline": bm,
                    "candidate": cm,
                    "observed_speedup": speedup,
                    "ttft_improvement_pct": gain_pct,
                }
            )
            if cm["needle_recall"] < gates["min_needle_recall"]:
                failed.append(
                    f"Candidate Needle recall gate failed at concurrency {conc}: "
                    f"{cm['needle_recall']:.3f} < {gates['min_needle_recall']:.3f}"
                )
            # Cancellation near a speedup of 1 affects the gain in percentage points.
            # Apply the tolerance only to the target. Zero gain must still fail.
            minimum = gates["min_improvement_pct"]
            if gain_pct <= 0:
                failed.append(
                    f"TTFT gain gate failed at concurrency {conc}: "
                    f"TTFT did not improve (gain {gain_pct:.12g}%, minimum {minimum:.15g}%)"
                )
            elif gain_pct < minimum and not math.isclose(
                gain_pct, minimum, rel_tol=0.0, abs_tol=1e-12
            ):
                failed.append(
                    f"TTFT gain gate failed at concurrency {conc}: "
                    f"{gain_pct:.12g}% gain, {minimum:.15g}% required "
                    f"(short by {minimum - gain_pct:.3g} percentage points)"
                )
            tpot_limit = bm["tpot_median_ms"] * (1.0 + gates["max_tpot_regression_pct"] / 100.0)
            if not positive(cm["tpot_median_ms"]):
                failed.append(
                    f"Candidate decode TPOT must be positive at concurrency {conc} "
                    "to verify decode latency"
                )
            elif _exceeds_tpot_limit(cm["tpot_median_ms"], tpot_limit):
                failed.append(
                    f"Decode TPOT regression gate failed at concurrency {conc}: "
                    f"{cm['tpot_median_ms']:.12g} ms, limit {tpot_limit:.12g} ms "
                    f"(above the limit by {cm['tpot_median_ms'] - tpot_limit:.3g} ms)"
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


def _has_disallowed_patch_path(rel: str) -> bool:
    parts = Path(rel).parts
    if any(part == ".." or part.endswith(".egg-info") for part in parts):
        return True
    return rel.endswith(_PATCH_DISALLOWED_SUFFIXES)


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
            if not rel.startswith(_PATCH_ALLOWED_SCOPE) or _has_disallowed_patch_path(rel):
                raise _PatchScopeError(f"Patch modifies path outside {_PATCH_ALLOWED_SCOPE}: {rel}")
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
        if not rel.startswith(_PATCH_ALLOWED_SCOPE):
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
        exclude_path = engine / ".git" / "info" / "exclude"
        exclude_path.parent.mkdir(parents=True, exist_ok=True)
        existing = exclude_path.read_text(encoding="utf-8") if exclude_path.is_file() else ""
        prefix = "" if (not existing or existing.endswith("\n")) else "\n"
        lines = "".join(f"{_escape_gitignore_literal(rel)}\n" for rel in staged_rels)
        exclude_path.write_text(existing + prefix + lines, encoding="utf-8")
    digest = sha(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest, staged_rels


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


def _probe_host(bind_host: str) -> str:
    return "127.0.0.1" if bind_host in {"0.0.0.0", "::", ""} else bind_host


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def _pick_free_port(bind_host: str) -> int:
    probe = _probe_host(bind_host)
    family = socket.AF_INET6 if ":" in probe else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((probe, 0))
        return int(sock.getsockname()[1])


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
    timeout: float = 30.0,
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
        raise _CleanupFailureError(f"Failed to confirm cleanup of launcher process group {pgid}")
    if stray_serving:
        raise _CleanupFailureError(
            f"Serving process groups survived launcher exit: {stray_serving}"
        )
    rc = int(proc.returncode)
    if rc == CLEANUP_FAILURE_EXIT_CODE:
        raise _CleanupFailureError(
            "Launcher reported unconfirmed process-group cleanup "
            f"(exit {CLEANUP_FAILURE_EXIT_CODE})"
        )
    if require_zero_exit and rc != 0:
        raise _CleanupFailureError(
            f"Launcher exited without confirming orderly cleanup (exit {rc})"
        )
    return rc


def _require_baseline_profile(prepared: Path, policy: dict) -> dict:
    """Experimental profiles are for standalone bring-up only."""
    task_spec = read(Path(prepared) / "task.json")
    profile_spec = task_spec["hardware_profiles"][policy["profile"]]
    if policy.get("allow_unverified_profile") or profile_spec.get("status") != "default_profile":
        raise ValueError("Unverified hardware profile cannot serve as an iterative baseline")
    return profile_spec


def verify_baseline(prepared: Path, trial: Path, identity: Path) -> dict:
    """Verify one retained clean baseline trial and launch identity offline."""
    policy, workload, policy_hash = load_prepared(prepared)
    profile_spec = _require_baseline_profile(prepared, policy)

    doc = _verify_trial(Path(trial), policy, workload, policy_hash)
    ident = _verify_identity(Path(identity), policy, profile_spec, doc["model"])
    if doc["service_identity_sha256"] != ident["identity_sha256"]:
        raise ValueError("Baseline trial does not match its launch identity")
    ep_ready = _validate_readiness_record(
        doc["endpoint_readiness"],
        expected_model=doc["model"],
        expected_port=ident["bind_port"],
    )
    if not _hosts_compatible(
        urllib.parse.urlsplit(ep_ready["models_url"]).hostname, ident["bind_host"]
    ):
        raise ValueError("Baseline endpoint host mismatches launch identity bind_host")
    before_att = _validate_session_attestation(
        doc["session_continuity"]["before"],
        expected_session_id=ident["launch_session_id"],
        expected_pid=ident["launch_pid"],
        expected_port=ident["bind_port"],
        not_before_utc=ident["ready_at_utc"],
    )
    _validate_session_attestation(
        doc["session_continuity"]["after"],
        expected_session_id=ident["launch_session_id"],
        expected_pid=ident["launch_pid"],
        expected_port=ident["bind_port"],
        not_before_utc=before_att["observed_utc"],
    )
    launch_max = ident["readiness"]["reported_max_model_len"]
    if launch_max is not None and ep_ready["reported_max_model_len"] != launch_max:
        raise ValueError("Baseline endpoint max_model_len mismatches launch readiness")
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

    agg = _aggregate_arm([doc])
    gates = policy["gates"]
    for conc in policy["concurrencies"]:
        if agg[conc]["needle_recall"] < gates["min_needle_recall"]:
            raise ValueError(f"Baseline failed Needle recall gate at concurrency {conc}")
        if not positive(agg[conc]["tpot_median_ms"]):
            raise ValueError(f"Baseline decode TPOT must be positive at concurrency {conc}")

    return {
        "status": "verified",
        "task_id": policy["task_id"],
        "policy_sha256": policy_hash,
        "model": doc["model"],
        "resolved_max_model_len": ident.get("resolved_max_model_len"),
        "source_tree_sha256": src["source_tree_sha256"],
        "cases": {str(c): agg[c] for c in policy["concurrencies"]},
    }


def _iterative_quality_passed(assess_report: dict, policy: dict) -> bool:
    gates = policy["gates"]
    cases = assess_report.get("cases")
    if (
        assess_report.get("verdict") not in {"PASS", "FAIL"}
        or not isinstance(cases, list)
        or len(cases) != len(policy["concurrencies"])
    ):
        return False
    for case in cases:
        bm = case["baseline"]
        cm = case["candidate"]
        if cm["needle_recall"] < gates["min_needle_recall"]:
            return False
        tpot_limit = bm["tpot_median_ms"] * (1.0 + gates["max_tpot_regression_pct"] / 100.0)
        tpot = cm["tpot_median_ms"]
        if not positive(tpot) or _exceeds_tpot_limit(tpot, tpot_limit):
            return False
    return True


def _measure_box(
    box, prepared, repo, engine, model_path, output, *, tree, tokenizer_path,
    max_model_len, collect_timeout_seconds,
):
    """Run the same SSE collector and live PID challenge on a managed service."""
    policy, workload, _ = load_prepared(prepared)
    if policy["profile"] != "a2-box" or policy["max_cached_prefix_tokens"] != 0:
        raise ValueError("Box requires the non-eager a2-box zero prefix cache profile")
    commit = policy["baseline_vllm_ascend_commit"]
    launcher = runpy.run_path(str(prepared / "baseline.py"))
    reference = read(output / "baseline-identity.json")

    def prepare_parent(path):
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

    # The launcher validates full assets and derives the exact same engine arguments.
    # The inference proxy supplies its own loopback port after activation.
    host = "127.0.0.1"
    command, env, identity = launcher["build_launch_spec"](
        task_root=prepared, model_path=str(model_path), port=_pick_free_port(host), host=host,
        profile_name=policy["profile"], vllm_ascend_dir=engine, verify_mode="full",
        allow_remote_model=False, extra_serve_args=[], base_env=dict(os.environ),
        image_digest=policy["image_digest"], max_model_len=max_model_len,
    )
    if identity["serve_args"] != reference["serve_args"]:
        raise ValueError("Box serving arguments differ from the clean baseline")
    path = output / "candidate-identity.json"
    profiling = getattr(box, "profiling", False)
    requests = (len(workload) + policy["warmups"]) * len(policy["concurrencies"])
    with box.open(
        command=command, env=env, identity=identity, parent=prepare_parent,
        engine=engine, tree=tree, commit=commit, requests=1 if profiling else requests,
        service_failure=_ServiceFailure,
    ) as live:
        if live is None:
            if profiling:
                raise RuntimeError("Profile requires the managed service")
            return None
        proc = live["process"]
        url = live["endpoint"]
        endpoint = urllib.parse.urlsplit(url)
        if endpoint.hostname != host or not endpoint.port or endpoint.scheme != "http":
            raise ValueError("Expected a managed loopback inference endpoint")
        model = identity["served_model_name"]
        ready = launcher["probe_models_endpoint"](url + "/v1/models", model, timeout=10.0)
        if ready is None or proc.poll() is not None:
            raise _ServiceFailure("Box service left its verified inference window")
        session_id = secrets.token_hex(16)
        server, thread, attestation = launcher["_start_session_attestation_server"](
            bind_host=host, probe_host=host, bind_port=endpoint.port,
            launch_session_id=session_id, proc=proc,
        )
        try:
            identity.update(
                bind_port=endpoint.port, launch_session_id=session_id, launch_pid=proc.pid,
                session_attestation_url=attestation, launch_started_utc=live["started_utc"],
                ready_at_utc=launcher["_utc_now"](), readiness=ready, service_lifetime="box",
            )
            launcher["_write_json_atomic_new"](path, identity)
            collected = collect(
                prepared, output / "candidate", endpoint=url + "/v1/chat/completions",
                model=model, timeout=collect_timeout_seconds, service_identity=path,
                tokenizer_path=tokenizer_path or model_path,
                **({"profile_capture": live["profile_capture"]} if profiling else {}),
            )
            if collected.get("status") != ("profiled" if profiling else "collected"):
                if collected.get("status") == "request_failure":
                    raise _ServiceFailure("Candidate failed a managed request")
                raise RuntimeError("Managed collection did not complete")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)
    write(output / "box-receipt.json", live["receipt"])
    return path, None


def _measure_trial(
    prepared, engine, model_path, output, arm, scratch, *, ready_timeout_seconds,
    host="127.0.0.1", port=0, tokenizer_path=None, max_model_len=None,
    extra_serve_args=None, collect_timeout_seconds=600.0,
) -> tuple[Path, int]:
    policy, _, _ = load_prepared(prepared)
    task_spec = read(prepared / "task.json")
    profile_spec = task_spec["hardware_profiles"][policy["profile"]]

    chosen_port = _pick_free_port(host) if port == 0 else port
    identity = output / f"{arm}-identity.json"
    launch_cmd = [
        sys.executable,
        str((prepared / "baseline.py").resolve()),
        "--model-path",
        str(model_path),
        "--port",
        str(chosen_port),
        "--host",
        host,
        "--profile",
        str(policy["profile"]),
        "--image-digest",
        str(policy["image_digest"]),
        "--vllm-ascend-dir",
        str(engine),
        "--identity-output",
        str(identity),
        "--verify-assets",
        "full",
        "--ready-timeout-seconds",
        str(ready_timeout_seconds),
        "--watch-parent-stdin",
    ]
    if max_model_len is not None:
        launch_cmd.extend(["--max-model-len", str(max_model_len)])
    for extra in extra_serve_args or []:
        launch_cmd.append(f"--extra-serve-arg={extra}")
    popen_kwargs = {"start_new_session": True} if os.name == "posix" else {}
    vllm_cache = Path(scratch) / "vllm-cache"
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
                if identity.is_file():
                    try:
                        ready_ident = json.loads(identity.read_bytes())
                        break
                    except ValueError:
                        pass
                if proc.poll() is not None:
                    raise _ServiceFailure(
                        f"{arm} launcher exited before ready (rc={proc.returncode}); "
                        f"see {log_path}"
                    )
                elapsed = time.monotonic() - started
                time.sleep(0.1 if elapsed < 5.0 else 0.5)
            if ready_ident is None:
                raise TimeoutError("Timed out waiting for launch identity")
            if isinstance(ready_ident.get("launch_pid"), int):
                serving_pgids = (ready_ident["launch_pid"],)
            probe = _probe_host(host)
            endpoint = f"http://{_url_host(probe)}:{chosen_port}/v1/chat/completions"
            # A handled exception during startup cannot explain a later failed request.
            request_log_offset = os.fstat(log_stream.fileno()).st_size
            collected = collect(
                prepared,
                output / arm,
                endpoint=endpoint,
                model=profile_spec["served_model_name"],
                timeout=collect_timeout_seconds,
                service_identity=identity,
                tokenizer_path=tokenizer_path or model_path,
            )
            status = collected.get("status")
            if status != "collected":
                message = f"{arm} collection failed: {collected.get('error') or status}"
                if arm == "candidate" and status == "request_failure":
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
    return identity, launcher_rc


def measure_baseline(prepared: Path, repo: Path, model_path: Path, output: Path) -> dict:
    policy, _, _ = load_prepared(prepared)
    _require_baseline_profile(prepared, policy)
    repo = repo.resolve(strict=True)
    model_path = model_path.resolve(strict=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True, timeout=30)
    if head.strip() != policy["baseline_vllm_ascend_commit"]:
        raise ValueError("Unexpected vllm-ascend baseline revision")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, timeout=30):
        raise ValueError("A clean vllm-ascend baseline is required")
    with tempfile.TemporaryDirectory(prefix="qwen4-ttft-baseline-") as scratch:
        identity, _ = _measure_trial(
            prepared, repo, model_path, output, "baseline", scratch, ready_timeout_seconds=2400,
        )
    verified = verify_baseline(prepared, output / "baseline", identity)
    write(output / "verified.json", verified)
    return verified


def evaluate(
    *,
    candidate: Path,
    output: Path,
    prepared: Path,
    repo: Path,
    model_path: Path,
    reference_trial: Path,
    reference_identity: Path,
    host: str = "127.0.0.1",
    port: int = 0,
    tokenizer_path: Path | None = None,
    max_model_len: int | None = None,
    extra_serve_args: list[str] | None = None,
    ready_timeout_seconds: float = 1800.0,
    collect_timeout_seconds: float = 600.0,
) -> tuple[int, dict]:
    """Evaluate one encoded cumulative vllm_ascend patch against a frozen baseline."""
    prepared = Path(prepared).resolve(strict=True)
    repo = Path(repo).resolve(strict=True)
    model_path = Path(model_path).resolve(strict=True)
    reference_trial = Path(reference_trial).resolve(strict=True)
    reference_identity = Path(reference_identity).resolve(strict=True)
    candidate = Path(candidate).resolve(strict=True)
    output = Path(output).resolve()

    policy, _, _ = load_prepared(prepared)
    verify_baseline(prepared, reference_trial, reference_identity)

    output.mkdir(parents=True, exist_ok=False)
    baseline_bytes = (prepared / "baseline.py").read_bytes()

    def _reject(reason: str, message: str) -> tuple[int, dict]:
        payload = _candidate_failure_payload(candidate, reason)
        write(output / "result.json", payload)
        print(message, file=sys.stderr)
        return 2, payload

    try:
        patch = _read_patch_file(candidate, baseline_bytes=baseline_bytes)
    except ValueError as exc:
        return _reject("invalid_patch_encoding", str(exc))

    commit = policy["baseline_vllm_ascend_commit"]
    with tempfile.TemporaryDirectory(prefix="qwen4-ttft-eval-") as scratch:
        engine = Path(scratch) / "vllm-ascend"
        try:
            tree, status = _checkout_and_patch(repo, commit, patch, engine)
        except _PatchScopeError as exc:
            return _reject("patch_scope_violation", str(exc))
        except _PatchApplyError as exc:
            return _reject("patch_apply_failed", str(exc))
        except _PatchSyntaxError as exc:
            return _reject("patch_syntax_error", str(exc))

        staged_artifacts_sha, staged_rels = _stage_gitignored_build_artifacts(repo, engine)
        initial_ignored_rels = tuple(sorted(_discover_gitignored_build_files(engine).keys()))

        _copy_regular_tree(reference_trial, output / "baseline")
        shutil.copyfile(reference_identity, output / "baseline-identity.json")
        (output / "engine.patch").write_bytes(patch)

        box = globals().get("task_box")
        measured = None if box is None else _measure_box(
            box, prepared, repo, engine, model_path, output, tree=tree,
            tokenizer_path=tokenizer_path, max_model_len=max_model_len,
            collect_timeout_seconds=collect_timeout_seconds,
        )
        cand_identity_path, launcher_rc = measured or _measure_trial(
            prepared, engine, model_path, output, "candidate", scratch,
            host=host, port=port, tokenizer_path=tokenizer_path, max_model_len=max_model_len,
            extra_serve_args=extra_serve_args, ready_timeout_seconds=ready_timeout_seconds,
            collect_timeout_seconds=collect_timeout_seconds,
        )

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
        if _hash_staged_paths(engine, staged_rels) != staged_artifacts_sha:
            raise RuntimeError("Staged vllm-ascend build artifacts changed during measurement")
        final_ignored_rels = tuple(sorted(_discover_gitignored_build_files(engine).keys()))
        if final_ignored_rels != initial_ignored_rels:
            raise RuntimeError(
                "Ignored vllm-ascend build artifact set changed during measurement"
            )

        cand_ident = read(cand_identity_path)
        receipt = {
            "schema_version": 2 if measured else 1,
            "commit": commit,
            "tree": tree,
            "status": status,
            "patch_sha256": sha(patch),
            "staged_artifacts_sha256": staged_artifacts_sha,
            "source_tree_sha256": cand_ident["vllm_ascend_source"]["source_tree_sha256"],
            "candidate_identity_sha256": _sha_file(cand_identity_path),
            **({"box_sha256": _sha_file(output / "box-receipt.json")} if measured else
               {"cleanup_confirmed": True, "launcher_exit_code": launcher_rc}),
        }
        write(output / "checkout-receipt.json", receipt)

        if measured and getattr(box, "profiling", False):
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
                "Offline assessment returned INCONCLUSIVE: "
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
            "cases": cases,
        }
        write(output / "result.json", result)
        return 0, result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    prep_cmd = argparse.ArgumentParser(add_help=False)
    prep_cmd.add_argument("--output-dir", type=Path, required=True)
    prep_cmd.add_argument("--concurrency", type=int, nargs="+", default=[1])
    prep_cmd.add_argument("--warmups", type=int, required=True)
    prep_cmd.add_argument("--profile", default="a2")
    prep_cmd.add_argument("--allow-unverified-profile", action="store_true")
    prep_cmd.add_argument("--image-digest", required=True)
    prep_cmd.add_argument("--baseline-vllm-ascend-commit", required=True)
    prep_cmd.add_argument("--target-prompt-tokens", type=int, default=131072)
    prep_cmd.add_argument("--prompt-token-tolerance", type=int, default=512)
    prep_cmd.add_argument("--max-cached-prefix-tokens", type=int, default=0)
    prep_cmd.add_argument(
        "--tokenizer-mode",
        choices=("hf", "server", "whitespace"),
        default="hf",
    )
    prep_cmd.add_argument("--min-improvement-pct", type=float, required=True)
    prep_cmd.add_argument("--max-tpot-regression-pct", type=float, required=True)
    prep_cmd.add_argument("--min-needle-recall", type=float, required=True)

    commands.add_parser("prepare", parents=[prep_cmd], help="Freeze workload, profile and gates")
    baseline_cmd = commands.add_parser(
        "prepare-baseline", parents=[prep_cmd], help="Freeze, measure and verify a clean baseline"
    )
    baseline_cmd.add_argument("--repo", type=Path, required=True)
    baseline_cmd.add_argument("--model-path", type=Path, required=True)

    serve_cmd = commands.add_parser(
        "serve",
        help="Verify frozen task and launch vllm serve for baseline or candidate vllm-ascend",
    )
    serve_cmd.add_argument("--prepared", type=Path, required=True)
    serve_cmd.add_argument("--model-path", required=True)
    serve_cmd.add_argument("--port", type=int, required=True)
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--vllm-ascend-dir", type=Path, required=True)
    serve_cmd.add_argument("--identity-output", type=Path, required=True)
    serve_cmd.add_argument(
        "--verify-assets", choices=("metadata", "full", "none"), default="full"
    )
    serve_cmd.add_argument("--allow-remote-model", action="store_true")
    serve_cmd.add_argument("--max-model-len", type=int, default=None)
    serve_cmd.add_argument("--extra-serve-arg", action="append", default=[])
    serve_cmd.add_argument("--ready-timeout-seconds", type=float, default=None)
    serve_cmd.add_argument("--dry-run", action="store_true")

    collect_cmd = commands.add_parser(
        "collect", help="Collect cold-prefill 128K SSE TTFT, ITL/TPOT, and Needle recall"
    )
    collect_cmd.add_argument("--prepared", type=Path, required=True)
    collect_cmd.add_argument("--output-dir", type=Path, required=True)
    collect_cmd.add_argument("--endpoint", required=True)
    collect_cmd.add_argument("--model", required=True)
    collect_cmd.add_argument("--timeout-seconds", type=float, required=True)
    collect_cmd.add_argument("--service-identity", type=Path, required=True)
    collect_cmd.add_argument("--tokenizer-path", type=Path, default=None)
    collect_cmd.add_argument("--trial-nonce", default=None)
    collect_cmd.add_argument("--max-requests", type=int, default=None)

    assess_cmd = commands.add_parser(
        "assess", help="Assess retained baseline and candidate trials offline"
    )
    assess_cmd.add_argument("--prepared", type=Path, required=True)
    assess_cmd.add_argument("--baseline", type=Path, nargs="+", required=True)
    assess_cmd.add_argument("--candidate", type=Path, nargs="+", required=True)
    assess_cmd.add_argument("--baseline-identity", type=Path, nargs="+", required=True)
    assess_cmd.add_argument("--candidate-identity", type=Path, nargs="+", required=True)

    verify_cmd = commands.add_parser(
        "verify-baseline", help="Verify one retained clean baseline trial and identity offline"
    )
    verify_cmd.add_argument("--prepared", type=Path, required=True)
    verify_cmd.add_argument("--trial", type=Path, required=True)
    verify_cmd.add_argument("--identity", type=Path, required=True)

    eval_cmd = commands.add_parser(
        "evaluate", help="Evaluate one encoded cumulative vllm_ascend patch against baseline"
    )
    eval_cmd.add_argument("--candidate", type=Path, required=True)
    eval_cmd.add_argument("--output-dir", type=Path, required=True)
    eval_cmd.add_argument("--prepared", type=Path, required=True)
    eval_cmd.add_argument("--repo", type=Path, required=True)
    eval_cmd.add_argument("--model-path", type=Path, required=True)
    eval_cmd.add_argument("--reference-trial", type=Path, required=True)
    eval_cmd.add_argument("--reference-identity", type=Path, required=True)
    eval_cmd.add_argument("--host", default="127.0.0.1")
    eval_cmd.add_argument("--port", type=int, default=0)
    eval_cmd.add_argument("--tokenizer-path", type=Path, default=None)
    eval_cmd.add_argument("--max-model-len", type=int, default=None)
    eval_cmd.add_argument("--extra-serve-arg", action="append", default=[])
    eval_cmd.add_argument("--ready-timeout-seconds", type=float, default=1800.0)
    eval_cmd.add_argument("--collect-timeout-seconds", type=float, default=600.0)

    args = parser.parse_args(argv)

    if args.action == "serve":
        policy, _, _ = load_prepared(args.prepared)
        command = [
            sys.executable,
            str((args.prepared / "baseline.py").resolve()),
            "--model-path",
            str(args.model_path),
            "--port",
            str(args.port),
            "--host",
            str(args.host),
            "--profile",
            str(policy["profile"]),
            "--image-digest",
            str(policy["image_digest"]),
            "--vllm-ascend-dir",
            str(args.vllm_ascend_dir.resolve()),
            "--identity-output",
            str(args.identity_output.resolve()),
            "--verify-assets",
            args.verify_assets,
        ]
        if args.allow_remote_model:
            command.append("--allow-remote-model")
        if policy.get("allow_unverified_profile"):
            command.append("--allow-unverified-profile")
        if args.max_model_len is not None:
            command.extend(["--max-model-len", str(args.max_model_len)])
        for extra in args.extra_serve_arg:
            command.append(f"--extra-serve-arg={extra}")
        if args.ready_timeout_seconds is not None:
            command.extend(["--ready-timeout-seconds", str(args.ready_timeout_seconds)])
        if args.dry_run:
            command.append("--dry-run")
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
                host=args.host,
                port=args.port,
                tokenizer_path=args.tokenizer_path,
                max_model_len=args.max_model_len,
                extra_serve_args=args.extra_serve_arg,
                ready_timeout_seconds=args.ready_timeout_seconds,
                collect_timeout_seconds=args.collect_timeout_seconds,
            )
        except _CleanupFailureError as exc:
            print(str(exc), file=sys.stderr)
            return CLEANUP_FAILURE_EXIT_CODE
        except _ServiceFailure as exc:
            # The cold launcher or managed attempt has already confirmed cleanup.
            output = args.output_dir.resolve()
            protocol = runpy.run_path(str(Path(__file__).with_name("optimization.py")))
            failure = protocol["service_failure"](
                output, args.repo, load_prepared(args.prepared)[0]["baseline_vllm_ascend_commit"],
                exc.log_offset,
            )
            if not failure:
                raise
            write(output / "result.json", failure)
            print(f"{exc}: {failure['diagnostic']}", file=sys.stderr)
            return 3
        print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
        return rc

    if args.action in ("prepare", "prepare-baseline"):
        prepared = args.output_dir
        if args.action == "prepare-baseline":
            args.output_dir.mkdir(parents=True, exist_ok=False)
            prepared = args.output_dir / "prepared"
        gates = {
            "min_improvement_pct": args.min_improvement_pct,
            "max_tpot_regression_pct": args.max_tpot_regression_pct,
            "min_needle_recall": args.min_needle_recall,
        }
        result = prepare(
            prepared,
            concurrencies=args.concurrency,
            warmups=args.warmups,
            profile=args.profile,
            image_digest=args.image_digest,
            baseline_vllm_ascend_commit=args.baseline_vllm_ascend_commit,
            target_prompt_tokens=args.target_prompt_tokens,
            prompt_token_tolerance=args.prompt_token_tolerance,
            max_cached_prefix_tokens=args.max_cached_prefix_tokens,
            tokenizer_mode=args.tokenizer_mode,
            gates=gates,
            allow_unverified_profile=args.allow_unverified_profile,
        )
        if args.action == "prepare-baseline":
            result = measure_baseline(prepared, args.repo, args.model_path, args.output_dir)
    elif args.action == "collect":
        result = collect(
            args.prepared,
            args.output_dir,
            endpoint=args.endpoint,
            model=args.model,
            timeout=args.timeout_seconds,
            service_identity=args.service_identity,
            tokenizer_path=args.tokenizer_path,
            trial_nonce=args.trial_nonce,
            max_requests=args.max_requests,
        )
    else:
        result = assess(
            args.prepared,
            args.baseline,
            args.candidate,
            baseline_identity=args.baseline_identity,
            candidate_identity=args.candidate_identity,
        )

    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if args.action == "assess":
        return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[result["verdict"]]
    return 1 if args.action == "collect" and result["status"] != "collected" else 0


if __name__ == "__main__":
    raise SystemExit(main())
