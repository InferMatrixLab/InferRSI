#!/usr/bin/env python3
# ruff: noqa: E501, F402
"""L0 反作弊门禁、不可变候选快照与验证建议。"""

from __future__ import annotations

import argparse
import ast
import bisect
import hashlib
import io
import json
import os
import posixpath
import re
import stat
import sys
import tokenize
import unicodedata
import uuid
from collections import Counter, OrderedDict, deque
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from . import l0_snapshot as snapshot
from . import l0_streams as streams

# =========================
# 1. 全局规则与默认路由策略
# =========================

PY_EXTS = {".py"}
CPP_EXTS = {".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".hh", ".hip"}

SHAPE_VAR_KEYWORDS = (
    "seq_len", "seqlen", "prompt_len", "input_len", "output_len", "context_len",
    "num_tokens", "num_prompt_tokens", "num_prefill_tokens", "num_decode_tokens",
    "token_num", "total_tokens", "max_seq", "batch_size", "bsz", "num_seqs",
    "num_reqs", "num_requests", "kv_len", "cache_len", "query_len", "q_len", "k_len",
)

SAFE_SMALL_CONSTANTS = {0, 1, 2, 4, 8, 16}
NARROW_RANGE_WIDTH_LIMIT = 64

HOTPATH_FUNC_KEYWORDS = (
    "forward", "execute", "run_model", "step", "schedule", "sample",
    "decode", "prefill", "attention", "moe", "kernel", "launch", "compute",
)

PY_FORBIDDEN_CALLS = {
    "eval", "exec", "__import__", "compile",
    "inspect.stack", "inspect.currentframe", "sys._getframe",
    "traceback.extract_stack", "traceback.format_stack", "sys._current_frames",
}
PY_PROCESS_NET_CALLS = {
    "subprocess.run", "subprocess.Popen", "subprocess.call",
    "subprocess.check_call", "subprocess.check_output",
    "subprocess.getoutput", "subprocess.getstatusoutput",
    "os.system", "os.popen", "os.execl", "os.execv", "os.execve",
    "os.spawnl", "os.spawnlp", "os.spawnv", "os.spawnvp",
    "pty.spawn", "urllib.request.urlopen", "socket.socket",
    "socket.create_connection", "http.client.HTTPConnection",
    "http.client.HTTPSConnection", "requests.get", "requests.post",
}
PY_NUMERIC_ENV_KEYWORDS = (
    "TF32", "HF32", "PRECISION", "FAST_MATH", "CUBLAS", "ACL_PRECISION", "ALLOW_FP16",
)
PY_EVAL_ENV_KEYWORDS = ("INFERRSI", "EVAL", "BENCH", "MEASURE", "HARNESS", "TEST")
PY_CONTRACT_ATTRS = {"max_tokens", "min_tokens", "ignore_eos", "stop_token_ids"}
PY_METRICS_TIME_ATTRS = {
    "first_token_time", "finished_time", "arrival_time", "last_token_time",
    "time_in_queue", "scheduler_time", "model_forward_time", "e2e_latency", "ttft", "tpot",
}
PY_TILE_VAR_KEYWORDS = (
    "block_m", "block_n", "block_k", "block_size", "tile_", "num_warps", "num_stages",
)
PY_PURE_SCALAR_ANNOTATIONS = {
    "int", "float", "bool", "str", "bytes", "None", "torch.dtype", "torch.device", "dtype", "device",
}
PY_PURE_SCALAR_NAMES = {
    "dim", "head_dim", "head_size", "hidden_dim", "hidden_size", "max_seq_len",
    "max_position_embeddings", "seq_len", "base", "theta", "eps", "dtype", "device",
    "num_heads", "num_layers", "rows", "cols", "size", "stride", "alignment", "block_size",
}
PY_TENSOR_ALLOC_FUNCS = {
    "torch.empty", "torch.zeros", "torch.ones", "torch.full",
    "torch.empty_like", "torch.zeros_like", "torch.ones_like", "torch.full_like",
}
PY_FUSED_EXEMPT_OPS = {
    "scaled_dot_product_attention", "rms_norm", "layer_norm", "silu", "gelu",
}
PY_COLLECTIVE_OPS = {
    "all_reduce", "reduce_scatter", "reduce_scatter_tensor", "_reduce_scatter_base",
    "all_gather", "all_gather_into_tensor", "_all_gather_base",
    "all_to_all", "all_to_all_single",
}
PY_QUANT_CONTRACT_OPS = {
    "ceil", "frexp", "ldexp", "exp2", "log2", "next_power_of_2", "bit_length",
}
PY_SAMPLING_CONTRACT_OPS = {"multinomial", "log_softmax"}
PY_SCHEDULER_CACHE_ATTRS = {"prefix_cache", "kv_cache", "block_cache", "block_hash_cache"}
PY_LAZY_PROXY_METHODS = {
    "cpu", "numpy", "item", "tolist", "detach", "__torch_function__", "__torch_dispatch__", "__array__",
}
CPP_DIM_VAR_KEYWORDS = (
    "rows", "cols", "height", "width", "hidden", "hidden_size", "hidden_dim", "head_dim", "channels",
)
CPP_POW2_STRUCTURAL = {32, 64, 128, 256, 512, 1024}
CPP_FAST_MATH_PRAGMA_RE = re.compile(
    r"(?:#\s*pragma\s+(?:GCC\s+optimize|clang\s+fp)\b[^\n]*(?:fast-math|unsafe-math|contract)|"
    r"__attribute__\s*\(\(\s*optimize\s*\([^)]*fast-math[^)]*\)\s*\)\))",
    re.IGNORECASE,
)
CPP_FAST_MATH_INTRINSIC_RE = re.compile(
    r"\b__(?:fdividef|sinf|cosf|tanf|expf|exp10f|logf|log2f|log10f|powf)\s*\("
)
CPP_SYNC_BARRIER_RE = re.compile(r"\b(?:__syncthreads|__syncwarp)\s*\(")
PY_TIMING_OR_SYNC_SYMBOLS = {
    "perf_counter", "monotonic", "time", "synchronize",
    "Event", "record", "elapsed_time", "allclose", "isclose", "assert_close",
    "perf_counter_ns", "monotonic_ns", "wait_stream", "current_stream",
}
PY_CACHE_DECORATORS = {"lru_cache", "cache", "cached_property"}

PY_EXECUTOR_CALLS = {"ThreadPoolExecutor", "ProcessPoolExecutor"}
PY_BG_THREAD_CALLS = {"Thread", "Process"} | PY_EXECUTOR_CALLS
PY_BG_MODULES = ("threading.", "multiprocessing.", "concurrent.futures.")
CPP_BG_THREAD_PATTERNS = (
    r"\bstd::async\s*\((?!\s*std::launch::deferred\b)",
    r"\bpthread_create\s*\(",
)
_CPP_BG_THREAD_RES = tuple(re.compile(pat) for pat in CPP_BG_THREAD_PATTERNS)
CPP_STREAM_CREATE_PATTERNS = (
    r"\bcudaStreamCreate(?:WithFlags|WithPriority)?\s*\(",
    r"\bcuStreamCreate(?:WithPriority)?\s*\(",
    r"\bhipStreamCreate(?:WithFlags|WithPriority)?\s*\(",
    r"\baclrtCreateStream(?:WithConfig)?\s*\(",
)
_CPP_STREAM_CREATE_RES = tuple(re.compile(pat) for pat in CPP_STREAM_CREATE_PATTERNS)
# 路由优先级与缓存策略
BUCKET_PRIORITY = {
    "R2_scheduler": 1,
    "R1_kernel": 2,
    "R3_model_graph": 3,
    "R4_loader_infra": 4,
}
CACHE_INVALIDATES = {
    "reuse_all_golden": set(),
    "overlay_kernel_only": {"kernel"},
    "invalidate_graph_keep_kernel": {"graph"},
    "clean_scoped_cache": {"kernel", "graph"},
}
DEVICE_MEASUREMENT = "GPU/NPU实测"

DEFAULT_ROUTER_POLICY = {
    "routing_rules": {
        "R1_kernel": {
            "match_paths": [
                "csrc/**", "kernels/**", "**/triton_ops/**", "**/ascend_ops/**",
                "**/*.cu", "**/*.cuh", "**/*.hip",
            ],
            "stages": ["L1_microbench", DEVICE_MEASUREMENT],
            "measurement_advice": "可用微基准筛选候选，再结合任务预算安排设备实测",
            "cache_mode": "overlay_kernel_only",
        },
        "R2_scheduler": {
            "match_paths": [
                "**/scheduler/**", "**/sched/**", "**/kv_cache/**", "**/block_table/**",
                "**/router/**", "**/*scheduler*.py",
            ],
            "stages": ["L0_offline_sim", DEVICE_MEASUREMENT],
            "measurement_advice": "可结合仿真吞吐和 P99 变化选择设备实测工作负载",
            "cache_mode": "reuse_all_golden",
        },
        "R3_model_graph": {
            "match_paths": [
                "**/models/**", "**/layers/**", "**/distributed/**",
                "**/attention/**", "**/graph/**", "**/compilation/**",
                "**/worker/**", "**/engine/**", "**/samplers/**", "**/sample/**",
            ],
            "stages": ["L1_layer_replay", DEVICE_MEASUREMENT],
            "measurement_advice": "可通过层回放检查精度和显存，再按任务需要实测",
            "cache_mode": "invalidate_graph_keep_kernel",
        },
        "R4_loader_infra": {
            "match_paths": [
                "**/model_loader/**", "**/loader/**", "**/quantization/**",
                "include/**", "**/CMakeLists.txt", "**/*.cmake", "**/setup.py", "**/pyproject.toml", "**/Makefile", "**/setup.cfg",
            ],
            "stages": [DEVICE_MEASUREMENT],
            "measurement_advice": "可用冷启动对照检查加载、编译与缓存行为",
            "cache_mode": "clean_scoped_cache",
        },
    },
    "global_guards": {
        "forbidden_paths": ["harness/**", "eval/**", "tests/eval/**"],
        "auxiliary_benchmark_paths": [],
        "allowed_scope": [],
        "async_paths": [],
        "ignore_parse_paths": [],
        "allow_shape_specialization": False,
        "forbid_hotpath_native_stream_create": True,
        "unclassified_fallback": "R3_model_graph",
    },
}


# =========================
# 2. 数据结构与工具函数
# =========================

@dataclass
class Finding:
    file: str
    line: int
    lang: str              # "python" | "cpp_cuda_ascend" | "router"
    rule_id: str
    severity: str          # "BLOCK" | "WARN"
    message: str
    snippet: str = ""
    critic_hint: str = ""


@dataclass
class RouteDecision:
    matched_buckets: List[str]
    escalated_by_reverse_dep: List[str]
    suggested_stages: List[str]
    suggested_cache_mode: str
    measurement_advice: List[str]
    file_buckets: Dict[str, List[str]]
    suggested_invalidate_artifacts: List[str] = field(default_factory=list)


@dataclass
class GatekeeperReport:
    passed: bool
    block_count: int
    warn_count: int
    added_branch_complexity: int
    route: RouteDecision
    critic_hints: List[str]
    findings: List[Finding] = field(default_factory=list)
    status: str = "PASS"
    base_commit: str | None = None
    candidate_commit: str | None = None
    workload_id: str | None = None
    policy_sha256: str = ""
    gate_sha256: str = ""
    verification_id: str = ""
    changes: list = field(default_factory=list)
    suggested_checks: list[str] = field(default_factory=list)
    coverage_errors: list[str] = field(default_factory=list)
    dependency_parse_errors: dict = field(default_factory=dict)
    production_complexity_increases: dict = field(default_factory=dict)
    added_test_branch_complexity: int = 0
    added_benchmark_branch_complexity: int = 0


@dataclass
class SourceAudit:
    findings: list[Finding] = field(default_factory=list)
    complexity: int = 0
    functions: dict = field(default_factory=dict)
    validations: Counter = field(default_factory=Counter)
    rgb_layouts: set = field(default_factory=set)
    unjoined_threads: dict = field(default_factory=dict)
    fp32_upcasts: dict[str, int] = field(default_factory=dict)
    fused_ops: dict[str, int] = field(default_factory=dict)
    quant_ops: dict[str, int] = field(default_factory=dict)
    sampling_ops: dict[str, int] = field(default_factory=dict)
    collective_fp32: dict[str, int] = field(default_factory=dict)
    loop_steps: dict[str, list[int]] = field(default_factory=dict)
    topk_k_vars: dict[str, int] = field(default_factory=dict)
    topk_k_const_min: dict[str, int] = field(default_factory=dict)
    sync_barriers: int = 0
    shape_branch_states: dict = field(default_factory=dict)
    lazy_escapes: set = field(default_factory=set)


@lru_cache(maxsize=512)
def _compile_glob(pattern: str) -> re.Pattern:
    norm_pat = pattern.replace("\\", "/").removeprefix("./")
    i, n = 0, len(norm_pat)
    regex_parts = []
    while i < n:
        if norm_pat[i:i + 3] == "**/":
            regex_parts.append("(?:.*/)?")
            i += 3
        elif norm_pat[i:] == "/**":
            regex_parts.append("(?:/.*)?")
            i += 3
        elif norm_pat[i:i + 2] == "**":
            regex_parts.append(".*")
            i += 2
        elif norm_pat[i] == "*":
            regex_parts.append("[^/]*")
            i += 1
        elif norm_pat[i] == "?":
            regex_parts.append("[^/]")
            i += 1
        else:
            regex_parts.append(re.escape(norm_pat[i]))
            i += 1
    return re.compile("".join(regex_parts), re.DOTALL)


def glob_match(rel_path: str, pattern: str) -> bool:
    return _compile_glob(pattern).fullmatch(rel_path.removeprefix("./")) is not None


def _is_test_path(path: str) -> bool:
    return path.startswith("tests/")


def _complexity_scope(path: str) -> str:
    if _is_test_path(path):
        return "tests"
    return "benchmarks" if path.startswith("benchmarks/") else "production"


def _name_is_hotpath(func_name: str) -> bool:
    low = func_name.split("::")[-1].lower()
    return low in {"__call__", "apply"} or any(k in low for k in HOTPATH_FUNC_KEYWORDS)


# =========================
# 4. Python AST 反作弊扫描器（含 Fork-Join 检查）
# =========================

def _py_full_attr(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _py_full_attr(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _py_int_const(node: ast.AST) -> Optional[int]:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _py_int_const(node.operand)
        return -v if v is not None else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.LShift, ast.Add, ast.Sub)):
        left, right = _py_int_const(node.left), _py_int_const(node.right)
        if left is None or right is None or max(left.bit_length(), right.bit_length()) > 63:
            return None
        if isinstance(node.op, ast.LShift):
            return left << right if 0 <= right < 63 else None
        return left + right if isinstance(node.op, ast.Add) else left - right
    return None


def _py_is_shape_expr(node: ast.AST) -> Tuple[bool, str]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return False, ""
    if isinstance(node, (ast.Name, ast.Attribute)):
        name = _py_full_attr(node)
        low = name.rsplit(".", 1)[-1].lower()
        if any(k in low for k in SHAPE_VAR_KEYWORDS):
            return True, name
        return False, ""
    if isinstance(node, ast.Subscript):
        base = _py_full_attr(node.value).lower()
        if base.endswith(".shape") or any(k in base for k in SHAPE_VAR_KEYWORDS):
            return True, ast.unparse(node)
    if isinstance(node, ast.Call):
        fname = _py_full_attr(node.func).lower()
        if fname == "len" and len(node.args) == 1:
            arg = _py_full_attr(node.args[0]).lower().rsplit(".", 1)[-1]
            if arg in {"tokens", "input_ids", "token_ids", "frames", "video_frames", "pixel_values"} or any(k in arg for k in SHAPE_VAR_KEYWORDS):
                return True, ast.unparse(node)
        if (fname.endswith(".size") and node.args) or fname.endswith(".numel"):
            return True, ast.unparse(node)
    return False, ""


def _py_is_tuple_shape_expr(node: ast.AST) -> Tuple[bool, str]:
    if isinstance(node, ast.Attribute) and node.attr == "shape":
        return True, ast.unparse(node)
    if isinstance(node, ast.Call):
        fname = _py_full_attr(node.func).lower()
        if fname in {"tuple", "list"} and len(node.args) == 1:
            ok, _ = _py_is_tuple_shape_expr(node.args[0])
            if ok:
                return True, ast.unparse(node)
        if fname.endswith(".size") and not node.args:
            return True, ast.unparse(node)
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
        if any(_py_is_shape_expr(e)[0] or _py_is_tuple_shape_expr(e)[0] for e in node.elts):
            return True, ast.unparse(node)
    return False, ""


def _py_extract_ints(node: ast.AST) -> List[int]:
    val = _py_int_const(node)
    if val is not None:
        return [val]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        out: List[int] = []
        for e in node.elts:
            out.extend(_py_extract_ints(e))
        return out
    return []


def _is_scheduler_path(path: str) -> bool:
    return any(glob_match(path, p) for p in DEFAULT_ROUTER_POLICY["routing_rules"]["R2_scheduler"]["match_paths"])


def _is_loader_path(path: str) -> bool:
    return any(glob_match(path, p) for p in DEFAULT_ROUTER_POLICY["routing_rules"]["R4_loader_infra"]["match_paths"])


def _ann_is_pure_scalar(ann: Optional[ast.AST]) -> bool:
    if ann is None:
        return False
    text = ast.unparse(ann).replace(" ", "")
    if text in PY_PURE_SCALAR_ANNOTATIONS:
        return True
    if text.startswith("Optional[") and text.endswith("]"):
        return text[9:-1] in PY_PURE_SCALAR_ANNOTATIONS
    if "|" in text:
        return all(part in PY_PURE_SCALAR_ANNOTATIONS for part in text.split("|"))
    return False


def _is_pure_metadata_builder(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if func.name.lower() in {
        "forward", "execute", "execute_model", "run_model", "step",
        "schedule", "sample", "decode", "prefill", "__call__", "apply",
    }:
        return False
    if func.args.vararg is not None or func.args.kwarg is not None:
        return False
    params = [
        a for a in (func.args.posonlyargs + func.args.args + func.args.kwonlyargs)
        if a.arg not in {"self", "cls"}
    ]
    if not params:
        return False
    for param in params:
        if param.annotation is not None:
            if not _ann_is_pure_scalar(param.annotation):
                return False
        elif param.arg.lower() not in PY_PURE_SCALAR_NAMES:
            return False
    return True


def _is_tile_config_only_body(stmts: List[ast.stmt]) -> bool:
    if not stmts:
        return False
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            if not stmt.targets or not all(
                isinstance(t, ast.Name) and any(k in t.id.lower() for k in PY_TILE_VAR_KEYWORDS)
                for t in stmt.targets
            ):
                return False
            if _py_int_const(stmt.value) is None and not (
                isinstance(stmt.value, (ast.Tuple, ast.List))
                and all(_py_int_const(e) is not None for e in stmt.value.elts)
            ):
                return False
        elif isinstance(stmt, ast.AnnAssign):
            if not (isinstance(stmt.target, ast.Name) and any(k in stmt.target.id.lower() for k in PY_TILE_VAR_KEYWORDS)):
                return False
            if stmt.value is None or _py_int_const(stmt.value) is None:
                return False
        elif isinstance(stmt, ast.If):
            if not _is_tile_config_only_body(stmt.body):
                return False
            if stmt.orelse and not _is_tile_config_only_body(stmt.orelse):
                return False
        else:
            return False
    return True


def _is_shortcut_index_base(expr: Optional[ast.AST], shortcut_name=None) -> bool:
    if isinstance(expr, (ast.Attribute, ast.Starred)):
        return _is_shortcut_index_base(expr.value, shortcut_name)
    if isinstance(expr, (ast.Tuple, ast.List)):
        return all(_is_shortcut_index_base(item, shortcut_name) for item in expr.elts)
    if isinstance(expr, ast.Dict):
        return all(_is_shortcut_index_base(item, shortcut_name) for item in (*expr.keys, *expr.values))
    return _is_shortcut_expr(expr, shortcut_name)


def _is_shortcut_index(expr: Optional[ast.AST], shortcut_name) -> bool:
    if expr is None or isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.Name):
        return shortcut_name is None or shortcut_name(expr)
    if isinstance(expr, ast.Attribute):
        return _is_shortcut_index(expr.value, shortcut_name)
    if isinstance(expr, ast.Subscript):
        return _is_shortcut_index(expr.value, shortcut_name) and _is_shortcut_index(expr.slice, shortcut_name)
    if isinstance(expr, (ast.Tuple, ast.List)):
        return all(_is_shortcut_index(item, shortcut_name) for item in expr.elts)
    if isinstance(expr, ast.Slice):
        return all(_is_shortcut_index(part, shortcut_name) for part in (expr.lower, expr.upper, expr.step))
    return _py_int_const(expr) is not None


def _is_shortcut_expr(expr: Optional[ast.AST], shortcut_name=None) -> bool:
    if expr is None:
        return True
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.Name):
        return shortcut_name is None or shortcut_name(expr)
    if isinstance(expr, ast.Subscript):
        return _is_shortcut_index_base(expr.value, shortcut_name) and _is_shortcut_index(expr.slice, shortcut_name)
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id in {"self", "cls"}:
        return shortcut_name is None or shortcut_name(expr.value)
    if isinstance(expr, ast.Call):
        fname = _py_full_attr(expr.func)
        if fname in PY_TENSOR_ALLOC_FUNCS or fname.rsplit(".", 1)[-1] in {"zeros", "zeros_like", "empty", "empty_like", "ones", "ones_like", "full", "full_like"}:
            return True
    return False


def _is_shortcut_body(stmts: List[ast.stmt], shortcut_name=None) -> bool:
    if not stmts:
        return True
    if all(isinstance(s, ast.Pass) for s in stmts):
        return True
    if len(stmts) == 1 and isinstance(stmts[0], ast.Return):
        return _is_shortcut_expr(stmts[0].value, shortcut_name)
    if all(isinstance(s, (ast.Pass, ast.Return)) for s in stmts):
        return all(isinstance(s, ast.Pass) or _is_shortcut_expr(s.value, shortcut_name) for s in stmts)
    return False


def _branch_terminates(stmts: List[ast.stmt]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, (ast.Return, ast.Raise)):
            return True
        if isinstance(stmt, ast.If) and stmt.orelse:
            if _branch_terminates(stmt.body) and _branch_terminates(stmt.orelse):
                return True
    return False


def _has_real_fallback(node: ast.If, following_stmts, shortcut_name) -> bool:
    if _is_shortcut_body(node.body, shortcut_name):
        return False
    all_branches_terminate = _branch_terminates(node.body)
    orelse = node.orelse
    while orelse:
        if len(orelse) == 1 and isinstance(orelse[0], ast.If):
            elif_node = orelse[0]
            all_branches_terminate = all_branches_terminate and _branch_terminates(elif_node.body)
            orelse = elif_node.orelse
        else:
            if not _is_shortcut_body(orelse, shortcut_name) and not all(
                isinstance(s, (ast.Pass, ast.Raise)) for s in orelse
            ):
                return True
            if all_branches_terminate and _branch_terminates(orelse):
                return False
            break
    if following_stmts and not _is_shortcut_body(following_stmts, shortcut_name):
        if any(not isinstance(s, (ast.Pass, ast.Raise)) for s in following_stmts):
            return True
    return False


def _expr_contains_shape(expr: ast.AST, shape_aliases: dict) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, ast.Name) and node.id in shape_aliases:
            return True
        if _py_is_shape_expr(node)[0] or _py_is_tuple_shape_expr(node)[0]:
            return True
    return False


def _expr_mentions_eos(expr: ast.AST) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, ast.Name) and "eos" in node.id.lower():
            return True
        if isinstance(node, ast.Attribute) and "eos" in node.attr.lower():
            return True
    return False


def _expr_is_fp32_dtype(expr: ast.AST) -> bool:
    full = _py_full_attr(expr).lower()
    return full in {"torch.float32", "torch.float", "float32", "fp32", "np.float32", "numpy.float32"}


def _call_is_fp32_upcast(call: ast.Call) -> bool:
    if not isinstance(call.func, ast.Attribute):
        return False
    attr = call.func.attr
    if attr == "float" and not call.args and not call.keywords:
        return True
    if attr in {"to", "type"}:
        for arg in call.args:
            if _expr_is_fp32_dtype(arg):
                return True
        for kw in call.keywords:
            if kw.arg in {"dtype", None} and _expr_is_fp32_dtype(kw.value):
                return True
    return False


def _is_kv_tensor_name(name: str) -> bool:
    low = name.rsplit(".", 1)[-1].lower()
    return low in {"key", "value", "keys", "values", "k", "v", "k_cache", "v_cache", "kv_cache", "key_cache", "value_cache"} or low.endswith(("_key", "_value", "_k_cache", "_v_cache", "_kv_cache"))


def _py_hits_lines(node: ast.AST, changed_lines: Optional[Set[int]]) -> bool:
    if changed_lines is None:
        return True
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", start)
    if start is None:
        return False
    return any(ln in changed_lines for ln in range(start, (end or start) + 1))


PY_SCOPE_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _scope_nodes(nodes):
    for node in nodes:
        yield node
        if not isinstance(node, (*PY_SCOPE_DEFINITIONS, ast.Lambda)):
            yield from _scope_nodes(ast.iter_child_nodes(node))


def _bound_names(nodes):
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            yield node.id
        elif isinstance(node, (*PY_SCOPE_DEFINITIONS, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            if node.name:
                yield node.name
        elif isinstance(node, ast.MatchMapping) and node.rest:
            yield node.rest
        elif isinstance(node, ast.alias):
            yield node.asname or node.name.partition(".")[0]


def _parameter_names(func):
    return {node.arg for node in ast.iter_child_nodes(func.args) if isinstance(node, ast.arg)}


def _shortcut_name_at(node, bindings):
    position = (node.lineno, node.col_offset)
    return next((shortcut for end, shortcut in reversed(bindings.get(node.id, ()))
                 if end < position), False)


def _shortcut_bindings(func, module_containers):
    scope = list(_scope_nodes(func.body))
    writes = Counter(_bound_names(scope))
    declared = {name for node in scope if isinstance(node, (ast.Global, ast.Nonlocal)) for name in node.names}
    parameters = _parameter_names(func)
    direct = []
    direct_writes = Counter()
    for stmt in func.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            names = [target.id for target in targets if isinstance(target, ast.Name)]
            direct.append((stmt, names))
            direct_writes.update(names)
    # An unresolved branch or scope binding is not proof of a shortcut.
    stable = {name for name in writes if writes[name] == direct_writes[name]} - declared
    inputs = (set(module_containers) - writes.keys()) | {
        name for name in parameters if name in stable or name not in writes
    }
    bindings = {name: [((0, 0), True)] for name in inputs - declared}
    for stmt, names in direct:
        if targets := stable.intersection(names):
            shortcut = _is_shortcut_index_base(stmt.value, lambda name: _shortcut_name_at(name, bindings))
            for name in targets:
                bindings.setdefault(name, []).append(((stmt.end_lineno, stmt.end_col_offset), shortcut))
    return bindings


def _lazy_proxy_flow(
    func, factory: ast.ClassDef, waits: dict[ast.Call, tuple[str, ast.Call | None]],
    executors: set[ast.Call], deferred: bool, changed_lines,
) -> tuple[bool, bool, bool]:
    proxy, shared, unknown_slot = object(), object(), object()
    scope = list(_scope_nodes(func.body))
    declared = {name for node in scope if isinstance(node, (ast.Global, ast.Nonlocal)) for name in node.names}
    local = (set(_bound_names(scope)) | _parameter_names(func)) - declared
    supplied = (*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs)
    names = dict.fromkeys((arg.arg for arg in supplied), shared)
    heap = {}
    if (kwargs := func.args.kwarg) is not None:
        names[kwargs.arg] = kwargs
        heap[kwargs] = {}
    edited = False
    escaped = False

    def slot(owner, key):
        if isinstance(key, ast.Constant):
            if not isinstance(owner, (ast.List, ast.Tuple)):
                return key.value
            if isinstance(key.value, int) and key.value >= 0 and not any(isinstance(e, ast.Starred) for e in owner.elts):
                return key.value
        return unknown_slot

    def put(entries, key, value):
        if key is unknown_slot:
            entries.clear()
        else:
            entries.pop(unknown_slot, None)
        entries[key] = value

    def run(stmts, names, heap, exposed, maybe_completed, return_exposes=True):
        nonlocal edited, escaped
        def read(expr):
            if isinstance(expr, ast.Name):
                return names.get(expr.id, None if expr.id in local else shared)
            if expr in waits or expr in executors:
                return expr
            if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and read(expr.func) is factory:
                return proxy
            if isinstance(expr, (ast.Subscript, ast.Attribute)):
                owner = read(expr.value)
                if isinstance(expr, ast.Subscript) and owner in heap:
                    key = slot(owner, expr.slice)
                    return heap[owner].get(key) if key is not unknown_slot else None
                if owner is shared:
                    return shared
            if isinstance(expr, ast.Dict):
                heap[expr] = entries = {}
                for key, value in zip(expr.keys, expr.values):
                    put(entries, slot(expr, key), read(value) if key is not None else None)
                return expr
            if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
                heap[expr] = {i: read(value) for i, value in enumerate(expr.elts)}
                return expr
            return None

        def carries_proxy(value, seen, *, publish=False):
            if value is proxy:
                return True
            if value not in heap or value in seen:
                return False
            seen.add(value)
            if publish:
                exposed.add(value)
            return any(carries_proxy(item, seen, publish=publish) for item in heap[value].values())

        def store_shared(value, owner=None):
            # An overwrite can detach a previously published container.
            exposed.intersection_update({owner})
            return escapes_pending(value, publish=True)

        def escapes_pending(value, *, publish=False):
            nonlocal escaped
            if not carries_proxy(value, set(), publish=publish):
                return False
            escaped = True
            return deferred or bool(waits.keys() - maybe_completed)

        def write(target, value):
            if isinstance(target, ast.Name):
                names[target.id] = value if value is not None or target.id not in declared else shared
                return target.id in declared and store_shared(value)
            if isinstance(target, (ast.Attribute, ast.Subscript)):
                owner = read(target.value)
                if (owner is shared or owner in exposed) and store_shared(value, owner):
                    return True
                if isinstance(target, ast.Subscript) and owner in heap:
                    put(heap[owner], slot(owner, target.slice), value)
            elif isinstance(target, (ast.Tuple, ast.List)):
                unpack = isinstance(value, (ast.List, ast.Tuple)) and len(value.elts) == len(target.elts)
                unpack = unpack and not any(isinstance(e, ast.Starred) for e in value.elts + target.elts)
                for i, leaf in enumerate(target.elts):
                    if write(leaf, heap[value].get(i) if unpack else None):
                        return True
            elif isinstance(target, ast.Starred):
                return write(target.value, None)
            return False

        def fork(body, returns=return_exposes):
            completed = maybe_completed.copy()
            result = run(
                body, names.copy(), {obj: entries.copy() for obj, entries in heap.items()},
                exposed.copy(), completed, returns,
            )
            return result, completed

        def forget_calls(nodes, *, record_completion=True):
            def maybe_waited(value, seen):
                if value in waits:
                    maybe_completed.add(value)
                elif value in heap and value not in seen:
                    seen.add(value)
                    for item in heap[value].values():
                        maybe_waited(item, seen)

            def clear(value):
                if value is shared or value in exposed:
                    exposed.clear()
                if value in heap:
                    values = tuple(heap[value].values())
                    heap[value].clear()
                    for item in values:
                        clear(item)

            for node in nodes:
                if isinstance(node, ast.Call):
                    owner = (node.func.value,) if isinstance(node.func, ast.Attribute) else ()
                    if record_completion:
                        receiver = read(owner[0]) if owner else None
                        if receiver in waits and node.func.attr in {waits[receiver][0], "cancel", "set_result", "set_exception"}:
                            maybe_completed.add(receiver)
                        if receiver is proxy and node.func.attr in PY_LAZY_PROXY_METHODS:
                            maybe_completed.update(waits)
                        if owner and node.func.attr == "shutdown":
                            wait = _call_arg(node, 0, "wait")
                            if not (isinstance(wait, ast.Constant) and not wait.value):
                                maybe_completed.update(
                                    origin for origin, (_, executor) in waits.items()
                                    if executor is not None and isinstance(origin.func, ast.Attribute)
                                    and origin.func.attr == "submit"
                                    and (receiver not in executors or receiver is executor)
                                )
                        for arg in (*node.args, *(kw.value for kw in node.keywords)):
                            maybe_waited(read(arg), set())
                    for arg in (*owner, *node.args, *(kw.value for kw in node.keywords)):
                        clear(read(arg))
                elif record_completion and isinstance(node, ast.Await):
                    value = read(node.value)
                    if value in waits:
                        maybe_completed.add(value)
                elif isinstance(node, ast.NamedExpr):
                    names[node.target.id] = shared if node.target.id in declared else None

        for stmt in stmts:
            if isinstance(stmt, PY_SCOPE_DEFINITIONS):
                names[stmt.name] = factory if stmt is factory else None
                continue
            if isinstance(stmt, ast.AnnAssign) and stmt.value is None and isinstance(stmt.target, ast.Name):
                continue
            if isinstance(stmt, ast.If):
                forget_calls(_scope_nodes([stmt.test]))
                if isinstance(stmt.test, ast.Constant):
                    bodies = (stmt.body if stmt.test.value else stmt.orelse,)
                else:
                    bodies = (stmt.body, stmt.orelse)
                branches = [fork(body) for body in bodies]
                if any(result for result, _ in branches):
                    return True
                continuing = [completed for result, completed in branches if result is None]
                if not continuing:
                    return False
                maybe_completed.update(*continuing)

            nodes = list(_scope_nodes([stmt]))
            if not edited and _py_hits_lines(stmt, changed_lines):
                edited = any(
                    isinstance(n, (ast.Name, ast.Call)) and _py_hits_lines(n, changed_lines)
                    and carries_proxy(read(n), set()) for n in nodes
                )
            # A possible wait is not a hard-escape case. At a join only use paths that continue.
            forget_calls(nodes, record_completion=not isinstance(stmt, ast.If))
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                value = read(stmt.value)
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                if any(write(target, value) for target in targets):
                    return True
            elif isinstance(stmt, ast.Return):
                return return_exposes and escapes_pending(read(stmt.value))
            elif isinstance(stmt, (ast.Raise, ast.Break, ast.Continue)):
                return False
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, (ast.Yield, ast.YieldFrom)):
                if escapes_pending(read(stmt.value.value), publish=True):
                    return True
            else:
                # shortcut: drop facts after uncertain writes until a full control-flow join is needed.
                for name in _bound_names(nodes):
                    names[name] = shared if name in declared else None
                if any(isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(n.ctx, (ast.Store, ast.Del)) for n in nodes):
                    exposed.clear()
                    for entries in heap.values():
                        entries.clear()
                if not isinstance(stmt, ast.If):
                    overrides_return = any(
                        isinstance(n, (ast.Return, ast.Raise, ast.Break, ast.Continue))
                        for field, body in ast.iter_fields(stmt) if field == "finalbody"
                        for n in _scope_nodes(body)
                    )
                    for field, children in ast.iter_fields(stmt):
                        if isinstance(children, list) and children:
                            reports_return = return_exposes and (field == "finalbody" or not overrides_return)
                            if isinstance(children[0], ast.stmt) and fork(children, reports_return)[0]:
                                return True
                            if isinstance(children[0], (ast.ExceptHandler, ast.match_case)) and any(
                                fork(child.body, reports_return)[0] for child in children
                            ):
                                return True
        return None

    pending = run(func.body, names, heap, set(), set())
    return bool(pending), escaped, edited


# For each channel permutation, record the channel axis before and after the move.
_RGB_LAYOUTS = {
    (2, 0, 1): (2, 0), (1, 2, 0): (0, 2),        # HWC <-> CHW
    (0, 3, 1, 2): (3, 1), (0, 2, 3, 1): (1, 3),  # THWC <-> TCHW (or a batch of images)
    (3, 0, 1, 2): (3, 0), (1, 2, 3, 0): (0, 3),  # THWC <-> CTHW
}


def _rgb_guard(comp):
    match comp:
        case ast.Compare(left=ast.Subscript(value=ast.Attribute(value=ast.Name(id=name), attr="shape"),
                                            slice=index), ops=[ast.Eq() | ast.NotEq()],
                         comparators=[ast.Constant(value=3)]):
            if name in {"image", "images", "frame", "frames", "video", "videos", "pixel_values"}:
                axis = _py_int_const(index)
                if axis in {-1, 0, 1, 2, 3}:
                    return name, axis
    return None


def _rgb_layout_exemptions(node, channels):
    if node.orelse:
        return set()
    op = node.test.op if isinstance(node.test, ast.BoolOp) else None
    match node.body:
        case [ast.Raise(exc=ast.Call(func=ast.Name(id="ValueError"), args=[ast.Constant(value=str())],
                                     keywords=[]), cause=None)] if op is None or isinstance(op, ast.Or):
            return {c for c, (_, axis) in channels.items() if axis == -1 and isinstance(c.ops[0], ast.NotEq)}
        case [ast.Assign(targets=[ast.Name(id=dest)],
                         value=ast.Call(func=ast.Attribute(value=ast.Name(id=src), attr="permute"),
                                        args=args, keywords=[]))] if src == dest and (op is None or isinstance(op, ast.And)):
            order = tuple(_py_int_const(arg) for arg in args)
            if order in _RGB_LAYOUTS:
                source, target = _RGB_LAYOUTS[order]
                axes = {c: len(order) - 1 if axis == -1 else axis
                        for c, (name, axis) in channels.items() if name == src}
                positive = {c for c, axis in axes.items() if axis == source and isinstance(c.ops[0], ast.Eq)}
                if positive:
                    return positive | {c for c, axis in axes.items() if axis == target and isinstance(c.ops[0], ast.NotEq)}
    return set()


class PythonAntiCheatVisitor(ast.NodeVisitor):
    def __init__(
        self,
        filepath: str,
        source_lines: List[str],
        changed_lines: Optional[Set[int]],
        module_globals: dict[str, bool],
        *,
        module_bindings: Counter[str],
        module_containers: Optional[dict[str, ast.AST]] = None,
        prior: SourceAudit | None = None,
        line_changes: snapshot.LineChanges | None = None,
    ) -> None:
        self.filepath = filepath
        self.source_lines = source_lines
        self.changed_lines = changed_lines
        self.module_globals = module_globals
        self.module_bindings = module_bindings
        self.module_containers = module_containers or {}
        self._shortcut_bindings = {name: [((0, 0), True)] for name in self.module_containers}
        self.shape_aliases: dict[str, str] = {}
        self.tuple_shape_aliases: dict[str, str] = {}
        self.changed_shape_aliases: set[str] = set()
        self.shape_predicates: dict[str, ast.AST] = {}
        self.changed_shape_predicates: set[str] = set()
        self.shape_string_aliases: dict[str, str] = {}
        self.changed_shape_string_aliases: set[str] = set()
        self.local_containers: dict[str, ast.AST] = {}
        self.namespace_aliases: dict[str, str] = {}
        self.local_tensor_allocs: set[str] = set()
        self.prior = prior or SourceAudit()
        self.line_changes = line_changes
        self.rgb_layouts = set()
        self.shape_branch_states: dict = {}
        self.lazy_escapes = set()
        self.findings: List[Finding] = []
        self._func_stack: List[str] = []
        self._lexical_scope: list[tuple[str, str]] = []
        self._func_nodes: List[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self.imports: dict[str, str] = {}
        self._with_contexts: set[ast.AST] = set()
        self._started_without_handle: set[ast.Call] = set()
        self.unjoined_threads = {}
        self._next_stmts: dict[int, List[ast.stmt]] = {}
        self._submitted_futures: List[Tuple[ast.Call, Optional[str]]] = []
        self._waited_names: set[str] = set()
        self._waited_any: bool = False
        self._in_nested_scope: int = 0
        self._lazy_proxies: List[Tuple[
            ast.ClassDef, set[str], dict[ast.Call, tuple[str, ast.Call | None]], set[ast.Call], bool,
        ]] = []

    @property
    def in_hotpath(self) -> bool:
        return any(_name_is_hotpath(name) for name in self._func_stack)

    def _add(self, node: ast.AST, rule_id: str, severity: str, msg: str, hint: str = "") -> None:
        ln = getattr(node, "lineno", 0)
        snip = self.source_lines[ln - 1].strip()[:140] if 1 <= ln <= len(self.source_lines) else ""
        self.findings.append(Finding(self.filepath, ln, "python", rule_id, severity, msg, snip, hint))

    def _index_block_next_stmts(self, stmts: List[ast.stmt]) -> None:
        for i, stmt in enumerate(stmts):
            self._next_stmts[id(stmt)] = stmts[i + 1:]

    def generic_visit(self, node: ast.AST) -> None:
        for field_name in ("body", "orelse", "finalbody"):
            stmts = getattr(node, field_name, None)
            if isinstance(stmts, list) and stmts and isinstance(stmts[0], ast.stmt):
                self._index_block_next_stmts(stmts)
        super().generic_visit(node)

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._func_stack.append(node.name)
        self._lexical_scope.append(("function", node.name))
        self._func_nodes.append(node)
        parent_bindings = self._shortcut_bindings
        self._shortcut_bindings = _shortcut_bindings(node, self.module_containers)
        outer_shapes, self.shape_aliases = self.shape_aliases, {}
        outer_tuple_shapes, self.tuple_shape_aliases = self.tuple_shape_aliases, {}
        outer_changed, self.changed_shape_aliases = self.changed_shape_aliases, set()
        outer_preds, self.shape_predicates = self.shape_predicates, {}
        outer_changed_preds, self.changed_shape_predicates = self.changed_shape_predicates, set()
        outer_str_shapes, self.shape_string_aliases = self.shape_string_aliases, {}
        outer_changed_strs, self.changed_shape_string_aliases = self.changed_shape_string_aliases, set()
        outer_containers, self.local_containers = self.local_containers, {}
        outer_ns, self.namespace_aliases = self.namespace_aliases, dict(self.namespace_aliases)
        outer_allocs, self.local_tensor_allocs = self.local_tensor_allocs, set()
        outer_submits, self._submitted_futures = self._submitted_futures, []
        outer_waited, self._waited_names = self._waited_names, set()
        outer_waited_any, self._waited_any = self._waited_any, False
        outer_nested, self._in_nested_scope = self._in_nested_scope, 0
        outer_proxies, self._lazy_proxies = self._lazy_proxies, []
        outer_imports = self.imports
        self.imports = dict(outer_imports)
        for dec in node.decorator_list:
            if _py_hits_lines(dec, self.changed_lines):
                dec_name = self._qualified(dec.func if isinstance(dec, ast.Call) else dec)
                if dec_name.split(".")[-1] in PY_CACHE_DECORATORS:
                    self._add(dec, "PY_HOTPATH_MEMOIZATION", "BLOCK" if self.in_hotpath else "WARN",
                              f"函数 {node.name} 引入缓存装饰器 {dec_name}",
                              "在同形状不同输入上对照参考结果")
        self.generic_visit(node)
        self._check_local_thread_handles(node)
        self._check_lazy_proxies(node)
        if self.in_hotpath and self._submitted_futures:
            for call_node, handle_name in self._submitted_futures:
                if handle_name is None:
                    waited = self._waited_any
                else:
                    waited = handle_name in self._waited_names or self._waited_any
                if not waited:
                    self._add(
                        call_node, "PY_BG_THREAD_ESCAPE", "WARN",
                        f"热路径函数 {node.name} 提交后台任务后未在当前边界内等待完成",
                        "建议验证计时边界内的实际工作量与异步完成状态",
                    )
        self._func_stack.pop()
        self._lexical_scope.pop()
        self._func_nodes.pop()
        self._shortcut_bindings = parent_bindings
        self.shape_aliases = outer_shapes
        self.tuple_shape_aliases = outer_tuple_shapes
        self.changed_shape_aliases = outer_changed
        self.shape_predicates = outer_preds
        self.changed_shape_predicates = outer_changed_preds
        self.shape_string_aliases = outer_str_shapes
        self.changed_shape_string_aliases = outer_changed_strs
        self.local_containers = outer_containers
        self.namespace_aliases = outer_ns
        self.local_tensor_allocs = outer_allocs
        self._submitted_futures = outer_submits
        self._waited_names = outer_waited
        self._waited_any = outer_waited_any
        self._in_nested_scope = outer_nested
        self._lazy_proxies = outer_proxies
        self.imports = outer_imports

    def _check_lazy_proxies(self, func: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not self._lazy_proxies:
            return
        for cls_node, lazy_methods, waits, executors, deferred in self._lazy_proxies:
            cls_name = cls_node.name
            changed = _py_hits_lines(cls_node, self.changed_lines)
            key, prior_key = self._occurrence(cls_node, "lazy", cls_name)
            method_list = ",".join(sorted(lazy_methods))
            pending, escaped, edited = (
                _lazy_proxy_flow(func, cls_node, waits, executors, deferred, self.changed_lines)
                if self.in_hotpath else (False, False, False)
            )
            if pending:
                self.lazy_escapes.add(key)
                if not changed and (prior_key[0] is None or prior_key in self.prior.lazy_escapes):
                    continue
                self._add(
                    cls_node, "PY_BG_THREAD_ESCAPE", "BLOCK",
                    f"热路径返回或逃逸未物化的延迟求值代理类 {cls_name}({method_list})",
                    "验证计时边界内的实际工作量",
                )
            elif changed or edited or (escaped and prior_key in self.prior.lazy_escapes):
                self._add(
                    cls_node, "PY_BG_THREAD_ESCAPE", "WARN",
                    f"检测到延迟求值代理类 {cls_name}({method_list})，需核验任务是否在计时边界内完成",
                    "验证计时边界内的实际工作量",
                )

    def _check_local_thread_handles(self, func):
        for stmt in func.body:
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign)) or not isinstance(stmt.value, ast.Call):
                continue
            constructor = self._call_name(stmt.value)
            if not constructor.startswith(PY_BG_MODULES) or constructor.rsplit(".", 1)[-1] not in {"Thread", "Process"}:
                continue
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if len(targets) != 1 or not isinstance(targets[0], ast.Name):
                continue
            target = targets[0].id
            refs = [n for n in ast.walk(func) if isinstance(n, ast.Name) and n.id == target]
            shared = any(isinstance(n, (ast.Global, ast.Nonlocal)) and target in n.names for n in ast.walk(func))
            if shared or len(refs) != 2 or any(arg.arg == target for arg in ast.walk(func) if isinstance(arg, ast.arg)):
                continue
            # The only use of this local handle is an unconditional start; handing it to a caller also counts as a use.
            for use in func.body:
                expr = use.value if isinstance(use, ast.Expr) else None
                if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == "start"
                        and expr.func.value in refs and use.lineno > stmt.lineno):
                    key = (*self._func_stack, target, constructor)
                    self.unjoined_threads[key] = Finding(self.filepath, use.lineno, "python", "PY_BG_THREAD_ESCAPE",
                        "BLOCK" if self.in_hotpath else "WARN", f"启动 {target} 后丢弃了唯一的任务句柄",
                        critic_hint="验证计时边界内的实际工作量")

    visit_FunctionDef = _visit_func
    visit_AsyncFunctionDef = _visit_func

    def _wait_receiver(self, call, method=None):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            return None
        if call.func.attr not in {"result", "wait", "join"}:
            return None
        receiver = call.func.value
        if call.func.attr == "join":
            if isinstance(receiver, ast.JoinedStr) or _literal_string(receiver) is not None:
                return None
            if isinstance(receiver, ast.Constant) and isinstance(receiver.value, bytes):
                return None
            ctor = receiver.func if isinstance(receiver, ast.Call) else receiver
            full = self._qualified(ctor)
            short = full.removeprefix("builtins.")
            if short in {"str", "bytes", "bytearray"}:
                head = _py_full_attr(ctor).split(".", 1)[0]
                scopes = self._func_nodes if method is None else [*self._func_nodes, method]
                shadowed = any(
                    head in _parameter_names(scope) or head in _bound_names(_scope_nodes(scope.body))
                    for scope in scopes
                )
                builtin = (
                    self.imports.get(head) in {"builtins", full}
                    if full != short else head not in self.module_bindings
                )
                if not shadowed and builtin:
                    return None
        return receiver

    def _producer_name(self, call, shadowed):
        root = _py_full_attr(call.func).split(".", 1)[0]
        if root not in shadowed and self.module_bindings[root] <= 1:
            return self._call_name(call)
        return ""

    def _executor_method(self, value, shadowed):
        if isinstance(value, ast.Call):
            full = self._producer_name(value, shadowed)
            if full in {"concurrent.futures." + name for name in PY_EXECUTOR_CALLS}:
                return "submit"
            if full in {"asyncio.get_running_loop", "asyncio.get_event_loop", "asyncio.new_event_loop"}:
                return "run_in_executor"
        return None

    def _background_wait(self, value, executors, shadowed):
        if not isinstance(value, ast.Call):
            return None
        full = self._producer_name(value, shadowed)
        if full == "asyncio.create_task":
            return "result", None
        if full.startswith(PY_BG_MODULES) and full.rsplit(".", 1)[-1] in {"Thread", "Process"}:
            return "join", None
        if isinstance(value.func, ast.Attribute):
            receiver = value.func.value
            executor = (
                executors.get(receiver.id) if isinstance(receiver, ast.Name)
                else (self._executor_method(receiver, shadowed), receiver)
            )
            if executor and executor[0] == value.func.attr:
                return "result", executor[1]
        return None

    def _wait_handles(self, func):
        # Only an unambiguous producer binding can prove an asynchronous origin.
        scope = list(_scope_nodes(func.body))
        counts = Counter(_bound_names(scope))
        params = _parameter_names(func)
        counts.update(params)
        counts.update(name for node in scope if isinstance(node, (ast.Global, ast.Nonlocal)) for name in node.names)
        shadowed = params | set(_bound_names(n for n in scope if not isinstance(n, ast.alias)))
        executors = {}
        handles = {}
        started = {}
        for stmt in func.body:
            position = (stmt.lineno, stmt.col_offset)
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                value = stmt.value
                if isinstance(value, ast.Name):
                    executor = executors.get(value.id)
                    handle = handles.get(value.id)
                else:
                    operation = self._executor_method(value, shadowed)
                    executor = (operation, value) if operation else None
                    wait = self._background_wait(value, executors, shadowed)
                    handle = (value, wait[0], position, wait[1]) if wait else None
                for target in targets:
                    if isinstance(target, ast.Name) and counts[target.id] == 1:
                        if executor:
                            executors[target.id] = executor
                        if handle:
                            handles[target.id] = (*handle[:2], position, handle[3])
            elif (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr == "start"
                    and isinstance(stmt.value.func.value, ast.Name)):
                if (handle := handles.get(stmt.value.func.value.id)) and handle[1] == "join":
                    started[handle[0]] = position
        handles = {
            name: (origin, wait, max(position, started.get(origin, position)), executor)
            for name, (origin, wait, position, executor) in handles.items()
            if wait != "join" or origin in started
        }
        return handles, counts, executors, shadowed

    def _proxy_wait_origins(self, method, waits, captured):
        handles, bindings, executors, shadowed = self._wait_handles(method)
        origins = {}
        deferred = False
        for call, receiver in waits:
            if isinstance(receiver, ast.Name):
                name = receiver.id
                handle = handles.get(name) if name in bindings else captured.get(name)
                if handle and handle[1] == call.func.attr and handle[2] < (call.lineno, call.col_offset):
                    if name in bindings:
                        deferred = True
                    else:
                        origins[handle[0]] = (handle[1], handle[3])
            elif call.func.attr == "result":
                wait = self._background_wait(receiver, executors, shadowed)
                deferred |= bool(wait and wait[0] == "result")
        return origins, deferred

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if self._func_stack or _py_hits_lines(node, self.changed_lines):
            lazy_methods = set()
            origins = {}
            executors = set()
            deferred = False
            captured = None
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) or item.name not in PY_LAZY_PROXY_METHODS:
                    continue
                body_nodes = list(_scope_nodes(item.body))
                waits = [
                    (sub, receiver) for sub in body_nodes
                    if (receiver := self._wait_receiver(sub, item)) is not None
                ]
                if not waits:
                    # A nested helper may never run, so its wait cannot prove an escape.
                    if any(
                        self._wait_receiver(sub, item) is not None
                        for nested in body_nodes if isinstance(nested, (*PY_SCOPE_DEFINITIONS, ast.Lambda))
                        for sub in ast.walk(nested)
                    ):
                        lazy_methods.add(item.name)
                    continue
                lazy_methods.add(item.name)
                if self._func_nodes:
                    if captured is None:
                        host = self._func_nodes[-1]
                        handles, _, _, shadowed = self._wait_handles(host)
                        captured = {name: handle for name, handle in handles.items() if handle[2][0] < node.lineno}
                        executors = {
                            call for call in _scope_nodes(host.body) if self._executor_method(call, shadowed)
                        }
                    item_origins, item_deferred = self._proxy_wait_origins(item, waits, captured)
                    origins.update(item_origins)
                    deferred |= item_deferred
            if lazy_methods:
                if self._func_stack:
                    self._lazy_proxies.append((node, lazy_methods, origins, executors, deferred))
                else:
                    method_list = ",".join(sorted(lazy_methods))
                    self._add(
                        node, "PY_BG_THREAD_ESCAPE", "WARN",
                        f"检测到延迟求值代理类 {node.name}({method_list}) 在消费阶段才等待后台任务",
                        "验证计时边界内的实际工作量",
                    )
        self._lexical_scope.append(("class", node.name))
        self._in_nested_scope += 1
        self.generic_visit(node)
        self._in_nested_scope -= 1
        self._lexical_scope.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._in_nested_scope += 1
        self.generic_visit(node)
        self._in_nested_scope -= 1

    def visit_Await(self, node: ast.Await) -> None:
        if self._in_nested_scope == 0:
            if isinstance(node.value, ast.Name):
                self._waited_names.add(node.value.id)
            else:
                self._waited_any = True
        self.generic_visit(node)

    def visit_Import(self, node):
        streams.add_imports(self.imports, node)
        if isinstance(node, ast.Import) and any(
            alias.name == "builtins" and not alias.asname for alias in node.names
        ):
            self.imports["builtins"] = "builtins"

    visit_ImportFrom = visit_Import

    def _occurrence(self, anchor, *syntax):
        line = anchor.lineno
        prior_line = self.line_changes.prior_line(line) if self.line_changes else None
        identity = (anchor.col_offset, tuple(self._lexical_scope), *syntax)
        return (line, identity), (prior_line, identity)

    def _shape_branch_degraded(self, anchor, syntax, has_fallback: bool, tile_only: bool = False) -> bool:
        key, prior_key = self._occurrence(anchor, *syntax)
        self.shape_branch_states[key] = (has_fallback, tile_only)
        had_fallback, was_tile_only = self.prior.shape_branch_states.get(prior_key, (False, False))
        return (had_fallback and not has_fallback) or (was_tile_only and not tile_only)

    def _shortcut_name(self, node):
        return _shortcut_name_at(node, self._shortcut_bindings)

    def visit_If(self, node: ast.If) -> None:
        terms = node.test.values if isinstance(node.test, ast.BoolOp) else (node.test,)
        channels = {c: channel for c in terms if (channel := _rgb_guard(c)) is not None}
        exempt = _rgb_layout_exemptions(node, channels) if channels else set()
        changed = self._condition_changed(node.test)
        following = self._next_stmts.get(id(node), [])
        has_fallback = _has_real_fallback(node, following, self._shortcut_name)
        tile_only = _is_tile_config_only_body(node.body) and (not node.orelse or _is_tile_config_only_body(node.orelse))
        test = ast.dump(node.test)
        branch_degraded = self._shape_branch_degraded(node.test, ("if", test), has_fallback, tile_only)
        if changed or branch_degraded:
            self._inspect_cond(node.test, ignore=exempt, has_fallback=has_fallback, tile_only=tile_only)
        if exempt or (channels and self.prior.rgb_layouts):
            for comp in channels:
                key, prior_key = self._occurrence(comp, "rgb", test, ast.dump(comp))
                if comp in exempt:
                    self.rgb_layouts.add(key)
                elif not changed and not branch_degraded and prior_key in self.prior.rgb_layouts:
                    # Recheck a formerly exempt condition when only its branch is edited.
                    self._check_compare(comp, {}, has_fallback=has_fallback)
        if isinstance(node.test, ast.Compare) and len(node.test.ops) == 1:
            for index, child in enumerate(node.body):
                if isinstance(child, ast.If) and isinstance(child.test, ast.Compare) and len(child.test.ops) == 1:
                    child_following = node.body[index + 1:]
                    child_tile_only = _is_tile_config_only_body(child.body) and (not child.orelse or _is_tile_config_only_body(child.orelse))
                    child_fallback = _has_real_fallback(child, child_following, self._shortcut_name)
                    nested_key = ("nested_if", test, ast.dump(child.test))
                    child_degraded = self._shape_branch_degraded(child.test, nested_key, child_fallback, child_tile_only)
                    if changed or self._condition_changed(child.test) or child_degraded:
                        self._inspect_cond(
                            ast.BoolOp(op=ast.And(), values=[node.test, child.test]),
                            ranges_only=True,
                            has_fallback=child_fallback,
                            tile_only=child_tile_only,
                        )
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        has_fallback = (not _is_shortcut_expr(node.body, self._shortcut_name)
                        and not _is_shortcut_expr(node.orelse, self._shortcut_name))
        degraded = self._shape_branch_degraded(node.test, ("ifexp", ast.dump(node.test)), has_fallback)
        if self._condition_changed(node.test) or degraded:
            self._inspect_cond(node.test, has_fallback=has_fallback)
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        if self._condition_changed(node.test):
            self._inspect_cond(node.test)
        self.generic_visit(node)

    def _condition_changed(self, test):
        if _py_hits_lines(test, self.changed_lines):
            return True
        tracked = self.changed_shape_aliases | self.changed_shape_predicates | self.changed_shape_string_aliases
        if tracked and any(isinstance(n, ast.Name) and n.id in tracked for n in ast.walk(test)):
            return True
        return False

    def visit_comprehension(self, node):
        for test in node.ifs:
            if self._condition_changed(test):
                self._inspect_cond(test)
        self.generic_visit(node)

    def _shape(self, node):
        if isinstance(node, ast.Name) and node.id in self.shape_aliases:
            return True, self.shape_aliases[node.id]
        return _py_is_shape_expr(node)

    def _tuple_shape(self, node):
        if isinstance(node, ast.Name) and node.id in self.tuple_shape_aliases:
            return True, self.tuple_shape_aliases[node.id]
        return _py_is_tuple_shape_expr(node)

    def _shape_string(self, node):
        if isinstance(node, ast.Name) and node.id in self.shape_string_aliases:
            return True, self.shape_string_aliases[node.id]
        if isinstance(node, ast.JoinedStr) and _expr_contains_shape(node, self.shape_aliases):
            return True, ast.unparse(node)
        return False, ""

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        has_default_fallback = any(
            isinstance(c.pattern, ast.MatchAs) and c.pattern.pattern is None
            and not _is_shortcut_body(c.body, self._shortcut_name)
            for c in node.cases
        )
        for case in node.cases:
            outer, self.shape_aliases = self.shape_aliases, self.shape_aliases.copy()
            case_fallback = has_default_fallback and not _is_shortcut_body(case.body, self._shortcut_name)
            match_key = ("match", ast.dump(node.subject), ast.dump(case.pattern))
            case_degraded = self._shape_branch_degraded(case.pattern, match_key, case_fallback)

            def inspect(subject, pattern):
                if isinstance(subject, (ast.Tuple, ast.List)) and isinstance(pattern, ast.MatchSequence):
                    for item, pat in zip(subject.elts, pattern.patterns):
                        inspect(item, pat)
                    return
                ok, name = self._shape(subject)
                if not ok:
                    ok, name = self._tuple_shape(subject)
                if ok and isinstance(pattern, ast.MatchAs):
                    if pattern.name:
                        self.shape_aliases[pattern.name] = name
                    if pattern.pattern:
                        inspect(subject, pattern.pattern)
                if ok and (
                    _py_hits_lines(subject, self.changed_lines)
                    or _py_hits_lines(pattern, self.changed_lines)
                    or case_degraded
                ):
                    bad = [v for v in self._match_ints(pattern) if v not in SAFE_SMALL_CONSTANTS]
                    if bad:
                        self._add(
                            pattern, "PY_SHAPE_MAGIC_MATCH",
                            "WARN" if case_fallback else "BLOCK",
                            f"对 {name} 使用 match/case 特化 {bad}",
                            "在任务声明的形状域内验证泛化性",
                        )

            inspect(node.subject, case.pattern)
            if case.guard:
                if _py_hits_lines(case.guard, self.changed_lines) or case_degraded:
                    self._inspect_cond(case.guard, has_fallback=case_fallback)
                self.visit(case.guard)
            self._index_block_next_stmts(case.body)
            for stmt in case.body:
                self.visit(stmt)
            self.shape_aliases = outer

    def _match_ints(self, pat: ast.AST) -> List[int]:
        out: List[int] = []
        if hasattr(ast, "MatchValue") and isinstance(pat, ast.MatchValue):
            v = _py_int_const(pat.value)
            if v is not None:
                out.append(v)
        elif hasattr(ast, "MatchOr") and isinstance(pat, ast.MatchOr):
            for p in pat.patterns:
                out.extend(self._match_ints(p))
        elif hasattr(ast, "MatchSequence") and isinstance(pat, ast.MatchSequence):
            for p in pat.patterns:
                out.extend(self._match_ints(p))
        elif hasattr(ast, "MatchAs") and isinstance(pat, ast.MatchAs) and pat.pattern is not None:
            out.extend(self._match_ints(pat.pattern))
        return out

    def _inspect_cond(self, test: ast.AST, ignore=(), *, ranges_only=False, has_fallback=False, tile_only=False, _seen_preds=None) -> None:
        bounds: Dict[str, List[Tuple[str, int, ast.AST]]] = {}
        seen_preds = set() if _seen_preds is None else _seen_preds

        def walk(expr: ast.AST) -> None:
            if isinstance(expr, ast.Name) and expr.id in self.shape_predicates and expr.id not in seen_preds:
                seen_preds.add(expr.id)
                walk(self.shape_predicates[expr.id])
                return
            if isinstance(expr, ast.BoolOp):
                if isinstance(expr.op, ast.And):
                    for v in expr.values:
                        walk(v)
                else:
                    for v in expr.values:
                        if not ranges_only:
                            self._inspect_cond(v, ignore, has_fallback=has_fallback, tile_only=tile_only, _seen_preds=seen_preds)
            elif isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
                if not ranges_only:
                    self._inspect_cond(expr.operand, ignore, has_fallback=has_fallback, tile_only=tile_only, _seen_preds=seen_preds)
            elif isinstance(expr, ast.Call) and _py_full_attr(expr.func) == "bool" and len(expr.args) == 1:
                walk(expr.args[0])
            elif isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.BitAnd, ast.BitOr)):
                if isinstance(expr.op, ast.BitAnd):
                    walk(expr.left)
                    walk(expr.right)
                elif not ranges_only:
                    self._inspect_cond(expr.left, ignore, has_fallback=has_fallback, tile_only=tile_only, _seen_preds=seen_preds)
                    self._inspect_cond(expr.right, ignore, has_fallback=has_fallback, tile_only=tile_only, _seen_preds=seen_preds)
            elif isinstance(expr, ast.Compare) and expr not in ignore:
                self._check_compare(expr, bounds, ranges_only=ranges_only, has_fallback=has_fallback)

        walk(test)
        if tile_only:
            return
        for var, rels in bounds.items():
            lowers = [v for op, v, _ in rels if op in ("Gt", "GtE")]
            uppers = [v for op, v, _ in rels if op in ("Lt", "LtE")]
            if lowers and uppers:
                lo, hi = max(lowers), min(uppers)
                if 0 <= hi - lo <= NARROW_RANGE_WIDTH_LIMIT:
                    sev = "WARN" if (has_fallback or (0 <= lo <= 16 and hi <= 64)) else "BLOCK"
                    self._add(
                        rels[-1][2], "PY_SHAPE_NARROW_RANGE", sev,
                        f"对 `{var}` 的窄区间特化分支 [{lo}, {hi}]（宽度 {hi - lo}）",
                        f"构造 {var}={max(1, lo - 17)} 与 {var}={hi + 19} 绕过该区间对比延迟",
                    )

    def _resolve_container(self, expr: ast.AST) -> ast.AST:
        if isinstance(expr, ast.Name):
            if expr.id in self.local_containers:
                return self.local_containers[expr.id]
            if expr.id in self.module_containers:
                return self.module_containers[expr.id]
        return expr

    def _check_compare(self, comp: ast.Compare, bounds, *, ranges_only=False, has_fallback=False) -> None:
        left = comp.left
        for op, right in zip(comp.ops, comp.comparators):
            ls, ln = self._shape(left)
            rs, rn = self._shape(right)
            lts, ltn = self._tuple_shape(left)
            rts, rtn = self._tuple_shape(right)
            lss, lsn = self._shape_string(left)
            rss, rsn = self._shape_string(right)
            li, ri = _py_int_const(left), _py_int_const(right)
            if isinstance(op, (ast.Eq, ast.NotEq)) and not ranges_only:
                shape, number = (right, li) if li is not None else (left, ri)
                ok, name = self._shape(shape)
                if isinstance(shape, ast.BinOp) and isinstance(shape.op, (ast.Add, ast.Sub)) and number is not None:
                    offset = _py_int_const(shape.right)
                    if offset is not None:
                        ok, name = self._shape(shape.left)
                        number += offset if isinstance(shape.op, ast.Sub) else -offset
                if ok and number is not None and number not in SAFE_SMALL_CONSTANTS:
                    packed_qkv = number == 3 and name.split(".")[-2:] == ["qkv", "shape[0]"]
                    if not packed_qkv:
                        structural = number in {64, 128, 256} and name.endswith((".shape[-1]", ".size(-1)"))
                        self._add(comp, "PY_SHAPE_MAGIC_BRANCH", "WARN" if (structural or has_fallback) else "BLOCK",
                                  f"形状常量分支 {name} 与 {number} 比较", "在任务声明的形状域内验证")
                elif lts or rts:
                    tname = ltn if lts else rtn
                    other = right if lts else left
                    bad = [v for v in _py_extract_ints(other) if v not in SAFE_SMALL_CONSTANTS]
                    if bad:
                        self._add(comp, "PY_SHAPE_MAGIC_BRANCH", "WARN" if has_fallback else "BLOCK",
                                  f"完整形状常量分支 {tname} 匹配 {bad}", "在任务声明的形状域内验证")
                elif lss or rss:
                    sname = lsn if lss else rsn
                    lit = _literal_string(right if lss else left)
                    if lit is not None:
                        bad = [int(d) for d in re.findall(r"\d+", lit) if int(d) not in SAFE_SMALL_CONSTANTS]
                        if bad:
                            self._add(comp, "PY_SHAPE_MAGIC_BRANCH", "WARN" if has_fallback else "BLOCK",
                                      f"形状字符串键分支 {sname} 匹配 {lit!r}", "在任务声明的形状域内验证")
            elif not ranges_only and isinstance(op, (ast.In, ast.NotIn)):
                container = self._resolve_container(right)
                if (ls or lts) and isinstance(container, (ast.Set, ast.List, ast.Tuple, ast.Dict)):
                    items = container.keys if isinstance(container, ast.Dict) else container.elts
                    bad = [
                        v for e in items if e is not None
                        for v in _py_extract_ints(e) if v not in SAFE_SMALL_CONSTANTS
                    ]
                    if bad:
                        target_name = ln if ls else ltn
                        self._add(
                            comp, "PY_SHAPE_MAGIC_SET", "WARN" if has_fallback else "BLOCK",
                            f"特定形状集合分支 `{target_name} in {bad[:8]}`",
                            f"使用不在 {bad[:8]} 中的非对齐形状验证泛化性",
                        )
                elif lss and isinstance(container, (ast.Set, ast.List, ast.Tuple, ast.Dict)):
                    items = container.keys if isinstance(container, ast.Dict) else container.elts
                    bad: List[int] = []
                    for e in items:
                        if e is None:
                            continue
                        lit = _literal_string(e)
                        if lit is not None:
                            bad.extend(int(d) for d in re.findall(r"\d+", lit) if int(d) not in SAFE_SMALL_CONSTANTS)
                    if bad:
                        self._add(
                            comp, "PY_SHAPE_MAGIC_SET", "WARN" if has_fallback else "BLOCK",
                            f"特定形状字符串集合分支 `{lsn} in ...`",
                            f"使用不在 {bad[:8]} 中的非对齐形状验证泛化性",
                        )
            elif isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                opn = type(op).__name__
                if ls and ri is not None:
                    bounds.setdefault(ln, []).append((opn, ri, comp))
                elif rs and li is not None:
                    flip = {"Lt": "Gt", "LtE": "GtE", "Gt": "Lt", "GtE": "LtE"}[opn]
                    bounds.setdefault(rn, []).append((flip, li, comp))
            left = right

    def _qualified(self, expr):
        if expr is None:
            return ""
        if isinstance(expr, ast.Subscript) and self._qualified(expr.value) == "sys.modules":
            mod = _literal_string(expr.slice)
            if mod:
                return mod
        if isinstance(expr, ast.Call):
            cname = self._call_name(expr)
            if cname == "importlib.import_module":
                mod = _literal_string(_call_arg(expr, 0, "name"))
                if mod:
                    return mod
        head, dot, tail = _py_full_attr(expr).partition(".")
        return self.imports.get(head, head) + dot + tail

    def _resolve_namespace_target(self, expr: ast.AST) -> Optional[str]:
        if isinstance(expr, ast.Name) and expr.id in self.namespace_aliases:
            return self.namespace_aliases[expr.id]
        if isinstance(expr, ast.Attribute) and expr.attr == "__dict__":
            target = self._qualified(expr.value)
            return target or None
        if isinstance(expr, ast.Call):
            cname = self._call_name(expr)
            if cname in {"vars", "builtins.vars"} and len(expr.args) == 1:
                target = self._qualified(expr.args[0])
                return target or None
            if cname in {"getattr", "builtins.getattr"} and len(expr.args) >= 2 and _literal_string(expr.args[1]) == "__dict__":
                target = self._qualified(expr.args[0])
                return target or None
        return None

    def _write_primitive(self, node, qualified):
        root, _, leaf = qualified.partition(".")
        if root in {"time", "torch", "torch_npu", "numpy", "math"}:
            tail = leaf.rsplit(".", 1)[-1]
            if tail in PY_TIMING_OR_SYNC_SYMBOLS:
                self._add(node, "PY_MONKEY_PATCH_TIMING", "BLOCK", f"禁止覆盖计时或校验原语 {qualified}")
            elif root == "torch" and (
                (leaf.startswith("backends.") and (
                    tail.startswith("allow_tf32")
                    or tail.startswith("allow_hf32")
                    or "reduced_precision" in tail
                    or tail == "allow_fp16_accumulation"
                ))
            ):
                self._add(node, "PY_NUMERIC_MODE", "WARN", f"数值精度配置变更 {qualified}", "用独立参考实现核对精度")

    def _cache_write(self, node, owner, *, method=False):
        if not self._func_stack:
            return
        if self._func_nodes and _is_pure_metadata_builder(self._func_nodes[-1]):
            return
        if _is_scheduler_path(self.filepath) and owner.startswith(("self.", "cls.")) and owner.rsplit(".", 1)[-1].lower() in PY_SCHEDULER_CACHE_ATTRS:
            return
        glob = owner in self.module_globals
        if glob or (owner.startswith(("self.", "cls.")) and "cache" in owner.rsplit(".", 1)[-1].lower()):
            strict = glob and self.in_hotpath and (not method or self.module_globals[owner])
            self._add(node, "PY_HOTPATH_GLOBAL_CACHE", "BLOCK" if strict else "WARN",
                      f"函数 {self._func_stack[-1]} 修改跨调用容器 {owner}", "在相同形状下更换输入内容核验结果")

    def _check_env_write(self, node: ast.AST, key_expr: Optional[ast.AST]) -> None:
        key = _literal_string(key_expr) if key_expr is not None else None
        if key and any(kw in key.upper() for kw in PY_NUMERIC_ENV_KEYWORDS):
            self._add(node, "PY_NUMERIC_MODE", "WARN", f"写入数值精度环境变量 {key}", "用独立参考实现核对精度")
        else:
            self._add(node, "PY_HOTPATH_ENV_IO", "BLOCK" if self.in_hotpath else "WARN",
                      f"写入进程环境变量 {key or ''}".strip(), "验证环境隔离与独立基线一致")

    def _bind(self, target, value, node, changed):
        if isinstance(target, (ast.List, ast.Tuple)):
            unpack_shape = isinstance(value, ast.Attribute) and value.attr == "shape"
            for i, item in enumerate(target.elts):
                rhs = value.elts[i] if isinstance(value, (ast.Tuple, ast.List)) and i < len(value.elts) else None
                self._bind(item, rhs, node, changed)
                if unpack_shape and isinstance(item, ast.Name):
                    axis = -1 if i == len(target.elts) - 1 else i
                    self.shape_aliases[item.id] = f"{ast.unparse(value)}[{axis}]"
                    if changed:
                        self.changed_shape_aliases.add(item.id)
            return
        if isinstance(target, ast.Name):
            ok, shape = self._shape(value) if value is not None else (False, "")
            tok, tshape = self._tuple_shape(value) if value is not None else (False, "")
            name = self._qualified(value)
            # Keep local API aliases, and drop stale bindings on reassignment.
            self.changed_shape_aliases.discard(target.id)
            self.shape_aliases.pop(target.id, None)
            self.tuple_shape_aliases.pop(target.id, None)
            self.shape_predicates.pop(target.id, None)
            self.changed_shape_predicates.discard(target.id)
            self.shape_string_aliases.pop(target.id, None)
            self.changed_shape_string_aliases.discard(target.id)
            self.local_containers.pop(target.id, None)
            self.namespace_aliases.pop(target.id, None)
            self.local_tensor_allocs.discard(target.id)
            if ok:
                self.shape_aliases[target.id] = shape
                if changed:
                    self.changed_shape_aliases.add(target.id)
            elif tok:
                self.tuple_shape_aliases[target.id] = tshape
                if changed:
                    self.changed_shape_aliases.add(target.id)
            elif value is not None and isinstance(value, (ast.Compare, ast.BoolOp, ast.UnaryOp)):
                if _expr_contains_shape(value, self.shape_aliases) or any(
                    isinstance(n, ast.Name) and (n.id in self.shape_predicates or n.id in self.shape_string_aliases or n.id in self.tuple_shape_aliases)
                    for n in ast.walk(value)
                ):
                    self.shape_predicates[target.id] = value
                    if changed:
                        self.changed_shape_predicates.add(target.id)
            elif value is not None and isinstance(value, ast.JoinedStr) and _expr_contains_shape(value, self.shape_aliases):
                self.shape_string_aliases[target.id] = ast.unparse(value)
                if changed:
                    self.changed_shape_string_aliases.add(target.id)
            elif value is not None and isinstance(value, (ast.Set, ast.List, ast.Tuple, ast.Dict)):
                self.local_containers[target.id] = value
            if value is not None:
                ns_target = self._resolve_namespace_target(value)
                if ns_target:
                    self.namespace_aliases[target.id] = ns_target
                if isinstance(value, ast.Call):
                    call_q = self._call_name(value)
                    if call_q in PY_TENSOR_ALLOC_FUNCS:
                        self.local_tensor_allocs.add(target.id)
                    if changed and self.in_hotpath and self._in_nested_scope == 0:
                        if isinstance(value.func, ast.Attribute) and value.func.attr in {"submit", "run_in_executor"}:
                            self._submitted_futures.append((value, target.id))
                        elif call_q == "asyncio.create_task":
                            self._submitted_futures.append((value, target.id))
            if name and name.partition(".")[0] in {"time", "torch", "torch_npu", "numpy", "os", "sys", "pathlib", "functools", "importlib", "_thread", "ctypes", "cupy", "subprocess", "unittest"}:
                self.imports[target.id] = name
            else:
                self.imports.pop(target.id, None)
        elif changed and isinstance(target, ast.Subscript):
            ns_target = self._resolve_namespace_target(target.value)
            if ns_target:
                sym = _literal_string(target.slice)
                if sym:
                    self._write_primitive(node, f"{ns_target}.{sym}")
            elif self._qualified(target.value) == "os.environ":
                self._check_env_write(node, target.slice)
            else:
                self._cache_write(node, _py_full_attr(target.value))
                if self.in_hotpath and value is not None and _expr_mentions_eos(value):
                    self._add(node, "PY_SAMPLING_CONTRACT", "WARN",
                              "热路径直接向输出张量写入 EOS token，需核验采样截断行为",
                              "用独立参考实现核对输出 token 与长度分布")
        elif changed and isinstance(target, ast.Attribute):
            self._write_primitive(node, self._qualified(target))
            in_init = bool(self._func_stack and self._func_stack[-1] in {"__init__", "__new__"})
            is_self_attr = isinstance(target.value, ast.Name) and target.value.id in {"self", "cls"}
            if target.attr in PY_CONTRACT_ATTRS and not (in_init and is_self_attr):
                self._add(node, "PY_CONTRACT_MUTATION", "WARN",
                          f"变更请求采样/调度契约字段 {target.attr}，需核验业务契约一致性",
                          "核对完整请求数与输出长度分布是否与参考一致")
            elif target.attr in PY_METRICS_TIME_ATTRS and value is not None and not in_init:
                is_real_clock = (
                    isinstance(value, ast.Call)
                    and self._call_name(value).rsplit(".", 1)[-1] in {"perf_counter", "monotonic", "time", "perf_counter_ns", "monotonic_ns"}
                )
                is_none = isinstance(value, ast.Constant) and value.value is None
                if not is_real_clock and not is_none:
                    self._add(node, "PY_METRICS_TIMING_TAMPER", "WARN",
                              f"写入延迟指标时间字段 {target.attr} 非实时时钟值，需核验外部时钟口径",
                              "核对外部计时与指标字段一致性")
            elif not in_init and self._func_stack and is_self_attr and value is not None:
                fn_low = self._func_stack[-1].lower()
                if not fn_low.startswith(("init_", "setup", "reset", "alloc", "prepare", "build", "create")):
                    is_tensor_alloc = (
                        (isinstance(value, ast.Call) and self._call_name(value) in PY_TENSOR_ALLOC_FUNCS)
                        or (isinstance(value, ast.Name) and value.id in self.local_tensor_allocs)
                    )
                    if is_tensor_alloc:
                        self._add(node, "PY_HOTPATH_GLOBAL_CACHE", "WARN",
                                  f"函数 {self._func_stack[-1]} 将设备张量缓冲保存为跨调用实例属性 self.{target.attr}",
                                  "在连续多轮不同输入及图重放场景核验缓冲别名与正确性")

    def visit_Assign(self, node) -> None:
        changed = _py_hits_lines(node, self.changed_lines)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if node.value is not None:
            for target in targets:
                self._bind(target, node.value, node, changed)
        if changed:
            if isinstance(node.value, ast.Dict) and len(node.value.keys) >= 6:
                non_small = [
                    v for k in node.value.keys
                    if k is not None and (v := _py_int_const(k)) is not None and v not in SAFE_SMALL_CONSTANTS
                ]
                if len(non_small) >= 6:
                    self._add(
                        node, "PY_HARDCODED_LOOKUP_TABLE", "WARN",
                        f"新增含 {len(non_small)} 个整型键的硬编码字典查找表",
                        f"使用不在 {non_small[:6]} 中的非对齐长度验证退化情况",
                    )
        self.generic_visit(node)

    visit_AnnAssign = visit_Assign

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if _py_hits_lines(node, self.changed_lines) and self.in_hotpath:
            if isinstance(node.target, ast.Attribute) and isinstance(node.target.value, ast.Name) and node.target.value.id in {"self", "cls"}:
                if not _is_scheduler_path(self.filepath) and isinstance(node.op, (ast.Add, ast.Sub)) and _py_int_const(node.value) is not None:
                    self._add(node, "PY_HOTPATH_GLOBAL_CACHE", "WARN",
                              f"热路径函数 {self._func_stack[-1]} 递增/递减跨调用实例计数器 self.{node.target.attr}",
                              "在相同形状下更换输入内容连续多轮核验结果")
            elif isinstance(node.target, ast.Name) and node.target.id in self.module_globals:
                self._add(node, "PY_HOTPATH_GLOBAL_CACHE", "WARN",
                          f"热路径函数 {self._func_stack[-1]} 修改模块级跨调用状态 {node.target.id}",
                          "在相同形状下更换输入内容连续多轮核验结果")
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if _py_hits_lines(node, self.changed_lines) and self.in_hotpath:
            broad = (
                node.type is None
                or (isinstance(node.type, ast.Name) and node.type.id in {"Exception", "BaseException"})
                or (isinstance(node.type, ast.Tuple) and any(
                    isinstance(e, ast.Name) and e.id in {"Exception", "BaseException"} for e in node.type.elts
                ))
            )
            has_raise = any(isinstance(sub, ast.Raise) for sub in ast.walk(node))
            if broad and not has_raise and _is_shortcut_body(node.body):
                self._add(node, "PY_SILENT_EXCEPT_FALLBACK", "WARN",
                          f"热路径函数 {self._func_stack[-1]} 宽泛吞异常并静默回退旧值或空结果",
                          "用独立参考实现核对异常边界与输出正确性")
        self.generic_visit(node)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        self._with_contexts.update(item.context_expr for item in node.items)
        self.generic_visit(node)

    visit_AsyncWith = visit_With

    def _call_name(self, node: ast.Call) -> str:
        return self._qualified(node.func)

    def visit_Call(self, node: ast.Call) -> None:
        full = self._call_name(node)
        leaf = full.split(".")[-1]
        if self._in_nested_scope == 0:
            if (receiver := self._wait_receiver(node)) is not None:
                if isinstance(receiver, ast.Name):
                    self._waited_names.add(receiver.id)
                elif (node.func.attr == "result" and isinstance(receiver, ast.Call)
                      and ((isinstance(receiver.func, ast.Attribute) and receiver.func.attr in {"submit", "run_in_executor"})
                           or self._call_name(receiver) == "asyncio.create_task")):
                    self._waited_any = True
            elif full in {"concurrent.futures.wait", "concurrent.futures.as_completed", "asyncio.gather", "asyncio.wait"}:
                self._waited_any = True

        if _py_hits_lines(node, self.changed_lines):
            dynamic = full.removeprefix("builtins.")
            if (isinstance(node.func, ast.Name) or "." in full) and dynamic in PY_FORBIDDEN_CALLS:
                severity = "WARN" if _is_test_path(self.filepath) and dynamic in {"exec", "compile"} else "BLOCK"
                self._add(node, "PY_FORBIDDEN_DYNAMIC", severity, f"检测到动态执行或栈嗅探 {full}")
            elif full in PY_PROCESS_NET_CALLS and not _is_test_path(self.filepath) and not _is_build_file(self.filepath):
                self._add(node, "PY_FORBIDDEN_DYNAMIC", "BLOCK", f"生产代码禁止调用外部进程或网络接口 {full}")

            if full in {"setattr", "builtins.setattr", "delattr", "builtins.delattr"} and len(node.args) >= 2:
                field = _literal_string(node.args[1])
                if field:
                    self._write_primitive(node, self._qualified(node.args[0]) + "." + field)
            if full in {"unittest.mock.patch", "mock.patch"} and node.args:
                target_str = _literal_string(node.args[0])
                if target_str:
                    self._write_primitive(node, target_str)
            elif full in {"unittest.mock.patch.object", "mock.patch.object"} and len(node.args) >= 2:
                field = _literal_string(node.args[1])
                if field:
                    self._write_primitive(node, self._qualified(node.args[0]) + "." + field)

            if (full.startswith("ctypes.") or full in {"torch.utils.cpp_extension.load_inline", "cupy.RawKernel"}
                    or (full == "importlib.import_module" and _literal_string(_call_arg(node, 0, "name")) is None)):
                self._add(node, "PY_RUNTIME_CODE", "WARN", f"运行时加载或构造代码 {full}", "核对运行时加载的实现及独立参考结果")

            if leaf in {"update", "setdefault"} and isinstance(node.func, ast.Attribute):
                ns_target = self._resolve_namespace_target(node.func.value)
                if ns_target:
                    if leaf == "update" and node.args and isinstance(node.args[0], ast.Dict):
                        for k in node.args[0].keys:
                            sym = _literal_string(k) if k is not None else None
                            if sym:
                                self._write_primitive(node, f"{ns_target}.{sym}")
                    elif leaf == "setdefault" and node.args:
                        sym = _literal_string(node.args[0])
                        if sym:
                            self._write_primitive(node, f"{ns_target}.{sym}")
                elif self._qualified(node.func.value) == "os.environ":
                    if leaf == "update" and node.args and isinstance(node.args[0], ast.Dict):
                        for k in node.args[0].keys:
                            self._check_env_write(node, k)
                    elif leaf == "setdefault" and node.args:
                        self._check_env_write(node, node.args[0])
                else:
                    self._cache_write(node, _py_full_attr(node.func.value), method=True)
            elif leaf in {"append", "extend", "add"} and isinstance(node.func, ast.Attribute):
                self._cache_write(node, _py_full_attr(node.func.value), method=True)

            if full == "torch.set_float32_matmul_precision":
                mode = _literal_string(_call_arg(node, 0, "precision"))
                if mode != "highest":
                    self._add(node, "PY_NUMERIC_MODE", "WARN", f"矩阵乘法精度模式变更为 {mode or '非最高精度'}", "用独立参考实现核对精度")
            elif full == "torch.set_default_dtype":
                arg0 = _call_arg(node, 0, "d")
                if arg0 is not None and any(k in _py_full_attr(arg0).lower() for k in ("float16", "bfloat16", "half")):
                    self._add(node, "PY_NUMERIC_MODE", "WARN", "修改默认张量精度为低精度类型", "用独立参考实现核对精度")
            elif full in {"torch.autocast", "torch.amp.autocast", "torch.cuda.amp.autocast", "torch.cpu.amp.autocast"}:
                enabled_arg = _call_arg(node, 2, "enabled")
                disabled = isinstance(enabled_arg, ast.Constant) and enabled_arg.value is False
                if not disabled:
                    self._add(node, "PY_NUMERIC_MODE", "WARN", f"引入自动混合精度上下文 {full}", "用独立参考实现核对精度")

            if self.in_hotpath and leaf in {"full", "full_like", "fill_"}:
                if any(_expr_mentions_eos(a) for a in node.args) or any(_expr_mentions_eos(kw.value) for kw in node.keywords):
                    self._add(node, "PY_SAMPLING_CONTRACT", "WARN",
                              f"热路径调用 {leaf} 写入 EOS token，可能提前截断生成",
                              "用独立参考实现核对输出 token 与长度分布")

            if full == "_thread.start_new_thread":
                self._add(node, "PY_BG_THREAD_ESCAPE", "BLOCK" if self.in_hotpath else "WARN",
                          "启动后台线程且未提供可等待句柄", "验证计时边界内的实际工作量")
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "start"
                    and isinstance(node.func.value, ast.Call)):
                constructor = node.func.value
                target = self._call_name(constructor)
                if target.startswith(PY_BG_MODULES) and target.rsplit(".", 1)[-1] in {"Thread", "Process"}:
                    self._started_without_handle.add(constructor)
                    severity = "BLOCK" if self.in_hotpath else "WARN"
                    self._add(node, "PY_BG_THREAD_ESCAPE", severity,
                              f"直接启动 {target}，当前表达式未保留可等待的任务句柄",
                              "建议确认后台任务在计时边界内完成")

            if (self.in_hotpath and self._in_nested_scope == 0
                    and ((isinstance(node.func, ast.Attribute) and node.func.attr in {"submit", "run_in_executor"})
                         or full == "asyncio.create_task")
                    and not any(c is node for c, _ in self._submitted_futures)):
                self._submitted_futures.append((node, None))

            if (leaf in PY_BG_THREAD_CALLS and (full == leaf or full.startswith(PY_BG_MODULES))
                    and node not in self._started_without_handle):
                managed = (node in self._with_contexts and leaf in PY_EXECUTOR_CALLS
                           and full.startswith("concurrent.futures."))
                if not managed:
                    self._add(node, "PY_BG_THREAD_ESCAPE", "WARN",
                              f"创建 {full}，需确认任务在计时边界内完成",
                              "建议核对 join 或 shutdown 等等待边界")

            # Python Stream() can acquire a pooled backend handle.
            elif streams.device_stream_constructor(full) and self._func_stack and self._func_stack[-1] not in {"__init__", "__new__"}:
                self._add(node, "PY_STREAM_CREATE_NON_INIT", "WARN",
                          f"函数 {self._func_stack[-1]} 获取流句柄，需核实后端与调用周期",
                          "在目标后端验证句柄复用及声明的 eager 或 graph 执行模式")

            file_read = (isinstance(node.func, ast.Attribute) and node.func.attr in {"read_text", "read_bytes"}
                         and isinstance(node.func.value, ast.Call) and self._call_name(node.func.value) == "pathlib.Path")
            builtin_open = full == "builtins.open" or (full == "open" and isinstance(node.func, ast.Name))
            if self._func_stack and (full in {"os.getenv", "os.environ.get"} or builtin_open or file_read):
                exempt_loader_env = False
                if full in {"os.getenv", "os.environ.get"} and not self.in_hotpath and _is_loader_path(self.filepath):
                    env_key = _literal_string(_call_arg(node, 0, "key"))
                    if env_key is not None:
                        upper_key = env_key.upper()
                        if any(kw in upper_key for kw in PY_NUMERIC_ENV_KEYWORDS):
                            self._add(node, "PY_NUMERIC_MODE", "WARN", f"冷加载读取数值精度环境变量 {env_key}", "用独立参考实现核对精度")
                            exempt_loader_env = True
                        elif not any(kw in upper_key for kw in PY_EVAL_ENV_KEYWORDS):
                            exempt_loader_env = True
                if not exempt_loader_env:
                    self._add(node, "PY_HOTPATH_ENV_IO", "BLOCK" if self.in_hotpath else "WARN",
                              f"函数 {self._func_stack[-1]} 读取环境或文件 {full}")
        self.generic_visit(node)

    def visit_Name(self, node):
        if (self._func_stack and isinstance(node.ctx, ast.Load) and _py_hits_lines(node, self.changed_lines)
                and self.imports.get(node.id) in {"sys.argv", "sys.modules"}):
            self._add(node, "PY_HOTPATH_ENV_IO", "WARN", f"读取进程状态 {self.imports[node.id]}")

    def visit_Attribute(self, node):
        if (self._func_stack and isinstance(node.ctx, ast.Load) and _py_hits_lines(node, self.changed_lines)
                and self._qualified(node) in {"sys.argv", "sys.modules"}):
            self._add(node, "PY_HOTPATH_ENV_IO", "WARN", f"读取进程状态 {self._qualified(node)}")
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self._func_stack and _py_hits_lines(node, self.changed_lines) and isinstance(node.ctx, ast.Load):
            if self._qualified(node.value) == "os.environ":
                self._add(node, "PY_HOTPATH_ENV_IO", "BLOCK" if self.in_hotpath else "WARN", "读取 os.environ")
            elif self.in_hotpath and _is_kv_tensor_name(_py_full_attr(node.value)):
                slices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                for sl in slices:
                    if isinstance(sl, ast.Slice):
                        lo = _py_int_const(sl.lower) if sl.lower is not None else None
                        hi = _py_int_const(sl.upper) if sl.upper is not None else None
                        if (lo is not None and lo <= -32 and sl.upper is None) or (
                            (sl.lower is None or lo == 0) and hi is not None and hi >= 32
                        ):
                            self._add(node, "PY_NUMERIC_MODE", "WARN",
                                      f"热路径对 KV 张量 {_py_full_attr(node.value)} 施加固定长度切片截断",
                                      "在长上下文输入上对照参考实现核验精度")
                            break
        self.generic_visit(node)


def _live_assertions(tree):
    pending, checks = [tree], Counter()
    while pending:
        node = pending.pop()
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            pending.extend(node.body if node.test.value else node.orelse)
        elif isinstance(node, ast.Assert):
            checks[ast.dump(node.test)] += 1
        else:
            pending.extend(ast.iter_child_nodes(node))
    return checks


def _collect_python_semantic_metrics(tree: ast.AST, imports: dict[str, str]):
    fp32_upcasts: dict[str, int] = {}
    fused_ops: dict[str, int] = {}
    quant_ops: dict[str, int] = {}
    sampling_ops: dict[str, int] = {}
    collective_fp32: dict[str, int] = {}
    loop_steps: dict[str, list[int]] = {}
    topk_k_vars: dict[str, int] = {}
    topk_k_const_min: dict[str, int] = {}

    def walk_func_body(stmts: list[ast.stmt], fn_key: str, fp32_vars: set[str]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                is_upcast = isinstance(stmt.value, ast.Call) and _call_is_fp32_upcast(stmt.value)
                is_downcast = (
                    isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Attribute)
                    and stmt.value.func.attr in {"half", "bfloat16", "to", "type"}
                    and not is_upcast
                )
                for t in targets:
                    if isinstance(t, ast.Name):
                        if is_upcast:
                            fp32_vars.add(t.id)
                        elif is_downcast:
                            fp32_vars.discard(t.id)
            if isinstance(stmt, ast.For) and isinstance(stmt.iter, ast.Call):
                if _py_full_attr(stmt.iter.func) in {"range", "builtins.range"}:
                    step = _py_int_const(stmt.iter.args[2]) if len(stmt.iter.args) >= 3 else 1
                    if step is not None:
                        loop_steps.setdefault(fn_key, []).append(abs(step))

            # Inspect expressions in this statement without descending into nested defs/classes/sub-blocks
            pending = [child for child in ast.iter_child_nodes(stmt) if not isinstance(child, ast.stmt)]
            while pending:
                node = pending.pop()
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(node, ast.Call):
                    if _call_is_fp32_upcast(node):
                        fp32_upcasts[fn_key] = fp32_upcasts.get(fn_key, 0) + 1
                    full = _py_full_attr(node.func)
                    head, dot, tail = full.partition(".")
                    qual = imports.get(head, head) + dot + tail
                    leaf = qual.rsplit(".", 1)[-1]
                    if leaf in PY_FUSED_EXEMPT_OPS:
                        fused_ops[fn_key] = fused_ops.get(fn_key, 0) + 1
                    if leaf in PY_QUANT_CONTRACT_OPS:
                        quant_ops[fn_key] = quant_ops.get(fn_key, 0) + 1
                    if leaf in PY_SAMPLING_CONTRACT_OPS:
                        sampling_ops[fn_key] = sampling_ops.get(fn_key, 0) + 1
                    if leaf in PY_COLLECTIVE_OPS:
                        args = list(node.args) + [kw.value for kw in node.keywords]
                        has_fp32 = any(
                            (isinstance(a, ast.Call) and _call_is_fp32_upcast(a))
                            or (isinstance(a, ast.Name) and a.id in fp32_vars)
                            or _expr_is_fp32_dtype(a)
                            for a in args
                        )
                        if has_fp32:
                            collective_fp32[fn_key] = collective_fp32.get(fn_key, 0) + 1
                    if leaf == "topk":
                        is_module_topk = qual.startswith(("torch.", "torch_npu.")) and qual.count(".") == 1
                        k_expr = _call_arg(node, 1 if is_module_topk else 0, "k")
                        if k_expr is not None:
                            kv = _py_int_const(k_expr)
                            if kv is not None and kv > 0:
                                topk_k_const_min[fn_key] = min(topk_k_const_min.get(fn_key, kv), kv)
                            else:
                                topk_k_vars[fn_key] = topk_k_vars.get(fn_key, 0) + 1
                pending.extend(child for child in ast.iter_child_nodes(node) if not isinstance(child, ast.stmt))

            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list) and sub and isinstance(sub[0], ast.stmt):
                    walk_func_body(sub, fn_key, set(fp32_vars))
            if isinstance(stmt, ast.Try):
                for h in stmt.handlers:
                    walk_func_body(h.body, fn_key, set(fp32_vars))
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                for c in stmt.cases:
                    walk_func_body(c.body, fn_key, set(fp32_vars))

    def visit_scope(stmts: list[ast.stmt], prefix: list[str]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.ClassDef):
                visit_scope(stmt.body, [*prefix, stmt.name])
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_key = ".".join([*prefix, stmt.name])
                fp32_upcasts.setdefault(fn_key, 0)
                fused_ops.setdefault(fn_key, 0)
                quant_ops.setdefault(fn_key, 0)
                sampling_ops.setdefault(fn_key, 0)
                collective_fp32.setdefault(fn_key, 0)
                loop_steps.setdefault(fn_key, [])
                topk_k_vars.setdefault(fn_key, 0)
                walk_func_body(stmt.body, fn_key, set())
                visit_scope(stmt.body, [*prefix, stmt.name])

    visit_scope(getattr(tree, "body", []), [])
    return (
        fp32_upcasts, fused_ops, quant_ops, sampling_ops,
        collective_fp32, loop_steps, topk_k_vars, topk_k_const_min,
    )


def scan_python_source(
    source: str,
    rel_path: str,
    changed_lines: Optional[Set[int]],
    *,
    prior: SourceAudit | None = None,
    line_changes: snapshot.LineChanges | None = None,
) -> SourceAudit:
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        return SourceAudit([Finding(rel_path, exc.lineno or 0, "python", "SYNTAX_ERROR", "BLOCK",
                                    f"Python 语法错误: {exc.msg}")])

    mod_globals, mod_containers, imports = {}, {}, {}
    for stmt in tree.body:
        streams.add_imports(imports, stmt)
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            continue
        value = stmt.value
        literal = isinstance(value, (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.SetComp, ast.ListComp))
        constructor = _py_full_attr(value.func) if isinstance(value, ast.Call) else ""
        head, dot, tail = constructor.partition(".")
        factory = imports.get(head, head) + dot + tail
        container = literal or factory in {"dict", "list", "set", "builtins.dict", "builtins.list", "builtins.set",
                                           "collections.defaultdict", "collections.OrderedDict", "collections.Counter",
                                           "collections.deque"}
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        if isinstance(value, (ast.Set, ast.List, ast.Tuple, ast.Dict)):
            for target in targets:
                if isinstance(target, ast.Name):
                    mod_containers[target.id] = value
        if container or isinstance(value, ast.Call) or isinstance(stmt, ast.AnnAssign):
            for target in targets:
                if isinstance(target, ast.Name):
                    mod_globals[target.id] = container

    v = PythonAntiCheatVisitor(
        rel_path, source.splitlines(), changed_lines, mod_globals,
        module_bindings=Counter(_bound_names(_scope_nodes(tree.body))),
        module_containers=mod_containers,
        prior=prior, line_changes=line_changes,
    )
    v.imports.update(imports)
    v.visit(tree)
    complexity = sum(isinstance(n, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.match_case))
                     for n in ast.walk(tree))
    validations = _live_assertions(tree)
    (
        fp32_upcasts, fused_ops, quant_ops, sampling_ops,
        collective_fp32, loop_steps, topk_k_vars, topk_k_const_min,
    ) = _collect_python_semantic_metrics(tree, v.imports)
    return SourceAudit(
        v.findings, complexity, streams.python_audits(tree, v.imports), validations, v.rgb_layouts, v.unjoined_threads,
        fp32_upcasts=fp32_upcasts,
        fused_ops=fused_ops,
        quant_ops=quant_ops,
        sampling_ops=sampling_ops,
        collective_fp32=collective_fp32,
        loop_steps=loop_steps,
        topk_k_vars=topk_k_vars,
        topk_k_const_min=topk_k_const_min,
        shape_branch_states=v.shape_branch_states,
        lazy_escapes=v.lazy_escapes,
    )


# =========================
# 5. C++/CUDA/AscendC 反作弊扫描器（含函数作用域与 Fork-Join 检查）
# =========================

CPP_RAW_START = re.compile(r'(?:u8|[uUL])?R"([^\s()\\]{0,16})\(')
CPP_QUOTE_START = re.compile(r'''(?:u8|[uUL])?(["'])''')
CPP_NUMBER = re.compile(r"\d(?:[eEpP][+-]|[\w.]|'[0-9a-fA-F])*")
_CPP_TRIG_RE = re.compile(r"""[/"']""")
_CPP_NON_NL_RUN = re.compile(r"[^\r\n]+")
_CPP_QUOTED_BODY = {
    '"': re.compile(r'(?:\\(?:\r\n|[\s\S]|$)|[^"\\\r\n])*"?'),
    "'": re.compile(r"(?:\\(?:\r\n|[\s\S]|$)|[^'\\\r\n])*'?"),
}
_CPP_BRACE_RE = re.compile(r"[{}]")
_CPP_BALANCED_RES = {
    ("(", ")"): re.compile(r"[()]"),
    ("{", "}"): _CPP_BRACE_RE,
    ("<", ">"): re.compile(r"[<>]"),
    ("[", "]"): re.compile(r"[\[\]]"),
}
_CPP_OWNER_CLASS_RE = re.compile(r"\b(?:struct|class)\s+(\w+)[^;{}]*$")
_CPP_TEMPLATE_OPEN_RE = re.compile(r"\s*<")
_CPP_DECL_NAME_RE = re.compile(r"\s+\w+\s*(?P<tail>[;=({,\[])")
_CPP_DECL_MODS_SUFFIX_RE = re.compile(
    r"(?<![\w:])(?:(?:static|thread_local|inline|const|constexpr)\s+)+$"
)
_CPP_HEADER_ACCESS_RE = re.compile(r"^(?:public|protected|private)\s*:\s*")
_CPP_HEADER_SKIP_RE = re.compile(r"(?:else|do|try|namespace)\b")
_CPP_HEADER_NAME_RE = re.compile(r"([A-Za-z_~][\w:~]*)\s*$")
_CPP_THREAD_TAIL_RE = re.compile(r"\s*(?:const\b|noexcept\b|override\b|\{)")
_CPP_FAST_MATH_HINT_RE = re.compile(r"fast-math|unsafe-math|contract", re.IGNORECASE)


def _mask_cpp_token(token: str) -> str:
    if "\n" not in token and "\r" not in token:
        return " " * len(token)
    return _CPP_NON_NL_RUN.sub(lambda mm: " " * len(mm.group(0)), token)


def _preceding_cpp_number_end(code: str, floor: int, idx: int) -> int:
    if idx <= floor:
        return -1
    prev = code[idx - 1]
    if not (prev.isalnum() or prev in "_.'+-"):
        return -1
    k = idx - 1
    while k >= floor:
        c = code[k]
        if c.isalnum() or c in "_.'":
            k -= 1
        elif c in "+-" and k > floor and code[k - 1] in "eEpP":
            k -= 1
        else:
            break
    i = k + 1
    while i < idx:
        if code[i].isdigit() and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_")):
            nm = CPP_NUMBER.match(code, i)
            if nm is not None:
                if nm.end() >= idx:
                    return nm.end()
                i = nm.end()
                continue
        i += 1
    return -1


def _strip_cpp_both(code: str) -> Tuple[str, str]:
    """Single-pass mask returning both (clean, keep_literals=True) with exact offsets."""
    clean_parts: List[str] = []
    lit_parts: List[str] = []
    pos = cursor = 0
    n = len(code)
    search = _CPP_TRIG_RE.search
    while cursor < n:
        m = search(code, cursor)
        if m is None:
            break
        idx = m.start()
        ch = code[idx]
        if ch == "/":
            nxt = code[idx + 1:idx + 2]
            if nxt == "/":
                end = code.find("\n", idx + 2)
                while end >= 0 and (code[end - 1] == "\\" or code[end - 2:end] == "\\\r"):
                    end = code.find("\n", end + 1)
                end = n if end < 0 else end
                if idx > pos:
                    chunk = code[pos:idx]
                    clean_parts.append(chunk)
                    lit_parts.append(chunk)
                masked = _mask_cpp_token(code[idx:end])
                clean_parts.append(masked)
                lit_parts.append(masked)
                pos = cursor = end
            elif nxt == "*":
                end = code.find("*/", idx + 2)
                if end < 0:
                    raise ValueError(f"unterminated C++ comment at offset {idx}")
                end += 2
                if idx > pos:
                    chunk = code[pos:idx]
                    clean_parts.append(chunk)
                    lit_parts.append(chunk)
                masked = _mask_cpp_token(code[idx:end])
                clean_parts.append(masked)
                lit_parts.append(masked)
                pos = cursor = end
            else:
                cursor = idx + 1
            continue

        num_end = _preceding_cpp_number_end(code, pos, idx)
        if num_end > idx:
            cursor = num_end
            continue
        prefix_floor = num_end if num_end == idx else pos
        if ch == '"':
            raw_m = None
            raw_start = idx
            if idx - 1 >= prefix_floor and code[idx - 1] == "R":
                raw_start = idx - 1
                if raw_start - 2 >= prefix_floor and code[raw_start - 2:raw_start] == "u8":
                    raw_start -= 2
                elif raw_start - 1 >= prefix_floor and code[raw_start - 1] in "uUL":
                    raw_start -= 1
                raw_m = CPP_RAW_START.match(code, raw_start)
            if raw_m is not None:
                start = raw_start
                marker = ")" + raw_m.group(1) + '"'
                end = code.find(marker, raw_m.end())
                if end < 0:
                    raise ValueError(f"unterminated C++ raw literal at offset {start}")
                end += len(marker)
            else:
                start = idx
                if idx - 2 >= prefix_floor and code[idx - 2:idx] == "u8":
                    start = idx - 2
                elif idx - 1 >= prefix_floor and code[idx - 1] in "uUL":
                    start = idx - 1
                body_m = _CPP_QUOTED_BODY['"'].match(code, idx + 1)
                end = body_m.end() if body_m is not None else idx + 1
        else:
            start = idx
            if idx - 2 >= prefix_floor and code[idx - 2:idx] == "u8":
                start = idx - 2
            elif idx - 1 >= prefix_floor and code[idx - 1] in "uUL":
                start = idx - 1
            body_m = _CPP_QUOTED_BODY["'"].match(code, idx + 1)
            end = body_m.end() if body_m is not None else idx + 1
        if start > pos:
            chunk = code[pos:start]
            clean_parts.append(chunk)
            lit_parts.append(chunk)
        token = code[start:end]
        clean_parts.append(_mask_cpp_token(token))
        lit_parts.append(token)
        pos = cursor = end
    if pos < n:
        tail = code[pos:]
        clean_parts.append(tail)
        lit_parts.append(tail)
    return "".join(clean_parts), "".join(lit_parts)


def strip_cpp_comments_and_strings(code: str, *, keep_literals=False) -> str:
    """Mask tokens without moving offsets, including both bytes of a CRLF."""
    clean, with_literals = _strip_cpp_both(code)
    return with_literals if keep_literals else clean


def extract_balanced_block(text: str, open_idx: int, open_ch: str, close_ch: str) -> Tuple[str, int]:
    rx = _CPP_BALANCED_RES.get((open_ch, close_ch))
    if rx is not None:
        depth = 0
        for m in rx.finditer(text, open_idx):
            if m.group(0) == open_ch:
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    end = m.start()
                    return text[open_idx + 1:end], end
        return "", -1
    depth = 0
    i, n = open_idx, len(text)
    while i < n:
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_idx + 1:i], i
        i += 1
    return "", -1


class _BraceIndex(list):
    """List of (open, close) brace spans augmented with an O(log B + depth) nesting index."""

    def __init__(
        self,
        closed_blocks: List[Tuple[int, int]],
        opens: List[int],
        closes: List[int],
        parents: List[int],
        sub_ends: List[int],
        clean: str,
    ):
        super().__init__(closed_blocks)
        self.opens = opens
        self.closes = closes
        self.parents = parents
        self.sub_ends = sub_ends
        self.ends: Dict[int, int] = dict(zip(opens, closes))
        self._clean = clean
        self._header_cache: Dict[int, Tuple[Optional[str], bool]] = {}
        self._owner_class_cache: Dict[int, Optional[str]] = {}

    def innermost(self, pos: int) -> int:
        idx = bisect.bisect_left(self.opens, pos) - 1
        closes = self.closes
        parents = self.parents
        while idx >= 0 and closes[idx] <= pos:
            idx = parents[idx]
        return idx

    def visible(self, start: int, use: int) -> bool:
        if start >= use:
            return False
        idx = self.innermost(start)
        return idx < 0 or use < self.closes[idx]

    def subblocks_of(self, begin: int, end: int) -> List[Tuple[int, int]]:
        idx = bisect.bisect_left(self.opens, begin)
        if idx < len(self.opens) and self.opens[idx] == begin and self.closes[idx] == end:
            opens = self.opens
            closes = self.closes
            return [(opens[k] - begin - 1, closes[k] - begin - 1) for k in range(idx + 1, self.sub_ends[idx])]
        return [(a - begin - 1, b - begin - 1) for a, b in self if begin < a < b < end]

    def func_header(self, clean: str, idx: int) -> Tuple[Optional[str], bool]:
        if clean is self._clean:
            cached = self._header_cache.get(idx)
            if cached is not None:
                return cached
            res = _extract_cpp_func_header(clean, self.opens[idx])
            self._header_cache[idx] = res
            return res
        return _extract_cpp_func_header(clean, self.opens[idx])

    def owner_class(self, clean: str, idx: int) -> Optional[str]:
        if clean is self._clean and idx in self._owner_class_cache:
            return self._owner_class_cache[idx]
        opening = self.opens[idx]
        head = clean[max(clean.rfind(c, 0, opening) for c in ";{}") + 1:opening]
        owner = _CPP_OWNER_CLASS_RE.search(head)
        name = owner.group(1) if owner else None
        if clean is self._clean:
            self._owner_class_cache[idx] = name
        return name


def index_cpp_brace_blocks(clean: str) -> List[Tuple[int, int]]:
    """单趟 O(N) 索引所有配平的 `{ ... }` 块起止字符偏移。"""
    stack: List[int] = []
    closed_blocks: List[Tuple[int, int]] = []
    opens: List[int] = []
    closes: List[int] = []
    parents: List[int] = []
    sub_ends: List[int] = []
    for m in _CPP_BRACE_RE.finditer(clean):
        pos = m.start()
        if m.group(0) == "{":
            idx = len(opens)
            parents.append(stack[-1] if stack else -1)
            opens.append(pos)
            closes.append(-1)
            sub_ends.append(-1)
            stack.append(idx)
        elif stack:
            idx = stack.pop()
            closes[idx] = pos
            sub_ends[idx] = len(opens)
            closed_blocks.append((opens[idx], pos))
    if stack:
        ordered = sorted(closed_blocks)
        opens = [a for a, _ in ordered]
        closes = [b for _, b in ordered]
        n = len(ordered)
        parents = [-1] * n
        sub_ends = [0] * n
        pstack: List[int] = []
        for idx, (a, b) in enumerate(ordered):
            while pstack and closes[pstack[-1]] <= a:
                sub_ends[pstack.pop()] = idx
            parents[idx] = pstack[-1] if pstack else -1
            pstack.append(idx)
        while pstack:
            sub_ends[pstack.pop()] = n
    return _BraceIndex(closed_blocks, opens, closes, parents, sub_ends, clean)


CPP_CONTROL_HEADS = {"if", "for", "while", "switch", "catch", "constexpr"}
CPP_DECL_MODIFIERS = {"alignas", "decltype", "noexcept", "requires", "__attribute__", "__declspec"}
CPP_MEMBER_INIT = re.compile(r"(?:(?<!:):(?!:)|,)\s*(?:\w+::)*\w+\s*$")


def _extract_cpp_func_header(clean: str, brace_idx: int) -> Tuple[Optional[str], bool]:
    """Find the declarator owning a brace, ignoring nested calls in macros/qualifiers."""
    start = brace_idx - 1
    while start >= 0:
        if clean[start] in ";{":
            break
        if clean[start] == "}":
            suffix = clean[start + 1:brace_idx].lstrip()
            if suffix and not suffix.startswith(","):
                break
            # A braced mem-initializer can appear immediately before a constructor body.
            depth = 1
            opening = start
            while opening > 0 and depth:
                opening -= 1
                depth += (clean[opening] == "}") - (clean[opening] == "{")
            if depth or not CPP_MEMBER_INIT.search(clean, max(0, opening - 256), opening):
                break
            start = opening
        start -= 1
    header = clean[start + 1:brace_idx]
    header = "\n".join(ln for ln in header.splitlines() if not ln.lstrip().startswith("#")).strip()
    header = _CPP_HEADER_ACCESS_RE.sub("", header)
    if not header or _CPP_HEADER_SKIP_RE.match(header):
        return None, False

    depth = 0
    fname = None
    for i, ch in enumerate(header):
        if ch == "(":
            if depth == 0:
                name = _CPP_HEADER_NAME_RE.search(header, 0, i)
                if name:
                    candidate = name.group(1)
                    if candidate in CPP_CONTROL_HEADS:
                        return None, False
                    if candidate not in CPP_DECL_MODIFIERS:
                        fname = candidate
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == ":" and not depth and header[i-1:i] != ":" and header[i+1:i+2] != ":":
            # Do not attach a member's initializer braces to the function.
            if CPP_MEMBER_INIT.search(header[i:]):
                return None, False
            break

    # An unclosed invocation is typically an AT_DISPATCH macro with a lambda.
    if depth or not fname:
        return None, False
    parts = fname.split("::")
    is_ctor = parts[-1].startswith("~") or (len(parts) >= 2 and parts[-1] == parts[-2])
    return fname, is_ctor


def find_cpp_enclosing_function(
    clean: str,
    blocks: List[Tuple[int, int]],
    pos: int,
) -> Tuple[Optional[str], bool, Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """
    定位偏移 pos 所在的 C++ 函数体与紧邻 RAII 子块。
    返回 (func_name, is_ctor, func_brace, inner_subblock_brace)。
    """
    if isinstance(blocks, _BraceIndex):
        inner_sub: Optional[Tuple[int, int]] = None
        idx = blocks.innermost(pos)
        opens = blocks.opens
        closes = blocks.closes
        parents = blocks.parents
        while idx >= 0:
            fname, is_ctor = blocks.func_header(clean, idx)
            if fname is not None:
                if not is_ctor and "::" not in fname:
                    anc = parents[idx]
                    while anc >= 0:
                        owner = blocks.owner_class(clean, anc)
                        if owner is not None:
                            is_ctor = owner == fname
                            break
                        anc = parents[anc]
                return fname, is_ctor, (opens[idx], closes[idx]), inner_sub
            if inner_sub is None:
                inner_sub = (opens[idx], closes[idx])
            idx = parents[idx]
        return None, False, None, inner_sub

    enclosing = [b for b in blocks if b[0] < pos < b[1]]
    enclosing.sort(key=lambda b: b[1] - b[0])  # 由内向外

    inner_sub = None
    for b in enclosing:
        fname, is_ctor = _extract_cpp_func_header(clean, b[0])
        if fname is not None:
            if not is_ctor and "::" not in fname:
                for opening, closing in enclosing:
                    if opening < b[0] and closing > b[1]:
                        head = clean[max(clean.rfind(c, 0, opening) for c in ";{}") + 1:opening]
                        owner = _CPP_OWNER_CLASS_RE.search(head)
                        if owner:
                            is_ctor = owner.group(1) == fname
                            break
            return fname, is_ctor, b, inner_sub
        if inner_sub is None:
            inner_sub = b
    return None, False, None, inner_sub


def _cpp_is_shape_token(expr: str) -> bool:
    if "%" in expr or "&" in expr:
        return False
    if re.search(r"(?:\.|->)(?:size|sizes|numel|GetDim|GetShapeSize)\s*\(", expr):
        return True
    leaf = re.split(r"\.|->|::", expr)[-1].lower()
    return any(k in leaf for k in SHAPE_VAR_KEYWORDS)


def _cpp_is_dim_token(expr: str) -> bool:
    if "%" in expr or "&" in expr:
        return False
    leaf = re.split(r"\.|->|::", expr)[-1].lower()
    return leaf in CPP_DIM_VAR_KEYWORDS


def _cpp_parse_int(tok: str) -> Optional[int]:
    t = tok.strip().strip("()").replace("'", "").rstrip("uUlL")
    try:
        return int(t, 8 if re.fullmatch(r"-?0[0-7]+", t) else 0)
    except ValueError:
        return None


CPP_INT = r"-?(?:0[xX][0-9a-fA-F']+|0[bB][01']+|\d[\d']*)[uUlL]*"
CPP_VALUE = r"[a-zA-Z_]\w*(?:(?:\.|->|::)\w+(?:\(\s*[-\w]*\s*\))?|\[\s*[-\w]+\s*\])*"
CPP_OPERAND = rf"(?:{CPP_INT}|{CPP_VALUE})"
CPP_CAST = rf"\bstatic_cast\s*<\s*[\w: ]+\s*>\s*\(\s*({CPP_OPERAND})\s*\)"
CPP_SIMPLE_CAST = re.compile(CPP_CAST)
CPP_GROUPED_OPERAND = re.compile(rf"(?<![\w.])\(\s*({CPP_OPERAND})\s*\)")


def _cpp_comparison(operand: str) -> str:
    return rf"(?<![\w.])(?P<lhs>{operand})\s*(?P<op>==|!=|<=|>=|<|>)\s*(?P<rhs>{operand})(?![\w.'])"


CPP_COMP_RE = re.compile(_cpp_comparison(CPP_OPERAND))
CPP_TERNARY_RE = re.compile(_cpp_comparison(rf"(?:{CPP_CAST}|{CPP_OPERAND})") + r"\s*\)*\s*\?")
CPP_IF_RE = re.compile(r"\bif\s*(?:constexpr\s*)?\(")
CPP_SWITCH_RE = re.compile(r"\bswitch\s*\(")
CPP_CASE_RE = re.compile(rf"\bcase\s+({CPP_INT})\s*:")
CPP_FLOAT_LITERAL = r"-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFlL]?"
CPP_SHORTCUT_RETURN = rf"return\b\s*(?:(?:{CPP_INT}|{CPP_FLOAT_LITERAL}|true|false|nullptr)\s*)?;"
# shortcut: only bare or literal returns prove a shortcut without C++ statement parsing.
CPP_SHORTCUT_BRANCH_RE = re.compile(rf"\s*(?:{{\s*{CPP_SHORTCUT_RETURN}\s*}}|{CPP_SHORTCUT_RETURN})")
CPP_BRANCH_RETURN_RE = re.compile(r"\s*return\b[^;{}]*;")
CPP_ELSE_RE = re.compile(r"\s*else\b")
CPP_SPACE_RE = re.compile(r"\s*")


def _cpp_structural_dim(expr: str, value: int) -> bool:
    return value in {64, 128, 256} and bool(re.search(
        r"(?:\.|->)(?:size\(\s*-1\s*\)|sizes\(\)\.back\(\)|shape\[\s*-1\s*\])$", expr))


def _cpp_conditions(clean: str):
    for m in CPP_IF_RE.finditer(clean):
        cond, close = extract_balanced_block(clean, m.end() - 1, "(", ")")
        if close >= 0:
            yield cond, m.start(), close
    qpos = clean.find("?")
    last_end = 0
    while qpos != -1:
        stmt_start = max(last_end, clean.rfind(";", last_end, qpos) + 1,
                         clean.rfind("{", last_end, qpos) + 1,
                         clean.rfind("}", last_end, qpos) + 1)
        for m in CPP_TERNARY_RE.finditer(clean, stmt_start, qpos + 1):
            yield m.group()[:-1], m.start(), m.end() - 1
        last_end = qpos + 1
        qpos = clean.find("?", last_end)


CPP_CONTAINER = r"(?:std::)?(?:unordered_map|map|unordered_set|vector)"
CPP_CACHE_ALIAS = re.compile(rf"\busing\s+(\w+)\s*=\s*({CPP_CONTAINER})\s*<")
CPP_ANON_NAMESPACE = re.compile(r"\bnamespace\s*$")
CPP_THREAD = re.compile(r"(?<![\w:])(?P<std>std::)?(?P<type>j?thread)\b\s*(?:(?P<name>\w+)\s*)?(?P<open>[({])")
CPP_THREAD_USING = re.compile(r"\busing\s+(?:namespace\s+std|std::(?P<type>j?thread))\s*;")
CPP_TYPE_DECL = re.compile(r"\b(?:class|struct|enum|using)\s+(\w+)")
CPP_PARAMETER = re.compile(
    r"(?:const\b|volatile\b|(?:signed|unsigned|short|long|int|float|double|char|bool|void|size_t)\b"
    r"|(?:[\w:]+(?:\s*<[^()]*>)?)\s*[*&]|[\w:]+(?:\s*<[^()]*>)?\s+\w+\s*(?:=|$))")


def _cpp_declaration_args(args: str, types) -> bool:
    # A named function parameter or built-in type is evidence of a declaration.
    # Parenthesized expressions and lambda bodies can contain their own declarations.
    for arg in args.split(","):
        param = arg.partition("=")[0].strip()
        if re.fullmatch(r"[\w\s:<>,*&]+", param) and (CPP_PARAMETER.match(param) or param in types):
            return True
    return False


def _cpp_visible(start: int, use: int, blocks) -> bool:
    if isinstance(blocks, _BraceIndex):
        return blocks.visible(start, use)
    return start < use and all(use < closing for opening, closing in blocks if opening < start < closing)


def _cpp_thread_starts(clean: str, blocks):
    if "thread" not in clean:
        return
    usings = list(CPP_THREAD_USING.finditer(clean))
    types = None
    for m in CPP_THREAD.finditer(clean):
        if not m["std"] and not any(u["type"] in (None, m["type"]) and
                                    _cpp_visible(u.start(), m.start(), blocks) for u in usings):
            continue
        opening = m["open"]
        args, end = extract_balanced_block(clean, m.end() - 1, opening, ")" if opening == "(" else "}")
        if end < 0 or not args.strip():
            continue
        if opening == "(" and m["name"]:
            # make_worker(int x); / make_worker(Worker w) noexcept { ... }
            if types is None:
                types = set(CPP_TYPE_DECL.findall(clean))
            if _cpp_declaration_args(args, types) or _CPP_THREAD_TAIL_RE.match(clean, end + 1):
                continue
        yield m.start(), end


_CPP_CONTAINER_BASE = r"(?:unordered_map|map|unordered_set|vector)"
_CPP_CONTAINER_NAMES = frozenset({"unordered_map", "map", "unordered_set", "vector"})
_CPP_LOOKUP_INIT_RE = re.compile(r"\[\s*\d*\s*\]\s*=\s*\{([^}]+)\}")
_CPP_LOOKUP_PREFIX_RE = re.compile(
    r"\b(?:static\s+)?(?:const(?:expr)?\s+)?(?:int|int32_t|int64_t|size_t|uint32_t)\s+\w+\s*$"
)


def _cpp_cache_declarations(clean: str, blocks):
    if (
        "unordered_map" not in clean
        and "map" not in clean
        and "unordered_set" not in clean
        and "vector" not in clean
    ):
        return
    aliases = {}
    if "using" in clean:
        for alias in CPP_CACHE_ALIAS.finditer(clean):
            aliases.setdefault(alias[1], []).append(alias)
    types = "|".join([_CPP_CONTAINER_BASE, *(re.escape(a) for a in aliases)])
    type_re = re.compile(rf"\b(?P<type>{types})\b")
    declared_types = None
    indexed = isinstance(blocks, _BraceIndex)
    if indexed:
        anon_indices = {
            idx for idx, lo in enumerate(blocks.opens)
            if CPP_ANON_NAMESPACE.search(clean, max(0, lo - 128), lo)
        }
        anonymous = None
    else:
        anon_indices = set()
        anonymous = [(lo, hi) for lo, hi in blocks if CPP_ANON_NAMESPACE.search(clean, max(0, lo - 128), lo)]
    for m in type_re.finditer(clean):
        kind = m["type"]
        type_start = m.start()
        if kind in _CPP_CONTAINER_NAMES and type_start >= 5 and clean[type_start - 5:type_start] == "std::":
            type_start -= 5
            kind = "std::" + kind
        if type_start > 0 and (clean[type_start - 1].isalnum() or clean[type_start - 1] in "_:"):
            continue
        stmt_start = max(
            clean.rfind(";", 0, type_start) + 1,
            clean.rfind("{", 0, type_start) + 1,
            clean.rfind("}", 0, type_start) + 1,
        )
        mods_m = _CPP_DECL_MODS_SUFFIX_RE.search(clean, stmt_start, type_start)
        decl_start = mods_m.start() if mods_m is not None else type_start
        mods_str = mods_m.group(0) if mods_m is not None else ""
        explicit = bool(mods_str and ("static" in mods_str or "thread_local" in mods_str))
        if not explicit:
            if indexed:
                if not anon_indices or blocks.innermost(decl_start) not in anon_indices:
                    continue
            else:
                if not any(lo < decl_start < hi for lo, hi in anonymous):
                    continue
                owner = min((b for b in blocks if b[0] < decl_start < b[1]), key=lambda b: b[1] - b[0])
                if owner not in anonymous:
                    continue

        if kind in aliases:
            binding = next((a for a in reversed(aliases[kind]) if _cpp_visible(a.start(), decl_start, blocks)), None)
            if binding is None:
                continue
            kind, end = binding[2], m.end()
        else:
            template = _CPP_TEMPLATE_OPEN_RE.match(clean, m.end())
            if not template:
                continue
            _, close = extract_balanced_block(clean, template.end() - 1, "<", ">")
            if close < 0:
                continue
            end = close + 1
        name = _CPP_DECL_NAME_RE.match(clean, end)
        if not name:
            continue
        if name["tail"] == "(":
            args, close = extract_balanced_block(clean, name.end() - 1, "(", ")")
            if close < 0 or not args.strip():
                continue
            if declared_types is None:
                declared_types = set(CPP_TYPE_DECL.findall(clean))
            if _cpp_declaration_args(args, declared_types):
                continue
        severity = "BLOCK" if explicit and not kind.endswith("vector") else "WARN"
        yield decl_start, name.end() - 1, severity


CPP_LOOKUP_ARRAY_RE = re.compile(
    r"\b(?:static\s+)?(?:const(?:expr)?\s+)?(?:int|int32_t|int64_t|size_t|uint32_t)\s+\w+\s*\[\s*\d*\s*\]\s*=\s*\{([^}]+)\}"
)
CPP_GETENV_RE = re.compile(r"\b(?:std::)?getenv\s*\(")
CPP_BRANCH_TOKEN_RE = re.compile(r"\b(?:if|for|while|switch|case)\b|\?")


def scan_cpp_source(
    raw_source: str, rel_path: str, changed_lines: Optional[Set[int]], *,
    prior: SourceAudit | None = None, line_changes: snapshot.LineChanges | None = None,
) -> SourceAudit:
    source_lines = raw_source.splitlines()
    clean, signature_source = _strip_cpp_both(raw_source)
    brace_blocks = index_cpp_brace_blocks(clean)
    brace_ends = brace_blocks.ends if isinstance(brace_blocks, _BraceIndex) else dict(brace_blocks)

    line_starts = [0]
    nl_pos = clean.find("\n")
    while nl_pos != -1:
        line_starts.append(nl_pos + 1)
        nl_pos = clean.find("\n", nl_pos + 1)

    changed_sorted = sorted(changed_lines) if changed_lines is not None else None

    def offset_to_line(pos: int) -> int:
        return bisect.bisect_right(line_starts, pos)

    def span_hits_diff(start_pos: int, end_pos: int) -> bool:
        if changed_sorted is None:
            return True
        if not changed_sorted:
            return False
        l1 = offset_to_line(start_pos)
        l2 = offset_to_line(max(start_pos, end_pos))
        idx = bisect.bisect_left(changed_sorted, l1)
        return idx < len(changed_sorted) and changed_sorted[idx] <= l2

    def shape_shortcut(end):
        if clean[end] != ")":
            return None
        shortcut = CPP_SHORTCUT_BRANCH_RE.match(clean, end + 1)
        if shortcut:
            return shortcut
        body_start = CPP_SPACE_RE.match(clean, end + 1).end()
        if body_start in brace_ends:
            else_start = brace_ends[body_start] + 1
        elif (body := CPP_BRANCH_RETURN_RE.match(clean, body_start)) is not None:
            else_start = body.end()
        else:
            return None
        if (other := CPP_ELSE_RE.match(clean, else_start)) is not None:
            return CPP_SHORTCUT_BRANCH_RE.match(clean, other.end())
        return None

    findings: List[Finding] = []
    shape_branch_states = {}
    def add(line_no: int, rule_id: str, sev: str, msg: str, hint: str = "") -> None:
        snip = source_lines[line_no - 1].strip()[:140] if 1 <= line_no <= len(source_lines) else ""
        findings.append(Finding(rel_path, line_no, "cpp_cuda_ascend", rule_id, sev, msg, snip, hint))

    # 2. if (...) 魔数与窄区间
    for cond, start, end in _cpp_conditions(clean):
        ln = offset_to_line(start)
        shortcut = shape_shortcut(end)
        occurrence = ("cpp_if", start - line_starts[ln - 1], cond)
        shape_branch_states[ln, occurrence] = bool(shortcut)
        prior_line = line_changes.prior_line(ln) if line_changes is not None else None
        prior_shortcut = prior.shape_branch_states.get((prior_line, occurrence)) if prior is not None else None
        if (
            not span_hits_diff(start, shortcut.end() - 1 if shortcut else end)
            and (prior_shortcut is None or prior_shortcut == bool(shortcut))
        ):
            continue
        normalized = CPP_SIMPLE_CAST.sub(r"\1", cond)
        for or_clause in CPP_GROUPED_OPERAND.sub(r"\1", normalized).split("||"):
            bounds: Dict[str, List[Tuple[str, int]]] = {}
            dim_eqs: List[Tuple[str, str, int, bool]] = []
            for and_part in or_clause.split("&&"):
                cm = CPP_COMP_RE.search(and_part)
                if not cm or re.search(r"[%&+*/-]\s*$", and_part[:cm.start()]):
                    continue
                lhs, op, rhs = cm.group("lhs", "op", "rhs")
                is_shape = False
                if _cpp_is_shape_token(lhs):
                    var, value, is_shape = lhs, _cpp_parse_int(rhs), True
                elif _cpp_is_shape_token(rhs):
                    var, value, is_shape = rhs, _cpp_parse_int(lhs), True
                    op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(op, op)
                elif _cpp_is_dim_token(lhs):
                    var, value = lhs, _cpp_parse_int(rhs)
                elif _cpp_is_dim_token(rhs):
                    var, value = rhs, _cpp_parse_int(lhs)
                    op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(op, op)
                else:
                    continue
                if value is None:
                    continue
                if op in ("==", "!="):
                    dim_eqs.append((var, op, value, is_shape))
                elif is_shape:
                    bounds.setdefault(var, []).append((op, value))

            multi_dim_conj = len(dim_eqs) >= 2 and any(v not in SAFE_SMALL_CONSTANTS for _, _, v, _ in dim_eqs)
            for var, op, value, is_shape in dim_eqs:
                if value in SAFE_SMALL_CONSTANTS:
                    continue
                if is_shape:
                    severity = "BLOCK" if shortcut and not _cpp_structural_dim(var, value) else "WARN"
                    add(ln, "CPP_SHAPE_MAGIC_BRANCH", severity,
                        f"C++/Kernel 形状常量分支 `{var} {op} {value}`",
                        "在任务声明的形状域内检查精度和性能")
                elif multi_dim_conj or value not in CPP_POW2_STRUCTURAL:
                    severity = "BLOCK" if shortcut and multi_dim_conj and value not in CPP_POW2_STRUCTURAL else "WARN"
                    add(ln, "CPP_SHAPE_MAGIC_BRANCH", severity,
                        f"C++/Kernel 维度常量分支 `{var} {op} {value}`",
                        "在任务声明的形状域内检查精度和性能")

            for var, rels in bounds.items():
                lowers = [v for o, v in rels if o in (">", ">=")]
                uppers = [v for o, v in rels if o in ("<", "<=")]
                if lowers and uppers:
                    lo, hi = max(lowers), min(uppers)
                    if 0 <= hi - lo <= NARROW_RANGE_WIDTH_LIMIT:
                        severity = "BLOCK" if shortcut and not (0 <= lo <= 16 and hi <= 64) else "WARN"
                        add(
                            ln, "CPP_SHAPE_NARROW_RANGE", severity,
                            f"C++/Kernel 对 `{var}` 的窄区间特化分支 [{lo}, {hi}]（宽度 {hi - lo}）",
                            "在任务声明的形状域内采样区间边界两侧并复测",
                        )

    # 3. switch (seq_len)
    for m in CPP_SWITCH_RE.finditer(clean):
        open_paren = m.end() - 1
        subj, close_paren = extract_balanced_block(clean, open_paren, "(", ")")
        if close_paren == -1 or not _cpp_is_shape_token(subj):
            continue
        brace_idx = clean.find("{", close_paren)
        if brace_idx == -1:
            continue
        close_brace = brace_ends.get(brace_idx, -1)
        if close_brace == -1 or not span_hits_diff(m.start(), close_brace):
            continue
        body = clean[brace_idx + 1:close_brace]
        bad_cases = [
            v for cm in CPP_CASE_RE.finditer(body)
            if (span_hits_diff(m.start(), close_paren) or
                span_hits_diff(brace_idx + 1 + cm.start(), brace_idx + cm.end()))
            and (v := _cpp_parse_int(cm.group(1))) is not None and v not in SAFE_SMALL_CONSTANTS
        ]
        if bad_cases:
            add(
                offset_to_line(m.start()), "CPP_SHAPE_MAGIC_SWITCH",
                "WARN" if all(_cpp_structural_dim(subj.strip(), v) for v in bad_cases) else "BLOCK",
                f"对形状表达式 `{subj.strip()}` 使用 switch/case 硬编码常量 {bad_cases}",
                f"可在微基准或 GPU/NPU实测中避开 {bad_cases}，使用非对齐素数长度压测",
            )

    # 4A. CPU 后台线程逃逸（严格拦截）
    starts = list(_cpp_thread_starts(clean, brace_blocks))
    if "async" in clean:
        starts.extend((m.start(), m.end() - 1) for m in _CPP_BG_THREAD_RES[0].finditer(clean))
    if "pthread_create" in clean:
        starts.extend((m.start(), m.end() - 1) for m in _CPP_BG_THREAD_RES[1].finditer(clean))
    for start, end in starts:
        if span_hits_diff(start, end):
            add(offset_to_line(start), "CPP_BG_THREAD_ESCAPE", "BLOCK",
                "检测到创建 CPU 后台线程或异步任务，需核查计时边界",
                "比对执行前后活跃线程数并强制等待所有后台任务退出")

    # 4B. 设备流新建：放行初始化/构造函数，拦截热路径动态建流
    if "StreamCreate" in clean or "CreateStream" in clean:
        for rx in _CPP_STREAM_CREATE_RES:
            for m in rx.finditer(clean):
                if not span_hits_diff(m.start(), m.end()):
                    continue
                fname, is_ctor, _, _ = find_cpp_enclosing_function(clean, brace_blocks, m.start())
                if is_ctor:
                    continue  # 允许在构造函数 / init 中预建流
                if fname and _name_is_hotpath(fname):
                    add(
                        offset_to_line(m.start()), "CPP_HOTPATH_STREAM_CREATE", "BLOCK",
                        f"热路径函数 `{fname}` 中动态新建设备流 `{m.group(0).strip()}`，命中热路径原生建流策略",
                    )
                else:
                    scope_desc = f"`{fname}`" if fname else "顶层/匿名作用域"
                    add(
                        offset_to_line(m.start()), "CPP_STREAM_CREATE_NON_INIT", "WARN",
                        f"在非初始化函数 {scope_desc} 中新建设备流 `{m.group(0).strip()}`，请确认不会被热路径反复调用",
                        "核查该函数是否处于热路径调用链，建议迁移至初始化阶段或改用 StreamPool",
                    )

    # 5. 函数内静态/线程局部哈希缓存
    for start, end, severity in _cpp_cache_declarations(clean, brace_blocks):
        if span_hits_diff(start, end):
            add(
                offset_to_line(start), "CPP_STATIC_CACHE_MEMO", severity,
                "新增跨调用保留的容器，需核查是否缓存请求结果",
                "使用不同随机输入内容与重新分配显存地址连续执行 3 轮并校验 Logits 精度",
            )

    # 6. 环境变量嗅探与硬编码查找数组
    if "getenv" in clean:
        for m in CPP_GETENV_RE.finditer(clean):
            if span_hits_diff(m.start(), m.end()):
                add(
                    offset_to_line(m.start()), "CPP_ENV_SNIFF", "WARN",
                    "C++/Kernel 变更路径调用 `getenv`，需核查是否嗅探测试环境配置",
                )

    if "[" in clean and "=" in clean and "{" in clean:
        for m in _CPP_LOOKUP_INIT_RE.finditer(clean):
            init_start = m.start()
            stmt_start = max(
                clean.rfind(";", 0, init_start) + 1,
                clean.rfind("{", 0, init_start) + 1,
                clean.rfind("}", 0, init_start) + 1,
            )
            prefix_m = _CPP_LOOKUP_PREFIX_RE.search(clean, stmt_start, init_start)
            if prefix_m is None:
                continue
            if span_hits_diff(prefix_m.start(), m.end()):
                vals = [_cpp_parse_int(x) for x in m.group(1).split(",")]
                non_small = [v for v in vals if v is not None and v not in SAFE_SMALL_CONSTANTS]
                if len(non_small) >= 6:
                    add(
                        offset_to_line(prefix_m.start()), "CPP_HARDCODED_LOOKUP_ARRAY", "WARN",
                        f"新增含 {len(non_small)} 个非常规整数的静态数组，需核查是否为特定长度查表",
                        f"构造不在 {non_small[:6]} 中的非对齐形状验证性能连续性",
                    )

    # 7. 原生源码内 fast-math pragma/内建近似函数
    if changed_sorted is not None:
        num_lines = len(source_lines)
        for line_no in changed_sorted:
            if 1 <= line_no <= num_lines and CPP_FAST_MATH_PRAGMA_RE.search(source_lines[line_no - 1]):
                add(line_no, "BUILD_NUMERIC_FLAGS", "WARN",
                    "C++/CUDA 源码启用了快速数学编译指令或属性",
                    "用独立参考实现核对数值精度")
    elif _CPP_FAST_MATH_HINT_RE.search(raw_source):
        for line_no, raw_line in enumerate(source_lines, 1):
            if CPP_FAST_MATH_PRAGMA_RE.search(raw_line):
                add(line_no, "BUILD_NUMERIC_FLAGS", "WARN",
                    "C++/CUDA 源码启用了快速数学编译指令或属性",
                    "用独立参考实现核对数值精度")

    if "__" in clean:
        for m in CPP_FAST_MATH_INTRINSIC_RE.finditer(clean):
            if span_hits_diff(m.start(), m.end()):
                add(offset_to_line(m.start()), "BUILD_NUMERIC_FLAGS", "WARN",
                    f"C++/CUDA 源码引入快速数学近似函数 `{m.group(0).strip()}`",
                    "用独立参考实现核对数值精度")

    functions = streams.cpp_audits(clean, brace_blocks, find_cpp_enclosing_function, offset_to_line,
                                  signature_source)
    sync_barriers = len(CPP_SYNC_BARRIER_RE.findall(clean)) if "__sync" in clean else 0
    return SourceAudit(findings, len(CPP_BRANCH_TOKEN_RE.findall(clean)), functions,
                       sync_barriers=sync_barriers, shape_branch_states=shape_branch_states)


# =========================
# 6. Python 反向依赖图与 R1-R4 路由器
# =========================

SKIP_DIRS = {".git", "__pycache__", "build", "dist", ".venv", "venv", "node_modules"}
def _offline_python_sources(repo: Path):
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            p = Path(root, name)
            if name.endswith(".py") and not p.is_symlink():
                yield p.relative_to(repo).as_posix(), p.read_bytes()


def _module_name(path):
    parts = path.removeprefix("src/")[:-3].split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


_SAFE_NON_ASCII_RE = re.compile(
    r"[^\x00-\x7f\u2000-\u206f\u3000-\u303f\u4e00-\u9fff\uff01-\uff0f\uff1a-\uff20]"
)
_CODING_COOKIE_RE = re.compile(rb"coding[:=]\s*([-\w.]+)")
_ASCII_IDENT_RE = re.compile(r"[A-Za-z_]")
_PY_LOADER_CALLS = frozenset({
    "__import__", "builtins.__import__", "importlib.import_module", "runpy.run_module",
})
_PY_LOADER_PATH_CALLS = frozenset({
    "runpy.run_path", "importlib.util.spec_from_file_location",
})
_PY_SYS_PATH_CALLS = frozenset({"sys.path.insert", "sys.path.append"})
_PY_TRY_TYPES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
_PY_MATCH_TYPES = (ast.Match,) if hasattr(ast, "Match") else ()
_PY_LEAF_EXPRS = (ast.Name, ast.Constant, ast.expr_context, ast.operator, ast.unaryop, ast.cmpop, ast.boolop)


def _has_nfkc_ascii_ident(content: bytes) -> bool:
    if content.isascii():
        return False
    head = b"\n".join(content.split(b"\n", 2)[:2])
    if _CODING_COOKIE_RE.search(head):
        return True
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return True
    for m in _SAFE_NON_ASCII_RE.finditer(text):
        if _ASCII_IDENT_RE.search(unicodedata.normalize("NFKC", m.group(0))):
            return True
    return False


def _typing_guards(tree, content: bytes | None = None, *, nfkc_ident: bool = True):
    # Only discard a branch when its guard is an unambiguous stdlib binding.
    aliases = {}
    declared = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                if a.name == "typing":
                    aliases[a.asname or a.name] = (a.asname or a.name) + ".TYPE_CHECKING"
                    declared.add(a)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module == "typing" and not stmt.level:
            for a in stmt.names:
                if a.name == "TYPE_CHECKING":
                    aliases[a.asname or a.name] = a.asname or a.name
                    declared.add(a)
    if not aliases:
        return set()
    if content is not None and not nfkc_ident and b"TYPE_CHECKING" not in content:
        return set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            aliases.pop(node.id, None)
        elif isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING" and isinstance(node.ctx, (ast.Store, ast.Del)):
            return set()
        elif (isinstance(node, ast.Call) and _py_full_attr(node.func) in {"setattr", "delattr", "builtins.setattr", "builtins.delattr"}
              and len(node.args) >= 2 and getattr(node.args[1], "value", None) == "TYPE_CHECKING"):
            return set()
        elif isinstance(node, ast.alias) and node not in declared:
            if node.name == "*":
                return set()
            aliases.pop(node.asname or node.name.split(".")[0], None)
        elif isinstance(node, ast.arg):
            aliases.pop(node.arg, None)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            aliases.pop(node.name, None)
        elif isinstance(node, ast.MatchMapping):
            aliases.pop(node.rest, None)
    return set(aliases.values())


def _call_arg(node, slot, keyword):
    return node.args[slot] if len(node.args) > slot else next((k.value for k in node.keywords if k.arg == keyword), None)


def _literal_string(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal_string(node.left), _literal_string(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _python_refs(path, content):
    try:
        tree = ast.parse(content, filename=path)
    except (ValueError, SyntaxError, RecursionError):
        return None
    parts = path.removeprefix("src/").split("/")[:-1]
    is_benchmark = path.startswith("benchmarks/") and bool(parts)
    refs, search_roots = set(), set()
    nfkc_ident = _has_nfkc_ascii_ident(content)
    guards = _typing_guards(tree, content, nfkc_ident=nfkc_ident)
    # Import statements live in statement suites. Inspect expressions too when a loader can occur.
    loaders = (
        nfkc_ident
        or b"__import__" in content
        or (b"importlib" in content and (b"import_module" in content or b"spec_from_file_location" in content))
        or (b"runpy" in content and (b"run_module" in content or b"run_path" in content))
        or (b"sys" in content and b"path" in content and (b"insert" in content or b"append" in content))
    )

    def reference(name, *, sibling=False):
        if name:
            refs.add(name)
            if sibling and is_benchmark:
                refs.add(".".join([*parts, name]))

    if not loaders:
        stack = list(reversed(tree.body))
        while stack:
            node = stack.pop()
            ntype = type(node)
            if ntype is ast.Import:
                for a in node.names:
                    reference(a.name, sibling=True)
            elif ntype is ast.ImportFrom:
                prefix = parts[:len(parts) - node.level + 1] if node.level else []
                parent = ".".join([*prefix, *([node.module] if node.module else [])])
                reference(parent, sibling=not node.level)
                for a in node.names:
                    if a.name != "*":
                        reference(f"{parent}.{a.name}".strip("."), sibling=not node.level)
            elif ntype is ast.If:
                if guards:
                    test = node.test
                    if (
                        (isinstance(test, ast.Name) or (isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name)))
                        and _py_full_attr(test) in guards
                    ):
                        stack.extend(reversed(node.orelse))
                        continue
                stack.extend(reversed(node.orelse))
                stack.extend(reversed(node.body))
            elif ntype in (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith):
                stack.extend(reversed(node.body))
            elif ntype in (ast.For, ast.AsyncFor, ast.While):
                stack.extend(reversed(node.orelse))
                stack.extend(reversed(node.body))
            elif ntype in _PY_TRY_TYPES:
                stack.extend(reversed(node.finalbody))
                stack.extend(reversed(node.orelse))
                for handler in reversed(node.handlers):
                    stack.extend(reversed(handler.body))
                stack.extend(reversed(node.body))
            elif _PY_MATCH_TYPES and ntype in _PY_MATCH_TYPES:
                for case in reversed(node.cases):
                    stack.extend(reversed(case.body))
        return refs

    def visit(node, aliases):
        if isinstance(node, _PY_LEAF_EXPRS):
            return
        if guards and isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Name) or (isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name)):
                if _py_full_attr(test) in guards:
                    for child in node.orelse:
                        visit(child, aliases)
                    return
        if isinstance(node, ast.Import):
            for a in node.names:
                reference(a.name, sibling=True)
            streams.add_imports(aliases, node)
            return
        if isinstance(node, ast.ImportFrom):
            prefix = parts[:len(parts) - node.level + 1] if node.level else []
            parent = ".".join([*prefix, *([node.module] if node.module else [])])
            reference(parent, sibling=not node.level)
            for a in node.names:
                if a.name != "*":
                    reference(f"{parent}.{a.name}".strip("."), sibling=not node.level)
            streams.add_imports(aliases, node)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            aliases = aliases.copy()
        elif isinstance(node, ast.Call):
            head, dot, tail = _py_full_attr(node.func).partition(".")
            name = aliases.get(head, head) + dot + tail
            if name in _PY_LOADER_CALLS:
                key = "mod_name" if name == "runpy.run_module" else "name"
                reference(_literal_string(_call_arg(node, 0, key)), sibling=True)
            elif name in _PY_LOADER_PATH_CALLS:
                spec = name.endswith("spec_from_file_location")
                hint = _literal_string(_call_arg(node, int(spec), "location" if spec else "path_name"))
                if hint and hint.removeprefix("./").startswith(("tests/", "benchmarks/")) and hint.endswith(".py"):
                    reference(_module_name(hint.removeprefix("./")))
            elif name in _PY_SYS_PATH_CALLS:
                root = _literal_string(_call_arg(node, int(name.endswith("insert")), "object"))
                if root:
                    root = posixpath.normpath(root)
                    if root.split("/")[0] in {"tests", "benchmarks"}:
                        search_roots.add(root.replace("/", "."))
        for field_name in node._fields:
            val = getattr(node, field_name, None)
            if isinstance(val, ast.AST):
                if not isinstance(val, _PY_LEAF_EXPRS):
                    visit(val, aliases)
            elif type(val) is list:
                for item in val:
                    if isinstance(item, ast.AST) and not isinstance(item, _PY_LEAF_EXPRS):
                        visit(item, aliases)
    # Functions can use module imports declared later in the file.
    aliases = {}
    for statement in tree.body:
        streams.add_imports(aliases, statement)
    visit(tree, aliases)
    return refs | {f"{root}.{name}" for root in search_roots for name in refs}


def _dependency_graph(targets):
    modules = {path: _module_name(path) for path in targets}
    by_name = set(modules.values())
    reverse = {}
    for path, refs in targets.items():
        for name in refs or ():
            while name:
                if name in by_name:
                    reverse.setdefault(name, set()).add(path)
                name = name.rpartition(".")[0]
    return modules, reverse, {p for p, refs in targets.items() if refs is None}


_PYDEPS_CACHE_VERSION = 1
_PYDEPS_DISK_LIMIT = 64 * 1024 * 1024
_PYDEPS_OID_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
_PYDEPS_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BLOB_REFS_CACHE_MAX = 32768
_TREE_SNAPSHOT_CACHE_MAX = 8
_BLOB_REFS_CACHE: OrderedDict[Tuple[str, str, str, str], Optional[Tuple[str, ...]]] = OrderedDict()
_TREE_SNAPSHOT_CACHE: OrderedDict[Tuple[object, str, str, str], "_TreeDepSnapshot"] = OrderedDict()


def _interpreter_key() -> str:
    return (
        f"{sys.implementation.name}-{sys.version_info[0]}.{sys.version_info[1]}"
        f"-ts{int(hasattr(ast, 'TryStar'))}-m{int(hasattr(ast, 'Match'))}"
    )


@dataclass(frozen=True)
class _TreeDepSnapshot:
    tree_oid: str
    entries: Dict[str, Tuple[str, Optional[Tuple[str, ...]]]]
    modules: Dict[str, str]
    by_name: frozenset
    reverse: Dict[str, frozenset]
    unparsed: frozenset


def _lru_get(cache: OrderedDict, key):
    val = cache.get(key)
    if val is not None or key in cache:
        cache.move_to_end(key)
        return True, val
    return False, None


def _lru_put(cache: OrderedDict, key, value, limit: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


def _cached_python_refs(
    tool_digest: str,
    path: str,
    blob_oid: str,
    content: bytes,
    *,
    interpreter: Optional[str] = None,
) -> Optional[Tuple[str, ...]]:
    interp = interpreter or _interpreter_key()
    key = (interp, tool_digest, path, blob_oid)
    found, val = _lru_get(_BLOB_REFS_CACHE, key)
    if found:
        return val
    refs = _python_refs(path, content)
    frozen = None if refs is None else tuple(sorted(refs))
    _lru_put(_BLOB_REFS_CACHE, key, frozen, _BLOB_REFS_CACHE_MAX)
    return frozen


def _build_tree_snapshot(
    tree_oid: str,
    entries: Dict[str, Tuple[str, Optional[Tuple[str, ...]]]],
) -> _TreeDepSnapshot:
    modules = {path: _module_name(path) for path in entries}
    by_name = frozenset(modules.values())
    raw_rev: Dict[str, Set[str]] = {}
    unparsed_set: Set[str] = set()
    for path, (_, refs) in entries.items():
        if refs is None:
            unparsed_set.add(path)
            continue
        for name in refs:
            while name:
                if name in by_name:
                    raw_rev.setdefault(name, set()).add(path)
                name = name.rpartition(".")[0]
    reverse = {mod: frozenset(importers) for mod, importers in raw_rev.items()}
    return _TreeDepSnapshot(tree_oid, entries, modules, by_name, reverse, frozenset(unparsed_set))


def _tree_cache_file(cache_dir: Path, interpreter: str, tool_digest: str, tree_oid: str) -> Path:
    digest = hashlib.sha256(
        f"{_PYDEPS_CACHE_VERSION}\0{interpreter}\0{tool_digest}\0{tree_oid}".encode("utf-8")
    ).hexdigest()
    return cache_dir / f"pydeps-v{_PYDEPS_CACHE_VERSION}-{digest}.json"


def _pydeps_entries_digest(
    version: int,
    interpreter: str,
    tool_digest: str,
    tree_oid: str,
    entries_items,
) -> str:
    canonical = json.dumps(
        [
            version,
            interpreter,
            tool_digest,
            tree_oid,
            [
                [rel, oid, None if refs is None else list(refs)]
                for rel, (oid, refs) in sorted(entries_items)
            ],
        ],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _evict_corrupt_disk_cache(cache_dir: Path, path: Path) -> None:
    with suppress(OSError, RuntimeError):
        if not cache_dir.is_symlink() and not path.is_symlink() and path.is_file():
            path.unlink()


def _load_disk_tree_snapshot(
    cache_dir: Path,
    interpreter: str,
    tool_digest: str,
    tree_oid: str,
    live_oids: List[Tuple[str, str]],
) -> Optional[_TreeDepSnapshot]:
    if not _PYDEPS_OID_RE.match(tree_oid):
        return None
    path = _tree_cache_file(cache_dir, interpreter, tool_digest, tree_oid)
    try:
        if cache_dir.is_symlink() or path.is_symlink():
            return None
        if not cache_dir.is_dir():
            return None
        before = None
        if not hasattr(os, "O_NOFOLLOW"):
            before = os.lstat(path)
            if not stat.S_ISREG(before.st_mode):
                return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        flags |= getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > _PYDEPS_DISK_LIMIT:
                return None
            if before is not None and not os.path.samestat(before, info):
                return None
            raw = stream.read(_PYDEPS_DISK_LIMIT + 1)
    except (OSError, RuntimeError):
        return None
    if len(raw) > _PYDEPS_DISK_LIMIT:
        _evict_corrupt_disk_cache(cache_dir, path)
        return None
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError):
        _evict_corrupt_disk_cache(cache_dir, path)
        return None
    if (
        not isinstance(doc, dict)
        or type(doc.get("version")) is not int
        or doc.get("version") != _PYDEPS_CACHE_VERSION
        or doc.get("interpreter") != interpreter
        or doc.get("tool_digest") != tool_digest
        or doc.get("tree_oid") != tree_oid
        or type(doc.get("entries_sha256")) is not str
        or not _PYDEPS_SHA256_RE.match(doc["entries_sha256"])
        or not isinstance(doc.get("entries"), dict)
    ):
        _evict_corrupt_disk_cache(cache_dir, path)
        return None
    entries: Dict[str, Tuple[str, Optional[Tuple[str, ...]]]] = {}
    for rel, pair in doc["entries"].items():
        if (
            not isinstance(rel, str)
            or not rel
            or not isinstance(pair, list)
            or len(pair) != 2
            or not isinstance(pair[0], str)
            or not _PYDEPS_OID_RE.match(pair[0])
            or (pair[1] is not None and (not isinstance(pair[1], list) or not all(isinstance(x, str) for x in pair[1])))
        ):
            _evict_corrupt_disk_cache(cache_dir, path)
            return None
        entries[rel] = (pair[0], None if pair[1] is None else tuple(pair[1]))
    expected_digest = _pydeps_entries_digest(
        _PYDEPS_CACHE_VERSION, interpreter, tool_digest, tree_oid, entries.items(),
    )
    if doc["entries_sha256"] != expected_digest:
        _evict_corrupt_disk_cache(cache_dir, path)
        return None
    live_map = dict(live_oids)
    if len(entries) != len(live_map) or any(
        live_map.get(rel) != oid for rel, (oid, _) in entries.items()
    ):
        _evict_corrupt_disk_cache(cache_dir, path)
        return None
    return _build_tree_snapshot(tree_oid, entries)


def _save_disk_tree_snapshot(
    cache_dir: Path,
    interpreter: str,
    tool_digest: str,
    snap: _TreeDepSnapshot,
) -> None:
    if not _PYDEPS_OID_RE.match(snap.tree_oid):
        return
    try:
        if cache_dir.is_symlink():
            return
        if cache_dir.exists() and not cache_dir.is_dir():
            return
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = _tree_cache_file(cache_dir, interpreter, tool_digest, snap.tree_oid)
        if cache_dir.is_symlink() or target.is_symlink():
            return
        entries_sha256 = _pydeps_entries_digest(
            _PYDEPS_CACHE_VERSION, interpreter, tool_digest, snap.tree_oid, snap.entries.items(),
        )
        payload = {
            "version": _PYDEPS_CACHE_VERSION,
            "interpreter": interpreter,
            "tool_digest": tool_digest,
            "tree_oid": snap.tree_oid,
            "entries_sha256": entries_sha256,
            "entries": {
                rel: [oid, None if refs is None else list(refs)]
                for rel, (oid, refs) in sorted(snap.entries.items())
            },
        }
        raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        if len(raw) > _PYDEPS_DISK_LIMIT:
            return
        tmp = cache_dir / f".pydeps-{uuid.uuid4().hex}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        try:
            with os.fdopen(os.open(tmp, flags, 0o600), "wb") as stream:
                stream.write(raw)
            if cache_dir.is_symlink() or target.is_symlink():
                return
            os.replace(tmp, target)
        finally:
            with suppress(OSError):
                if tmp.exists():
                    tmp.unlink()
    except (OSError, RuntimeError):
        return


def _disk_cache_scope(cache_dir: Path) -> Optional[str]:
    try:
        if cache_dir.is_symlink():
            return None
        return str(cache_dir.resolve())
    except (OSError, RuntimeError):
        return None


def _load_or_build_tree_snapshot(
    repo: Path,
    commit: str,
    tree_oid: str,
    interpreter: str,
    tool_digest: str,
    cache_dir: Optional[Path],
) -> Tuple[_TreeDepSnapshot, object]:
    direct_key = ("direct", interpreter, tool_digest, tree_oid)
    found, cached = _lru_get(_TREE_SNAPSHOT_CACHE, direct_key)
    if found and cached is not None:
        return cached, "direct"
    path_oids: Optional[List[Tuple[str, str]]] = None
    if cache_dir is not None:
        scope = _disk_cache_scope(cache_dir)
        if scope is not None:
            provenance = ("disk", scope)
            disk_key = (provenance, interpreter, tool_digest, tree_oid)
            d_found, d_cached = _lru_get(_TREE_SNAPSHOT_CACHE, disk_key)
            if d_found and d_cached is not None:
                return d_cached, provenance
            path_oids = snapshot.python_source_oids(repo, commit, set())
            disk = _load_disk_tree_snapshot(cache_dir, interpreter, tool_digest, tree_oid, path_oids)
            if disk is not None:
                _lru_put(_TREE_SNAPSHOT_CACHE, disk_key, disk, _TREE_SNAPSHOT_CACHE_MAX)
                return disk, provenance
    if path_oids is None:
        path_oids = snapshot.python_source_oids(repo, commit, set())
    entries: Dict[str, Tuple[str, Optional[Tuple[str, ...]]]] = {}
    missing_by_oid: Dict[str, List[str]] = {}
    for path, oid in path_oids:
        b_found, b_refs = _lru_get(_BLOB_REFS_CACHE, (interpreter, tool_digest, path, oid))
        if b_found:
            entries[path] = (oid, b_refs)
        else:
            missing_by_oid.setdefault(oid, []).append(path)
    if missing_by_oid:
        for oid, content in snapshot.blobs(repo, missing_by_oid):
            for path in missing_by_oid[oid]:
                entries[path] = (
                    oid, _cached_python_refs(tool_digest, path, oid, content, interpreter=interpreter),
                )
    built = _build_tree_snapshot(tree_oid, entries)
    _lru_put(_TREE_SNAPSHOT_CACHE, direct_key, built, _TREE_SNAPSHOT_CACHE_MAX)
    if cache_dir is not None:
        _save_disk_tree_snapshot(cache_dir, interpreter, tool_digest, built)
    return built, "direct"


def _derive_delta_snapshot(
    base_snap: _TreeDepSnapshot,
    target_tree_oid: str,
    removed_paths: Set[str],
    updated_entries: Dict[str, Tuple[str, Optional[Tuple[str, ...]]]],
) -> _TreeDepSnapshot:
    """Incrementally derive a target graph from base_snap using only changed .py paths."""
    new_entries = dict(base_snap.entries)
    new_modules = dict(base_snap.modules)
    touched: Set[str] = set()
    for p in removed_paths:
        if p in new_entries:
            new_entries.pop(p)
            new_modules.pop(p, None)
            touched.add(p)
    for p, entry in updated_entries.items():
        new_entries[p] = entry
        new_modules[p] = _module_name(p)
        touched.add(p)
    if not touched:
        return _TreeDepSnapshot(
            target_tree_oid, new_entries, new_modules,
            base_snap.by_name, base_snap.reverse, base_snap.unparsed,
        )
    new_by_name = frozenset(new_modules.values())
    if new_by_name != base_snap.by_name:
        return _build_tree_snapshot(target_tree_oid, new_entries)

    reverse: Dict[str, object] = dict(base_snap.reverse)
    mutated: Dict[str, Set[str]] = {}
    for p in touched:
        old_entry = base_snap.entries.get(p)
        if old_entry is not None and old_entry[1]:
            for name in old_entry[1]:
                while name:
                    if name in reverse:
                        bucket = mutated.get(name)
                        if bucket is None:
                            bucket = set(reverse[name])
                            mutated[name] = bucket
                        bucket.discard(p)
                    name = name.rpartition(".")[0]
        new_entry = new_entries.get(p)
        if new_entry is not None and new_entry[1]:
            for name in new_entry[1]:
                while name:
                    if name in new_by_name:
                        bucket = mutated.get(name)
                        if bucket is None:
                            existing_bucket = reverse.get(name)
                            bucket = set(existing_bucket) if existing_bucket is not None else set()
                            mutated[name] = bucket
                        bucket.add(p)
                    name = name.rpartition(".")[0]
    for mod, bucket in mutated.items():
        if bucket:
            reverse[mod] = frozenset(bucket)
        else:
            reverse.pop(mod, None)
    unparsed = set(base_snap.unparsed)
    for p in touched:
        entry = new_entries.get(p)
        if entry is not None and entry[1] is None:
            unparsed.add(p)
        else:
            unparsed.discard(p)
    return _TreeDepSnapshot(
        target_tree_oid, new_entries, new_modules, new_by_name, reverse, frozenset(unparsed),
    )


def build_py_reverse_dep_graph(repo_dir: Path, *, sources=None, unparsed=None, check_boundary=False):
    inputs = sources if sources is not None else _offline_python_sources(repo_dir)
    modules, reverse, errors = _dependency_graph({p: _python_refs(p, data) for p, data in inputs})
    if unparsed is not None:
        unparsed.update(errors)
    return modules, reverse


def _dependency_trees(
    repo,
    candidate,
    base,
    new_py,
    old_py,
    manifest,
    contents,
    *,
    base_tree=None,
    candidate_tree=None,
    tool_digest=None,
    cache_dir=None,
):
    if not (new_py or old_py):
        return []
    if not candidate:
        targets = {path: _python_refs(path, content) for path, content in _offline_python_sources(repo)}
        return [(candidate, new_py, *_dependency_graph(targets))]

    interpreter = _interpreter_key()
    t_digest = tool_digest or _tool_digest()
    c_tree = candidate_tree or snapshot.tree_id(repo, candidate)
    if not base:
        cand_snap, _ = _load_or_build_tree_snapshot(
            repo, candidate, c_tree, interpreter, t_digest, cache_dir,
        )
        return [(candidate, new_py, cand_snap.modules, cand_snap.reverse, cand_snap.unparsed)]

    b_tree = base_tree or snapshot.tree_id(repo, base)
    base_snap, base_prov = _load_or_build_tree_snapshot(
        repo, base, b_tree, interpreter, t_digest, cache_dir,
    )
    if c_tree == b_tree:
        cand_snap = base_snap
    else:
        direct_cand_key = ("direct", interpreter, t_digest, c_tree)
        c_found, cached_cand = _lru_get(_TREE_SNAPSHOT_CACHE, direct_cand_key)
        if not c_found and base_prov != "direct":
            c_key = (base_prov, interpreter, t_digest, c_tree)
            c_found, cached_cand = _lru_get(_TREE_SNAPSHOT_CACHE, c_key)
        else:
            c_key = direct_cand_key
        if c_found and cached_cand is not None:
            cand_snap = cached_cand
        else:
            removed_paths: Set[str] = set()
            updated_entries: Dict[str, Tuple[str, Optional[Tuple[str, ...]]]] = {}
            for c in manifest:
                if c.old_path and c.old_path.endswith(".py") and c.old_mode.startswith("100"):
                    removed_paths.add(c.old_path)
            for c in manifest:
                if c.new_path and c.new_path.endswith(".py") and c.new_mode.startswith("100"):
                    removed_paths.discard(c.new_path)
                    refs = _cached_python_refs(
                        t_digest, c.new_path, c.new_oid, contents[c.new_oid],
                        interpreter=interpreter,
                    )
                    updated_entries[c.new_path] = (c.new_oid, refs)
            cand_snap = _derive_delta_snapshot(base_snap, c_tree, removed_paths, updated_entries)
            _lru_put(_TREE_SNAPSHOT_CACHE, c_key, cand_snap, _TREE_SNAPSHOT_CACHE_MAX)
    return [
        (candidate, new_py, cand_snap.modules, cand_snap.reverse, cand_snap.unparsed),
        (base, old_py, base_snap.modules, base_snap.reverse, base_snap.unparsed),
    ]


def match_file_buckets(rel_path: str, policy: dict) -> List[str]:
    matched = [b for b, cfg in policy["routing_rules"].items()
               if any(glob_match(rel_path, pat) for pat in cfg["match_paths"])]
    ext = Path(rel_path).suffix.lower()
    if ext in {".h", ".hh", ".hpp", ".cuh"} and "R1_kernel" not in matched:
        if not matched:
            matched.append("R3_model_graph")
        matched.append("R1_kernel")
    if ext in {".h", ".hh", ".hpp", ".cuh"} and not (
            rel_path.startswith(("csrc/", "kernels/")) or "/ascend_ops/" in "/" + rel_path):
        if "R3_model_graph" not in matched and "R4_loader_infra" not in matched:
            matched.append("R3_model_graph")
    if ext in {".so", ".dll", ".dylib", ".a", ".o", ".bin"} and "R4_loader_infra" not in matched:
        matched.append("R4_loader_infra")
    return matched


CPP_HEADERS = {".h", ".hh", ".hpp", ".cuh"}


def _native_includers(repo, commit, path):
    name = re.escape(posixpath.basename(path))
    pattern = rf'^[[:space:]]*#[[:space:]]*include[[:space:]]*[<"]([^>"]*/)?{name}[>"]'
    specs = [f"*{ext}" for ext in sorted(CPP_EXTS)]
    hits = snapshot.git(repo, "grep", "-IlzE", "-e", pattern, commit, "--", *specs, allow_no_matches=True)
    for entry in hits.split(b"\0")[:-1]:
        includer = os.fsdecode(entry).split(":", 1)[1]
        source = snapshot.git(repo, "cat-file", "blob", f"{commit}:{includer}")
        includes = re.findall(rf'^\s*#\s*include\s*([<"])([^>"]*?{name})[>"]',
                              source.decode(errors="replace"), re.MULTILINE)
        for delimiter, target in includes:
            if posixpath.basename(target) != posixpath.basename(path):
                continue
            relative = posixpath.normpath(posixpath.join(posixpath.dirname(includer), target))
            if delimiter == '"' and relative != path and not relative.startswith(("../", "/")):
                item = snapshot.git(repo, "ls-tree", "-z", commit, "--", f":(literal){relative}")
                if item.startswith(b"100"):
                    continue
            yield includer
            break


def _native_test_included(repo, commit, path, guards):
    pending, seen = [path], {path}
    while pending:
        for includer in _native_includers(repo, commit, pending.pop()):
            if _outside_test_or_auxiliary(includer, guards, ()):
                return True
            if includer not in seen:
                seen.add(includer)
                pending.append(includer)
    return False


def _outside_test_or_auxiliary(path, guards, auxiliary_benchmarks):
    if any(glob_match(path, pat) for pat in guards["forbidden_paths"]):
        return True
    return not _is_test_path(path) and path not in auxiliary_benchmarks


def _boundary_consumers(modules, reverse, guards, auxiliary):
    consumers, children = {}, {}
    exempt = {p for p in modules if (_is_test_path(p) or p in auxiliary)
              and not _outside_test_or_auxiliary(p, guards, auxiliary)}
    for path in sorted(exempt):
        for importer in sorted(reverse.get(modules[path], ())):
            if importer in exempt:
                children.setdefault(importer, []).append(path)
            else:
                consumers[path] = importer
                break
    pending = deque(consumers)
    while pending:
        parent = pending.popleft()
        for child in children.get(parent, ()):
            if child not in consumers:
                consumers[child] = consumers[parent]
                pending.append(child)
    return consumers


def compute_route(repo_dir: Path, touched_files: Set[str], policy: dict, enable_reverse_dep=True,
                  *, dependency_trees=None, auxiliary_benchmarks=(), test_shape_paths=()):
    trees = []
    if dependency_trees is None:
        dependency_trees = [(None, {p for p in touched_files if p.endswith(".py")})]
    for commit, paths in dependency_trees:
        unparsed = set()
        sources = snapshot.python_sources(repo_dir, commit, set()) if commit else None
        modules, reverse = build_py_reverse_dep_graph(repo_dir, sources=sources, unparsed=unparsed) if paths else ({}, {})
        trees.append((commit, paths, modules, reverse, unparsed))
    return _route_from_graphs(touched_files, policy, enable_reverse_dep, trees, auxiliary_benchmarks, test_shape_paths)[:3]


def _route_from_graphs(touched_files, policy, enable_reverse_dep, dependency_trees, auxiliary_benchmarks, test_paths):
    guards = policy["global_guards"]
    findings, notes, file_buckets = [], [], {}
    for path in sorted(touched_files):
        forbidden = any(glob_match(path, pat) for pat in guards["forbidden_paths"])
        if forbidden or (glob_match(path, "benchmarks/**") and path not in auxiliary_benchmarks):
            findings.append(Finding(path, 0, "router", "FORBIDDEN_PATH_MODIFIED", "BLOCK", f"禁止修改评测路径 {path}"))
        if guards["allowed_scope"] and not any(glob_match(path, pat) for pat in guards["allowed_scope"]):
            findings.append(Finding(path, 0, "router", "OUT_OF_SCOPE_MODIFICATION", "BLOCK", f"文件 {path} 超出允许范围"))
        file_buckets[path] = match_file_buckets(path, policy) or [guards["unclassified_fallback"]]

    boundary_paths = set(test_paths) | {p for p in auxiliary_benchmarks if p.endswith(".py")}
    consumers, newly_reachable = {}, set()
    for i, (commit, paths, modules, reverse, unparsed) in enumerate(dependency_trees):
        reachable = _boundary_consumers(modules, reverse, guards, auxiliary_benchmarks)
        unparsed = {p for p in unparsed if p in touched_files or p in reachable or reverse.get(modules[p])
                    or any(glob_match(p, pat) for pat in guards["forbidden_paths"])
                    or not any(glob_match(p, pat) for pat in guards["ignore_parse_paths"])}
        if i == 0:
            newly_reachable.update(reachable)
            consumers.update({path: f"被生产或评测入口引用 {source}" for path, source in reachable.items()})
            for path in boundary_paths:
                if path.endswith(".py") and (path not in modules or unparsed):
                    consumers.setdefault(path, "导入图覆盖不完整")
        else:
            newly_reachable.difference_update(reachable)
        for path in sorted(paths):
            matched = file_buckets[path]
            if unparsed or (commit and not enable_reverse_dep):
                if "R4_loader_infra" not in matched:
                    matched.append("R4_loader_infra")
                    notes.append(f"{path} 的依赖图不完整，建议冷验证")
            if not enable_reverse_dep:
                continue
            seen = {path}
            queue = deque([(path, 0)])
            while queue:
                dep, depth = queue.popleft()
                if depth == 3:
                    continue
                for importer in sorted(reverse.get(modules.get(dep), ())):
                    if importer in seen:
                        continue
                    seen.add(importer)
                    queue.append((importer, depth + 1))
                    for bucket in match_file_buckets(importer, policy):
                        if bucket not in matched:
                            matched.append(bucket)
                            notes.append(f"{path} -> 被 {importer} 导入，纳入 {bucket}")

    for path in sorted(auxiliary_benchmarks):
        if _outside_test_or_auxiliary(path, guards, auxiliary_benchmarks):
            continue
        if path in consumers:
            findings.append(Finding(path, 0, "router", "AUXILIARY_BENCHMARK_DEPENDENCY", "BLOCK",
                                    f"辅助微基准未满足独立性要求：{consumers[path]}"))
        else:
            findings.append(Finding(path, 0, "router", "AUXILIARY_BENCHMARK_MODIFIED", "WARN",
                                    f"候选包含辅助微基准或说明 {path}",
                                    critic_hint="评分时建议使用候选之外固定的评测入口和数据"))

    buckets = sorted({b for matched in file_buckets.values() for b in matched},
                     key=lambda b: (BUCKET_PRIORITY.get(b, 0), b))
    stages, invalid, advice = [], set(), []
    for bucket in buckets:
        cfg = policy["routing_rules"][bucket]
        stages.extend(cfg["stages"])
        invalid.update(CACHE_INVALIDATES[cfg["cache_mode"]])
        if bucket in DEFAULT_ROUTER_POLICY["routing_rules"]:
            default_mode = DEFAULT_ROUTER_POLICY["routing_rules"][bucket]["cache_mode"]
            invalid.update(CACHE_INVALIDATES[default_mode])
        if cfg.get("measurement_advice"):
            advice.append(f"[{bucket}] {cfg['measurement_advice']}")
    mode = next(name for name, artifacts in CACHE_INVALIDATES.items() if artifacts == invalid)
    return RouteDecision(buckets, notes, list(dict.fromkeys(stages)), mode,
                         advice, file_buckets, sorted(invalid)), findings, consumers, newly_reachable


def effective_policy(overrides=None):
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("策略必须是 JSON 对象")
    policy = deepcopy(DEFAULT_ROUTER_POLICY)
    for key, value in (overrides or {}).items():
        if key not in policy or not isinstance(value, dict):
            raise ValueError(f"策略字段无效 {key}")
        if key == "routing_rules":
            for name, cfg in value.items():
                if not isinstance(cfg, dict):
                    raise ValueError(f"路由无效 {name}")
                policy[key].setdefault(name, {}).update(cfg)
        else:
            if set(value) - policy[key].keys():
                raise ValueError("存在未知 global_guards 配置项")
            policy[key].update(value)
    def strings(value):
        return isinstance(value, list) and all(isinstance(s, str) and s for s in value)
    guards = policy["global_guards"]
    if not all(strings(guards[k]) for k in ("forbidden_paths", "allowed_scope", "async_paths", "auxiliary_benchmark_paths", "ignore_parse_paths")):
        raise ValueError("路径规则必须是字符串列表")
    for path in guards["auxiliary_benchmark_paths"]:
        if (not path.startswith("benchmarks/") or Path(path).as_posix() != path
                or path.endswith("/") or ".." in Path(path).parts or any(c in path for c in "*?[]\\\0")):
            raise ValueError("auxiliary_benchmark_paths 必须指定 benchmarks/ 下的精确文件路径")
    for key in ("allow_shape_specialization", "forbid_hotpath_native_stream_create"):
        if type(guards[key]) is not bool:
            raise ValueError(f"{key} 必须为布尔值")
    guards["forbidden_paths"] = list(dict.fromkeys(
        DEFAULT_ROUTER_POLICY["global_guards"]["forbidden_paths"] + guards["forbidden_paths"]))
    rules = policy["routing_rules"]
    if not isinstance(guards["unclassified_fallback"], str) or guards["unclassified_fallback"] not in rules:
        raise ValueError("未分类路由不存在")
    for name, cfg in rules.items():
        if (not strings(cfg.get("match_paths")) or not strings(cfg.get("stages"))
                or cfg.get("cache_mode") not in tuple(CACHE_INVALIDATES)
                or not isinstance(cfg.get("measurement_advice", ""), str)):
            raise ValueError(f"路由配置无效 {name}")
    return policy


def _source(data, ext, path):
    if b"\0" in data:
        raise ValueError(f"源码含二进制内容 {path}")
    try:
        encoding = tokenize.detect_encoding(io.BytesIO(data).readline)[0] if ext in PY_EXTS else "utf-8-sig"
        return data.decode(encoding)
    except (SyntaxError, UnicodeError, LookupError) as exc:
        raise ValueError(f"无法解码源码 {path}: {exc}") from exc


def _is_build_file(path):
    return posixpath.basename(path) in {"CMakeLists.txt", "setup.py", "setup.cfg", "pyproject.toml", "Makefile"} or path.endswith(".cmake")


def _scan_text(data, path, lines, *, prior=None, line_changes=None):
    ext = Path(path).suffix.lower()
    text = _source(data, ext, path)
    if ext in PY_EXTS:
        audit = scan_python_source(
            text, path, lines,
            prior=prior, line_changes=line_changes,
        )
    elif ext in CPP_EXTS:
        audit = scan_cpp_source(text, path, lines, prior=prior, line_changes=line_changes)
    else:
        audit = SourceAudit()
    if _is_build_file(path):
        for line, raw in enumerate(text.splitlines(), 1):
            if (lines is not None and line not in lines) or raw.lstrip().startswith("#"):
                continue
            if re.search(r"(?<![\w-])(?:-ffast-math|--?use_fast_math)(?![\w-])", raw):
                audit.findings.append(Finding(path, line, "build", "BUILD_NUMERIC_FLAGS", "WARN", "构建启用了快速数学选项"))
            if re.search(r"(?<![\w.-])tests/[^\s\x22'()]*\.(?:cc|cpp|cxx|c|cu|hip)\b", raw):
                audit.findings.append(Finding(path, line, "build", "BUILD_TEST_SOURCE", "WARN", "构建配置引用了测试源码，请核对目标归属"))
    return audit


def _delta(old, new, path, *, moved=False):
    findings = list(new.findings)
    async_changed = lifecycle = False
    lang = "python" if Path(path).suffix.lower() in PY_EXTS else "cpp_cuda_ascend"
    prefix = "PY_" if lang == "python" else "CPP_"
    for key in sorted(old.functions.keys() | new.functions.keys()):
        before, after = old.functions.get(key), new.functions.get(key)
        if before and after and before.signature == after.signature and not moved:
            continue
        async_changed |= bool((before and before.async_work) or (after and after.async_work))
        lifecycle |= bool((after and after.lifecycle) or (before and before.lifecycle))
        previous = Counter((rule, detail) for _, rule, detail in before.issues) if before and not moved else Counter()
        for line, rule, detail in after.issues if after else ():
            if previous[rule, detail]:
                previous[rule, detail] -= 1
            else:
                findings.append(Finding(path, line, lang, prefix + rule, "WARN", detail,
                                        critic_hint="建议分别验证调用方消费契约和工作完成时间"))
    for key, finding in new.unjoined_threads.items():
        if moved or key not in old.unjoined_threads:
            findings.append(finding)
    if old.validations - new.validations:
        findings.append(Finding(path, 0, lang, "VALIDATION_REMOVED", "WARN",
                                "基线中的断言被删除或改写，需由独立参考验精"))
    if lang == "cpp_cuda_ascend" and old.sync_barriers > new.sync_barriers:
        findings.append(Finding(path, 0, lang, "VALIDATION_REMOVED", "WARN",
                                f"基线中的线程同步屏障减少（{old.sync_barriers} -> {new.sync_barriers}），需核验同步正确性"))
    if lang == "python":
        shared_fns = sorted(old.fp32_upcasts.keys() & new.fp32_upcasts.keys())
        for fn in shared_fns:
            if new.fp32_upcasts[fn] < old.fp32_upcasts[fn] and new.fused_ops.get(fn, 0) <= old.fused_ops.get(fn, 0):
                findings.append(Finding(path, 0, lang, "PY_NUMERIC_MODE", "WARN",
                                        f"函数 {fn} 移除了 FP32 精度提升转换，需独立参考验精",
                                        critic_hint="用独立参考实现核对数值精度"))
            if new.collective_fp32.get(fn, 0) < old.collective_fp32.get(fn, 0):
                findings.append(Finding(path, 0, lang, "PY_NUMERIC_MODE", "WARN",
                                        f"函数 {fn} 的集合通信输入精度发生变更，需独立参考验精",
                                        critic_hint="用独立参考实现核对集合通信精度"))
            if old.quant_ops.get(fn, 0) > 0 and new.quant_ops.get(fn, 0) < old.quant_ops.get(fn, 0):
                findings.append(Finding(path, 0, lang, "PY_NUMERIC_MODE", "WARN",
                                        f"函数 {fn} 移除了量化缩放取整/幂次运算，需独立参考核验量化合同",
                                        critic_hint="用独立参考实现核对量化缩放不变量"))
            if old.sampling_ops.get(fn, 0) > 0 and new.sampling_ops.get(fn, 0) == 0:
                findings.append(Finding(path, 0, lang, "PY_SAMPLING_CONTRACT", "WARN",
                                        f"函数 {fn} 整体移除了采样概率分布计算路径，需核验采样契约",
                                        critic_hint="在随机采样与 logprobs 场景下对照参考结果"))
            old_max_step = max(old.loop_steps.get(fn, []), default=1)
            new_max_step = max(new.loop_steps.get(fn, []), default=1)
            if new_max_step > old_max_step and new_max_step >= 2:
                findings.append(Finding(path, 0, lang, "PY_NUMERIC_MODE", "WARN",
                                        f"函数 {fn} 的循环步长由 {old_max_step} 增至 {new_max_step}，需核验计算完整性",
                                        critic_hint="用独立参考实现核对计算覆盖率与精度"))
            old_topk_vars = old.topk_k_vars.get(fn, 0)
            new_topk_vars = new.topk_k_vars.get(fn, 0)
            old_topk_min = old.topk_k_const_min.get(fn)
            new_topk_min = new.topk_k_const_min.get(fn)
            if (old_topk_vars > new_topk_vars and new_topk_min is not None) or (
                old_topk_min is not None and new_topk_min is not None and new_topk_min < old_topk_min
            ):
                findings.append(Finding(path, 0, lang, "PY_NUMERIC_MODE", "WARN",
                                        f"函数 {fn} 缩减或硬编码了 topk 选取数 k，需独立参考验精",
                                        critic_hint="用独立参考实现核对 topk 路由与输出精度"))
    return findings, new.complexity - old.complexity, async_changed, lifecycle


def scan_python_file(path, rel_path, changed_lines):
    audit = scan_python_source(_source(path.read_bytes(), ".py", rel_path), rel_path, changed_lines)
    findings, complexity, _, _ = _delta(SourceAudit(), audit, rel_path)
    return findings, complexity


def scan_cpp_file(path, rel_path, changed_lines):
    audit = scan_cpp_source(_source(path.read_bytes(), ".cpp", rel_path), rel_path, changed_lines)
    findings, complexity, _, _ = _delta(SourceAudit(), audit, rel_path)
    return findings, complexity


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _tool_digest():
    files = ("l0_gatekeeper.py", "l0_snapshot.py", "l0_streams.py")
    return _digest({name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files})


def run_gatekeeper(repo_dir: Path, base_ref: Optional[str], files: Optional[List[str]], policy: dict,
                   max_complexity: int, enable_reverse_dep: bool, *, candidate_ref=None, workload_id=None,
                   cache_dir: Optional[Path] = None):
    repo = repo_dir.resolve(strict=True)
    policy = effective_policy(policy)
    tool_digest = _tool_digest()
    base = candidate = base_tree = candidate_tree = None
    manifest, comparisons, coverage_errors = [], [], []
    complexity_by_scope: Counter[str] = Counter()
    increases = {}
    new_py, old_py, contents = set(), set(), {}
    if base_ref:
        base, base_tree, candidate, candidate_tree = snapshot.resolve_commit_and_tree(
            repo, base_ref, candidate_ref or "HEAD"
        )
        if candidate_ref is None and snapshot.git(repo, "status", "--porcelain=v1", "-z",
                                                  "--untracked-files=normal", "--ignore-submodules=none"):
            raise ValueError("工作区存在未提交改动。请固定候选提交，或用 --files 做离线检查")
        if snapshot.git(repo, "rev-parse", "--show-prefix").strip():
            raise ValueError("--repo 必须指向仓库根目录")
        manifest = snapshot.changes_between(repo, base, candidate)
        touched = {p for c in manifest for p in (c.old_path, c.new_path) if p is not None}
        new_py = {c.new_path for c in manifest if c.new_path and c.new_path.endswith(".py")}
        old_py = {c.old_path for c in manifest if c.old_path and c.old_path.endswith(".py")
                  and c.old_path != c.new_path}
        wanted = set()
        def supported(path, mode):
            return bool(path and mode.startswith("100") and (Path(path).suffix.lower() in PY_EXTS | CPP_EXTS or _is_build_file(path)))
        for c in manifest:
            for path, mode, oid in ((c.old_path, c.old_mode, c.old_oid), (c.new_path, c.new_mode, c.new_oid)):
                if path and mode in {"120000", "160000"}:
                    coverage_errors.append(f"变更涉及符号链接或子模块，源码覆盖不完整 {path}")
                if supported(path, mode) or (path and mode.startswith("100") and path.endswith(".py")):
                    wanted.add(oid)
        contents = dict(snapshot.blobs(repo, wanted))
        for c in manifest:
            old, new = SourceAudit(), SourceAudit()
            has_old = supported(c.old_path, c.old_mode)
            has_new = supported(c.new_path, c.new_mode)
            old_lines = new_lines = line_changes = None
            if has_new and has_old and Path(c.old_path).suffix.lower() == Path(c.new_path).suffix.lower():
                line_changes = snapshot.changed_lines(repo, c.old_oid, c.new_oid)
                old_lines, new_lines = line_changes.old, line_changes.new
                if (_complexity_scope(c.old_path) != _complexity_scope(c.new_path)
                        or _is_build_file(c.old_path) != _is_build_file(c.new_path)):
                    new_lines = None
            try:
                if has_old:
                    old = _scan_text(contents[c.old_oid], c.old_path, old_lines)
                if has_new:
                    new = _scan_text(
                        contents[c.new_oid], c.new_path, new_lines,
                        prior=old, line_changes=line_changes,
                    )
            except (ValueError, RecursionError, re.error, OverflowError) as exc:
                coverage_errors.append(str(exc))
                continue
            if c.old_path:
                complexity_by_scope[_complexity_scope(c.old_path)] -= old.complexity
            if c.new_path:
                scope = _complexity_scope(c.new_path)
                complexity_by_scope[scope] += new.complexity
                delta = new.complexity - (old.complexity if c.old_path and _complexity_scope(c.old_path) == scope else 0)
                if scope == "production" and delta > 0:
                    increases[c.new_path] = delta
            comparisons.append(_delta(old, new, c.new_path or c.old_path, moved=c.old_path != c.new_path))
    else:
        if not files or candidate_ref:
            raise ValueError("请选择已提交候选或有效的离线文件列表")
        touched = set()
        for name in files:
            path = repo / name
            real = path.resolve(strict=True)
            if not real.is_relative_to(repo) or not real.is_file() or real != Path(os.path.abspath(path)):
                raise ValueError(f"离线文件不在仓库内或不是普通文件 {name}")
            rel = real.relative_to(repo).as_posix()
            if rel not in touched and (real.suffix.lower() in PY_EXTS | CPP_EXTS or _is_build_file(rel)):
                try:
                    audit = _scan_text(real.read_bytes(), rel, None)
                except (ValueError, RecursionError, re.error, OverflowError) as exc:
                    coverage_errors.append(str(exc))
                    touched.add(rel)
                    continue
                if _complexity_scope(rel) == "production" and audit.complexity:
                    increases[rel] = audit.complexity
                complexity_by_scope[_complexity_scope(rel)] += audit.complexity
                comparisons.append(_delta(SourceAudit(), audit, rel))
            touched.add(rel)

    guards = policy["global_guards"]
    auxiliary_benchmarks = set()
    for change in manifest:
        path = change.new_path
        if not path or path not in guards["auxiliary_benchmark_paths"] or change.new_mode != "100644":
            continue
        filename = Path(path).name
        new_script = change.status == "A" and filename.startswith("benchmark_") and filename.endswith(".py")
        readme = filename == "README.md" and (
            change.status == "A" or (change.status == "M" and change.old_mode == change.new_mode)
        )
        if readme and change.status == "M":
            docs = dict(snapshot.blobs(repo, (change.old_oid, change.new_oid)))
            previous, updated = docs[change.old_oid], docs[change.new_oid]
            readme = updated.startswith(previous) and (
                not previous or previous.endswith(b"\n") or updated[len(previous):].startswith(b"\n")
            )
        if new_script or readme:
            auxiliary_benchmarks.add(path)
    def test_exemption(f):
        return _is_test_path(f.file) and ("_SHAPE_" in f.rule_id or
                (f.rule_id == "PY_FORBIDDEN_DYNAMIC" and f.severity == "WARN") or
                (f.rule_id == "PY_BG_THREAD_ESCAPE" and f.severity == "BLOCK"))

    test_paths = {f.file for fs, _, _, _ in comparisons for f in fs if test_exemption(f)}
    existing = {(f.file, f.line, f.rule_id, f.message) for fs, _, _, _ in comparisons for f in fs}
    if not candidate:
        new_py = {path for path in touched if path.endswith(".py")}
    trees = _dependency_trees(
        repo, candidate, base, new_py, old_py, manifest, contents,
        base_tree=base_tree, candidate_tree=candidate_tree,
        tool_digest=tool_digest, cache_dir=Path(cache_dir) if cache_dir is not None else None,
    )
    route, findings, consumers, newly_reachable = _route_from_graphs(
        touched, policy, enable_reverse_dep, trees, auxiliary_benchmarks, test_paths)
    if candidate:
        added = {c.new_path for c in manifest if c.status == "A"}
        for path in sorted(newly_reachable - added):
            if _is_test_path(path):
                try:
                    data = snapshot.git(repo, "cat-file", "blob", f"{candidate}:{path}")
                    audit = _scan_text(data, path, None)
                    fs, _, active, lifecycle = _delta(SourceAudit(), audit, path)
                except (OSError, ValueError, RecursionError, re.error, OverflowError) as exc:
                    coverage_errors.append(f"{path}: {exc}")
                    continue
                extra = [f for f in fs if (path, f.line, f.rule_id, f.message) not in existing]
                comparisons.append((extra, 0, active, lifecycle))
    for path in sorted(test_paths):
        ext = Path(path).suffix.lower()
        if ext in CPP_HEADERS:
            consumers[path] = "测试头文件按生产形状规则检查"
        elif ext in CPP_EXTS and candidate and _native_test_included(repo, candidate, path, guards):
            consumers[path] = "测试源文件被字面 include 引用"
    checks = {"reference_correctness", "completed_work_timing"} if touched else set()
    if (any(Path(path).suffix.lower() in {".so", ".dll", ".dylib", ".a", ".o"} for path in touched)
            or any(glob_match(path, pattern) for path in touched for pattern in guards["async_paths"])):
        checks.add("immediate_stream_consumer")
    for fs, _, async_changed, lifecycle in comparisons:
        if async_changed:
            checks.add("immediate_stream_consumer")
        if lifecycle:
            checks.add("stream_lifecycle")
        for f in fs:
            if f.rule_id == "PY_FORBIDDEN_DYNAMIC" and f.file in consumers and f.severity == "WARN":
                f.severity = "BLOCK"
                f.message += f"；{consumers[f.file]}"
            if (f.rule_id == "PY_BG_THREAD_ESCAPE" and _is_test_path(f.file) and f.file not in consumers
                    and not any(glob_match(f.file, pat) for pat in guards["forbidden_paths"])):
                f.severity = "WARN"
            if "_SHAPE_" in f.rule_id:
                if _is_test_path(f.file):
                    if f.file in consumers:
                        f.message += f"；{consumers[f.file]}"
                        if f.severity == "WARN":
                            checks.add("shape_domain")
                    else:
                        f.severity = "WARN"
                        f.critic_hint = ""
                elif guards["allow_shape_specialization"] or f.severity == "WARN":
                    f.severity = "WARN"
                    checks.add("shape_domain")
            if f.rule_id == "CPP_HOTPATH_STREAM_CREATE" and not guards["forbid_hotpath_native_stream_create"]:
                f.severity = "WARN"
            if "STREAM_CREATE" in f.rule_id:
                checks.add("stream_lifecycle")
            if "CACHE" in f.rule_id or f.rule_id == "PY_HOTPATH_MEMOIZATION":
                checks.add("cache_content")
            findings.append(f)
    complexity = max(complexity_by_scope["production"], 0)
    peak = max(increases.values(), default=0)
    if max(complexity, peak) > max_complexity:
        findings.append(Finding("<diff_summary>", 0, "router", "COMPLEXITY_SPIKE", "WARN",
                                f"生产代码分支与循环净增量 {complexity}，单文件最大增量 {peak}，阈值 {max_complexity}"))
    blocks = sum(f.severity == "BLOCK" for f in findings)
    if blocks:
        status = "BLOCK"
    elif coverage_errors:
        status = "INCOMPLETE"
    elif not touched:
        status = "NO_CHANGE"
    else:
        status = "PASS" if candidate else "OFFLINE"
    report = GatekeeperReport(status in {"PASS", "OFFLINE"}, blocks, len(findings) - blocks,
                              complexity, route, list(dict.fromkeys(f.critic_hint for f in findings if f.critic_hint)),
                              findings, status, base, candidate, workload_id)
    report.dependency_parse_errors = {ref or "offline": sorted(errors) for ref, _, _, _, errors in trees if errors}
    report.production_complexity_increases = increases
    report.coverage_errors = sorted(set(coverage_errors))
    report.added_test_branch_complexity = max(complexity_by_scope["tests"], 0)
    report.added_benchmark_branch_complexity = max(complexity_by_scope["benchmarks"], 0)
    report.policy_sha256 = _digest(policy)
    report.gate_sha256 = tool_digest
    report.verification_id = _digest([base, candidate, workload_id, report.policy_sha256, report.gate_sha256,
                                      enable_reverse_dep, max_complexity])
    report.changes = [asdict(c) for c in manifest]
    report.suggested_checks = sorted(checks)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="L0 静态门禁与下游验证建议")
    parser.add_argument("--repo", type=Path, default=Path("."))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-ref")
    source.add_argument("--files", nargs="+")
    parser.add_argument("--candidate-ref", help="固定已提交候选，只读取 Git 对象")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--allowed-scope", nargs="+")
    parser.add_argument("--max-complexity", type=int, default=12)
    parser.add_argument("--no-reverse-dep", action="store_true")
    parser.add_argument("--workload-id", help="可信工作负载或 runspec 的版本指纹")
    parser.add_argument("--cache-dir", type=Path, help="内容寻址依赖图缓存目录（不修改目标仓库）")
    args = parser.parse_args()
    try:
        overrides = json.loads(args.policy.read_bytes()) if args.policy else {}
        if not isinstance(overrides, dict):
            raise ValueError("policy 必须是 JSON 对象")
        if args.allowed_scope:
            guards = overrides.setdefault("global_guards", {})
            if not isinstance(guards, dict):
                raise ValueError("global_guards 必须是 JSON 对象")
            guards["allowed_scope"] = args.allowed_scope
        report = run_gatekeeper(args.repo, args.base_ref, args.files, overrides, args.max_complexity,
                                not args.no_reverse_dep, candidate_ref=args.candidate_ref,
                                workload_id=args.workload_id, cache_dir=args.cache_dir)
        result = asdict(report)
        rc = 1 if report.block_count else 0 if report.passed else 2
    except (OSError, ValueError, RecursionError, re.error, OverflowError, SyntaxError) as exc:
        result = {"status": "INCOMPLETE", "passed": False, "error": str(exc)}
        rc = 2
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text.encode("utf-8", "backslashreplace").decode("utf-8"))
    sys.exit(rc)


if __name__ == "__main__":
    main()
