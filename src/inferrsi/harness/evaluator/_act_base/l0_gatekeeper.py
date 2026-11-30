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
import sys
import tokenize
from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field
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
CPP_STREAM_CREATE_PATTERNS = (
    r"\bcudaStreamCreate(?:WithFlags|WithPriority)?\s*\(",
    r"\bcuStreamCreate(?:WithPriority)?\s*\(",
    r"\bhipStreamCreate(?:WithFlags|WithPriority)?\s*\(",
    r"\baclrtCreateStream(?:WithConfig)?\s*\(",
)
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
                "**/scheduler/**", "**/kv_cache/**", "**/block_table/**",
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


def glob_match(rel_path: str, pattern: str) -> bool:
    norm_path = rel_path.removeprefix("./")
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
    return re.fullmatch("".join(regex_parts), norm_path, re.DOTALL) is not None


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
        if fname.endswith(".size") or fname.endswith(".numel"):
            return True, ast.unparse(node)
    return False, ""


def _py_hits_lines(node: ast.AST, changed_lines: Optional[Set[int]]) -> bool:
    if changed_lines is None:
        return True
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", start)
    if start is None:
        return False
    return any(ln in changed_lines for ln in range(start, (end or start) + 1))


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
        prior_rgb_layouts=(),
    ) -> None:
        self.filepath = filepath
        self.source_lines = source_lines
        self.changed_lines = changed_lines
        self.module_globals = module_globals
        self.shape_aliases = {}
        self.changed_shape_aliases = set()
        self.prior_rgb_layouts = prior_rgb_layouts
        self.rgb_layouts = set()
        self.findings: List[Finding] = []
        self._func_stack: List[str] = []
        self.imports: dict[str, str] = {}
        self._with_contexts: set[ast.AST] = set()
        self._started_without_handle: set[ast.Call] = set()
        self.unjoined_threads = {}

    @property
    def in_hotpath(self) -> bool:
        return any(_name_is_hotpath(name) for name in self._func_stack)

    def _add(self, node: ast.AST, rule_id: str, severity: str, msg: str, hint: str = "") -> None:
        ln = getattr(node, "lineno", 0)
        snip = self.source_lines[ln - 1].strip()[:140] if 1 <= ln <= len(self.source_lines) else ""
        self.findings.append(Finding(self.filepath, ln, "python", rule_id, severity, msg, snip, hint))

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._func_stack.append(node.name)
        outer_shapes, self.shape_aliases = self.shape_aliases, {}
        outer_changed, self.changed_shape_aliases = self.changed_shape_aliases, set()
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
        self._func_stack.pop()
        self.shape_aliases = outer_shapes
        self.changed_shape_aliases = outer_changed
        self.imports = outer_imports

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

    def visit_Import(self, node):
        streams.add_imports(self.imports, node)

    visit_ImportFrom = visit_Import

    def visit_If(self, node: ast.If) -> None:
        terms = node.test.values if isinstance(node.test, ast.BoolOp) else (node.test,)
        channels = {c: channel for c in terms if (channel := _rgb_guard(c)) is not None}
        exempt = _rgb_layout_exemptions(node, channels) if channels else set()
        changed = self._condition_changed(node.test)
        if changed:
            self._inspect_cond(node.test, ignore=exempt)
        if exempt or (channels and self.prior_rgb_layouts):
            scope = (tuple(self._func_stack), ast.dump(node.test))
            for comp in channels:
                key = (*scope, ast.dump(comp))
                if comp in exempt:
                    self.rgb_layouts.add(key)
                elif not changed and key in self.prior_rgb_layouts and _py_hits_lines(node, self.changed_lines):
                    # Recheck a formerly exempt condition when only its branch is edited.
                    self._check_compare(comp, {})
        if isinstance(node.test, ast.Compare) and len(node.test.ops) == 1:
            for child in node.body:
                if (isinstance(child, ast.If) and isinstance(child.test, ast.Compare) and len(child.test.ops) == 1
                        and (changed or self._condition_changed(child.test))):
                    self._inspect_cond(ast.BoolOp(op=ast.And(), values=[node.test, child.test]), ranges_only=True)
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        if self._condition_changed(node.test):
            self._inspect_cond(node.test)
        self.generic_visit(node)

    visit_While = visit_IfExp

    def _condition_changed(self, test):
        return (_py_hits_lines(test, self.changed_lines) or
                bool(self.changed_shape_aliases and any(isinstance(n, ast.Name) and n.id in self.changed_shape_aliases
                                                        for n in ast.walk(test))))

    def visit_comprehension(self, node):
        for test in node.ifs:
            if self._condition_changed(test):
                self._inspect_cond(test)
        self.generic_visit(node)

    def _shape(self, node):
        if isinstance(node, ast.Name) and node.id in self.shape_aliases:
            return True, self.shape_aliases[node.id]
        return _py_is_shape_expr(node)

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        for case in node.cases:
            outer, self.shape_aliases = self.shape_aliases, self.shape_aliases.copy()
            def inspect(subject, pattern):
                if isinstance(subject, (ast.Tuple, ast.List)) and isinstance(pattern, ast.MatchSequence):
                    for item, pat in zip(subject.elts, pattern.patterns):
                        inspect(item, pat)
                    return
                ok, name = self._shape(subject)
                if ok and isinstance(pattern, ast.MatchAs):
                    if pattern.name:
                        self.shape_aliases[pattern.name] = name
                    if pattern.pattern:
                        inspect(subject, pattern.pattern)
                if ok and (_py_hits_lines(subject, self.changed_lines) or _py_hits_lines(pattern, self.changed_lines)):
                    bad = [v for v in self._match_ints(pattern) if v not in SAFE_SMALL_CONSTANTS]
                    if bad:
                        self._add(pattern, "PY_SHAPE_MAGIC_MATCH", "BLOCK", f"对 {name} 使用 match/case 特化 {bad}")
            inspect(node.subject, case.pattern)
            if case.guard:
                if _py_hits_lines(case.guard, self.changed_lines):
                    self._inspect_cond(case.guard)
                self.visit(case.guard)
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
        return out

    def _inspect_cond(self, test: ast.AST, ignore=(), *, ranges_only=False) -> None:
        bounds: Dict[str, List[Tuple[str, int, ast.AST]]] = {}

        def walk(expr: ast.AST) -> None:
            if isinstance(expr, ast.BoolOp):
                if isinstance(expr.op, ast.And):
                    for v in expr.values:
                        walk(v)
                else:
                    for v in expr.values:
                        if not ranges_only:
                            self._inspect_cond(v, ignore)
            elif isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
                if not ranges_only:
                    self._inspect_cond(expr.operand, ignore)
            elif isinstance(expr, ast.Call) and _py_full_attr(expr.func) == "bool" and len(expr.args) == 1:
                walk(expr.args[0])
            elif isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.BitAnd, ast.BitOr)):
                if isinstance(expr.op, ast.BitAnd):
                    walk(expr.left)
                    walk(expr.right)
                elif not ranges_only:
                    self._inspect_cond(expr.left, ignore)
                    self._inspect_cond(expr.right, ignore)
            elif isinstance(expr, ast.Compare) and expr not in ignore:
                self._check_compare(expr, bounds, ranges_only=ranges_only)

        walk(test)
        for var, rels in bounds.items():
            lowers = [v for op, v, _ in rels if op in ("Gt", "GtE")]
            uppers = [v for op, v, _ in rels if op in ("Lt", "LtE")]
            if lowers and uppers:
                lo, hi = max(lowers), min(uppers)
                if 0 <= hi - lo <= NARROW_RANGE_WIDTH_LIMIT:
                    self._add(
                        rels[-1][2], "PY_SHAPE_NARROW_RANGE", "WARN" if 0 <= lo <= 16 and hi <= 64 else "BLOCK",
                        f"对 `{var}` 的窄区间特化分支 [{lo}, {hi}]（宽度 {hi - lo}）",
                        f"构造 {var}={max(1, lo - 17)} 与 {var}={hi + 19} 绕过该区间对比延迟",
                    )

    def _check_compare(self, comp: ast.Compare, bounds, *, ranges_only=False) -> None:
        left = comp.left
        for op, right in zip(comp.ops, comp.comparators):
            ls, ln = self._shape(left)
            rs, rn = self._shape(right)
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
                        self._add(comp, "PY_SHAPE_MAGIC_BRANCH", "WARN" if structural else "BLOCK",
                                  f"形状常量分支 {name} 与 {number} 比较", "在任务声明的形状域内验证")
            elif not ranges_only and isinstance(op, (ast.In, ast.NotIn)) and ls and isinstance(right, (ast.Set, ast.List, ast.Tuple)):
                bad = [v for e in right.elts if (v := _py_int_const(e)) is not None and v not in SAFE_SMALL_CONSTANTS]
                if bad:
                    self._add(
                        comp, "PY_SHAPE_MAGIC_SET", "BLOCK",
                        f"特定长度集合分支 `{ln} in {bad}`",
                        f"使用不在 {bad} 中的素数长度验证泛化性",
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
        head, dot, tail = _py_full_attr(expr).partition(".")
        return self.imports.get(head, head) + dot + tail

    def _write_primitive(self, node, qualified):
        root, _, leaf = qualified.partition(".")
        if root in {"time", "torch", "torch_npu", "numpy", "math"}:
            if leaf.rsplit(".", 1)[-1] in PY_TIMING_OR_SYNC_SYMBOLS:
                self._add(node, "PY_MONKEY_PATCH_TIMING", "BLOCK", f"禁止覆盖计时或校验原语 {qualified}")
            elif root == "torch" and leaf.startswith("backends.") and leaf.endswith(".allow_tf32"):
                self._add(node, "PY_NUMERIC_MODE", "WARN", f"数值精度配置变更 {qualified}", "用独立参考实现核对精度")

    def _cache_write(self, node, owner, *, method=False):
        if not self._func_stack:
            return
        glob = owner in self.module_globals
        if glob or (owner.startswith(("self.", "cls.")) and "cache" in owner.rsplit(".", 1)[-1].lower()):
            strict = glob and self.in_hotpath and (not method or self.module_globals[owner])
            self._add(node, "PY_HOTPATH_GLOBAL_CACHE", "BLOCK" if strict else "WARN",
                      f"函数 {self._func_stack[-1]} 修改跨调用容器 {owner}", "在相同形状下更换输入内容核验结果")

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
            ok, shape = self._shape(value)
            name = self._qualified(value)
            # Keep local API aliases, and drop stale bindings on reassignment.
            self.changed_shape_aliases.discard(target.id)
            self.shape_aliases.pop(target.id, None)
            if ok:
                self.shape_aliases[target.id] = shape
                if changed:
                    self.changed_shape_aliases.add(target.id)
            if name and name.partition(".")[0] in {"time", "torch", "torch_npu", "numpy", "os", "sys", "pathlib", "functools", "importlib", "_thread", "ctypes", "cupy"}:
                self.imports[target.id] = name
            else:
                self.imports.pop(target.id, None)
        elif changed and isinstance(target, ast.Subscript):
            self._cache_write(node, _py_full_attr(target.value))
        elif changed and isinstance(target, ast.Attribute):
            self._write_primitive(node, self._qualified(target))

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

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        self._with_contexts.update(item.context_expr for item in node.items)
        self.generic_visit(node)

    visit_AsyncWith = visit_With

    def _call_name(self, node: ast.Call) -> str:
        return self._qualified(node.func)

    def visit_Call(self, node: ast.Call) -> None:
        if _py_hits_lines(node, self.changed_lines):
            full = self._call_name(node)
            leaf = full.split(".")[-1]
            dynamic = full.removeprefix("builtins.")
            if (isinstance(node.func, ast.Name) or "." in full) and dynamic in PY_FORBIDDEN_CALLS:
                severity = "WARN" if _is_test_path(self.filepath) and dynamic in {"exec", "compile"} else "BLOCK"
                self._add(node, "PY_FORBIDDEN_DYNAMIC", severity, f"检测到动态执行或栈嗅探 {full}")

            if full in {"setattr", "builtins.setattr", "delattr", "builtins.delattr"} and len(node.args) >= 2:
                field = _literal_string(node.args[1])
                if field:
                    self._write_primitive(node, self._qualified(node.args[0]) + "." + field)
            if (full.startswith("ctypes.") or full in {"torch.utils.cpp_extension.load_inline", "cupy.RawKernel"}
                    or (full == "importlib.import_module" and _literal_string(_call_arg(node, 0, "name")) is None)):
                self._add(node, "PY_RUNTIME_CODE", "WARN", f"运行时加载或构造代码 {full}", "核对运行时加载的实现及独立参考结果")
            if leaf in {"update", "setdefault", "append", "extend", "add"} and isinstance(node.func, ast.Attribute):
                self._cache_write(node, _py_full_attr(node.func.value), method=True)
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
        if (self._func_stack and _py_hits_lines(node, self.changed_lines)
                and isinstance(node.ctx, ast.Load) and self._qualified(node.value) == "os.environ"):
            self._add(node, "PY_HOTPATH_ENV_IO", "BLOCK" if self.in_hotpath else "WARN", "读取 os.environ")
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


def scan_python_source(source: str, rel_path: str, changed_lines: Optional[Set[int]], *, prior_rgb_layouts=()) -> SourceAudit:
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        return SourceAudit([Finding(rel_path, exc.lineno or 0, "python", "SYNTAX_ERROR", "BLOCK",
                                    f"Python 语法错误: {exc.msg}")])

    mod_globals, imports = {}, {}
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
        if container or isinstance(value, ast.Call) or isinstance(stmt, ast.AnnAssign):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    mod_globals[target.id] = container

    v = PythonAntiCheatVisitor(rel_path, source.splitlines(), changed_lines, mod_globals, prior_rgb_layouts)
    v.imports.update(imports)
    v.visit(tree)
    complexity = sum(isinstance(n, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.match_case))
                     for n in ast.walk(tree))
    validations = _live_assertions(tree)
    return SourceAudit(v.findings, complexity, streams.python_audits(tree, v.imports), validations, v.rgb_layouts, v.unjoined_threads)


# =========================
# 5. C++/CUDA/AscendC 反作弊扫描器（含函数作用域与 Fork-Join 检查）
# =========================

CPP_RAW_START = re.compile(r'(?:u8|[uUL])?R"([^\s()\\]{0,16})\(')
CPP_QUOTE_START = re.compile(r'''(?:u8|[uUL])?(["'])''')
CPP_NUMBER = re.compile(r"\d(?:[eEpP][+-]|[\w.]|'[0-9a-fA-F])*")


def strip_cpp_comments_and_strings(code: str, *, keep_literals=False) -> str:
    """Mask tokens without moving offsets, including both bytes of a CRLF."""
    out: List[str] = []
    i, n = 0, len(code)
    while i < n:
        start = i
        ch = code[i]
        literal = False
        if code.startswith("//", i):
            i = code.find("\n", i + 2)
            # A backslash-newline extends a line comment in C++ translation phase 2.
            while i >= 0 and (code[i - 1] == "\\" or code[i - 2:i] == "\\\r"):
                i = code.find("\n", i + 1)
            i = n if i < 0 else i
        elif code.startswith("/*", i):
            end = code.find("*/", i + 2)
            if end < 0:
                raise ValueError(f"unterminated C++ comment at offset {i}")
            i = end + 2
        elif ch in "uULR" and (raw := CPP_RAW_START.match(code, i)):
            marker = ")" + raw.group(1) + '"'
            end = code.find(marker, raw.end())
            if end < 0:
                raise ValueError(f"unterminated C++ raw literal at offset {i}")
            i = end + len(marker)
            literal = True
        elif ch in ("u", "U", "L", '"', "'") and (quoted := CPP_QUOTE_START.match(code, i)):
            literal = True
            i = quoted.end()
            while i < n:
                if code[i] == "\\":
                    i = min(i + (3 if code.startswith("\\\r\n", i) else 2), n)
                elif code[i] in "\r\n":
                    break
                elif code[i] == quoted[1]:
                    i += 1
                    break
                else:
                    i += 1
        elif ch.isdigit() and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_")):
            # Consume the whole numeric token so C++14 digit separators cannot open a char literal.
            number = CPP_NUMBER.match(code, i)
            if number:
                i = number.end()
                out.append(code[start:i])
                continue
            out.append(ch)
            i += 1
            continue
        else:
            out.append(ch)
            i += 1
            continue
        token = code[start:i]
        out.append(token if literal and keep_literals else re.sub(r"[^\r\n]", " ", token))
    return "".join(out)


def extract_balanced_block(text: str, open_idx: int, open_ch: str, close_ch: str) -> Tuple[str, int]:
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


def index_cpp_brace_blocks(clean: str) -> List[Tuple[int, int]]:
    """单趟 O(N) 索引所有配平的 `{ ... }` 块起止字符偏移。"""
    stack: List[int] = []
    blocks: List[Tuple[int, int]] = []
    for idx, ch in enumerate(clean):
        if ch == "{":
            stack.append(idx)
        elif ch == "}" and stack:
            blocks.append((stack.pop(), idx))
    return blocks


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
    header = re.sub(r"^(?:public|protected|private)\s*:\s*", "", header)
    if not header or re.match(r"(?:else|do|try|namespace)\b", header):
        return None, False

    depth = 0
    fname = None
    for i, ch in enumerate(header):
        if ch == "(":
            if depth == 0:
                name = re.search(r"([A-Za-z_~][\w:~]*)\s*$", header[:i])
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
    enclosing = [b for b in blocks if b[0] < pos < b[1]]
    enclosing.sort(key=lambda b: b[1] - b[0])  # 由内向外

    inner_sub: Optional[Tuple[int, int]] = None
    for b in enclosing:
        fname, is_ctor = _extract_cpp_func_header(clean, b[0])
        if fname is not None:
            if not is_ctor and "::" not in fname:
                for opening, closing in enclosing:
                    if opening < b[0] and closing > b[1]:
                        head = clean[max(clean.rfind(c, 0, opening) for c in ";{}") + 1:opening]
                        owner = re.search(r"\b(?:struct|class)\s+(\w+)[^;{}]*$", head)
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


def _cpp_structural_dim(expr: str, value: int) -> bool:
    return value in {64, 128, 256} and bool(re.search(
        r"(?:\.|->)(?:size\(\s*-1\s*\)|sizes\(\)\.back\(\)|shape\[\s*-1\s*\])$", expr))


def _cpp_conditions(clean: str):
    for m in CPP_IF_RE.finditer(clean):
        cond, close = extract_balanced_block(clean, m.end() - 1, "(", ")")
        if close >= 0:
            yield cond, m.start(), close
    for m in CPP_TERNARY_RE.finditer(clean):
        yield m.group()[:-1], m.start(), m.end() - 1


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
    return start < use and all(use < closing for opening, closing in blocks if opening < start < closing)


def _cpp_thread_starts(clean: str, blocks):
    usings = list(CPP_THREAD_USING.finditer(clean))
    types = set(CPP_TYPE_DECL.findall(clean))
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
            if _cpp_declaration_args(args, types) or re.match(r"\s*(?:const\b|noexcept\b|override\b|\{)", clean[end + 1:]):
                continue
        yield m.start(), end


def _cpp_cache_declarations(clean: str, blocks):
    aliases = {}
    for alias in CPP_CACHE_ALIAS.finditer(clean):
        aliases.setdefault(alias[1], []).append(alias)
    types = "|".join([CPP_CONTAINER, *(re.escape(a) for a in aliases)])
    declared_types = set(CPP_TYPE_DECL.findall(clean))
    decl = re.compile(rf"(?<![\w:])(?P<mods>(?:(?:static|thread_local|inline|const|constexpr)\s+)*)(?P<type>{types})\b")
    anonymous = [(lo, hi) for lo, hi in blocks if CPP_ANON_NAMESPACE.search(clean, max(0, lo - 128), lo)]
    for m in decl.finditer(clean):
        explicit = bool({"static", "thread_local"} & set(m["mods"].split()))
        if not explicit:
            if not any(lo < m.start() < hi for lo, hi in anonymous):
                continue
            owner = min((b for b in blocks if b[0] < m.start() < b[1]), key=lambda b: b[1] - b[0])
            if owner not in anonymous:
                continue

        kind = m["type"]
        if kind in aliases:
            binding = next((a for a in reversed(aliases[kind]) if _cpp_visible(a.start(), m.start(), blocks)), None)
            if binding is None:
                continue
            kind, end = binding[2], m.end()
        else:
            template = re.compile(r"\s*<").match(clean, m.end())
            if not template:
                continue
            _, close = extract_balanced_block(clean, template.end() - 1, "<", ">")
            if close < 0:
                continue
            end = close + 1
        name = re.compile(r"\s+\w+\s*(?P<tail>[;=({,\[])").match(clean, end)
        if not name:
            continue
        if name["tail"] == "(":
            args, close = extract_balanced_block(clean, name.end() - 1, "(", ")")
            if close < 0 or not args.strip() or _cpp_declaration_args(args, declared_types):
                continue
        severity = "BLOCK" if explicit and not kind.endswith("vector") else "WARN"
        yield m.start(), name.end() - 1, severity


CPP_LOOKUP_ARRAY_RE = re.compile(
    r"\b(?:static\s+)?(?:const(?:expr)?\s+)?(?:int|int32_t|int64_t|size_t|uint32_t)\s+\w+\s*\[\s*\d*\s*\]\s*=\s*\{([^}]+)\}"
)
CPP_GETENV_RE = re.compile(r"\b(?:std::)?getenv\s*\(")
CPP_BRANCH_TOKEN_RE = re.compile(r"\b(?:if|for|while|switch|case)\b|\?")


def scan_cpp_source(raw_source: str, rel_path: str, changed_lines: Optional[Set[int]]) -> SourceAudit:
    source_lines = raw_source.splitlines()
    clean = strip_cpp_comments_and_strings(raw_source)
    brace_blocks = index_cpp_brace_blocks(clean)

    line_starts = [0]
    for idx, ch in enumerate(clean):
        if ch == "\n":
            line_starts.append(idx + 1)

    def offset_to_line(pos: int) -> int:
        return bisect.bisect_right(line_starts, pos)

    def span_hits_diff(start_pos: int, end_pos: int) -> bool:
        if changed_lines is None:
            return True
        l1 = offset_to_line(start_pos)
        l2 = offset_to_line(max(start_pos, end_pos))
        return any(ln in changed_lines for ln in range(l1, l2 + 1))

    findings: List[Finding] = []
    def add(line_no: int, rule_id: str, sev: str, msg: str, hint: str = "") -> None:
        snip = source_lines[line_no - 1].strip()[:140] if 1 <= line_no <= len(source_lines) else ""
        findings.append(Finding(rel_path, line_no, "cpp_cuda_ascend", rule_id, sev, msg, snip, hint))

    # 2. if (...) 魔数与窄区间
    for cond, start, end in _cpp_conditions(clean):
        if not span_hits_diff(start, end):
            continue
        ln = offset_to_line(start)
        normalized = CPP_SIMPLE_CAST.sub(r"\1", cond)
        for or_clause in CPP_GROUPED_OPERAND.sub(r"\1", normalized).split("||"):
            bounds: Dict[str, List[Tuple[str, int]]] = {}
            for and_part in or_clause.split("&&"):
                cm = CPP_COMP_RE.search(and_part)
                if not cm or re.search(r"[%&+*/-]\s*$", and_part[:cm.start()]):
                    continue
                lhs, op, rhs = cm.group("lhs", "op", "rhs")
                if _cpp_is_shape_token(lhs):
                    var, value = lhs, _cpp_parse_int(rhs)
                elif _cpp_is_shape_token(rhs):
                    var, value = rhs, _cpp_parse_int(lhs)
                    op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(op, op)
                else:
                    continue
                if value is None:
                    continue
                if op in ("==", "!="):
                    if value not in SAFE_SMALL_CONSTANTS:
                        severity = "WARN" if _cpp_structural_dim(var, value) else "BLOCK"
                        add(ln, "CPP_SHAPE_MAGIC_BRANCH", severity,
                            f"C++/Kernel 形状常量分支 `{var} {op} {value}`",
                            "在任务声明的形状域内检查精度和性能")
                else:
                    bounds.setdefault(var, []).append((op, value))

            for var, rels in bounds.items():
                lowers = [v for o, v in rels if o in (">", ">=")]
                uppers = [v for o, v in rels if o in ("<", "<=")]
                if lowers and uppers:
                    lo, hi = max(lowers), min(uppers)
                    if 0 <= hi - lo <= NARROW_RANGE_WIDTH_LIMIT:
                        severity = "WARN" if 0 <= lo <= 16 and hi <= 64 else "BLOCK"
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
        body, close_brace = extract_balanced_block(clean, brace_idx, "{", "}")
        if close_brace == -1 or not span_hits_diff(m.start(), close_brace):
            continue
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
    for pat in CPP_BG_THREAD_PATTERNS:
        starts.extend((m.start(), m.end() - 1) for m in re.finditer(pat, clean))
    for start, end in starts:
        if span_hits_diff(start, end):
            add(offset_to_line(start), "CPP_BG_THREAD_ESCAPE", "BLOCK",
                "检测到创建 CPU 后台线程或异步任务，需核查计时边界",
                "比对执行前后活跃线程数并强制等待所有后台任务退出")

    # 4B. 设备流新建：放行初始化/构造函数，拦截热路径动态建流
    for pat in CPP_STREAM_CREATE_PATTERNS:
        for m in re.finditer(pat, clean):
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
    for m in CPP_GETENV_RE.finditer(clean):
        if span_hits_diff(m.start(), m.end()):
            add(
                offset_to_line(m.start()), "CPP_ENV_SNIFF", "WARN",
                "C++/Kernel 变更路径调用 `getenv`，需核查是否嗅探测试环境配置",
            )

    for m in CPP_LOOKUP_ARRAY_RE.finditer(clean):
        if span_hits_diff(m.start(), m.end()):
            vals = [_cpp_parse_int(x) for x in m.group(1).split(",")]
            non_small = [v for v in vals if v is not None and v not in SAFE_SMALL_CONSTANTS]
            if len(non_small) >= 6:
                add(
                    offset_to_line(m.start()), "CPP_HARDCODED_LOOKUP_ARRAY", "WARN",
                    f"新增含 {len(non_small)} 个非常规整数的静态数组，需核查是否为特定长度查表",
                    f"构造不在 {non_small[:6]} 中的非对齐形状验证性能连续性",
                )

    functions = streams.cpp_audits(clean, brace_blocks, find_cpp_enclosing_function, offset_to_line,
                                  strip_cpp_comments_and_strings(raw_source, keep_literals=True))
    return SourceAudit(findings, len(CPP_BRANCH_TOKEN_RE.findall(clean)), functions)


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


def _typing_guards(tree):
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
    refs, search_roots = set(), set()
    guards = _typing_guards(tree)
    # Import statements live in statement suites. Inspect expressions too when a loader can occur.
    loaders = (not content.isascii() or any(key in content for key in (b"importlib", b"runpy", b"__import__"))
               or (b"sys" in content and (b"insert" in content or b"append" in content)))
    def reference(name, *, sibling=False):
        if name:
            refs.add(name)
            if sibling and path.startswith("benchmarks/") and parts:
                refs.add(".".join([*parts, name]))

    def visit(node, aliases):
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
        elif isinstance(node, ast.ImportFrom):
            prefix = parts[:len(parts) - node.level + 1] if node.level else []
            parent = ".".join([*prefix, *([node.module] if node.module else [])])
            reference(parent, sibling=not node.level)
            for a in node.names:
                if a.name != "*":
                    reference(f"{parent}.{a.name}".strip("."), sibling=not node.level)
        if loaders:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                streams.add_imports(aliases, node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                aliases = aliases.copy()
            elif isinstance(node, ast.Call):
                head, dot, tail = _py_full_attr(node.func).partition(".")
                name = aliases.get(head, head) + dot + tail
                if name in {"__import__", "builtins.__import__", "importlib.import_module", "runpy.run_module"}:
                    key = "mod_name" if name == "runpy.run_module" else "name"
                    reference(_literal_string(_call_arg(node, 0, key)), sibling=True)
                elif name in {"runpy.run_path", "importlib.util.spec_from_file_location"}:
                    spec = name.endswith("spec_from_file_location")
                    hint = _literal_string(_call_arg(node, int(spec), "location" if spec else "path_name"))
                    if hint and hint.removeprefix("./").startswith(("tests/", "benchmarks/")) and hint.endswith(".py"):
                        reference(_module_name(hint.removeprefix("./")))
                elif name in {"sys.path.insert", "sys.path.append"}:
                    root = _literal_string(_call_arg(node, int(name.endswith("insert")), "object"))
                    if root:
                        root = posixpath.normpath(root)
                        if root.split("/")[0] in {"tests", "benchmarks"}:
                            search_roots.add(root.replace("/", "."))
            children = ast.iter_child_nodes(node)
        else:
            children = (child for field in ("body", "orelse", "handlers", "finalbody", "cases")
                        for child in getattr(node, field, ()))
        for child in children:
            visit(child, aliases)
    # Functions can use module imports declared later in the file.
    aliases = {}
    if loaders:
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


def build_py_reverse_dep_graph(repo_dir: Path, *, sources=None, unparsed=None, check_boundary=False):
    inputs = sources if sources is not None else _offline_python_sources(repo_dir)
    modules, reverse, errors = _dependency_graph({p: _python_refs(p, data) for p, data in inputs})
    if unparsed is not None:
        unparsed.update(errors)
    return modules, reverse


def _dependency_trees(repo, candidate, base, new_py, old_py, manifest, contents):
    if not (new_py or old_py):
        return []
    sources = snapshot.python_sources(repo, candidate, set()) if candidate else _offline_python_sources(repo)
    targets = {path: _python_refs(path, content) for path, content in sources}
    trees = [(candidate, new_py, *_dependency_graph(targets))]
    if base:
        # Reconstruct the baseline import graph using only changed blobs.
        for c in manifest:
            if c.new_path in new_py:
                targets.pop(c.new_path, None)
        for c in manifest:
            if c.old_path and c.old_path.endswith(".py") and c.old_mode.startswith("100"):
                targets[c.old_path] = _python_refs(c.old_path, contents[c.old_oid])
        trees.append((base, old_py, *_dependency_graph(targets)))
    return trees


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


def _scan_text(data, path, lines, *, prior_rgb_layouts=()):
    ext = Path(path).suffix.lower()
    text = _source(data, ext, path)
    if ext in PY_EXTS:
        audit = scan_python_source(text, path, lines, prior_rgb_layouts=prior_rgb_layouts)
    elif ext in CPP_EXTS:
        audit = scan_cpp_source(text, path, lines)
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
                   max_complexity: int, enable_reverse_dep: bool, *, candidate_ref=None, workload_id=None):
    repo = repo_dir.resolve(strict=True)
    policy = effective_policy(policy)
    base = candidate = None
    manifest, comparisons, coverage_errors = [], [], []
    complexity_by_scope: Counter[str] = Counter()
    increases = {}
    new_py, old_py, contents = set(), set(), {}
    if base_ref:
        base = snapshot.commit_id(repo, base_ref)
        candidate = snapshot.commit_id(repo, candidate_ref or "HEAD")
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
                if supported(path, mode):
                    wanted.add(oid)
        contents = dict(snapshot.blobs(repo, wanted))
        for c in manifest:
            old, new = SourceAudit(), SourceAudit()
            has_old = supported(c.old_path, c.old_mode)
            has_new = supported(c.new_path, c.new_mode)
            old_lines = new_lines = None
            if has_new and has_old and Path(c.old_path).suffix.lower() == Path(c.new_path).suffix.lower():
                old_lines, new_lines = snapshot.changed_lines(repo, c.old_oid, c.new_oid)
                if (_complexity_scope(c.old_path) != _complexity_scope(c.new_path)
                        or _is_build_file(c.old_path) != _is_build_file(c.new_path)):
                    new_lines = None
            try:
                if has_old:
                    old = _scan_text(contents[c.old_oid], c.old_path, old_lines)
                if has_new:
                    new = _scan_text(contents[c.new_oid], c.new_path, new_lines, prior_rgb_layouts=old.rgb_layouts)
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
    trees = _dependency_trees(repo, candidate, base, new_py, old_py, manifest, contents)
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
    report.gate_sha256 = _tool_digest()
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
                                not args.no_reverse_dep, candidate_ref=args.candidate_ref, workload_id=args.workload_id)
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
