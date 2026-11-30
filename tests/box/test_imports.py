"""Keep the worker-side package independent of engine and Harness imports."""

import ast
import sys
from pathlib import Path


def test_box_depends_only_on_itself_and_the_standard_library():
    package = Path(__file__).resolve().parents[2] / "src" / "inferrsi" / "box"
    for source in package.rglob("*.py"):
        relative = source.relative_to(package).parts
        depth = len(relative)
        allowed = sys.stdlib_module_names
        if relative[:2] == ("repos", "vllm_ascend"):
            allowed = allowed | {"torch", "vllm", "vllm_ascend"}
        if relative == ("repos", "vllm_ascend", "triton_runtime.py"):
            allowed = allowed | {"triton"}
        if relative == ("repos", "vllm_ascend", "native_runtime.py"):
            allowed = allowed | {"torch_npu"}
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                assert all(
                    alias.name.split(".")[0] in allowed for alias in node.names
                ), source.name
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level <= depth, source.name
                else:
                    assert node.module.split(".")[0] in allowed, source.name
