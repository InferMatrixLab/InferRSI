"""Keep the worker-side package independent of engine and Harness imports."""

import ast
import subprocess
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
        elif relative[:2] == ("repos", "vllm_omni"):
            allowed = allowed | {"torch", "vllm", "vllm_ascend", "vllm_omni"}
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


def test_vllm_ascend_adapter_imports_without_engine_dependencies():
    source_root = Path(__file__).resolve().parents[2] / "src"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import inferrsi.box.repos.vllm_ascend as va; "
                "assert hasattr(va, 'VllmAscendConfig'); "
                "assert hasattr(va, 'AscendWorkerExtension'); "
                "assert hasattr(va, 'VllmAscendFrontend'); "
                "assert hasattr(va, 'VllmAscendLab'); "
                "assert not {'torch', 'torch_npu', 'vllm', 'vllm_ascend'}.intersection(sys.modules)"
            ),
        ],
        env={"PYTHONPATH": str(source_root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_vllm_omni_adapter_imports_without_engine_dependencies():
    source_root = Path(__file__).resolve().parents[2] / "src"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import inferrsi.box.repos.vllm_omni as vo; "
                "assert hasattr(vo, 'VllmOmniConfig'); "
                "assert hasattr(vo, 'AscendDiffusionWorkerExtension'); "
                "assert hasattr(vo, 'NativeOmniServeLab'); "
                "assert hasattr(vo, 'OmniBoxAdmissionMiddleware'); "
                "assert not {'torch', 'torch_npu', 'vllm', 'vllm_ascend', 'vllm_omni'}"
                ".intersection(sys.modules)"
            ),
        ],
        env={"PYTHONPATH": str(source_root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
