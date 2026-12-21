"""Keep the worker-side package independent of engine and Harness imports."""

import ast
import os
import subprocess
import sys
from pathlib import Path


def test_box_depends_only_on_itself_and_the_standard_library():
    package = Path(__file__).resolve().parents[2] / "src" / "inferrsi" / "box"
    for source in package.rglob("*.py"):
        relative = source.relative_to(package).parts
        depth = len(relative)
        allowed = sys.stdlib_module_names
        if relative == ("repos", "vllm_common", "vllm_entrypoint.py"):
            allowed = allowed | {"fastapi", "vllm"}
        elif relative[:2] == ("repos", "vllm_ascend"):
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


def _run_import_probe(code: str) -> None:
    source_root = Path(__file__).resolve().parents[2] / "src"
    env = {"PYTHONPATH": str(source_root)}
    if sys.platform == "win32":
        # Windows needs SystemRoot to initialize _overlapped via asyncio.
        env["SystemRoot"] = os.environ["SystemRoot"]
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, f"exit {result.returncode}: {result.stderr}"


def test_vllm_common_entrypoint_imports_without_engine_dependencies():
    _run_import_probe(
        "import sys; "
        "import inferrsi.box.repos.vllm_common as vc; "
        "import inferrsi.box.repos.vllm_common.vllm_entrypoint as ve; "
        "assert hasattr(vc, 'NativeHttpVllmLab'); "
        "assert hasattr(ve, 'attach_box_collective_rpc'); "
        "assert not {'fastapi', 'torch', 'vllm'}.intersection(sys.modules)"
    )


def test_vllm_ascend_adapter_imports_without_engine_dependencies():
    _run_import_probe(
        "import sys; "
        "import inferrsi.box.repos.vllm_ascend as va; "
        "assert hasattr(va, 'VllmAscendConfig'); "
        "assert hasattr(va, 'AscendWorkerExtension'); "
        "assert hasattr(va, 'VllmAscendFrontend'); "
        "assert hasattr(va, 'VllmAscendLab'); "
        "assert not {'torch', 'torch_npu', 'vllm', 'vllm_ascend'}.intersection(sys.modules)"
    )


def test_vllm_omni_adapter_imports_without_engine_dependencies():
    _run_import_probe(
        "import sys; "
        "import inferrsi.box.repos.vllm_omni as vo; "
        "assert hasattr(vo, 'VllmOmniConfig'); "
        "assert hasattr(vo, 'AscendDiffusionWorkerExtension'); "
        "assert hasattr(vo, 'NativeOmniServeLab'); "
        "assert hasattr(vo, 'OmniBoxAdmissionMiddleware'); "
        "assert not {'torch', 'torch_npu', 'vllm', 'vllm_ascend', 'vllm_omni'}"
        ".intersection(sys.modules)"
    )
