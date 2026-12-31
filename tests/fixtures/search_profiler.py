"""A real subprocess wrapper around a CPU workload for diagnostic replay tests."""

import os
import sys

import pytest


@pytest.fixture
def fake_msprof(tmp_path, monkeypatch):
    if os.name != "posix":
        pytest.skip("The synthetic collector uses a POSIX script")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    tool = tmp_path / "msprof"
    tool.write_text(
        f"#!{sys.executable}\n"
        "import subprocess, sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[1].split('=', 1)[1])\n"
        "assert out.name == 'traces' and out.parent.parent.name == 'search-profiles'\n"
        "with Path(__file__).with_suffix('.log').open('a') as log:\n"
        "    print(out.parent.name, file=log)\n"
        "subprocess.run(sys.argv[2:], check=True)\n"
        "(out/'op_summary_1.csv').write_text("
        "'Op Type,Task Duration(us)\\nMatMul,12.5\\nMatMul,7.5\\nAdd,1\\n')\n",
        encoding="utf-8",
    )
    tool.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    return tool
