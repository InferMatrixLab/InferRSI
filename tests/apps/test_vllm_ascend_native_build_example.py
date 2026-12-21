import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from inferrsi.harness.executor.serving._plan import retain_service_revision
from workloads.vllm_ascend_native_build import native_build

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(tarfile, "data_filter"),
    reason="The Ascend adapter needs Linux flock and safe tar extraction",
)

_SETUP = r"""
import json
import os
from pathlib import Path

header = Path("csrc/shared.h").read_bytes()
if not Path("csrc/build/build.ninja").exists():
    with open(os.environ["NATIVE_BUILD_TRACE"], "a") as log:
        log.write(json.dumps({
            "runtime_file": Path("vllm_ascend/attention.py").exists(),
            "soc": os.environ.get("SOC_VERSION"),
        }) + "\n")
package = Path("vllm_ascend")
for name in ("vllm_ascend_C.test.so", "libvllm_ascend_kernels.so",
             "lib64/libvllm_ascend_kernels.so",
             "_cann_ops_custom/config/fixture.ini",
             "_cann_ops_custom/vendors/custom_transformer/op_api/lib/operator.so",
             "_cann_ops_custom/vendors/custom_transformer/op_api/lib/other.so"):
    path = package / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + name.encode())
(package / "__init__.py").touch()
Path("torch.py").write_text(
    "from types import SimpleNamespace\n"
    "ops = SimpleNamespace(_C_ascend=SimpleNamespace())\n"
)
Path("torch_npu.py").touch()
(package / "vllm_ascend_C.py").write_text(
    "import os\n"
    "from pathlib import Path\n"
    "import torch\n"
    "config = Path(__file__).parent / '_cann_ops_custom/config/fixture.ini'\n"
    "if config.read_bytes() != Path('csrc/shared.h').read_bytes() + "
    "b'_cann_ops_custom/config/fixture.ini':\n"
    "    raise ValueError('unexpected native config')\n"
    "if not os.environ.get('NATIVE_TEST_SKIP_REGISTRATION'):\n"
    "    torch.ops._C_ascend.dispatch_ffn_combine = object()\n"
)
"""

_INCREMENTAL_SETUP = r"""
import shutil

assert not Path.cwd().parent.name.startswith("."), "CANN skips hidden host object paths"
leaf = Path("csrc/host_operator.cpp").resolve()
obj = Path("CMakeFiles/vllm_ascend_C.dir/csrc/host_operator.cpp.o")
build = Path("build/temp.fixture").resolve()
extension = "vllm_ascend_C.test.so"
(build / obj).parent.mkdir(parents=True, exist_ok=True)
if not (build / obj).exists():
    (build / obj).write_bytes(leaf.read_bytes())
if not (build / extension).exists():
    (build / extension).write_bytes((build / obj).read_bytes())
(build / "CMakeCache.txt").write_text(
    "CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n"
    f"CMAKE_HOME_DIRECTORY:INTERNAL={Path.cwd()}\n"
    f"CMAKE_INSTALL_PREFIX:PATH={package.resolve()}\n"
)
(build / "compile_commands.json").write_text(json.dumps([{
    "file": str(leaf),
    "directory": str(build),
    "command": f"c++ -o {obj} -c {leaf}",
}]))
link = build / "CMakeFiles/vllm_ascend_C.dir/link.txt"
link.write_text(f"c++ -shared {obj} -o {extension}")
link.with_name("build.make").write_text(
    f"{obj}: {Path('csrc/shared.h').resolve()} {Path('csrc/included.cpp').resolve()}\n"
)
shutil.copy2(build / extension, package / extension)

opp = Path("csrc/build").resolve()
opp.mkdir(exist_ok=True)
(package / "_cann_ops_custom/config/.gitkeep").touch()
compat = opp / "compat.so"
if not compat.is_symlink():
    compat.symlink_to("optional/compat/not-built.so")
(opp / "cann-ops-transformer-fixture.run").touch()
commands = []
graph = ['digraph ninja {', '"package" [label="package"]']
for op in ("rotary", "norm"):
    kernel = Path(f"csrc/attention/{op}/op_kernel/kernel.cpp").resolve()
    copied = opp / f"binary/fixture_soc/src/{op}"
    binaries = opp / f"binary/fixture_soc/bin/{op}"
    copy_stamp = copied / "copy.done"
    compile_stamp = opp / f"binary/fixture_soc/gen/{op}.done"
    if not copy_stamp.exists():
        copied.mkdir(parents=True, exist_ok=True)
        shutil.copy2(kernel, copied / kernel.name)
        copy_stamp.touch()
    if not compile_stamp.exists():
        binaries.mkdir(parents=True)
        (binaries / "kernel.o").write_bytes((copied / kernel.name).read_bytes())
        (binaries / "kernel.json").write_text("{}")
        compile_stamp.parent.mkdir(parents=True, exist_ok=True)
        compile_stamp.touch()
    installed = package / "_cann_ops_custom/vendors/custom_transformer"
    installed /= f"op_impl/ai_core/tbe/kernel/fixture_soc/{op}"
    shutil.copytree(binaries, installed, dirs_exist_ok=True)
    commands.extend([
        {
            "output": str(copy_stamp.relative_to(opp)),
            "command": f"cp -rf {kernel} {copied} && touch {copy_stamp}",
        },
        {
            "output": str(compile_stamp.relative_to(opp)),
            "command": f"bash {op}.sh {copied}/{op}.py {binaries} && touch {compile_stamp}",
        },
    ])
    graph.extend([
        f'"{op}-copy" [label="{copy_stamp.relative_to(opp)}"]',
        f'"{op}-compile" [label="{compile_stamp.relative_to(opp)}"]',
        f'"{op}-copy" -> "{op}-compile"',
        f'"{op}-compile" -> "package"',
    ])
(opp / "build.ninja").write_text("build package: phony\n")
(opp / "commands.json").write_text(json.dumps(commands))
(opp / "graph.dot").write_text("\n".join([*graph, "}"]))
"""

_NINJA = """#!/usr/bin/env python3
import sys
from pathlib import Path

flag, directory, tool, action, target = sys.argv[1:]
assert flag == "-C" and tool == "-t"
file = {("compdb", "CUSTOM_COMMAND"): "commands.json", ("graph", "package"): "graph.dot"}
print((Path(directory) / file[action, target]).read_text())
"""


@pytest.fixture
def task(tmp_path, monkeypatch):
    repo = tmp_path / "project"
    repo.mkdir()
    (repo / "vllm_ascend").mkdir()
    (repo / "vllm_ascend/_cann_ops_custom/config").mkdir(parents=True)
    (repo / "vllm_ascend/_cann_ops_custom/config/.gitkeep").touch()
    (repo / "csrc").mkdir()
    (repo / "csrc/shared.h").write_text("native input\n")
    (repo / "setup.py").write_text(_SETUP)
    subprocess.run(["git", "init", "-q", repo], check=True)
    archive = tmp_path / "catlass.tar"
    with tarfile.open(archive, "w") as tar:
        content = b"// Catlass fixture header\n"
        entry = tarfile.TarInfo("include/fixture.h")
        entry.size = len(content)
        tar.addfile(entry, io.BytesIO(content))
    pins = {}
    scripts = []
    for component in ("cann", "atb", "compiler", "torch", "torch_npu"):
        path = tmp_path / component
        path.write_text(f"# Frozen {component}\n")
        pins[component] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}
        if component in {"cann", "atb"}:
            scripts.append(path)
    trace = tmp_path / "compiler.jsonl"
    monkeypatch.setenv("NATIVE_BUILD_TRACE", str(trace))
    monkeypatch.setenv("SOC_VERSION", "ascend910_9391")
    monkeypatch.setattr(native_build, "_ASCEND_ENV", scripts)
    config = {
        "native_root": str(tmp_path / "cache"),
        "catlass_archive": str(archive),
        "catlass_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "native_build_cache": {
            "toolchain_files": pins,
            "runtime_only_python": ["vllm_ascend/attention.py"],
        },
    }

    def snapshot(label, *, header=None):
        (repo / "vllm_ascend/attention.py").write_text(f"candidate = {label!r}\n")
        if header is not None:
            (repo / "csrc/shared.h").write_text(header)
        subprocess.run(["git", "-C", repo, "add", "."], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                repo,
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "user.name=Fixture",
                "commit",
                "-qm",
                label,
            ],
            check=True,
        )
        revision = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"],
            text=True,
        ).strip()
        attempt = tmp_path / label
        attempt.mkdir()
        workspace = attempt / "workspace"
        retain_service_revision(repo, workspace, ["setup.py", "csrc", "vllm_ascend"], revision)
        return {"revision": revision, "effective_config": config}, workspace, attempt

    return config, snapshot, trace


@pytest.fixture
def incremental_task(task, tmp_path, monkeypatch):
    config, snapshot, trace = task
    config["native_build_cache"]["incremental_native_build"] = True
    repo = tmp_path / "project"
    (repo / "setup.py").write_text(_SETUP + _INCREMENTAL_SETUP)
    sources = {
        "host": repo / "csrc/host_operator.cpp",
        "included": repo / "csrc/included.cpp",
    }
    (repo / "csrc/consumer.hpp").write_text('#include "included.cpp"\n')
    for name in ("rotary", "norm"):
        sources[name] = repo / f"csrc/attention/{name}/op_kernel/kernel.cpp"
        sources[name].parent.mkdir(parents=True)
    for source in sources.values():
        source.write_text("int leaf = 1;")
    program = tmp_path / "ninja"
    program.write_text(_NINJA)
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    ascend_command = native_build._ascend_command

    def build_fixture(argv, **kwargs):
        if argv[:2] == ["cmake", "--install"]:
            return
        if argv[:2] == ["cmake", "--build"] or Path(argv[0]).match("cann-ops-transformer*.run"):
            argv = [sys.executable, "setup.py", "build_ext", "--inplace"]
        return ascend_command(argv, **kwargs)

    monkeypatch.setattr(native_build, "_ascend_command", build_fixture)

    def candidate(label, text, *, operator="host", **kwargs):
        sources[operator].write_text(text)
        return snapshot(label, **kwargs)

    return config, candidate, trace


def test_leaf_rebuild_reuses_unaffected_native_files(incremental_task):
    _, snapshot, trace = incremental_task
    original = native_build.ensure_native_build(*snapshot("baseline", "int leaf = 1;"))
    candidate = snapshot("candidate", "int leaf = 2;")
    incremental = native_build.ensure_native_build(*candidate)
    launch = native_build.install_native_build(*candidate)
    assert incremental["build_mode"] == "incremental_build"
    assert incremental["rebuilt_targets"] == [
        "build/temp.fixture/CMakeFiles/vllm_ascend_C.dir/csrc/host_operator.cpp.o",
        "vllm_ascend_C",
    ]
    assert incremental["native_input_fingerprint"] != original["native_input_fingerprint"]
    assert launch["revision"] == incremental["revision"] == candidate[0]["revision"]
    assert launch["build_mode"] == "cache_hit"
    assert launch["files"] == incremental["files"]
    assert set(incremental["files"]) == set(original["files"])
    assert [
        name for name, digest in incremental["files"].items() if digest != original["files"][name]
    ] == ["vllm_ascend_C.test.so"]
    assert (candidate[1] / "vllm_ascend/vllm_ascend_C.test.so").read_text() == "int leaf = 2;"
    assert len(trace.read_text().splitlines()) == 1


@pytest.mark.parametrize("operator", ["rotary", "norm"])
def test_aclnn_rebuild_uses_the_device_dependency_graph(incremental_task, operator):
    _, snapshot, trace = incremental_task
    original = native_build.ensure_native_build(*snapshot("baseline", "int leaf = 1;"))
    candidate = snapshot("candidate", "int kernel = 7;", operator=operator)
    incremental = native_build.ensure_native_build(*candidate)
    launch = native_build.install_native_build(*candidate)
    assert incremental["build_mode"] == "incremental_build"
    assert incremental["rebuilt_targets"] == [
        f"csrc/build/binary/fixture_soc/gen/{operator}.done",
        "vllm_ascend_C",
    ]
    assert launch["build_mode"] == "cache_hit"
    assert launch["files"] == incremental["files"]
    (binary,) = [
        name for name, digest in incremental["files"].items() if digest != original["files"][name]
    ]
    assert binary.endswith(f"/{operator}/kernel.o")
    assert (candidate[1] / "vllm_ascend" / binary).read_text() == "int kernel = 7;"
    assert len(trace.read_text().splitlines()) == 1


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("shared_header", "incremental_inputs_changed"),
        ("included_source", "incremental_inputs_changed"),
        ("commented_include", "incremental_inputs_changed"),
        ("template_include", "incremental_inputs_changed"),
        ("missing_object", "invalid_incremental_state"),
        ("changed_toolchain", "incremental_inputs_changed"),
        ("failed_rebuild", "incremental_build_failed"),
    ],
)
def test_incremental_build_falls_back_for_unverified_reuse(
    incremental_task,
    monkeypatch,
    tmp_path,
    change,
    reason,
):
    config, snapshot, trace = incremental_task
    repo = tmp_path / "project"
    consumer = repo / "csrc/consumer.hpp"
    if change == "commented_include":
        consumer.write_text('/* lead */ # /* keyword */ include /* operand */ "included.cpp"\n')
    elif change == "template_include":
        consumer.unlink()
        (repo / "vllm_ascend/consumer.tpl").write_text('#include "../csrc/included.cpp"\n')
    native_build.ensure_native_build(*snapshot("baseline", "int leaf = 1;"))
    header = None
    operator = "host"
    if change == "shared_header":
        header = "changed shared header"
    elif change in {"included_source", "commented_include", "template_include"}:
        operator = "included"
    elif change == "missing_object":
        seed = Path(config["native_root"]) / "native-incremental/source/build/temp.fixture"
        (seed / "CMakeFiles/vllm_ascend_C.dir/csrc/host_operator.cpp.o").unlink()
    elif change == "changed_toolchain":
        pins = config["native_build_cache"]["toolchain_files"]["compiler"]
        (compiler,) = map(Path, pins)
        compiler.write_text("changed compiler")
        pins[str(compiler)] = hashlib.sha256(compiler.read_bytes()).hexdigest()
    elif change == "failed_rebuild":
        ascend_command = native_build._ascend_command

        def fail_rebuild(argv, **kwargs):
            if argv[:2] == ["cmake", "--build"]:
                raise subprocess.CalledProcessError(1, argv)
            return ascend_command(argv, **kwargs)

        monkeypatch.setattr(native_build, "_ascend_command", fail_rebuild)

    result = native_build.ensure_native_build(
        *snapshot("candidate", "int leaf = 2;", header=header, operator=operator)
    )
    assert result["build_mode"] == "full_build"
    assert result["build_reason"] == reason
    assert len(trace.read_text().splitlines()) == 2


def test_precheck_and_cold_launch_reuse_artifacts_across_revisions(task, monkeypatch):
    _, snapshot, trace = task
    first = snapshot("baseline")
    candidate = snapshot("candidate")
    monkeypatch.setenv("PYTHONPATH", str(first[1]))
    monkeypatch.setenv("INFERRSI_ATTEMPT_REQUEST", str(first[2] / "request.json"))
    baseline = native_build.ensure_native_build(*first)
    monkeypatch.setenv("PYTHONPATH", str(candidate[1]))
    monkeypatch.setenv("INFERRSI_ATTEMPT_REQUEST", str(candidate[2] / "request.json"))
    precheck = native_build.ensure_native_build(*candidate)
    launch = native_build.install_native_build(*candidate)

    assert baseline["build_mode"] == "full_build"
    assert precheck["build_mode"] == launch["build_mode"] == "cache_hit"
    assert precheck["build_seconds"] == launch["build_seconds"] == 0
    assert (
        baseline["revision"]
        != precheck["revision"]
        == launch["revision"]
        == candidate[0]["revision"]
    )
    assert (
        baseline["native_input_fingerprint"]
        == precheck["native_input_fingerprint"]
        == launch["native_input_fingerprint"]
    )
    assert baseline["files"] == precheck["files"] == launch["files"]
    config_path = "_cann_ops_custom/config/fixture.ini"
    assert (candidate[1] / "vllm_ascend" / config_path).read_bytes() == (
        b"native input\n" + config_path.encode()
    )
    for name, expected in launch["files"].items():
        assert hashlib.sha256((candidate[1] / "vllm_ascend" / name).read_bytes()).hexdigest() == (
            expected
        )
    assert (candidate[1] / "vllm_ascend/attention.py").read_text() == "candidate = 'candidate'\n"
    assert json.loads((candidate[2] / "native-build-precheck.json").read_text()) == precheck
    assert json.loads((candidate[2] / "native-build-launch.json").read_text()) == launch
    assert [json.loads(line) for line in trace.read_text().splitlines()] == [
        {"runtime_file": False, "soc": "ascend910_9391"}
    ]

    changed = snapshot("changed-header", header="changed native input\n")
    monkeypatch.setenv("PYTHONPATH", str(changed[1]))
    rebuilt = native_build.ensure_native_build(*changed)
    rebuilt_launch = native_build.install_native_build(*changed)
    assert rebuilt["build_mode"] == "full_build"
    assert rebuilt["native_input_fingerprint"] != baseline["native_input_fingerprint"]
    assert rebuilt_launch["native_input_fingerprint"] == rebuilt["native_input_fingerprint"]
    assert rebuilt_launch["files"] == rebuilt["files"] != baseline["files"]
    assert len(trace.read_text().splitlines()) == 2


def test_cold_relaunch_reuses_the_same_retained_workspace(task):
    _, snapshot, trace = task
    candidate = snapshot("candidate")
    config = "vllm_ascend/_cann_ops_custom/config/fixture.ini"
    precheck = native_build.ensure_native_build(*candidate)

    def launch_and_stop():
        receipt = native_build.install_native_build(*candidate)
        read_config = (
            "import pathlib, sys; print(pathlib.Path(sys.argv[1]).read_text(), end=''); input()"
        )
        with subprocess.Popen(
            [sys.executable, "-c", read_config, config],
            cwd=candidate[1],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as service:
            output, _ = service.communicate("\n", timeout=5)
            assert service.returncode == 0
            assert output == "native input\n_cann_ops_custom/config/fixture.ini"
        return receipt

    first = launch_and_stop()
    next_precheck = native_build.ensure_native_build(*candidate)
    second = launch_and_stop()
    for receipt in (first, next_precheck, second):
        assert receipt["build_mode"] == "cache_hit"
        assert receipt["build_seconds"] == 0
        for key in ("revision", "native_input_fingerprint", "files"):
            assert receipt[key] == precheck[key]
    assert len(trace.read_text().splitlines()) == 1


def test_relaunch_refuses_changed_installed_artifacts_and_restores_missing_ones(task):
    _, snapshot, trace = task
    candidate = snapshot("candidate")
    launch = native_build.install_native_build(*candidate)
    config = candidate[1] / "vllm_ascend/_cann_ops_custom/config/fixture.ini"
    original = config.read_bytes()
    config.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Installed native output changed"):
        native_build.install_native_build(*candidate)
    assert config.read_bytes() == b"changed"
    config.unlink()
    retry = native_build.install_native_build(*candidate)
    assert retry["build_mode"] == "cache_hit"
    assert retry["files"] == launch["files"]
    assert config.read_bytes() == original
    assert len(trace.read_text().splitlines()) == 1


def test_launch_refuses_to_replace_an_identical_retained_native_file(task, tmp_path):
    _, snapshot, _ = task
    name = "vllm_ascend_C.test.so"
    content = b"native input\n" + name.encode()
    (tmp_path / "project/vllm_ascend" / name).write_bytes(content)
    candidate = snapshot("candidate")
    preexisting = candidate[1] / "vllm_ascend" / name

    with pytest.raises(ValueError, match="Native build overlaps source"):
        native_build.install_native_build(*candidate)
    assert preexisting.read_bytes() == content


@pytest.mark.parametrize("damage", ["corrupted", "incomplete"])
def test_cold_launch_rebuilds_invalid_artifacts(task, damage):
    config, snapshot, trace = task
    original = native_build.ensure_native_build(*snapshot("baseline"))
    entry = Path(config["native_root"]) / f"native-v1-{original['native_input_fingerprint']}"
    path = entry / "_cann_ops_custom/config/fixture.ini"
    if damage == "corrupted":
        path.write_bytes(b"bad")
    else:
        path.unlink()
    launch = native_build.install_native_build(*snapshot("candidate"))
    assert launch["build_mode"] == "full_build"
    assert launch["build_reason"] == "invalid_artifacts"
    assert launch["files"] == original["files"]
    assert len(trace.read_text().splitlines()) == 2


def test_unverified_toolchain_uses_clean_build(task, tmp_path):
    _, snapshot, trace = task
    native_build.ensure_native_build(*snapshot("baseline"))
    (tmp_path / "compiler").write_text("different toolchain")
    result = native_build.ensure_native_build(*snapshot("candidate"))
    assert result["build_mode"] == "full_build"
    assert result["build_reason"] == "unverified_build_inputs"
    assert result["native_input_fingerprint"] is None
    assert json.loads(trace.read_text().splitlines()[-1])["runtime_file"] is True


@pytest.mark.parametrize("optimize", ["0", "1"])
def test_missing_registration_is_never_published_and_can_retry(task, monkeypatch, optimize):
    config, snapshot, trace = task
    candidate = snapshot("candidate")
    monkeypatch.setenv("PYTHONOPTIMIZE", optimize)
    with monkeypatch.context() as broken:
        broken.setenv("NATIVE_TEST_SKIP_REGISTRATION", "1")
        with pytest.raises(subprocess.CalledProcessError):
            native_build.ensure_native_build(*candidate)
    assert "dispatch_ffn_combine" in (candidate[2] / "native-build.log").read_text()
    assert not list(Path(config["native_root"]).glob("native-v1-*"))
    assert not (candidate[1] / "vllm_ascend/vllm_ascend_C.test.so").exists()
    assert not (candidate[2] / "native-build-precheck.json").exists()

    launch = native_build.install_native_build(*candidate)
    assert launch["build_mode"] == "full_build"
    assert len(trace.read_text().splitlines()) == 2


def test_concurrent_prechecks_publish_one_complete_bundle(task):
    _, snapshot, trace = task
    first = snapshot("first")
    second = snapshot("second")
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(lambda args: native_build.ensure_native_build(*args), (first, second))
        )
    assert {result["build_mode"] for result in results} == {"full_build", "cache_hit"}
    assert results[0]["files"] == results[1]["files"]
    assert len(trace.read_text().splitlines()) == 1
