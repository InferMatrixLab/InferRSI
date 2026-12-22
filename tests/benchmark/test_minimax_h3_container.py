import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path("inferrsi/benchmark/tasks/minimax-h3-t2va")
TASK = ROOT / "src" / PACKAGE
RUNNER = ROOT / "tools/experiments/minimax_h3_container.sh"


def test_model_assets_cover_fl2va_snapshot():
    manifest = json.loads((TASK / "model-assets.json").read_bytes())
    assert len(manifest) == 81
    assert all(key.startswith("FL2VA/") for key in manifest)
    assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in manifest.values())
    assert manifest["FL2VA/model_index.json"] == (
        "d1113e0f123c69f79cd0de35ca1771606ebc3ec924270d257b771f96f584aa6b")
    assert manifest["FL2VA/transformer/config.json"] == (
        "f619093a231fcfbcc3d035bec26c50ad864e7331a500d5c519f5045dc1e50458")
    assert manifest["FL2VA/audio_vae/config.yaml"] == (
        "259f675c9f71eedc24ca4f23965cd32a1b3878fc894f56664c40328d99831a5e")


@pytest.fixture
def bash():
    command = shutil.which("bash")
    if not command:
        pytest.skip("Bash unavailable")
    return command


def test_shell_syntax(bash):
    subprocess.run([bash, "-n", str(RUNNER)], check=True)


def test_image_check_without_allocation(bash):
    command = 'docker() { printf "%s\\n" "$*"; }; source "$1" --check-image "$2"'
    image = "image@sha256:" + "a" * 64
    result = subprocess.run([bash, "-c", command, "test", RUNNER, image],
                            text=True, capture_output=True, check=True)
    assert result.stdout.startswith(f"run --rm --network=none --entrypoint bash {image} -ec")
    assert "pcm_f64le" in result.stdout and "npu run" not in result.stdout


@pytest.fixture
def run(bash, tmp_path):
    # Only host devices, the engine checkout and Docker are synthetic.
    for name in ("weights/FL2VA/model_index.json", "runtime/inferrsi/__main__.py",
                 "base/reference/8step_run1.mp4", "candidate.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    (tmp_path / "engine/.git").mkdir(parents=True)
    manifest = tmp_path / "runtime" / PACKAGE / "task.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes((TASK / "task.json").read_bytes())
    revision = json.loads(manifest.read_bytes())["revision"]
    script = RUNNER.read_text(encoding="utf-8")
    hardware = next(s for s in script.splitlines() if s.startswith("[[ -S /run/canhazgpu/"))
    script = script.replace(hardware, ":")
    prelude = r'''
git() {
    case "$*" in
        *" config "*) return "${CONFIG_RC:-1}" ;;
        *" status "*) return "${STATUS_RC:-0}" ;;
        *" rev-parse HEAD") echo "$ENGINE_REVISION" ;;
        *) return 2 ;;
    esac
}
stat() { echo 123; }
timeout() { shift; "$@"; }
docker() {
    printf '%s\n' "$*" >> calls
    case "$1" in
        create) printf '%064d\n' 1 > "$3"; cat "$3" ;;
        inspect) case "$*" in
            *HostConfig.Privileged*) echo "${H3_PRIVILEGED:-0}" ;;
            *) printf 'sha256:%064d\n' 2 ;;
        esac ;;
        cp) return "${COPY_RC:-0}" ;;
    esac
}
'''

    def invoke(*args, devices=(3, 1, 2, 0), **options):
        (tmp_path / "base/reference.json").write_text(
            json.dumps({"devices": [f"npu:{d}" for d in devices]}), encoding="utf-8")
        env = {"PATH": str(Path(bash).parent) + ":/usr/bin:/bin", "H3_REPO": "engine",
               "H3_IMAGE": "image@sha256:" + "0" * 64, "H3_HOST_ID": "host-a",
               "H3_MODEL": "weights", "H3_RUNTIME": "runtime", "ENGINE_REVISION": revision}
        return subprocess.run([bash, "-c", prelude + script, "runner", "run", *args],
                              cwd=tmp_path, env={**env, **options}, capture_output=True, text=True)

    return invoke


@pytest.mark.parametrize("mode,copy_rc", [
    ("baseline", 0), ("candidate", 0), ("shell", 0), ("shell", 1)])
def test_disposable_container(run, tmp_path, mode, copy_rc):
    args = {"baseline": [], "candidate": ["candidate.py", "base"], "shell": ["--shell", "base"]}
    result = run(*args[mode], COPY_RC=str(copy_rc))
    assert result.returncode == copy_rc, result.stderr
    calls = (tmp_path / "calls").read_text(encoding="utf-8")
    assert "--privileged" not in calls and "--reuid=benchmark" in calls
    assert "--network=none" in calls and "--shm-size=32g" in calls
    assert "--hostname host-a" in calls and "-e H3_HOST_ID=host-a" in calls
    assert "--gpus 4" in calls and "--timeout 90m --wait 60m" in calls
    assert "--entrypoint /bin/sleep" in calls and " infinity" in calls
    assert ("--gpu-ids 3,1,2,0" in calls) == (mode != "baseline")
    assert "npu status" in calls and "--no-schedule" not in calls
    assert "importlib.metadata" in calls and "import yaml, vllm" not in calls
    for mount in ("weights", "opt/source", "opt/runtime"):
        assert f"dst=/{mount},readonly" in calls
    assert ("dst=/input/baseline,readonly" in calls) == (mode != "baseline")
    assert ("dst=/input/candidate.py,readonly" in calls) == (mode == "candidate")
    assert ("H3_EVAL_PREFIX=npu run --gpus 4" in calls) == (mode == "shell")
    image_id = (tmp_path / "run/image-id").read_text().strip()
    assert image_id == "sha256:" + "0" * 63 + "2" and f"H3_RUNTIME_ID={image_id}" in calls
    cid = (tmp_path / "run/container-id").read_text().strip()
    assert f"cp {cid}:/work/result" in calls
    if copy_rc:
        assert (tmp_path / "run/copy-pending").exists() and "rm -f" not in calls
    else:
        assert calls.index(f"cp {cid}:") < calls.index(f"rm -f {cid}")


@pytest.mark.parametrize("options,reason", [
    ({"H3_DEADLINE": "1"}, "32 lowercase hex digits"),
    ({"H3_HOST_ID": "Bad Host"}, "lowercase DNS label"),
    ({"H3_IMAGE": "mutable-tag"}, "digest"),
    ({"H3_TIMEOUT": "0m"}, "positive"),
    ({"H3_GPU_IDS": "0,1,2"}, "four distinct"),
    ({"H3_GPU_IDS": "0,1,2,01"}, "four distinct"),
    ({"CONFIG_RC": "0"}, "authentication settings"),
    ({"ENGINE_REVISION": "1" * 40}, "revision mismatch"),
])
def test_rejects_invalid_launch_before_creating_output(run, tmp_path, options, reason):
    proc = run(**options)
    assert proc.returncode == 2 and reason in proc.stderr
    assert not (tmp_path / "run").exists() and not (tmp_path / "calls").exists()


@pytest.mark.parametrize("devices", [(0, 0, 1, 2), (0, 1, 3, 2), (0, 1, 2, 3, 4)])
def test_reference_devices_must_match_explicit_order(run, tmp_path, devices):
    proc = run("candidate.py", "base", devices=devices, H3_GPU_IDS="0,1,2,3")
    assert proc.returncode == 2 and "four distinct" in proc.stderr
    assert not (tmp_path / "run").exists()


def test_runtime_id_mismatch_stops_before_scheduling(run, tmp_path):
    result = run(H3_RUNTIME_ID="sha256:" + "f" * 64)
    assert result.returncode == 1
    calls = (tmp_path / "calls").read_text()
    assert "rm -f" in calls and "npu run" not in calls
    assert "does not match" in (tmp_path / "run/runner.log").read_text()


def test_driver_privileges_require_explicit_opt_in(run, tmp_path):
    assert run(H3_PRIVILEGED="1").returncode == 0
    assert "--privileged=true" in (tmp_path / "calls").read_text()
    assert "WARNING" in (tmp_path / "run/runner.log").read_text()
