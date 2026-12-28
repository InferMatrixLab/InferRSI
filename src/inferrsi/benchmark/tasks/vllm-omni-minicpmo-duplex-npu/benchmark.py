"""Measure a fresh MiniCPM-o 4.5 full-duplex server on one allocated Ascend NPU."""

import asyncio
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from client import replay
from optimization import RUNTIME_PACKAGES, SPEC, evaluate, inspect_run, parser, read_patch, sha


def fixed_deployment(path):
    """Strip only the Ascend execution options allowed to vary from Day 0."""
    import yaml

    deploy = yaml.safe_load(path.read_bytes())
    npu = deploy["platforms"]["npu"]
    extra = npu["connectors"]["connector_of_shared_memory"]["extra"]
    for key in ("enable_hift_graph", "enable_cfm_graph", "enable_code2wav_encoder_graph",
                "cfm_fused_body", "cfm_cross_bucket_merge", "cfm_npu_cross_reference_batching",
                "cfm_graph_precapture_at_init"):
        if type(extra.pop(key)) is not bool:
            raise ValueError(f"Invalid graph switch: {key}")
    thinker, talker, vocoder = npu["stages"]
    for stage in (thinker, talker):
        if type(stage.pop("enforce_eager")) is not bool:
            raise ValueError("Invalid execution mode")
        mode = stage["compilation_config"].pop("cudagraph_mode")
        if mode not in ("NONE", "FULL_DECODE_ONLY", "PIECEWISE"):
            raise ValueError("Invalid decode graph mode")
        if "speculative_config" in stage:
            spec = stage.pop("speculative_config")
            if spec != {"method": "ngram", "num_speculative_tokens": 7,
                        "prompt_lookup_min": 1, "prompt_lookup_max": 1}:
                raise ValueError("Only the release ngram profile is allowed")
    for stage, key in ((thinker, "encoder_enable_npu_graph"),
                       (vocoder, "code2wav_enable_npu_graph")):
        if type(stage["additional_config"].pop(key)) is not bool:
            raise ValueError(f"Invalid graph switch: {key}")
    return json.dumps(deploy, sort_keys=True, allow_nan=False)


def checkout(repo, engine, patch):
    """Accept a checkout or offline export. Never import the caller's working tree."""
    scope = SPEC["scope"]
    shutil.copytree(repo / scope, engine / scope, symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_version.py"))

    def git(*args, data=None):
        return subprocess.check_output(["git", *args], cwd=engine, input=data)

    git("init", "-q")
    git("add", "-f", "--", scope)

    def tree():
        return git("write-tree", "--prefix=" + scope).decode().strip()

    if tree() != SPEC["engine_tree"]:
        raise ValueError("Supply the unmodified vllm_omni tree at " + SPEC["revision"])
    if patch:
        git_base = git("write-tree").decode().strip()
        git("apply", "--index", "--whitespace=nowarn", "-", data=patch)
        paths = git("diff", "--name-only", "--no-renames", "-z", "--cached",
                    git_base).split(b"\0")[:-1]
        deploy = SPEC["deploy"]
        if not paths or any(not path.startswith(scope.encode())
                            or not (path.endswith(b".py") or path == deploy.encode())
                            or (engine / os.fsdecode(path)).is_symlink() for path in paths):
            raise ValueError("Only Python sources and the MiniCPM NPU profile are allowed")
        if (deploy.encode() in paths
                and fixed_deployment(engine / deploy) != fixed_deployment(repo / deploy)):
            raise ValueError("Only NPU execution options may change")
    return tree()


@contextmanager
def server(engine, model, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", str(model),
           "--omni", "--host", "127.0.0.1", "--port", str(port), "--trust-remote-code",
           "--stage-init-timeout", "720", "--init-timeout", "1140",
           "--deploy-config", SPEC["deploy"], "--served-model-name", SPEC["model"]]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
           "PYTHONPATH": os.pathsep.join([str(engine), os.environ.get("PYTHONPATH", "")])}
    with log.open("xb") as stream:
        proc = subprocess.Popen(cmd, cwd=engine, env=env, start_new_session=True,
                                stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 1200
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("Duplex server failed to become ready. See server.log")
            yield port
            if proc.poll() is not None:
                raise RuntimeError("Duplex server stopped during replay")
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=30)
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=10)


def measure(repo, model, output, patch):
    import torch
    import torch_npu  # noqa: F401

    if torch.npu.device_count() != 1:
        raise RuntimeError("Allocate exactly one visible NPU")
    fixture = repo / SPEC["fixture"]
    if sha(fixture) != SPEC["fixture_sha256"]:
        raise ValueError("Unexpected speech fixture")
    for name, digest in SPEC["model_sha256"].items():
        if sha(model / name) != digest:
            raise ValueError(f"Incorrect model asset {name}")
    versions = {name: version(name) for name in RUNTIME_PACKAGES}
    with tempfile.TemporaryDirectory(prefix="minicpm-") as tmp:
        engine = Path(tmp)
        tree = checkout(repo, engine, patch)
        with server(engine, model, output / "server.log") as port:
            sessions = asyncio.run(replay(port, fixture, model))
        subprocess.run(["git", "diff", "--quiet"], cwd=engine, check=True)
    return {"protocol": sha(Path(__file__).with_name("task.json")), "tree": tree,
            "patch_sha256": hashlib.sha256(patch).hexdigest(), "sessions": sessions,
            "device": torch.npu.get_device_name(), "versions": versions}


def run(args):
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    try:
        patch = read_patch(args.candidate) if args.candidate else b""
    except ValueError as error:
        print(error, file=sys.stderr)
        raise SystemExit(2) from None
    if args.reference:
        shutil.copyfile(args.reference / "run.json", output / "baseline.json")
        inspect_run(output / "baseline.json", b"")
    run = measure(args.repo.resolve(), args.model.resolve(), output, patch)
    (output / "run.json").write_text(json.dumps(run, allow_nan=False), encoding="utf-8")
    if args.reference:
        summary = evaluate(output, args.candidate)
    else:
        summary = inspect_run(output / "run.json", b"")
    (output / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    cli = parser(require_reference=False)
    cli.description = __doc__
    cli.add_argument("--candidate", type=Path, help="Cumulative patch encoded as a string literal")
    cli.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args()
    if bool(args.candidate) != bool(args.reference):
        cli.error("Supply both --candidate and --reference, or omit both for a clean baseline")
    # Let the server context clean up its process group on scheduler cancellation.
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    run(args)
