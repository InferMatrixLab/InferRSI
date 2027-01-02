"""Offline CPU tests for iterative optimization protocols of both Qwen4-35B tasks."""

import hashlib
import json
import math
import os
import re
import runpy
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from inferrsi.apps.cli import main as cli_main
from inferrsi.apps.cli.arguments import _session_parser, parser
from inferrsi.benchmark import registry
from inferrsi.harness.executor import prepare_task_protocol, run_task_protocol
from inferrsi.harness.executor._ordinary import execute_ordinary
from tests.benchmark.engineering_task_support import load_task_module
from tests.benchmark.test_qwen4_pd_decode_benchmark import _set_trial_timings
from tests.benchmark.test_qwen4_ttft_benchmark import _set_trial_timings as _set_ttft_timings
from tests.fixtures.diagnosis import diagnosis_args

ROOT = Path(__file__).resolve().parents[2]
TTFT_TASK_DIR = ROOT / "src/inferrsi/benchmark/tasks/qwen4-35b-ttft-npu"
PD_TASK_DIR = ROOT / "src/inferrsi/benchmark/tasks/qwen4-35b-pd-decode-npu"
TEST_IMAGE_DIGEST = "sha256:" + "a" * 64


def _benchmark_start_block(path: Path) -> str:
    text = path.read_bytes().decode("utf-8")
    match = re.search(r"^(inferrsi session start benchmark .*?)\r?\n```", text, re.M | re.S)
    assert match, path
    return match.group(1)


@pytest.mark.parametrize("task_dir", [TTFT_TASK_DIR, PD_TASK_DIR], ids=lambda path: path.name)
@pytest.mark.parametrize("guide", [False, True], ids=["task", "guide"])
def test_qwen4_documented_benchmark_start(task_dir, guide):
    task = task_dir / "TASK.md"
    block = _benchmark_start_block(task)
    if guide:
        slug = task_dir.name.removesuffix("-npu")
        published = _benchmark_start_block(ROOT / "docs/benchmarks" / f"{slug}-benchmark.md")
        assert published == block
        block = published

    numbers = {"<N>": "2", "<M>": "60", "<T>": "600"}
    argv = shlex.split(block.replace("\r\n", "\n").replace("\\\n", ""))[1:]
    argv = [numbers.get(arg, arg) for arg in argv]
    expected = (
        "--prepared <prepared-dir> --repo <vllm-ascend-repo> --model-path <local-qwen4-w4a8-dir> "
        "--reference-trial <baseline-dir> --reference-identity <baseline-identity.json>"
    )
    if task_dir == PD_TASK_DIR:
        expected += " --local-ip <host-service-ip> --nic-name <service-network-interface>"

    for build_parser in (parser, _session_parser):
        args = build_parser().parse_args(argv)
        assert args.task == task_dir.name
        assert args.condition == "current-agent-with-rsi"
        assert args.evaluation_args == expected


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_local_model(root: Path) -> tuple[Path, dict]:
    model = root / "model"
    model.mkdir(parents=True, exist_ok=True)
    files = {
        "config.json": b'{"model_type":"qwen4_synthetic"}\n',
        "weights.safetensors": b"synthetic-qwen4-weights-bytes\n",
    }
    entries = []
    for name, data in files.items():
        path = model / name
        path.write_bytes(data)
        entries.append(
            {
                "path": name,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    manifest = {
        "model": "Eco-Tech/Qwen4-35B-A3B-w4a8",
        "revision": "synthetic-rev",
        "files": entries,
    }
    return model, manifest


def _stage_task_copy(source: Path, dest: Path, manifest: dict) -> Path:
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    _write_json(dest / "model-assets.json", manifest)
    return dest


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test Author",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test Author",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path, files: dict[str, str]) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "baseline")
    return _git(repo, "rev-parse", "HEAD")


def _make_patch_from_repo(repo: Path, commit: str, edits: dict[str, str]) -> str:
    clone = repo.parent / f"patch-work-{os.urandom(4).hex()}"
    subprocess.run(
        ["git", "clone", "-q", "--no-local", str(repo), str(clone)],
        check=True,
        timeout=30,
    )
    try:
        _git(clone, "checkout", "-q", "--detach", commit)
        for rel, content in edits.items():
            target = clone / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        _git(clone, "add", "-A")
        proc = subprocess.run(
            ["git", "diff", "--cached", "--no-renames", "HEAD"],
            cwd=clone,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return proc.stdout
    finally:
        shutil.rmtree(clone, ignore_errors=True)


def _install_fake_vllm(bin_dir: Path, script_body: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    vllm_path = bin_dir / "vllm"
    vllm_path.write_text(f"#!{sys.executable}\n{script_body}", encoding="utf-8")
    vllm_path.chmod(vllm_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


_FAKE_TTFT_VLLM = """
import json
import re
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from vllm_ascend import tune

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
host = args[args.index("--host") + 1]
model_name = args[args.index("--served-model-name") + 1]
max_len = int(args[args.index("--max-model-len") + 1])


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({
                "object": "list",
                "data": [{"id": model_name, "object": "model", "max_model_len": max_len}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        content = req["messages"][0]["content"]
        pt = len(content.split()) + 16
        m = re.search(r"(?:confirmation code |确认码为 )([A-Z]+-\\d+-[A-Z]+)", content)
        needle = m.group(1) if m else "UNKNOWN-0000-NONE"
        if getattr(tune, "CORRUPT_NEEDLE", False):
            needle = "WRONG-0000-CODE"
        single = req.get("max_tokens") == 1
        pieces = ["The"] if single else ["The confirmation code is ", needle, "."]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(float(tune.PREFILL_DELAY_S))
        for idx, piece in enumerate(pieces):
            if idx > 0:
                time.sleep(float(tune.CHUNK_DELAY_S))
            chunk = {
                "id": "cmpl-ttft",
                "object": "chat.completion.chunk",
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": piece},
                        "finish_reason": "length" if single else (
                            "stop" if idx == len(pieces) - 1 else None
                        ),
                    }
                ],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\\n\\n".encode("utf-8"))
            self.wfile.flush()
        usage_chunk = {
            "id": "cmpl-ttft",
            "object": "chat.completion.chunk",
            "model": model_name,
            "choices": [],
            "usage": {
                "prompt_tokens": pt,
                "completion_tokens": 1 if single else 10,
                "total_tokens": pt + (1 if single else 10),
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }
        self.wfile.write(f"data: {json.dumps(usage_chunk)}\\n\\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()

    def log_message(self, fmt, *a):
        return


class ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True


server = ReusableServer((host, port), Handler)


def _stop(*_a):
    threading.Thread(target=server.shutdown, daemon=True).start()


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
timer = threading.Timer(60.0, server.shutdown)
timer.daemon = True
timer.start()
server.serve_forever(poll_interval=0.02)
timer.cancel()
server.server_close()
"""


_FAKE_PD_VLLM = """
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from vllm_ascend import decode_tuning

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
host = args[args.index("--host") + 1]
model_name = args[args.index("--served-model-name") + 1]
max_len = int(args[args.index("--max-model-len") + 1])

lock = threading.Lock()
stats = {"prompt": 0.0, "gen": 0.0, "ext_q": 0.0, "ext_h": 0.0, "drafts": 0.0, "acc": 0.0}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({
                "object": "list",
                "data": [{"id": model_name, "object": "model", "max_model_len": max_len}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/_tuning":
            body = json.dumps({
                "chunk_delay_s": float(decode_tuning.CHUNK_DELAY_S),
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/metrics":
            with lock:
                lbl = f'engine="0",model_name="{model_name}"'
                lines = [
                    f'vllm:prompt_tokens_total{{{lbl}}} {stats["prompt"]}',
                    f'vllm:generation_tokens_total{{{lbl}}} {stats["gen"]}',
                    f'vllm:external_prefix_cache_queries_total{{{lbl}}} {stats["ext_q"]}',
                    f'vllm:external_prefix_cache_hits_total{{{lbl}}} {stats["ext_h"]}',
                    f'vllm:spec_decode_num_drafts_total{{{lbl}}} {stats["drafts"]}',
                    f'vllm:spec_decode_num_accepted_tokens_total{{{lbl}}} {stats["acc"]}',
                    f'vllm:num_preemptions_total{{{lbl}}} 0.0',
                ]
            body = ("\\n".join(lines) + "\\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/_record":
            with lock:
                for k, v in req.items():
                    stats[k] = stats.get(k, 0.0) + float(v)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *a):
        return


class ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 64


server = ReusableServer((host, port), Handler)


def _stop(*_a):
    threading.Thread(target=server.shutdown, daemon=True).start()


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
timer = threading.Timer(60.0, server.shutdown)
timer.daemon = True
timer.start()
server.serve_forever(poll_interval=0.02)
timer.cancel()
server.server_close()
"""


_FAKE_PD_PROXY = """
import errno
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
host = args[args.index("--host") + 1]
port = int(args[args.index("--port") + 1])
p_host = args[args.index("--prefiller-hosts") + 1]
p_port = int(args[args.index("--prefiller-ports") + 1])
d_host = args[args.index("--decoder-hosts") + 1]
d_port = int(args[args.index("--decoder-ports") + 1])

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
req_idx = [0]
lock = threading.Lock()


def _post_record(h, p, payload):
    req = urllib.request.Request(
        f"http://{h}:{p}/_record",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=5) as resp:
        resp.read()


def _decode_delay():
    with opener.open(f"http://{d_host}:{d_port}/_tuning", timeout=5) as resp:
        return float(json.loads(resp.read().decode("utf-8"))["chunk_delay_s"])


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            with opener.open(f"http://{d_host}:{d_port}/v1/models", timeout=5) as resp:
                body = resp.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/healthcheck":
            body = json.dumps({
                "status": "ok",
                "prefill_instances": 1,
                "decode_instances": 1,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        content = req["messages"][0]["content"]
        pt = len(content.split()) + 16
        ignore_eos = bool(req.get("ignore_eos", False))
        max_tokens = int(req.get("max_tokens", 32))
        delay = _decode_delay()
        with lock:
            req_idx[0] += 1
            idx = req_idx[0]
        if ignore_eos:
            ct = max_tokens
            finish = "length"
            words = [f"tok{idx}w{i}z{(i * 7 + idx) % 97}" for i in range(ct)]
            chunks = 4
            step = max(1, len(words) // chunks)
            pieces = [
                " ".join(words[i : i + step]) + " " for i in range(0, len(words), step)
            ]
        else:
            m = re.search(r"(?:confirmation code |确认码为 )([A-Z]+-\\d+-[A-Z]+)", content)
            needle = m.group(1) if m else "UNKNOWN-0000-NONE"
            ct = 10
            finish = "stop"
            pieces = ["The confirmation code is ", needle, "."]
        _post_record(p_host, p_port, {"prompt": pt - 1, "gen": 1, "ext_q": pt - 1})
        _post_record(
            d_host,
            d_port,
            {
                "prompt": pt,
                "gen": ct,
                "ext_q": pt,
                "ext_h": pt - 1,
                "drafts": ct // 2,
                "acc": ct // 2,
            },
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(0.05)
        for i, piece in enumerate(pieces):
            if i > 0:
                time.sleep(delay)
            chunk = {
                "id": f"cmpl-pd-{idx}",
                "object": "chat.completion.chunk",
                "model": "Qwen4-35B-A3B",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": piece},
                        "finish_reason": finish if i == len(pieces) - 1 else None,
                    }
                ],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\\n\\n".encode("utf-8"))
            self.wfile.flush()
        usage_chunk = {
            "id": f"cmpl-pd-{idx}",
            "object": "chat.completion.chunk",
            "model": "Qwen4-35B-A3B",
            "choices": [],
            "usage": {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }
        self.wfile.write(f"data: {json.dumps(usage_chunk)}\\n\\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()

    def log_message(self, fmt, *a):
        return


class ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 64

    def server_bind(self):
        try:
            super().server_bind()
        except OSError as exc:
            attempt = os.environ.get("INFERRSI_TEST_PD_BIND_ATTEMPT")
            if exc.errno != errno.EADDRINUSE or not attempt:
                raise
            print(f"PD proxy EADDRINUSE attempt={attempt} port={port}", file=sys.stderr, flush=True)
            raise SystemExit(73) from exc


server = ReusableServer((host, port), Handler)


def _stop(*_a):
    threading.Thread(target=server.shutdown, daemon=True).start()


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
timer = threading.Timer(60.0, server.shutdown)
timer.daemon = True
timer.start()
server.serve_forever(poll_interval=0.02)
timer.cancel()
server.server_close()
"""


def _build_ttft_fixture(
    tmp_path: Path, monkeypatch, *, extra_repo_files: dict[str, str] | None = None,
    profile: str = "a2",
) -> dict:
    model, manifest = _make_local_model(tmp_path)
    task_dir = _stage_task_copy(TTFT_TASK_DIR, tmp_path / "task-ttft", manifest)
    repo = tmp_path / "repo-ttft"
    repo_files = {
        "README.md": "synthetic vllm-ascend repo\n",
        "vllm_ascend/__init__.py": "",
        "vllm_ascend/tune.py": (
            "PREFILL_DELAY_S = 0.12\n"
            "CHUNK_DELAY_S = 0.015\n"
            "CORRUPT_NEEDLE = False\n"
        ),
    }
    if extra_repo_files:
        repo_files.update(extra_repo_files)
    commit = _init_git_repo(repo, repo_files)
    bin_dir = tmp_path / "bin-ttft"
    _install_fake_vllm(bin_dir, _FAKE_TTFT_VLLM)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "6,7")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    reference = tmp_path / "reference-ttft"
    prep = subprocess.run(
        [
            sys.executable,
            str(task_dir / "benchmark.py"),
            "prepare-baseline",
            "--repo", str(repo),
            "--model-path", str(model),
            "--output-dir",
            str(reference),
            "--profile",
            profile,
            "--image-digest",
            TEST_IMAGE_DIGEST,
            "--baseline-vllm-ascend-commit",
            commit,
            "--concurrency",
            "1",
            "--warmups",
            "1",
            "--target-prompt-tokens",
            "256",
            "--prompt-token-tolerance",
            "64",
            "--max-cached-prefix-tokens",
            "0" if profile == "a2-box" else "32",
            "--tokenizer-mode",
            "whitespace",
            "--min-improvement-pct",
            "40",
            "--max-tpot-regression-pct",
            "400",
            "--min-needle-recall",
            "1.0",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert json.loads(prep.stdout)["task_id"] == "qwen4-35b-ttft-npu-v1"

    assert json.loads((reference / "verified.json").read_bytes())["status"] == "verified"

    return {
        "task_dir": task_dir,
        "prepared": reference / "prepared",
        "repo": repo,
        "commit": commit,
        "model": model,
        "base_trial": reference / "baseline",
        "base_ident": reference / "baseline-identity.json",
    }


def _build_pd_fixture(
    tmp_path: Path,
    monkeypatch,
    *,
    extra_repo_files: dict[str, str] | None = None,
    max_latency_regression_pct: int = 400,
    profile: str = "a2",
) -> dict:
    model, manifest = _make_local_model(tmp_path)
    task_dir = _stage_task_copy(PD_TASK_DIR, tmp_path / "task-pd", manifest)
    repo = tmp_path / "repo-pd"
    repo_files = {
        "vllm_ascend/__init__.py": "",
        "vllm_ascend/decode_tuning.py": "CHUNK_DELAY_S = 0.15\n",
        "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py": (
            _FAKE_PD_PROXY
        ),
    }
    if extra_repo_files:
        repo_files.update(extra_repo_files)
    commit = _init_git_repo(repo, repo_files)
    bin_dir = tmp_path / "bin-pd"
    _install_fake_vllm(bin_dir, _FAKE_PD_VLLM)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    prepared = tmp_path / "prepared-pd"
    prep = subprocess.run(
        [
            sys.executable,
            str(task_dir / "benchmark.py"),
            "prepare",
            "--output-dir",
            str(prepared),
            "--profile",
            profile,
            "--image-digest",
            TEST_IMAGE_DIGEST,
            "--baseline-vllm-ascend-commit",
            commit,
            "--concurrency",
            "2",
            "--requests-per-concurrency",
            "2",
            "--warmup-requests",
            "1",
            "--warmup-output-tokens",
            "8",
            "--target-prompt-tokens",
            "256",
            "--prompt-token-tolerance",
            "64",
            "--target-output-tokens",
            "16",
            "--output-token-tolerance",
            "4",
            "--max-cached-prefix-tokens",
            "32",
            "--min-external-kv-hit-ratio",
            "0.9",
            "--tokenizer-mode",
            "whitespace",
            "--min-improvement-pct",
            "25",
            "--max-tpot-regression-pct",
            str(max_latency_regression_pct),
            "--max-ttft-regression-pct",
            str(max_latency_regression_pct),
            "--min-needle-recall",
            "1.0",
            "--max-repetition-ratio",
            "0.8",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "policy_sha256" in json.loads(prep.stdout)

    base_ident = tmp_path / "base-pd-identity.json"
    base_trial = tmp_path / "base-pd-trial"
    with _pd_reference(
        [
            sys.executable,
            str(prepared / "baseline.py"),
            "--model-path",
            str(model),
            "--host",
            "127.0.0.1",
            "--proxy-workers",
            "2",
            "--local-ip",
            "127.0.0.1",
            "--profile",
            profile,
            "--vllm-ascend-dir",
            str(repo),
            "--image-digest",
            TEST_IMAGE_DIGEST,
            "--identity-output",
            str(base_ident),
            "--verify-assets",
            "full",
            "--ready-timeout-seconds",
            "30",
        ],
        base_ident,
    ) as proxy_p:
        col = subprocess.run(
            [
                sys.executable,
                str(task_dir / "benchmark.py"),
                "collect",
                "--prepared",
                str(prepared),
                "--service-identity",
                str(base_ident),
                "--endpoint",
                f"http://127.0.0.1:{proxy_p}/v1/chat/completions",
                "--model",
                "Qwen4-35B-A3B",
                "--tokenizer-path",
                str(model),
                "--timeout-seconds",
                "30",
                "--output-dir",
                str(base_trial),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert col.returncode == 0, (col.stdout, col.stderr)
        assert json.loads(col.stdout)["status"] == "collected"

    return {
        "task_dir": task_dir,
        "prepared": prepared,
        "repo": repo,
        "commit": commit,
        "model": model,
        "base_trial": base_trial,
        "base_ident": base_ident,
    }


def _stop_pd_reference(srv):
    # Match the benchmark's grace period for the launcher's three child sessions.
    # Only the launcher belongs to this fixture.
    try:
        srv.terminate()
    finally:
        try:
            code = srv.wait(timeout=75)
        except subprocess.TimeoutExpired:
            try:
                if srv.poll() is None:
                    srv.kill()
            finally:
                srv.wait(timeout=5)
            raise
    return code


def _pd_reference_conflict(code, text, attempt, ports):
    if code == 73 and f"PD proxy EADDRINUSE attempt={attempt} port={ports[0]}" in text.splitlines():
        return ports[0]
    if code == 1:
        # The launcher rejects a live listener before creating any services.
        last = text.rstrip("\n").rpartition("\n")[2]
        for port in ports:
            if last == (
                f"RuntimeError: Port {port} on 127.0.0.1 is already accepting connections before "
                "launch; refusing to attach a live 1P1D launch receipt to a pre-existing server"
            ):
                return port
    return None


@contextmanager
def _pd_reference(command, base_ident):
    deadline = time.monotonic() + 20.0
    ports = _distinct_free_ports(5)
    for attempt in (1, 2):
        assert time.monotonic() < deadline, "PD reference startup timed out"
        proxy_p, pref_p, dec_p, pref_kv, dec_kv = ports
        log = base_ident.with_name(f"base-pd-launch-{attempt}.log")
        with log.open("wb") as output:
            srv = subprocess.Popen(
                [
                    *command,
                    "--proxy-port", str(proxy_p),
                    "--prefill-port", str(pref_p),
                    "--decode-port", str(dec_p),
                    "--prefill-kv-port", str(pref_kv),
                    "--decode-kv-port", str(dec_kv),
                ],
                env={**os.environ, "INFERRSI_TEST_PD_BIND_ATTEMPT": str(attempt)},
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        code = None
        primary = None
        try:
            while time.monotonic() < deadline:
                published = base_ident.is_file()
                code = srv.poll()
                if code is None:
                    if published:
                        yield proxy_p
                        return
                    time.sleep(0.05)
                    continue
                srv.wait(timeout=15)
                # Poll can race identity publication. Cleanup failure (86)
                # overrides the proxy exit and must never trigger a retry.
                text = log.read_text(encoding="utf-8", errors="replace")
                conflict = _pd_reference_conflict(code, text, attempt, ports)
                assert (
                    attempt == 1
                    and conflict is not None
                    and not published
                    and not base_ident.is_file()
                ), f"PD reference exited {code}: {text}"
                print(text, file=sys.stderr)
                # Draw one spare so even a released port stays out of every role.
                ports = [p for p in _distinct_free_ports(6) if p != conflict][:5]
                break
            else:
                raise AssertionError("PD reference startup timed out")
        except BaseException as exc:
            primary = exc
            raise
        finally:
            if code is None:
                try:
                    code = _stop_pd_reference(srv)
                    if code != 0:
                        text = log.read_text(encoding="utf-8", errors="replace")
                        raise AssertionError(f"PD reference exited {code}: {text}")
                except Exception as cleanup:
                    if primary is None:
                        raise
                    while cleanup is not None and cleanup is not primary:
                        detail = f"PD reference cleanup failed: {cleanup}"
                        if hasattr(primary, "add_note"):
                            primary.add_note(detail)
                        else:  # Python 3.10
                            print(detail, file=sys.stderr)
                        cleanup = cleanup.__context__


_PD_BIND_LOG = "PD proxy EADDRINUSE attempt={attempt} port={port}"
_PD_PREFLIGHT_LOG = (
    "RuntimeError: Port {port} on 127.0.0.1 is already accepting connections before launch; "
    "refusing to attach a live 1P1D launch receipt to a pre-existing server"
)


@pytest.mark.parametrize(
    ("role", "first", "second"),
    [
        *((role, 1, None) for role in ("proxy", "prefill", "decode", "prefill-kv", "decode-kv")),
        ("decode-kv", 1, 1),
        ("prefill", 1, 73),
        ("proxy", 73, 1),
    ],
)
def test_pd_reference_preflight_collision(tmp_path, monkeypatch, role, first, second):
    identity = tmp_path / "identity.json"
    launches = []
    # Even if the listener goes away before the redraw, don't reuse its port.
    monkeypatch.setattr(
        sys.modules[__name__], "_distinct_free_ports", lambda n: list(range(50000, 50000 + n))
    )

    def launch(argv, *, stdout, env, **kwargs):
        attempt = int(env["INFERRSI_TEST_PD_BIND_ATTEMPT"])
        assert attempt == len(launches) + 1 <= 2
        code = (first, second)[attempt - 1]
        if launches:
            assert launches[0] not in argv[1::2]
        port = argv[argv.index(f"--{role if code == 1 else 'proxy'}-port") + 1]
        launches.append(port)
        if code is None:
            identity.touch()
        else:
            message = _PD_PREFLIGHT_LOG if code == 1 else _PD_BIND_LOG
            stdout.write(f"trace\n{message.format(attempt=attempt, port=port)}\n\n".encode())
        process = Mock()
        process.poll.return_value = code
        process.wait.return_value = code or 0
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    if second is None:
        with _pd_reference([], identity) as proxy:
            assert str(proxy) == launches[1]
    else:
        with (
            pytest.raises(AssertionError, match=f"PD reference exited {second}"),
            _pd_reference([], identity),
        ):
            pytest.fail("second collision reached collection")
        assert not identity.exists()
    assert len(launches) == 2
    for attempt, port in enumerate(launches, 1):
        log = tmp_path / f"base-pd-launch-{attempt}.log"
        assert log.is_file()
        if attempt == 1 or second is not None:
            assert port in log.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("code", "message", "published"),
    [
        (86, _PD_BIND_LOG, None),
        (1, _PD_BIND_LOG, None),
        (73, _PD_BIND_LOG + " other", None),
        (73, _PD_BIND_LOG, "before-poll"),
        (73, _PD_BIND_LOG, "during-poll"),
        (73, _PD_BIND_LOG, "during-wait"),
        (86, _PD_PREFLIGHT_LOG, None),
        (73, _PD_PREFLIGHT_LOG, None),
        (1, _PD_PREFLIGHT_LOG + " other", None),
        (1, _PD_PREFLIGHT_LOG + "\nRuntimeError: unrelated", None),
        (1, _PD_PREFLIGHT_LOG.replace("{port}", "1"), None),
        (1, _PD_PREFLIGHT_LOG.removeprefix("RuntimeError: "), None),
        (1, _PD_PREFLIGHT_LOG, "before-poll"),
        (1, _PD_PREFLIGHT_LOG, "during-poll"),
        (1, _PD_PREFLIGHT_LOG, "during-wait"),
    ],
)
def test_pd_reference_does_not_retry_other_exits(tmp_path, monkeypatch, code, message, published):
    identity = tmp_path / "identity.json"
    process = Mock()

    def poll():
        if published == "during-poll":
            identity.touch()
        return code

    def launch(argv, *, stdout, **kwargs):
        if published == "before-poll":
            identity.touch()
        port = argv[argv.index("--proxy-port") + 1]
        stdout.write((message.format(attempt=1, port=port) + "\n").encode())
        process.poll.side_effect = poll
        if published == "during-wait":
            process.wait.side_effect = lambda timeout: identity.touch()
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    with (
        pytest.raises(AssertionError, match=f"PD reference exited {code}"),
        _pd_reference([], identity),
    ):
        pytest.fail("failed launch reached collection")
    process.poll.assert_called_once()
    process.wait.assert_called_once()


@pytest.mark.parametrize("collection_failed", [False, True])
@pytest.mark.parametrize(
    ("fault", "error", "message"),
    [
        ("exit86", AssertionError, "exited 86: 1P1D cleanup failed"),
        ("terminate", PermissionError, "termination denied"),
        ("timeout", subprocess.TimeoutExpired, "timed out"),
    ],
)
def test_pd_reference_cleanup_failure_after_identity(
    tmp_path, monkeypatch, capsys, collection_failed, fault, error, message,
):
    identity = tmp_path / "identity.json"
    process = Mock()
    process.poll.return_value = None
    process.wait.return_value = 86 if fault == "exit86" else 0
    if fault == "terminate":
        process.terminate.side_effect = PermissionError(message)
    if fault == "timeout":
        process.wait.side_effect = [subprocess.TimeoutExpired("pd-reference", 75), -9]

    def launch(argv, *, stdout, **kwargs):
        identity.touch()
        stdout.write(b"1P1D cleanup failed\n")
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    failure = RuntimeError("collection failed")
    with (
        pytest.raises(RuntimeError if collection_failed else error) as caught,
        _pd_reference([], identity),
    ):
        if collection_failed:
            raise failure
    if collection_failed:
        assert caught.value is failure
        assert message in "\n".join(getattr(failure, "__notes__", ())) + capsys.readouterr().err
    else:
        assert message in str(caught.value)
    expected = [call.poll(), call.terminate(), call.wait(timeout=75)]
    if fault == "timeout":
        expected.extend([call.poll(), call.kill(), call.wait(timeout=5)])
    assert process.method_calls == expected


@pytest.mark.skipif(os.name != "posix", reason="POSIX PD launcher and bind semantics")
@pytest.mark.parametrize("persistent", [False, True], ids=["once", "persistent"])
def test_pd_reference_proxy_bind_collision(tmp_path, monkeypatch, persistent):
    ports = tmp_path / "proxy-ports"
    # Occupy the port inside the reference proxy, after the launcher's preflight.
    inject = f"""
import socket
with open({str(ports)!r}, "a") as log:
    if not log.tell() or {persistent!r}:
        held = socket.socket()
        held.bind((host, port))
        held.listen(1)
    print(port, file=log)
"""
    anchor = "class ReusableServer("
    proxy = _FAKE_PD_PROXY.replace(anchor, inject + anchor, 1)
    files = {"examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py": proxy}
    if persistent:
        with pytest.raises(AssertionError, match="PD proxy EADDRINUSE attempt=2"):
            _build_pd_fixture(tmp_path, monkeypatch, extra_repo_files=files)
        assert not (tmp_path / "base-pd-identity.json").exists()
    else:
        fx = _build_pd_fixture(tmp_path, monkeypatch, extra_repo_files=files)
        assert fx["base_ident"].is_file()
    first, second = ports.read_text(encoding="utf-8").splitlines()
    assert first != second


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group semantics")
def test_ttft_launcher_posix_process_group_reaps_stubborn_grandchild(tmp_path, monkeypatch):
    model, manifest = _make_local_model(tmp_path)
    task_dir = _stage_task_copy(TTFT_TASK_DIR, tmp_path / "task-pg", manifest)
    repo = tmp_path / "repo-pg"
    commit = _init_git_repo(repo, {"vllm_ascend/__init__.py": ""})
    prepared = tmp_path / "prepared-pg"
    subprocess.run(
        [
            sys.executable,
            str(task_dir / "benchmark.py"),
            "prepare",
            "--output-dir",
            str(prepared),
            "--profile",
            "a2",
            "--image-digest",
            TEST_IMAGE_DIGEST,
            "--baseline-vllm-ascend-commit",
            commit,
            "--concurrency",
            "1",
            "--warmups",
            "1",
            "--tokenizer-mode",
            "whitespace",
            "--min-improvement-pct",
            "5",
            "--max-tpot-regression-pct",
            "5",
            "--min-needle-recall",
            "1.0",
        ],
        check=True,
        timeout=30,
    )

    grandchild_pid_file = tmp_path / "grandchild.pid"
    stubborn_vllm = f"""
import json, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
host = args[args.index("--host") + 1]
model_name = args[args.index("--served-model-name") + 1]
max_len = int(args[args.index("--max-model-len") + 1])

gc = subprocess.Popen(
    [sys.executable, "-c",
     "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"]
)
with open({str(grandchild_pid_file)!r}, "w", encoding="utf-8") as fh:
    fh.write(str(gc.pid))

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({{
            "object": "list",
            "data": [{{"id": model_name, "object": "model", "max_model_len": max_len}}],
        }}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, fmt, *a):
        return

srv = ThreadingHTTPServer((host, port), H)
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
srv.serve_forever(poll_interval=0.02)
"""
    bin_dir = tmp_path / "bin-pg"
    _install_fake_vllm(bin_dir, stubborn_vllm)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "6,7")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    port = _free_port()
    ident_path = tmp_path / "pg-ident.json"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(prepared / "baseline.py"),
            "--model-path",
            str(model),
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "--profile",
            "a2",
            "--vllm-ascend-dir",
            str(repo),
            "--image-digest",
            TEST_IMAGE_DIGEST,
            "--identity-output",
            str(ident_path),
            "--verify-assets",
            "full",
            "--ready-timeout-seconds",
            "20",
        ]
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ident_path.is_file() and time.monotonic() < deadline:
            assert proc.poll() is None
            time.sleep(0.05)
        assert ident_path.is_file() and grandchild_pid_file.is_file()
        gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
        os.kill(gc_pid, 0)
        proc.terminate()
        proc.wait(timeout=25)
        with pytest.raises(ProcessLookupError):
            os.kill(gc_pid, 0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group semantics")
def test_ttft_terminate_and_reap_raises_when_pgroup_unconfirmed(monkeypatch):
    ttft_launcher = load_task_module("qwen4-35b-ttft-npu", "baseline")

    class FakeProc:
        pid = os.getpgrp() + 99999

        def poll(self):
            return 0

        def kill(self):
            return None

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(ttft_launcher, "_pgroup_exists", lambda _pgid: True)
    monkeypatch.setattr(ttft_launcher, "_signal_process_tree", lambda _proc, _sig: None)
    with pytest.raises(RuntimeError, match="Failed to confirm cleanup"):
        ttft_launcher._terminate_and_reap(FakeProc(), timeout=0.05, kill_timeout=0.05)


def test_ttft_iterative_static_rejections_and_tamper_guards(tmp_path, monkeypatch):
    fx = _build_ttft_fixture(tmp_path, monkeypatch)
    mod = runpy.run_path(str(fx["task_dir"] / "optimization.py"))
    eval_args = [
        "--prepared",
        str(fx["prepared"]),
        "--repo",
        str(fx["repo"]),
        "--model-path",
        str(fx["model"]),
        "--reference-trial",
        str(fx["base_trial"]),
        "--reference-identity",
        str(fx["base_ident"]),
    ]
    settings = mod["validate_arguments"](eval_args)

    with pytest.raises(ValueError, match="max-model-len"):
        mod["validate_arguments"]([*eval_args, "--max-model-len", "131072"])

    outside_patch = _make_patch_from_repo(fx["repo"], fx["commit"], {"README.md": "edited\n"})
    pyc_patch = _make_patch_from_repo(
        fx["repo"], fx["commit"], {"vllm_ascend/bad.pyc": "binary\n"}
    )
    syntax_patch = _make_patch_from_repo(
        fx["repo"], fx["commit"], {"vllm_ascend/tune.py": "def broken(:\n"}
    )
    unapplicable_patch = (
        "diff --git a/vllm_ascend/tune.py b/vllm_ascend/tune.py\n"
        "--- a/vllm_ascend/tune.py\n"
        "+++ b/vllm_ascend/tune.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-DOES_NOT_EXIST = 1\n"
        "+DOES_NOT_EXIST = 2\n"
    )
    symlink_patch = (
        "diff --git a/vllm_ascend/link.py b/vllm_ascend/link.py\n"
        "new file mode 120000\n"
        "--- /dev/null\n"
        "+++ b/vllm_ascend/link.py\n"
        "@@ -0,0 +1 @@\n"
        "+../README.md\n"
        "\\ No newline at end of file\n"
    )

    cases = [
        ("print('SHOULD_NOT_RUN')", "invalid_patch_encoding"),
        ("'not a diff'", "invalid_patch_encoding"),
        (repr(outside_patch), "patch_scope_violation"),
        (repr(pyc_patch), "patch_scope_violation"),
        (repr(symlink_patch), "patch_scope_violation"),
        (repr(unapplicable_patch), "patch_apply_failed"),
        (repr(syntax_patch), "patch_syntax_error"),
    ]
    for idx, (source, expected_reason) in enumerate(cases):
        attempt = tmp_path / f"reject-{idx}"
        attempt.mkdir()
        candidate = attempt / "candidate.py"
        candidate.write_text(source, encoding="utf-8")
        out = attempt / "measurement"
        argv = mod["arguments"](candidate, out, settings)
        proc = subprocess.run(
            [sys.executable, str(fx["task_dir"] / "benchmark.py"), *argv],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 2, (expected_reason, proc.stdout, proc.stderr)
        assert "SHOULD_NOT_RUN" not in proc.stdout
        assessment = run_task_protocol(
            fx["task_dir"],
            _sha256(fx["task_dir"] / "optimization.py"),
            "assess",
            directory=attempt,
            settings=settings,
            execution={"status": "failed", "returncode": 2},
        )
        assert assessment["status"] == "candidate_failure"
        assert assessment["reason"] == expected_reason
        assert assessment["score"] is None
        assert assessment["eligible"] is False

    valid_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {
            "vllm_ascend/tune.py": (
                "PREFILL_DELAY_S = 0.03\nCHUNK_DELAY_S = 0.005\nCORRUPT_NEEDLE = False\n"
            )
        },
    )
    tamper_dir = tmp_path / "tamper-valid"
    tamper_dir.mkdir()
    cand = tamper_dir / "candidate.py"
    cand.write_text(repr(valid_patch), encoding="utf-8")
    out = tamper_dir / "measurement"
    proc = subprocess.run(
        [
            sys.executable,
            str(fx["task_dir"] / "benchmark.py"),
            *mod["arguments"](cand, out, settings),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    ok = run_task_protocol(
        fx["task_dir"],
        _sha256(fx["task_dir"] / "optimization.py"),
        "assess",
        directory=tamper_dir,
        settings=settings,
        execution={"status": "completed", "returncode": 0},
    )
    assert ok["status"] == "completed" and ok["verdict"] == "PASS" and ok["eligible"] is True

    result_data = json.loads((out / "result.json").read_bytes())
    _write_json(out / "result.json", {**result_data, "speedup": 99.0})
    with pytest.raises(ValueError, match="mismatch"):
        mod["assess"](tamper_dir, settings, {"status": "completed", "returncode": 0})
    _write_json(out / "result.json", result_data)

    receipt_data = json.loads((out / "checkout-receipt.json").read_bytes())
    _write_json(out / "checkout-receipt.json", {**receipt_data, "tree": "0" * 40})
    with pytest.raises(ValueError, match="Checkout receipt"):
        mod["assess"](tamper_dir, settings, {"status": "completed", "returncode": 0})
    _write_json(out / "checkout-receipt.json", receipt_data)

    orig_base = (out / "baseline" / "result.json").read_bytes()
    (out / "baseline" / "result.json").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="Baseline reference changed"):
        mod["assess"](tamper_dir, settings, {"status": "completed", "returncode": 0})
    (out / "baseline" / "result.json").write_bytes(orig_base)

    orig_cand_id = (out / "candidate-identity.json").read_bytes()
    shutil.copyfile(out / "baseline-identity.json", out / "candidate-identity.json")
    with pytest.raises(ValueError, match="cannot be reused"):
        mod["assess"](tamper_dir, settings, {"status": "completed", "returncode": 0})
    (out / "candidate-identity.json").write_bytes(orig_cand_id)

    # A matching digest plus a plausible diagnostic is insufficient: the logged
    # fault must resolve to a line added by the submitted patch.
    fake = tmp_path / "unrelated-error"
    measurement = fake / "measurement"
    shutil.copytree(out, measurement)
    shutil.copyfile(cand, fake / "candidate.py")
    (measurement / "checkout-receipt.json").unlink()
    log = measurement / "server.log"
    log.write_text('File "vllm_ascend/other.py", line 1\nKeyError: missing\n')
    _write_json(measurement / "result.json", {
        "log": "server.log", "diagnostic": "KeyError at vllm_ascend/tune.py:1",
        "patch_sha256": _sha256(measurement / "engine.patch"), "log_sha256": _sha256(log),
    })
    frozen = tmp_path / "frozen"
    plan = prepare_task_protocol(
        fx["task_dir"], frozen, eval_args,
        shared_resources=registry.protocol_resources(TTFT_TASK_DIR.name),
    )
    with pytest.raises(ValueError, match="Invalid candidate failure evidence"):
        run_task_protocol(
            frozen, plan["frozen_files"]["optimization.py"], "assess",
            directory=fake, settings=settings, execution={"status": "failed", "returncode": 3},
        )

    forged_fail = tmp_path / "forged-fail"
    forged_fail.mkdir()
    (forged_fail / "candidate.py").write_text(repr(valid_patch), encoding="utf-8")
    _write_json(
        forged_fail / "measurement" / "result.json",
        mod["candidate_failure_result"](forged_fail / "candidate.py", "invalid_patch_encoding"),
    )
    with pytest.raises(ValueError, match="disagrees with reproduced"):
        mod["assess"](forged_fail, settings, {"status": "failed", "returncode": 2})

    orig_policy = (fx["prepared"] / "policy.json").read_bytes()
    (fx["prepared"] / "policy.json").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="Prepared task files changed"):
        mod["assess"](tamper_dir, settings, {"status": "completed", "returncode": 0})
    (fx["prepared"] / "policy.json").write_bytes(orig_policy)


def test_ttft_request_timeout_ignores_handled_startup_error(tmp_path, monkeypatch):
    fx = _build_ttft_fixture(tmp_path, monkeypatch)
    patch = _make_patch_from_repo(
        fx["repo"], fx["commit"],
        {"vllm_ascend/tune.py": (
            "import traceback\n"
            "try:\n"
            "    object().optional_backend\n"
            "except AttributeError:\n"
            "    traceback.print_exc()\n"
            "class Delay:\n"
            "    def __float__(self):\n"
            "        raise RuntimeError('HCCL operation timed out')\n"
            "PREFILL_DELAY_S = Delay()\n"
        )},
    )
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(patch), encoding="utf-8")
    output = tmp_path / "measurement"
    bench = runpy.run_path(str(fx["task_dir"] / "benchmark.py"))
    with pytest.raises(RuntimeError, match="candidate collection failed: request_failure"):
        bench["main"]([
            "evaluate", "--candidate", str(candidate), "--output-dir", str(output),
            "--prepared", str(fx["prepared"]), "--repo", str(fx["repo"]),
            "--model-path", str(fx["model"]), "--reference-trial", str(fx["base_trial"]),
            "--reference-identity", str(fx["base_ident"]),
        ])
    log = (output / "server.log").read_text(encoding="utf-8")
    assert "AttributeError:" in log and "RuntimeError: HCCL operation timed out" in log
    trial = json.loads((output / "candidate/result.json").read_bytes())
    assert trial["status"] == "request_failure"
    assert not (output / "result.json").exists()


def _wait_ttft_round(session, capsys):
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "submitted" and receipt["snapshot_committed"]
    assert cli_main(["session", "wait", "--session", str(session),
                     "--attempt", receipt["attempt_id"], "--until", "settled"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["authoritative"] and result["reached"] == "settled"
    return result


def _start_ttft_session(tmp_path, monkeypatch, capsys, fx, rounds):
    real_resources = registry.task_resources
    monkeypatch.setattr(
        registry,
        "task_resources",
        lambda name: fx["task_dir"] if name == "qwen4-35b-ttft-npu" else real_resources(name),
    )

    session = tmp_path / "session-ttft"
    eval_args = shlex.join(
        [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
        ]
    )
    assert (
        cli_main(
            [
                "session",
                "start",
                "benchmark",
                "qwen4-35b-ttft-npu",
                "--session",
                str(session),
                "--rounds",
                str(rounds),
                "--max-minutes",
                "10",
                "--evaluation-timeout-seconds",
                "60",
                "--condition",
                "software-control",
                "--knowledge",
                "off",
                "--python",
                sys.executable,
                "--evaluation-args",
                eval_args,
            ]
        )
        == 0
    )
    started = json.loads(capsys.readouterr().out)
    assert started["next_action"] == "record_bottleneck_diagnosis"

    assert cli_main(diagnosis_args(session, "session")) == 0
    capsys.readouterr()
    return session


_GDN_PATH = "vllm_ascend/attention/gdn.py"
_DEVICE_PATH = "vllm_ascend/device/device_op.py"
_UNION_PATH = "vllm_ascend/models/qwen4_exp/gbsa_union.py"
_OPERATOR_FILES = {
    _GDN_PATH: """from vllm_ascend.device.device_op import fla_gdn_prefill
def _forward_core(length):
    return fla_gdn_prefill(length)
def prefill():
    return _forward_core(4094)
""",
    _DEVICE_PATH: """from fake_runtime.fla_npu.ops.ascendc import wrapper as fused_fwd
def fla_gdn_prefill(length):
    return fused_fwd(
        length,
        use_exp2=False,
    )
""",
    "fake_runtime/fla_npu/ops/ascendc/__init__.py": """
from ._stable import npu_chunk_gated_delta_rule_fwd
def wrapper(*args, **kwargs):
    return npu_chunk_gated_delta_rule_fwd(*args, **kwargs)
""",
    "fake_runtime/fla_npu/ops/ascendc/_stable.py": """
from fake_runtime.torch._ops import op
def npu_chunk_gated_delta_rule_fwd(length, use_exp2):
    return op(length=length, use_exp2=use_exp2)
""",
    _UNION_PATH: """from vllm_ascend.ops import gbsa
def _run_union_gbsa():
    common = dict(
        mask_mode=3,
        softmax_precision=0,
    )
    return gbsa.generic_block_sparse_attention_metadata(**common)
""",
    "vllm_ascend/ops/gbsa.py": """from fake_runtime.torch._ops import op
def generic_block_sparse_attention_metadata(**kw):
    return op(**kw)
""",
    "fake_runtime/torch/_ops.py": """
def op(length=4094, use_exp2=False, mask_mode=0, softmax_precision=0):
    gdn = "fla_npu(stable): aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize failed: 161002. "
    if length != 4094:
        raise RuntimeError(gdn + "Invalid_Argument(EZ0027): Parameters cuSeqlens[0],cuSeqlens[last]"
                           " of aclnnChunkGatedDeltaRuleFwd have incorrect values 0,4095. "
                           "Reason: cuSeqlens must start at 0 and end at T=4094.")
    if use_exp2:
        raise RuntimeError(gdn + "Invalid_Argument(EZ0026): Parameter useExp2 of "
                           "aclnnChunkGatedDeltaRuleFwd has incorrect value true. "
                           "Reason: DAV_2201 ChunkFwdO does not support useExp2.")
    if mask_mode == 3 and softmax_precision == 1:
        raise RuntimeError("call aclnnGenericBlockSparseAttentionMetadata failed, detail: "
                           "AclNN_Parameter_Error(EZ1001): Union mode (maskType=3) "
                           "only supports softmaxPrecision=0, but got 1.")
    return 0.05
""",
}


def test_ttft_operator_failure_requires_matching_worker_phase_and_edit(tmp_path):
    protocol = runpy.run_path(str(TTFT_TASK_DIR / "optimization.py"))
    repo = tmp_path / "repo"
    commit = _init_git_repo(repo, _OPERATOR_FILES)
    log = tmp_path / "server.log"
    patch = tmp_path / "engine.patch"
    worker = "(Worker_TP0 pid=1) ERROR "
    frames = [
        "Traceback (most recent call last):",
        f'  File "{repo / _UNION_PATH}", line 7, in _run_union_gbsa',
        '  File "pkg/vllm_ascend/ops/gbsa.py", line 3, in generic_block_sparse_attention_metadata',
        '  File "pkg/torch/_ops.py", line 2, in __call__',
        "RuntimeError: call aclnnGenericBlockSparseAttentionMetadata failed, detail: "
        "AclNN_Parameter_Error(EZ1001): Union mode (maskType=3) only supports "
        "softmaxPrecision=0, but got 1.",
    ]
    trace = "".join(worker + line + "\n" for line in frames)
    original = _OPERATOR_FILES[_UNION_PATH]
    changed = original.replace("softmax_precision=0", "softmax_precision=1")
    patch.write_text(_make_patch_from_repo(repo, commit, {_UNION_PATH: changed}))

    def replay(text, offset=0):
        log.write_bytes(text.encode())
        return protocol["service_failure"](tmp_path, repo, commit, offset)

    rejection = replay(trace)
    assert rejection["diagnostic"] == f"RuntimeError (softmax_precision) at {_UNION_PATH}:5"
    assert rejection["log_sha256"] == _sha256(log) and rejection["patch_sha256"] == _sha256(patch)
    native = "ERROR HCCL operation timed out; connection lost\n"
    assert replay(native + trace) is None
    assert replay(trace + native) is None
    assert replay(native + trace, len(native.encode()))["diagnostic"] == rejection["diagnostic"]
    config = "INFO HCCL timeout configured\nERROR plugin configuration: HCCL timeout=30\n"
    assert replay(config + trace)["diagnostic"] == rejection["diagnostic"]
    assert replay(trace.replace(worker, "(Worker_TP1 pid=2) ERROR ", 2)) is None
    assert replay(trace + "connection lost\n", len(trace.encode())) is None
    assert replay(trace.replace("RuntimeError:", "Traceback (most recent call last):\n"
                                + worker + "RuntimeError:")) is None
    for error in ("RuntimeError: HCCL operation timed out", "OutOfMemoryError: NPU exhausted",
                  "RuntimeError: device unavailable", "OSError: no space left on device"):
        assert replay(trace + worker + error + "\n") is None
    # An edit to the same keyword in a different function is not the failing call.
    unrelated = original + "\ndef other():\n    common = dict(softmax_precision=1)\n"
    patch.write_text(_make_patch_from_repo(repo, commit, {_UNION_PATH: unrelated}))
    assert replay(trace) is None


def test_ttft_operator_rejections_spend_one_round_and_preserve_session(
    tmp_path, monkeypatch, capsys,
):
    fx = _build_ttft_fixture(tmp_path, monkeypatch, extra_repo_files=_OPERATOR_FILES)
    session = _start_ttft_session(tmp_path, monkeypatch, capsys, fx, 5)
    candidate = session / "work/candidate.py"

    def submit(source, **edits):
        patch = _make_patch_from_repo(
            fx["repo"], fx["commit"], {"vllm_ascend/tune.py": source, **edits},
        )
        candidate.write_text(repr(patch), encoding="utf-8")
        assert cli_main([
            "session", "round", "--session", str(session), "--candidate", str(candidate),
            "--hypothesis", "Change the prefill operator inputs",
        ]) == 0
        return _wait_ttft_round(session, capsys)

    best = submit("PREFILL_DELAY_S = 0.04\nCHUNK_DELAY_S = 0.005\n")["best"]
    assert best["kind"] == "candidate"
    for step, (path, before, after, parameter) in enumerate([
        (_GDN_PATH, "_forward_core(4094)", "_forward_core(4095)", "cuSeqlens"),
        (_DEVICE_PATH, "use_exp2=False", "use_exp2=True", "use_exp2"),
        (_UNION_PATH, "softmax_precision=0", "softmax_precision=1", "softmax_precision"),
    ], start=2):
        entry = ("models.qwen4_exp.gbsa_union import _run_union_gbsa"
                 if path == _UNION_PATH else "attention.gdn import prefill")
        source = (
            f"from vllm_ascend.{entry} as run\n"
            "class Delay:\n"
            "    def __float__(self):\n"
            "        return run()\n"
            "PREFILL_DELAY_S = Delay()\n"
        )
        status = submit(source, **{path: _OPERATOR_FILES[path].replace(before, after)})
        assert status["state"] == "active" and status["completed_rounds"] == step
        assert status["best"] == best
        result = status["latest_observation"]["assessment"]
        assert result["status"] == "candidate_failure" and result["verdict"] == "FAIL"
        assert result["reason"] == "candidate_code_error"
        assert result["score"] is None and not result["eligible"]
        assert result["diagnostic"].startswith(f"RuntimeError ({parameter}) at {path}:")

        # Replay the same stack against a baseline that already has this input.
        # A comment or whitespace-only edit on the precise line cannot explain it.
        record = json.loads((session / "state.json").read_bytes())["rounds"][-1]
        log = session / record["path"] / "measurement/server.log"
        control = tmp_path / f"unchanged-{step}"
        repo = control / "repo"
        original = _OPERATOR_FILES[path].replace(before, after)
        commit = _init_git_repo(repo, {path: original})
        cosmetic = original.replace(after, after.replace("=", " = ")) if "=" in after else (
            original.replace(after, after + "  # unchanged")
        )
        patch = _make_patch_from_repo(repo, commit, {path: cosmetic})
        (control / "engine.patch").write_text(patch)
        shutil.copyfile(log, control / "server.log")
        protocol = runpy.run_path(str(TTFT_TASK_DIR / "optimization.py"))
        assert protocol["service_failure"](control, repo, commit, 0) is None

    status = submit("PREFILL_DELAY_S = 0.09\nCHUNK_DELAY_S = 0.005\n")
    assert status["completed_rounds"] == status["round_limit"] == 5
    assert status["best"] == best and status["can_finalize"]
    assert cli_main(["session", "final", "--session", str(session)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "completed"
    state = json.loads((session / "state.json").read_bytes())
    assert len(state["rounds"]) == 5
    assert state["final"]["candidate_sha256"] == best["sha256"]


@pytest.mark.parametrize("startup_error", [
    None, "AttributeError", "ModuleNotFoundError", "KeyError", "ZeroDivisionError",
])
def test_ttft_full_managed_iterative_session_and_final(
    tmp_path, monkeypatch, capsys, startup_error,
):
    fx = _build_ttft_fixture(tmp_path, monkeypatch)
    rounds = 3 if startup_error else 4
    session = _start_ttft_session(tmp_path, monkeypatch, capsys, fx, rounds)

    broken_source = {
        "AttributeError": "PREFILL_DELAY_S = object().missing\n",
        "ModuleNotFoundError": "import missing_candidate_backend\n",
        "KeyError": 'PREFILL_DELAY_S = {}["key"]\n',
        "ZeroDivisionError": "PREFILL_DELAY_S = 1 / 0\n",
    }
    r1_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {
            "vllm_ascend/tune.py": (
                broken_source[startup_error] if startup_error else
                "PREFILL_DELAY_S = 0.02\nCHUNK_DELAY_S = 0.005\nCORRUPT_NEEDLE = True\n"
            )
        },
    )
    (session / "work/candidate.py").write_text(repr(r1_patch), encoding="utf-8")
    assert (
        cli_main(
            [
                "session",
                "round",
                "--session",
                str(session),
                "--candidate",
                str(session / "work/candidate.py"),
                "--hypothesis",
                "Aggressive prefill shortcut (expected quality failure)",
            ]
        )
        == 0
    )
    r1_status = _wait_ttft_round(session, capsys)
    assert r1_status["state"] == "active"
    assert r1_status["best"]["kind"] == "baseline"
    if startup_error:
        assessment = r1_status["latest_observation"]["assessment"]
        assert assessment["reason"] == "candidate_code_error"
        assert assessment["diagnostic"] == f"{startup_error} at vllm_ascend/tune.py:1"
        assert assessment["score"] is None and not assessment["eligible"]

    r2_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {
            "vllm_ascend/tune.py": (
                "PREFILL_DELAY_S = 0.085\nCHUNK_DELAY_S = 0.005\nCORRUPT_NEEDLE = False\n"
            )
        },
    )
    (session / "work/candidate.py").write_text(repr(r2_patch), encoding="utf-8")
    assert (
        cli_main(
            [
                "session",
                "round",
                "--session",
                str(session),
                "--candidate",
                str(session / "work/candidate.py"),
                "--hypothesis",
                "Moderate valid prefill improvement below target gate",
            ]
        )
        == 0
    )
    r2_status = _wait_ttft_round(session, capsys)
    assert r2_status["best"]["kind"] == "candidate"
    assert r2_status["best"]["score"] > 1.0

    if not startup_error:
        # The server starts successfully, then the first request reaches a broken edit.
        broken_patch = _make_patch_from_repo(
            fx["repo"], fx["commit"],
            {"vllm_ascend/tune.py": (
                "class QwenGatedDeltaNetAttention:\n"
                "    def __float__(self):\n"
                "        return self._get_gdn_decay_scale()\n"
                "PREFILL_DELAY_S = QwenGatedDeltaNetAttention()\n"
            )},
        )
        candidate = session / "work/candidate.py"
        candidate.write_text(repr(broken_patch), encoding="utf-8")
        assert cli_main([
            "session", "round", "--session", str(session), "--candidate", str(candidate),
            "--hypothesis", "Reuse the GDN decay scale during prefill",
        ]) == 0
        failed = _wait_ttft_round(session, capsys)
        assert failed["state"] == "active"
        assert failed["best"]["candidate_id"] == r2_status["best"]["candidate_id"]
        assessment = failed["latest_observation"]["assessment"]
        assert assessment["reason"] == "candidate_code_error"
        assert assessment["diagnostic"] == "AttributeError at vllm_ascend/tune.py:3"
        assert assessment["score"] is None and not assessment["eligible"]

    last_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {
            "vllm_ascend/tune.py": (
                "PREFILL_DELAY_S = 0.025\nCHUNK_DELAY_S = 0.005\nCORRUPT_NEEDLE = False\n"
            )
        },
    )
    (session / "work/candidate.py").write_text(repr(last_patch), encoding="utf-8")
    assert (
        cli_main(
            [
                "session",
                "round",
                "--session",
                str(session),
                "--candidate",
                str(session / "work/candidate.py"),
                "--hypothesis",
                "Full sparse prefill optimization meeting target gate",
            ]
        )
        == 0
    )
    last_status = _wait_ttft_round(session, capsys)
    assert last_status["best"]["candidate_id"] == f"candidate-{rounds:03d}"
    assert last_status["best"]["score"] > r2_status["best"]["score"]

    assert cli_main(["session", "final", "--session", str(session)]) == 0
    final_status = json.loads(capsys.readouterr().out)
    assert final_status["state"] == "completed"
    summary = json.loads((session / "summary.json").read_bytes())
    assert summary["optimization_speedup"] > 1.5
    state = json.loads((session / "state.json").read_bytes())
    assert state["rounds"][0]["assessment"]["status"] == "candidate_failure"
    assert state["rounds"][0]["assessment"]["reason"] == (
        "candidate_code_error" if startup_error else "quality_or_guardrail_rejected"
    )
    assert state["rounds"][1]["assessment"]["verdict"] == "FAIL"
    assert state["rounds"][1]["selection"]["outcome"] == "adopted"
    assert state["rounds"][-1]["assessment"]["verdict"] == "PASS"
    assert state["final"]["assessment"]["verdict"] == "PASS"


def test_ttft_zero_improvement_session_final_replays_baseline(tmp_path, monkeypatch, capsys):
    fx = _build_ttft_fixture(tmp_path, monkeypatch)
    real_resources = registry.task_resources
    monkeypatch.setattr(
        registry,
        "task_resources",
        lambda name: fx["task_dir"] if name == "qwen4-35b-ttft-npu" else real_resources(name),
    )

    session = tmp_path / "session-ttft-zero"
    eval_args = shlex.join(
        [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
        ]
    )
    assert (
        cli_main(
            [
                "session",
                "start",
                "benchmark",
                "qwen4-35b-ttft-npu",
                "--session",
                str(session),
                "--rounds",
                "1",
                "--max-minutes",
                "10",
                "--evaluation-timeout-seconds",
                "60",
                "--condition",
                "software-control",
                "--knowledge",
                "off",
                "--python",
                sys.executable,
                "--evaluation-args",
                eval_args,
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert cli_main(diagnosis_args(session, "session")) == 0
    capsys.readouterr()

    (session / "work/candidate.py").write_text("'not a valid git diff'", encoding="utf-8")
    assert (
        cli_main(
            [
                "session",
                "round",
                "--session",
                str(session),
                "--candidate",
                str(session / "work/candidate.py"),
                "--hypothesis",
                "Malformed candidate submission",
            ]
        )
        == 0
    )
    r1 = _wait_ttft_round(session, capsys)
    assert r1["best"]["kind"] == "baseline"

    assert cli_main(["session", "final", "--session", str(session)]) == 0
    final_status = json.loads(capsys.readouterr().out)
    assert final_status["state"] == "completed"
    state = json.loads((session / "state.json").read_bytes())
    assert state["final"]["assessment"]["status"] == "completed"
    assert state["final"]["assessment"]["reason"] == "no_change"
    assert state["final"]["assessment"]["score"] == 1.0


def test_pd_decode_iterative_static_rejections_and_tamper_guards(tmp_path, monkeypatch):
    fx = _build_pd_fixture(tmp_path, monkeypatch)
    mod = runpy.run_path(str(fx["task_dir"] / "optimization.py"))
    eval_args = [
        "--prepared",
        str(fx["prepared"]),
        "--repo",
        str(fx["repo"]),
        "--model-path",
        str(fx["model"]),
        "--reference-trial",
        str(fx["base_trial"]),
        "--reference-identity",
        str(fx["base_ident"]),
        "--local-ip",
        "127.0.0.1",
    ]
    settings = mod["validate_arguments"](eval_args)
    assert settings["proxy_workers"] == 2

    with pytest.raises(ValueError, match="pairwise distinct"):
        mod["validate_arguments"]([*eval_args, "--proxy-port", "18510", "--prefill-port", "18510"])
    with pytest.raises(ValueError, match="proxy-workers"):
        mod["validate_arguments"]([*eval_args, "--proxy-workers", "4"])
    with pytest.raises(ValueError, match="max-model-len"):
        mod["validate_arguments"]([*eval_args, "--max-model-len", "131072"])

    proxy_edit_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {
            "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py": (
                _FAKE_PD_PROXY + "\nX = 1\n"
            )
        },
    )
    syntax_patch = _make_patch_from_repo(
        fx["repo"], fx["commit"], {"vllm_ascend/decode_tuning.py": "CHUNK_DELAY_S = (\n"}
    )
    for idx, (source, expected_reason) in enumerate(
        [
            ("print('NO_EXEC')", "invalid_patch_encoding"),
            (repr(proxy_edit_patch), "patch_scope_violation"),
            (repr(syntax_patch), "patch_syntax_error"),
        ]
    ):
        attempt = tmp_path / f"pd-reject-{idx}"
        attempt.mkdir()
        cand = attempt / "candidate.py"
        cand.write_text(source, encoding="utf-8")
        out = attempt / "measurement"
        proc = subprocess.run(
            [
                sys.executable,
                str(fx["task_dir"] / "benchmark.py"),
                *mod["arguments"](cand, out, settings),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 2, (expected_reason, proc.stdout, proc.stderr)
        assert "NO_EXEC" not in proc.stdout
        assessment = run_task_protocol(
            fx["task_dir"],
            _sha256(fx["task_dir"] / "optimization.py"),
            "assess",
            directory=attempt,
            settings=settings,
            execution={"status": "failed", "returncode": 2},
        )
        assert assessment["status"] == "candidate_failure"
        assert assessment["reason"] == expected_reason
        assert assessment["score"] is None
        assert assessment["eligible"] is False


@pytest.mark.parametrize(
    ("ttft_ms", "tpot_ms", "span_s", "reason"),
    [
        (115.0, 13.8, 0.45, "target_reached"),
        (115.0, 13.8, 0.55, "target_not_reached"),
        (115.000001, 13.8, 0.45, "quality_or_guardrail_rejected"),
        (115.0, 13.800001, 0.45, "quality_or_guardrail_rejected"),
    ],
)
def test_pd_latency_boundary_survives_isolated_replay(
    tmp_path, monkeypatch, ttft_ms, tpot_ms, span_s, reason
):
    fx = _build_pd_fixture(tmp_path, monkeypatch, max_latency_regression_pct=15)
    _set_trial_timings(fx["base_trial"], ttft_ms=100, tpot_ms=12, decode_span_s=0.6)
    task = fx["task_dir"]
    protocol = runpy.run_path(str(task / "optimization.py"))
    settings = protocol["validate_arguments"](
        [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
            "--local-ip",
            "127.0.0.1",
        ]
    )
    patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {"vllm_ascend/decode_tuning.py": "CHUNK_DELAY_S = 0.03\n"},
    )
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(patch), encoding="utf-8")
    measurement = tmp_path / "measurement"
    benchmark = load_task_module("qwen4-35b-pd-decode-npu", "benchmark")
    collect = benchmark.collect

    def collect_at_boundary(prepared, output, **kwargs):
        # Keep the launch, identities, counters and cleanup from the loopback
        # stack. Set deterministic timestamps before evaluate calls assess.
        collected = collect(prepared, output, **kwargs)
        _set_trial_timings(output, ttft_ms=ttft_ms, tpot_ms=tpot_ms, decode_span_s=span_s)
        return collected

    monkeypatch.setattr(benchmark, "collect", collect_at_boundary)
    rc, recorded = benchmark.evaluate(
        candidate=candidate,
        output=measurement,
        prepared=fx["prepared"],
        repo=fx["repo"],
        model_path=fx["model"],
        reference_trial=fx["base_trial"],
        reference_identity=fx["base_ident"],
        ready_timeout_seconds=30,
        collect_timeout_seconds=30,
    )
    assert rc == 0
    quality_ok = reason != "quality_or_guardrail_rejected"
    assert recorded["quality_passed"] is quality_ok
    assert recorded["target_met"] is (reason == "target_reached")
    assert recorded["raw_speedup"] == pytest.approx(0.6 / span_s)

    replay = run_task_protocol(
        task,
        _sha256(task / "optimization.py"),
        "assess",
        directory=tmp_path,
        settings=settings,
        execution={"status": "completed", "returncode": rc},
    )
    assert replay["reason"] == reason
    assert replay["status"] == ("completed" if quality_ok else "candidate_failure")
    assert replay["eligible"] is quality_ok
    assert replay["score"] == (recorded["speedup"] if quality_ok else None)
    assert replay["assess_reasons"] == recorded["assess_reasons"]
    assert replay["evidence_files"]["measurement/result.json"] == _sha256(
        measurement / "result.json"
    )


@pytest.mark.parametrize("variant", ["ttft", "pd-decode"])
def test_aggregate_speedup_replay(tmp_path, monkeypatch, variant):
    is_pd = variant == "pd-decode"
    build = _build_pd_fixture if is_pd else _build_ttft_fixture
    fx = build(tmp_path, monkeypatch)
    task = f"qwen4-35b-{variant}-npu"
    protocol = runpy.run_path(str(fx["task_dir"] / "optimization.py"))
    benchmark = load_task_module(task, "benchmark")
    set_timings = _set_trial_timings if is_pd else _set_ttft_timings
    reference = {"ttft_ms": 100, "tpot_ms": 12, **({"decode_span_s": 0.6} if is_pd else {})}
    faster = {**reference, **({"decode_span_s": 0.3} if is_pd else {"ttft_ms": 50})}
    set_timings(fx["base_trial"], **reference)
    args = [
        "--prepared", str(fx["prepared"]), "--repo", str(fx["repo"]),
        "--model-path", str(fx["model"]), "--reference-trial", str(fx["base_trial"]),
        "--reference-identity", str(fx["base_ident"]),
    ]
    if is_pd:
        args.extend(["--local-ip", "127.0.0.1"])
    settings = protocol["validate_arguments"](args)
    edit = (
        {"vllm_ascend/decode_tuning.py": "CHUNK_DELAY_S = 0.03\n"} if is_pd else
        {"vllm_ascend/tune.py": "PREFILL_DELAY_S = 0.04\nCHUNK_DELAY_S = 0.015\n"
                               "CORRUPT_NEEDLE = False\n"}
    )
    patch = _make_patch_from_repo(fx["repo"], fx["commit"], edit)
    collect = benchmark.collect
    execution = {"status": "completed", "returncode": 0}

    def capture(name, candidate_patch, timings):
        attempt = tmp_path / name
        attempt.mkdir()
        candidate = attempt / "candidate.py"
        candidate.write_text(repr(candidate_patch), encoding="utf-8")

        def collect_with_timings(prepared, output, **kwargs):
            collected = collect(prepared, output, **kwargs)
            set_timings(output, **timings)
            return collected

        with monkeypatch.context() as mp:
            mp.setattr(benchmark, "collect", collect_with_timings)
            rc, recorded = benchmark.evaluate(
                candidate=candidate, output=attempt / "measurement", prepared=fx["prepared"],
                repo=fx["repo"], model_path=fx["model"], reference_trial=fx["base_trial"],
                reference_identity=fx["base_ident"], ready_timeout_seconds=30,
                collect_timeout_seconds=30,
            )
        assert rc == 0 and recorded["quality_passed"], recorded
        return attempt, recorded

    def assess(attempt):
        return protocol["assess"](attempt, settings, execution)

    def assess_with_exp(attempt, value):
        with monkeypatch.context() as mp:
            mp.setattr(math, "exp", lambda _: value)
            return assess(attempt)

    def write_result(attempt, result):
        _write_json(attempt / "measurement/result.json", result)

    attempt, recorded = capture("faster", patch, faster)
    score = recorded["raw_speedup"]
    assert score == recorded["speedup"] == 2.0
    below = math.nextafter(score, 0.0)
    above = math.nextafter(score, math.inf)
    control = assess(attempt)
    assert control["status"] == "completed" and control["score"] == score
    for value in (score * (1 + 1e-6), math.nextafter(below, 0.0)):
        with pytest.raises(ValueError, match="Evaluation result or process status mismatch"):
            assess_with_exp(attempt, value)
    for value in (math.inf, math.nan, True):
        # Bypass the strict writer to exercise malformed retained evidence.
        text = json.dumps({**recorded, "raw_speedup": value, "speedup": value})
        (attempt / "measurement/result.json").write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="Evaluation result or process status mismatch"):
            assess(attempt)
    write_result(attempt, {**recorded, "speedup": above})
    with pytest.raises(ValueError, match="Evaluation result or process status mismatch"):
        assess(attempt)
    other = {**recorded["cases"][0], "observed_speedup": above}
    write_result(attempt, {**recorded, "cases": [other, *recorded["cases"][1:]]})
    with pytest.raises(ValueError, match="Evaluation result or process status mismatch"):
        assess(attempt)
    write_result(attempt, recorded)
    receipt_path = attempt / "measurement/checkout-receipt.json"
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    _write_json(receipt_path, {**receipt, "candidate_identity_sha256": "0" * 64})
    with pytest.raises(ValueError, match="Checkout receipt does not match candidate patch"):
        assess(attempt)
    receipt_path.write_bytes(receipt_bytes)
    control = assess(attempt)
    for value in (below, above):
        assert assess_with_exp(attempt, value) == control

    tied, tied_record = capture("tie", patch, reference)
    assert tied_record["speedup"] == 1.0 and assess(tied)["eligible"] is False
    over_tie = math.nextafter(1.0, math.inf)
    with pytest.raises(ValueError, match="Evaluation result or process status mismatch"):
        assess_with_exp(tied, over_tie)
    write_result(tied, {**tied_record, "raw_speedup": over_tie, "speedup": over_tie})
    with pytest.raises(ValueError, match="Evaluation result or process status mismatch"):
        assess(tied)

    no_patch, no_patch_record = capture("no-patch", "", reference)
    assert no_patch_record["speedup"] == 1.0
    assert assess_with_exp(no_patch, over_tie)["score"] == 1.0
    write_result(no_patch, {**no_patch_record, "speedup": over_tie})
    with pytest.raises(ValueError, match="Evaluation result or process status mismatch"):
        assess(no_patch)


def test_pd_decode_full_managed_iterative_session_and_final(tmp_path, monkeypatch, capsys):
    fx = _build_pd_fixture(tmp_path, monkeypatch)
    real_resources = registry.task_resources
    monkeypatch.setattr(
        registry,
        "task_resources",
        lambda name: fx["task_dir"] if name == "qwen4-35b-pd-decode-npu" else real_resources(name),
    )

    session = tmp_path / "session-pd"
    eval_args = shlex.join(
        [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
            "--local-ip",
            "127.0.0.1",
        ]
    )
    assert (
        cli_main(
            [
                "session",
                "start",
                "benchmark",
                "qwen4-35b-pd-decode-npu",
                "--session",
                str(session),
                "--rounds",
                "2",
                "--max-minutes",
                "10",
                "--evaluation-timeout-seconds",
                "60",
                "--condition",
                "software-control",
                "--knowledge",
                "off",
                "--python",
                sys.executable,
                "--evaluation-args",
                eval_args,
            ]
        )
        == 0
    )
    started = json.loads(capsys.readouterr().out)
    assert started["next_action"] == "record_bottleneck_diagnosis"

    assert cli_main(diagnosis_args(session, "session")) == 0
    capsys.readouterr()

    proxy_edit_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {
            "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py": (
                _FAKE_PD_PROXY + "\nY = 1\n"
            )
        },
    )
    (session / "work/candidate.py").write_text(repr(proxy_edit_patch), encoding="utf-8")
    assert (
        cli_main(
            [
                "session",
                "round",
                "--session",
                str(session),
                "--candidate",
                str(session / "work/candidate.py"),
                "--hypothesis",
                "Attempt out-of-scope proxy edit",
            ]
        )
        == 0
    )
    r1 = _wait_ttft_round(session, capsys)
    assert r1["state"] == "active"
    assert r1["best"]["kind"] == "baseline"

    faster_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {"vllm_ascend/decode_tuning.py": "CHUNK_DELAY_S = 0.03\n"},
    )
    (session / "work/candidate.py").write_text(repr(faster_patch), encoding="utf-8")
    assert (
        cli_main(
            [
                "session",
                "round",
                "--session",
                str(session),
                "--candidate",
                str(session / "work/candidate.py"),
                "--hypothesis",
                "Optimize decode step kernel inside vllm_ascend",
            ]
        )
        == 0
    )
    r2 = _wait_ttft_round(session, capsys)
    assert r2["best"]["candidate_id"] == "candidate-002"
    assert r2["best"]["score"] > 1.5

    assert cli_main(["session", "final", "--session", str(session)]) == 0
    final_status = json.loads(capsys.readouterr().out)
    assert final_status["state"] == "completed"
    summary = json.loads((session / "summary.json").read_bytes())
    assert summary["optimization_speedup"] > 1.5
    state = json.loads((session / "state.json").read_bytes())
    assert state["rounds"][0]["assessment"]["reason"] == "patch_scope_violation"
    assert state["rounds"][1]["assessment"]["verdict"] == "PASS"
    assert state["final"]["assessment"]["verdict"] == "PASS"
    final_case = state["final"]["assessment"]["cases"][0]
    assert final_case["baseline"]["tpot_median_ms"] > 10.0
    assert final_case["candidate"]["tpot_median_ms"] > 1.0
    assert re.fullmatch(r"[0-9a-f]{40}", state["final"]["assessment"]["checkout_tree"])


def test_stage_gitignored_build_artifacts_preserves_prebuilt_extensions(tmp_path):
    ttft_bench = load_task_module("qwen4-35b-ttft-npu", "benchmark")
    pd_bench = load_task_module("qwen4-35b-pd-decode-npu", "benchmark")
    ttft_opt = runpy.run_path(str(TTFT_TASK_DIR / "optimization.py"))
    pd_opt = runpy.run_path(str(PD_TASK_DIR / "optimization.py"))
    repo = tmp_path / "repo-prebuilt"
    commit = _init_git_repo(
        repo,
        {
            ".gitignore": (
                "vllm_ascend/_version.py\n"
                "vllm_ascend/*.so\n"
                "vllm_ascend/_custom/\n"
                "csrc/build/\n"
                "__pycache__/\n"
            ),
            "vllm_ascend/__init__.py": "VALUE = 1\n",
        },
    )
    (repo / "vllm_ascend" / "_version.py").write_text("__version__ = '0.34.0'\n", encoding="utf-8")
    (repo / "vllm_ascend" / "libkernels.so").write_bytes(b"\x7fELFprebuilt")
    (repo / "vllm_ascend" / "_custom" / "lib").mkdir(parents=True)
    real_so = repo / "vllm_ascend" / "_custom" / "lib" / "real.so"
    real_so.write_bytes(b"so-body")
    if os.name == "posix":
        os.symlink("real.so", repo / "vllm_ascend" / "_custom" / "lib" / "alias.so")
    (repo / "vllm_ascend" / "__pycache__").mkdir()
    (repo / "vllm_ascend" / "__pycache__" / "junk.pyc").write_bytes(b"pyc")
    (repo / "csrc" / "build").mkdir(parents=True)
    (repo / "csrc" / "build" / "cmake.cache").write_text("cached\n", encoding="utf-8")

    exclude_file = repo / ".git" / "info" / "exclude"
    exclude_file.parent.mkdir(parents=True, exist_ok=True)
    exclude_file.write_text(
        "vllm_ascend/_local_only.so\nvllm_ascend/_local\\[1\\].bin\n",
        encoding="utf-8",
    )
    (repo / "vllm_ascend" / "_local_only.so").write_bytes(b"\x7fELFlocal-exclude")
    (repo / "vllm_ascend" / "_local[1].bin").write_bytes(b"\x7fELFbrackets")

    for name, bench, opt in (("ttft", ttft_bench, ttft_opt), ("pd", pd_bench, pd_opt)):
        with pytest.raises(ValueError, match="Invalid pinned commit SHA"):
            bench._checkout_and_patch(repo, "not-a-sha", b"", tmp_path / f"bad-sha-{name}")
        with pytest.raises(ValueError, match="Unsupported newline"):
            bench._escape_gitignore_literal("vllm_ascend/bad\nname.so")

        eng = tmp_path / f"staged-{name}"
        tree, status = bench._checkout_and_patch(repo, commit, b"", eng)
        staged_sha, staged_rels = bench._stage_gitignored_build_artifacts(repo, eng)
        initial_ignored = tuple(sorted(bench._discover_gitignored_build_files(eng).keys()))
        assert staged_sha == bench._hash_gitignored_build_artifacts(repo)
        assert staged_sha == opt["_hash_gitignored_build_artifacts"](repo)
        assert staged_sha == bench._hash_staged_paths(eng, staged_rels)
        assert initial_ignored == staged_rels
        assert "vllm_ascend/_local_only.so" in staged_rels
        assert "vllm_ascend/_local[1].bin" in staged_rels
        assert status == ""
        assert (eng / "vllm_ascend" / "_version.py").read_text(encoding="utf-8") == (
            "__version__ = '0.34.0'\n"
        )
        assert (eng / "vllm_ascend" / "libkernels.so").read_bytes() == b"\x7fELFprebuilt"
        assert (eng / "vllm_ascend" / "_local_only.so").read_bytes() == b"\x7fELFlocal-exclude"
        assert (eng / "vllm_ascend" / "_local[1].bin").read_bytes() == b"\x7fELFbrackets"
        assert (eng / "vllm_ascend" / "_custom" / "lib" / "real.so").is_file()
        if os.name == "posix":
            alias = eng / "vllm_ascend" / "_custom" / "lib" / "alias.so"
            assert alias.is_file() and not alias.is_symlink()
            assert alias.read_bytes() == b"so-body"
        assert not (eng / "vllm_ascend" / "__pycache__").exists()
        assert not (eng / "csrc" / "build").exists()
        post_tree = subprocess.check_output(["git", "write-tree"], cwd=eng, text=True).strip()
        assert post_tree == tree
        assert subprocess.check_output(["git", "status", "--short"], cwd=eng, text=True) == ""

        extra = eng / "vllm_ascend" / "_custom" / "lib" / "runtime_extra.so"
        extra.write_bytes(b"created-at-runtime")
        assert subprocess.check_output(["git", "status", "--short"], cwd=eng, text=True) == ""
        assert bench._hash_staged_paths(eng, staged_rels) == staged_sha
        final_ignored = tuple(sorted(bench._discover_gitignored_build_files(eng).keys()))
        assert final_ignored != initial_ignored
        assert "vllm_ascend/_custom/lib/runtime_extra.so" in final_ignored
        extra.unlink()

        (eng / "vllm_ascend" / "_local_only.so").write_bytes(b"\x7fELFmutated")
        assert bench._hash_staged_paths(eng, staged_rels) != staged_sha

    if os.name == "posix":
        outside = tmp_path / "outside-secret.so"
        outside.write_bytes(b"outside")
        escape = repo / "vllm_ascend" / "_custom" / "escape.so"
        os.symlink(str(outside), escape)
        for bench in (ttft_bench, pd_bench):
            with pytest.raises(ValueError, match="Out-of-scope symlink"):
                bench._hash_gitignored_build_artifacts(repo)
        escape.unlink()

        dangling = repo / "vllm_ascend" / "_custom" / "dangling.so"
        os.symlink("does-not-exist.so", dangling)
        for bench in (ttft_bench, pd_bench):
            with pytest.raises(ValueError, match="Dangling symlink"):
                bench._hash_gitignored_build_artifacts(repo)
        dangling.unlink()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group semantics")
def test_pgroup_exists_ignores_zombie_only_container_grandchildren(tmp_path, monkeypatch):
    ttft_base = load_task_module("qwen4-35b-ttft-npu", "baseline")
    pd_base = load_task_module("qwen4-35b-pd-decode-npu", "baseline")
    ttft_bench = load_task_module("qwen4-35b-ttft-npu", "benchmark")
    pd_bench = load_task_module("qwen4-35b-pd-decode-npu", "benchmark")

    proc_dir = tmp_path / "proc"
    (proc_dir / "7487").mkdir(parents=True)
    (proc_dir / "7487" / "stat").write_text(
        "7487 (VLLM::Worker_TP) Z 1 6914 6914 0 -1\n", encoding="utf-8"
    )
    (proc_dir / "7488").mkdir(parents=True)
    (proc_dir / "7488" / "stat").write_text(
        "7488 (VLLM::Worker_TP) X 1 6914 6914 0 -1\n", encoding="utf-8"
    )
    monkeypatch.setattr(os, "killpg", lambda _pgid, _sig: None)

    for mod in (ttft_base, pd_base, ttft_bench, pd_bench):
        assert mod._pgroup_exists(6914, proc_root=proc_dir) is False

    (proc_dir / "7489").mkdir(parents=True)
    (proc_dir / "7489" / "stat").write_text(
        "7489 (VLLM::Worker (1)) S 1 6914 6914 0 -1\n", encoding="utf-8"
    )
    for mod in (ttft_base, pd_base, ttft_bench, pd_bench):
        assert mod._pgroup_exists(6914, proc_root=proc_dir) is True


def test_candidate_file_is_never_imported_or_executed_on_rejection(tmp_path, monkeypatch):
    ttft_fx = _build_ttft_fixture(tmp_path / "ttft", monkeypatch)
    pd_fx = _build_pd_fixture(tmp_path / "pd", monkeypatch)

    for label, fx in (("ttft", ttft_fx), ("pd", pd_fx)):
        marker = tmp_path / f"executed-{label}.txt"
        cand = tmp_path / f"side-effect-{label}.py"
        cand.write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).write_text('EXECUTED')\n",
            encoding="utf-8",
        )
        out = tmp_path / f"eval-{label}"
        cmd = [
            sys.executable,
            str(fx["task_dir"] / "benchmark.py"),
            "evaluate",
            "--candidate",
            str(cand),
            "--output-dir",
            str(out),
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
        ]
        if label == "pd":
            cmd.extend(["--prefill-devices", "0,1", "--decode-devices", "2,3"])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 2
        assert not marker.exists()
        recorded = json.loads((out / "result.json").read_bytes())
        assert recorded["status"] == "candidate_failure"
        assert recorded["reason"] == "invalid_patch_encoding"

        mod = runpy.run_path(str(fx["task_dir"] / "optimization.py"))
        val_args = [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
        ]
        if label == "pd":
            val_args.extend(["--prefill-devices", "0,1", "--decode-devices", "2,3"])
        settings = mod["validate_arguments"](val_args)
        cand_dir = tmp_path / f"assess-{label}"
        cand_dir.mkdir()
        shutil.copyfile(cand, cand_dir / "candidate.py")
        shutil.copytree(out, cand_dir / "measurement")
        verdict = mod["assess"](
            cand_dir, settings, {"status": "failed", "returncode": 2}
        )
        assert verdict["status"] == "candidate_failure"
        assert verdict["reason"] == "invalid_patch_encoding"
        assert not marker.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup semantics")
def test_ttft_early_server_exit_reaps_port_holding_grandchild_and_cleanup_failure_not_promotable(
    tmp_path, monkeypatch
):
    fx = _build_ttft_fixture(tmp_path, monkeypatch)
    fixed_port = _free_port()
    grandchild_pid_file = tmp_path / "early-exit-gc.pid"

    gc_script = tmp_path / "early_exit_gc.py"
    gc_script.write_text(
        "import http.server, json, os, signal, socketserver, sys\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "host, port = sys.argv[1], int(sys.argv[2])\n"
        "model_name, pid_file = sys.argv[3], sys.argv[4]\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        body = json.dumps({'data': [{'id': model_name, 'max_model_len': 524288}]})\n"
        "        data = body.encode()\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Type', 'application/json')\n"
        "        self.send_header('Content-Length', str(len(data)))\n"
        "        self.end_headers()\n"
        "        self.wfile.write(data)\n"
        "    def log_message(self, *a):\n"
        "        pass\n"
        "class S(socketserver.ThreadingMixIn, http.server.HTTPServer):\n"
        "    allow_reuse_address = True\n"
        "Path(pid_file).write_text(str(os.getpid()), encoding='utf-8')\n"
        "S((host, port), H).serve_forever(poll_interval=0.02)\n",
        encoding="utf-8",
    )
    early_exit_vllm = (
        "import subprocess, sys, time\n"
        "args = sys.argv[1:]\n"
        "port = args[args.index('--port') + 1]\n"
        "host = args[args.index('--host') + 1]\n"
        "model_name = args[args.index('--served-model-name') + 1]\n"
        f"subprocess.Popen([sys.executable, {str(gc_script)!r}, host, port, model_name, "
        f"{str(grandchild_pid_file)!r}])\n"
        "time.sleep(0.4)\n"
        "sys.exit(0)\n"
    )
    orig_path = os.environ.get("PATH", "")
    bin_early = tmp_path / "bin-early"
    _install_fake_vllm(bin_early, early_exit_vllm)
    monkeypatch.setenv("PATH", f"{bin_early}{os.pathsep}{orig_path}")

    ident1 = tmp_path / "early-ident.json"
    p1 = subprocess.run(
        [
            sys.executable,
            str(fx["prepared"] / "baseline.py"),
            "--model-path",
            str(fx["model"]),
            "--port",
            str(fixed_port),
            "--host",
            "127.0.0.1",
            "--profile",
            "a2",
            "--vllm-ascend-dir",
            str(fx["repo"]),
            "--image-digest",
            TEST_IMAGE_DIGEST,
            "--identity-output",
            str(ident1),
            "--verify-assets",
            "full",
            "--ready-timeout-seconds",
            "10",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p1.returncode != 0
    gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(gc_pid, 0)

    monkeypatch.setenv("PATH", orig_path)
    fast_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {"vllm_ascend/prefill_tuning.py": "PREFILL_DELAY_S = 0.030\n"},
    )
    cand = tmp_path / "reuse-port-candidate.py"
    cand.write_text(repr(fast_patch), encoding="utf-8")
    out_reuse = tmp_path / "eval-reuse-port"
    reuse = subprocess.run(
        [
            sys.executable,
            str(fx["task_dir"] / "benchmark.py"),
            "evaluate",
            "--candidate",
            str(cand),
            "--output-dir",
            str(out_reuse),
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
            "--port",
            str(fixed_port),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert reuse.returncode == 0, reuse.stderr
    receipt = json.loads((out_reuse / "checkout-receipt.json").read_bytes())
    assert receipt["cleanup_confirmed"] is True
    assert receipt["launcher_exit_code"] == 0
    assert re.fullmatch(r"[0-9a-f]{64}", receipt["staged_artifacts_sha256"])
    cand_ident = json.loads((out_reuse / "candidate-identity.json").read_bytes())
    assert cand_ident["bind_port"] == fixed_port

    mod = runpy.run_path(str(fx["task_dir"] / "optimization.py"))
    settings = mod["validate_arguments"](
        [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
            "--port",
            str(fixed_port),
        ]
    )

    unconfirmed_dir = tmp_path / "unconfirmed-cleanup"
    unconfirmed_dir.mkdir()
    shutil.copyfile(cand, unconfirmed_dir / "candidate.py")
    shutil.copytree(out_reuse, unconfirmed_dir / "measurement")
    bad_receipt = json.loads((unconfirmed_dir / "measurement/checkout-receipt.json").read_bytes())
    bad_receipt["cleanup_confirmed"] = False
    _write_json(unconfirmed_dir / "measurement/checkout-receipt.json", bad_receipt)
    with pytest.raises(ValueError, match="Unconfirmed launcher cleanup"):
        mod["assess"](unconfirmed_dir, settings, {"status": "completed", "returncode": 0})

    sigkill_receipt_dir = tmp_path / "sigkill-launcher-receipt"
    sigkill_receipt_dir.mkdir()
    shutil.copyfile(cand, sigkill_receipt_dir / "candidate.py")
    shutil.copytree(out_reuse, sigkill_receipt_dir / "measurement")
    bad_rc = json.loads((sigkill_receipt_dir / "measurement/checkout-receipt.json").read_bytes())
    bad_rc["launcher_exit_code"] = -9
    _write_json(sigkill_receipt_dir / "measurement/checkout-receipt.json", bad_rc)
    with pytest.raises(ValueError, match="Unconfirmed launcher cleanup"):
        mod["assess"](sigkill_receipt_dir, settings, {"status": "completed", "returncode": 0})

    tampered_staged_dir = tmp_path / "tampered-staged-receipt"
    tampered_staged_dir.mkdir()
    shutil.copyfile(cand, tampered_staged_dir / "candidate.py")
    shutil.copytree(out_reuse, tampered_staged_dir / "measurement")
    bad_staged = json.loads(
        (tampered_staged_dir / "measurement/checkout-receipt.json").read_bytes()
    )
    bad_staged["staged_artifacts_sha256"] = "0" * 64
    _write_json(tampered_staged_dir / "measurement/checkout-receipt.json", bad_staged)
    with pytest.raises(ValueError, match="Checkout receipt does not match"):
        mod["assess"](tampered_staged_dir, settings, {"status": "completed", "returncode": 0})

    exit86_dir = tmp_path / "exit86-cleanup"
    exit86_dir.mkdir()
    shutil.copyfile(cand, exit86_dir / "candidate.py")
    (exit86_dir / "measurement").mkdir()
    verdict86 = mod["assess"](exit86_dir, settings, {"status": "failed", "returncode": 86})
    assert verdict86["status"] == "infrastructure_failure"
    assert verdict86["verdict"] == "INCONCLUSIVE"
    assert verdict86["reason"] == "launcher_cleanup_failed"
    assert verdict86["score"] is None

    ttft_bench = load_task_module("qwen4-35b-ttft-npu", "benchmark")
    orig_stop = ttft_bench._stop_launcher_process

    def _fail_cleanup_after_collect(proc, timeout=30.0, **kwargs):
        orig_stop(proc, timeout=timeout, **kwargs)
        raise ttft_bench._CleanupFailureError("simulated unconfirmed cleanup")

    monkeypatch.setattr(ttft_bench, "_stop_launcher_process", _fail_cleanup_after_collect)
    out_fail_cleanup = tmp_path / "eval-fail-cleanup"
    with pytest.raises(ttft_bench._CleanupFailureError):
        ttft_bench.evaluate(
            candidate=cand,
            output=out_fail_cleanup,
            prepared=fx["prepared"],
            repo=fx["repo"],
            model_path=fx["model"],
            reference_trial=fx["base_trial"],
            reference_identity=fx["base_ident"],
            port=fixed_port,
        )
    assert not (out_fail_cleanup / "result.json").exists()
    assert not (out_fail_cleanup / "checkout-receipt.json").exists()


def test_real_protocol_subprocess_empty_patch_parity_and_120s_budget(tmp_path, monkeypatch):
    for label, builder in (("ttft", _build_ttft_fixture), ("pd", _build_pd_fixture)):
        fx = builder(tmp_path / label, monkeypatch)
        eval_args = [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
        ]
        if label == "pd":
            eval_args.extend(["--prefill-devices", "0,1", "--decode-devices", "2,3"])

        proto_sha = _sha256(fx["task_dir"] / "optimization.py")
        t0 = time.monotonic()
        settings = run_task_protocol(
            fx["task_dir"],
            proto_sha,
            "validate_arguments",
            arguments=eval_args,
        )
        t_val = time.monotonic() - t0
        assert t_val < 15.0

        cand_dir = tmp_path / f"proto-{label}"
        cand_dir.mkdir()
        cand_file = cand_dir / "candidate.py"
        shutil.copyfile(fx["prepared"] / "baseline.py", cand_file)
        out = cand_dir / "measurement"

        cli_args = run_task_protocol(
            fx["task_dir"],
            proto_sha,
            "arguments",
            candidate=str(cand_file),
            output=str(out),
            settings=settings,
        )
        assert cli_args[0] == "evaluate"

        proc = subprocess.run(
            [sys.executable, str(fx["task_dir"] / "benchmark.py"), *cli_args],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

        base_ident = json.loads((out / "baseline-identity.json").read_bytes())
        cand_ident = json.loads((out / "candidate-identity.json").read_bytes())
        assert (
            cand_ident["vllm_ascend_source"]["source_tree_sha256"]
            == base_ident["vllm_ascend_source"]["source_tree_sha256"]
        )
        assert (
            cand_ident["vllm_ascend_source"]["git_head"]
            == base_ident["vllm_ascend_source"]["git_head"]
        )
        assert cand_ident["vllm_ascend_source"]["git_dirty"] is False

        t1 = time.monotonic()
        verdict = run_task_protocol(
            fx["task_dir"],
            proto_sha,
            "assess",
            directory=str(cand_dir),
            settings=settings,
            execution={"status": "completed", "returncode": 0},
        )
        t_assess = time.monotonic() - t1
        assert t_assess < 15.0
        assert verdict["status"] == "completed"
        assert verdict["reason"] == "no_change"
        assert verdict["speedup"] == 1.0
        assert verdict["eligible"] is False


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup semantics")
def test_abrupt_launcher_exit_and_surviving_serving_pgroup_rejected_as_non_promotable(
    tmp_path, monkeypatch
):
    ttft_bench = load_task_module("qwen4-35b-ttft-npu", "benchmark")
    pd_bench = load_task_module("qwen4-35b-pd-decode-npu", "benchmark")

    class StubProc:
        def __init__(self, pid: int, rc: int):
            self.pid = pid
            self.returncode = rc

        def poll(self):
            return self.returncode

        def terminate(self):
            return None

        def kill(self):
            return None

        def wait(self, timeout=None):
            return self.returncode

    for bench in (ttft_bench, pd_bench):
        monkeypatch.setattr(bench, "_pgroup_exists", lambda _pgid: False)
        assert bench._stop_launcher_process(
            StubProc(os.getpgrp() + 1001, 0),
            serving_pgids=(os.getpgrp() + 2001,),
            require_zero_exit=True,
        ) == 0

        for bad_rc in (-9, -15, 1, 86):
            with pytest.raises(bench._CleanupFailureError):
                bench._stop_launcher_process(
                    StubProc(os.getpgrp() + 1002, bad_rc),
                    serving_pgids=(os.getpgrp() + 2002,),
                    require_zero_exit=True,
                )

        assert bench._stop_launcher_process(
            StubProc(os.getpgrp() + 1003, 1),
            serving_pgids=(os.getpgrp() + 2003,),
            require_zero_exit=False,
        ) == 1
        with pytest.raises(bench._CleanupFailureError):
            bench._stop_launcher_process(
                StubProc(os.getpgrp() + 1004, 86),
                serving_pgids=(os.getpgrp() + 2004,),
                require_zero_exit=False,
            )

        stray_pgid = os.getpgrp() + 3001
        reaped: list[int] = []
        monkeypatch.setattr(bench, "_pgroup_exists", lambda pgid, sp=stray_pgid: pgid == sp)
        monkeypatch.setattr(bench, "_reap_stray_pgroup", lambda pgid, acc=reaped: acc.append(pgid))
        with pytest.raises(bench._CleanupFailureError, match="survived launcher exit"):
            bench._stop_launcher_process(
                StubProc(os.getpgrp() + 1005, 0),
                serving_pgids=(stray_pgid,),
                require_zero_exit=True,
            )
        assert reaped == [stray_pgid]

    monkeypatch.undo()
    fx = _build_ttft_fixture(tmp_path / "sigkill-e2e", monkeypatch)
    ttft_mod = load_task_module("qwen4-35b-ttft-npu", "benchmark")
    real_popen = ttft_mod.subprocess.Popen
    real_collect = ttft_mod.collect
    launched: list[subprocess.Popen] = []

    def _capture_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        launched.append(proc)
        return proc

    def _collect_then_sigkill_launcher(*args, **kwargs):
        res = real_collect(*args, **kwargs)
        assert launched
        launched[-1].kill()
        launched[-1].wait(timeout=5)
        return res

    monkeypatch.setattr(ttft_mod.subprocess, "Popen", _capture_popen)
    monkeypatch.setattr(ttft_mod, "collect", _collect_then_sigkill_launcher)
    cand = tmp_path / "sigkill-e2e" / "cand.py"
    shutil.copyfile(fx["prepared"] / "baseline.py", cand)
    out_sigkill = tmp_path / "sigkill-e2e" / "eval-out"
    rc = ttft_mod.main(
        [
            "evaluate",
            "--candidate",
            str(cand),
            "--output-dir",
            str(out_sigkill),
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
        ]
    )
    assert rc == 86
    assert (out_sigkill / "candidate" / "result.json").is_file()
    assert not (out_sigkill / "result.json").exists()
    assert not (out_sigkill / "checkout-receipt.json").exists()
    ident = json.loads((out_sigkill / "candidate-identity.json").read_bytes())
    assert ttft_mod._pgroup_exists(ident["launch_pid"]) is False


def test_caller_local_exclude_prebuilt_artifact_scores_and_detects_mid_session_drift(
    tmp_path, monkeypatch
):
    new_ignored_writer = (
        "from pathlib import Path as _P\n"
        "_d = _P(__file__).resolve().parent / '_ignored_build'\n"
        "_d.mkdir(parents=True, exist_ok=True)\n"
        "(_d / 'runtime_extra.so').write_bytes(b'created-during-measurement')\n"
    )
    for label, builder, patch_updates, new_ignored_updates in (
        (
            "ttft",
            _build_ttft_fixture,
            {
                "vllm_ascend/tune.py": (
                    "PREFILL_DELAY_S = 0.03\nCHUNK_DELAY_S = 0.015\nCORRUPT_NEEDLE = False\n"
                )
            },
            {
                "vllm_ascend/tune.py": (
                    new_ignored_writer
                    + "PREFILL_DELAY_S = 0.03\nCHUNK_DELAY_S = 0.015\nCORRUPT_NEEDLE = False\n"
                )
            },
        ),
        (
            "pd",
            _build_pd_fixture,
            {"vllm_ascend/decode_tuning.py": "CHUNK_DELAY_S = 0.03\n"},
            {"vllm_ascend/decode_tuning.py": new_ignored_writer + "CHUNK_DELAY_S = 0.03\n"},
        ),
    ):
        fx = builder(
            tmp_path / label,
            monkeypatch,
            extra_repo_files={".gitignore": "vllm_ascend/_ignored_build/\n"},
        )
        ignored_dir = fx["repo"] / "vllm_ascend" / "_ignored_build"
        ignored_dir.mkdir(parents=True, exist_ok=True)
        (ignored_dir / "pre.so").write_bytes(b"\x7fELFtracked-ignored-pre")
        exclude_file = fx["repo"] / ".git" / "info" / "exclude"
        exclude_file.parent.mkdir(parents=True, exist_ok=True)
        exclude_file.write_text("vllm_ascend/_local_prebuilt.so\n", encoding="utf-8")
        prebuilt = fx["repo"] / "vllm_ascend" / "_local_prebuilt.so"
        prebuilt.write_bytes(b"\x7fELFlocal-prebuilt-v1")

        eval_args = [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
        ]
        if label == "pd":
            eval_args.extend(["--prefill-devices", "0,1", "--decode-devices", "2,3"])

        proto_sha = _sha256(fx["task_dir"] / "optimization.py")
        settings = run_task_protocol(
            fx["task_dir"],
            proto_sha,
            "validate_arguments",
            arguments=eval_args,
        )
        assert settings["staged_artifacts_sha256"] != hashlib.sha256(b"{}").hexdigest()

        empty_dir = tmp_path / f"local-exc-empty-{label}"
        empty_dir.mkdir()
        empty_cand = empty_dir / "candidate.py"
        shutil.copyfile(fx["prepared"] / "baseline.py", empty_cand)
        empty_out = empty_dir / "measurement"
        empty_cli = run_task_protocol(
            fx["task_dir"],
            proto_sha,
            "arguments",
            candidate=str(empty_cand),
            output=str(empty_out),
            settings=settings,
        )
        r_empty = subprocess.run(
            [sys.executable, str(fx["task_dir"] / "benchmark.py"), *empty_cli],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert r_empty.returncode == 0, r_empty.stderr
        empty_ident = json.loads((empty_out / "candidate-identity.json").read_bytes())
        assert empty_ident["vllm_ascend_source"]["git_dirty"] is False
        empty_receipt = json.loads((empty_out / "checkout-receipt.json").read_bytes())
        assert empty_receipt["staged_artifacts_sha256"] == settings["staged_artifacts_sha256"]
        v_empty = run_task_protocol(
            fx["task_dir"],
            proto_sha,
            "assess",
            directory=str(empty_dir),
            settings=settings,
            execution={"status": "completed", "returncode": 0},
        )
        assert v_empty["status"] == "completed"
        assert v_empty["reason"] == "no_change"

        fast_dir = tmp_path / f"local-exc-fast-{label}"
        fast_dir.mkdir()
        fast_cand = fast_dir / "candidate.py"
        patch_text = _make_patch_from_repo(fx["repo"], fx["commit"], patch_updates)
        fast_cand.write_text(repr(patch_text), encoding="utf-8")
        fast_out = fast_dir / "measurement"
        fast_cli = run_task_protocol(
            fx["task_dir"],
            proto_sha,
            "arguments",
            candidate=str(fast_cand),
            output=str(fast_out),
            settings=settings,
        )
        r_fast = subprocess.run(
            [sys.executable, str(fx["task_dir"] / "benchmark.py"), *fast_cli],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert r_fast.returncode == 0, r_fast.stderr
        fast_receipt = json.loads((fast_out / "checkout-receipt.json").read_bytes())
        assert fast_receipt["staged_artifacts_sha256"] == settings["staged_artifacts_sha256"]
        v_fast = run_task_protocol(
            fx["task_dir"],
            proto_sha,
            "assess",
            directory=str(fast_dir),
            settings=settings,
            execution={"status": "completed", "returncode": 0},
        )
        assert v_fast["status"] == "completed"
        assert v_fast["eligible"] is True
        assert v_fast["verdict"] == "PASS"

        new_ign_dir = tmp_path / f"new-ignored-during-run-{label}"
        new_ign_dir.mkdir()
        new_ign_cand = new_ign_dir / "candidate.py"
        new_ign_patch = _make_patch_from_repo(fx["repo"], fx["commit"], new_ignored_updates)
        new_ign_cand.write_text(repr(new_ign_patch), encoding="utf-8")
        new_ign_out = new_ign_dir / "measurement"
        new_ign_cli = run_task_protocol(
            fx["task_dir"],
            proto_sha,
            "arguments",
            candidate=str(new_ign_cand),
            output=str(new_ign_out),
            settings=settings,
        )
        r_new_ign = subprocess.run(
            [sys.executable, str(fx["task_dir"] / "benchmark.py"), *new_ign_cli],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert r_new_ign.returncode != 0
        assert "Ignored vllm-ascend build artifact set changed during measurement" in (
            r_new_ign.stderr
        )
        assert not (new_ign_out / "checkout-receipt.json").exists()
        assert not (new_ign_out / "result.json").exists()
        v_new_ign = run_task_protocol(
            fx["task_dir"],
            proto_sha,
            "assess",
            directory=str(new_ign_dir),
            settings=settings,
            execution={"status": "failed", "returncode": r_new_ign.returncode},
        )
        assert v_new_ign["status"] == "infrastructure_failure"
        assert v_new_ign["verdict"] == "INCONCLUSIVE"
        assert v_new_ign["reason"] == "missing_or_failed_evaluation"
        assert v_new_ign["score"] is None
        assert not v_new_ign.get("eligible", False)

        prebuilt.write_bytes(b"\x7fELFlocal-prebuilt-v2-mutated")
        mod = runpy.run_path(str(fx["task_dir"] / "optimization.py"))
        with pytest.raises(ValueError, match="Staged prebuilt vllm_ascend artifacts"):
            mod["assess"](fast_dir, settings, {"status": "completed", "returncode": 0})


def _distinct_free_ports(count: int) -> list[int]:
    sockets = []
    try:
        ports = []
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            sockets.append(sock)
            ports.append(int(sock.getsockname()[1]))
        return ports
    finally:
        for sock in sockets:
            sock.close()


def _port_reusable(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.1)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", port))
            listener.listen(1)
            return True
        except OSError:
            return False


@pytest.mark.skipif(os.name != "posix", reason="POSIX detached-session SIGKILL timeout semantics")
@pytest.mark.parametrize("label", ["ttft", "pd"])
def test_harness_timeout_tears_down_detached_serving_groups_and_frees_ports(
    label, tmp_path, monkeypatch
):
    if label == "ttft":
        fx = _build_ttft_fixture(tmp_path / "ttft", monkeypatch)
        bench_mod = load_task_module("qwen4-35b-ttft-npu", "benchmark")
        ports = _distinct_free_ports(1)
        eval_args = [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
            "--port",
            str(ports[0]),
        ]
        slow_edits = {
            "vllm_ascend/tune.py": (
                "PREFILL_DELAY_S = 10.0\nCHUNK_DELAY_S = 0.015\nCORRUPT_NEEDLE = False\n"
            )
        }
        fast_edits = {
            "vllm_ascend/tune.py": (
                "PREFILL_DELAY_S = 0.03\nCHUNK_DELAY_S = 0.015\nCORRUPT_NEEDLE = False\n"
            )
        }
        check_ports = ports
    else:
        fx = _build_pd_fixture(tmp_path / "pd", monkeypatch)
        bench_mod = load_task_module("qwen4-35b-pd-decode-npu", "benchmark")
        ports = _distinct_free_ports(5)
        eval_args = [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
            "--prefill-devices",
            "0,1",
            "--decode-devices",
            "2,3",
            "--proxy-port",
            str(ports[0]),
            "--prefill-port",
            str(ports[1]),
            "--decode-port",
            str(ports[2]),
            "--prefill-kv-port",
            str(ports[3]),
            "--decode-kv-port",
            str(ports[4]),
        ]
        slow_edits = {"vllm_ascend/decode_tuning.py": "CHUNK_DELAY_S = 4.0\n"}
        fast_edits = {"vllm_ascend/decode_tuning.py": "CHUNK_DELAY_S = 0.03\n"}
        check_ports = ports[:3]

    session_root = tmp_path / f"session-timeout-{label}"
    frozen = session_root / "frozen"
    shutil.copytree(fx["task_dir"], frozen)
    proto_sha = _sha256(frozen / "optimization.py")
    settings = run_task_protocol(
        frozen,
        proto_sha,
        "validate_arguments",
        arguments=eval_args,
    )
    attempt_dir = session_root / "rounds" / "001"
    attempt_dir.mkdir(parents=True)
    patch_text = _make_patch_from_repo(fx["repo"], fx["commit"], slow_edits)
    (attempt_dir / "candidate.py").write_text(repr(patch_text), encoding="utf-8")

    plan = {
        "task_source": "benchmark",
        "python": sys.executable,
        "evaluation_prefix": [],
        "evaluation_timeout_seconds": 6.0,
        "evaluation_settings": settings,
        "frozen_files": {"optimization.py": proto_sha},
    }
    record = execute_ordinary(session_root, attempt_dir, plan, time.time() + 30.0)
    assert record["status"] == "timeout"
    assert record["returncode"] == -9

    meas = attempt_dir / "measurement"
    cand_ident_path = meas / "candidate-identity.json"
    assert cand_ident_path.is_file()
    assert not (meas / "result.json").exists()
    assert not (meas / "checkout-receipt.json").exists()

    ident = json.loads(cand_ident_path.read_bytes())
    if label == "ttft":
        serving_pgids = [int(ident["launch_pid"])]
    else:
        serving_pgids = [int(v) for v in ident["launch_pids"].values()]

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        groups_gone = all(not bench_mod._pgroup_exists(pgid) for pgid in serving_pgids)
        ports_free = all(_port_reusable(port) for port in check_ports)
        if groups_gone and ports_free:
            break
        time.sleep(0.1)

    for pgid in serving_pgids:
        assert bench_mod._pgroup_exists(pgid) is False, f"serving pgroup {pgid} survived timeout"
    for port in check_ports:
        assert _port_reusable(port) is True, f"port {port} still occupied after timeout"

    verdict = run_task_protocol(
        frozen,
        proto_sha,
        "assess",
        directory=str(attempt_dir),
        settings=settings,
        execution=record,
    )
    assert verdict["status"] == "infrastructure_failure"
    assert verdict["verdict"] == "INCONCLUSIVE"
    assert verdict["score"] is None

    followup_dir = session_root / "rounds" / "002"
    followup_dir.mkdir(parents=True)
    fast_patch = _make_patch_from_repo(fx["repo"], fx["commit"], fast_edits)
    (followup_dir / "candidate.py").write_text(repr(fast_patch), encoding="utf-8")
    followup_plan = {**plan, "evaluation_timeout_seconds": 60.0}
    followup_record = execute_ordinary(
        session_root, followup_dir, followup_plan, time.time() + 60.0
    )
    assert followup_record["status"] == "completed"
    assert followup_record["returncode"] == 0
    followup_verdict = run_task_protocol(
        frozen,
        proto_sha,
        "assess",
        directory=str(followup_dir),
        settings=settings,
        execution=followup_record,
    )
    assert followup_verdict["status"] == "completed"
    assert followup_verdict["verdict"] == "PASS"
    assert followup_verdict["eligible"] is True


@pytest.mark.parametrize("diagnostic", [False, True])
def test_ttft_box_replays_full_sse_window_and_rejects_cross_route_receipts(
    tmp_path, monkeypatch, diagnostic,
):
    """Keep the live task's PID challenge, collector, scoring and offline replay in the test."""
    fx = _build_ttft_fixture(tmp_path, monkeypatch, profile="a2-box")
    protocol = runpy.run_path(str(fx["task_dir"] / "optimization.py"))
    settings = protocol["validate_arguments"]([
        "--prepared", str(fx["prepared"]), "--repo", str(fx["repo"]),
        "--model-path", str(fx["model"]), "--reference-trial", str(fx["base_trial"]),
        "--reference-identity", str(fx["base_ident"]),
    ])
    assert "box_ineligible_reason" not in settings
    assert settings["box_profile"] == "ttft-first-token-v1"
    directory = tmp_path / "session/rounds/round-01/attempt-1"
    directory.mkdir(parents=True)
    candidate = directory / "candidate.py"
    patch = _make_patch_from_repo(fx["repo"], fx["commit"], {
        "vllm_ascend/tune.py": "PREFILL_DELAY_S = 0.03\nCHUNK_DELAY_S = 0.005\n",
    })
    candidate.write_text(repr(patch))
    measurement = directory / "measurement"
    launcher = runpy.run_path(str(fx["task_dir"] / "baseline.py"))

    calls = []

    @contextmanager
    def capture():
        calls.append("start")
        try:
            yield
        finally:
            calls.append("stop")

    class StandIn:
        profiling = diagnostic

        @contextmanager
        def open(self, *, command, env, parent, requests, tree, commit, **kwargs):
            parent(tmp_path / "verified-parent")
            assert requests == (1 if diagnostic else 7)
            assert command.count("--profiler-config") == 1
            config = json.loads(command[command.index("--profiler-config") + 1])
            assert config["profiler"] == "torch"
            assert config["torch_profiler_dir"] == "{trace_dir}"
            endpoint = "http://127.0.0.1:" + command[6]
            started = launcher["_utc_now"]()
            # Match NativeRound's launch environment so imports cannot dirty the checkout.
            environment = {**os.environ, **env, "PYTHONDONTWRITEBYTECODE": "1"}
            with subprocess.Popen(command, env=environment) as proc:
                try:
                    limit = time.monotonic() + 10
                    while not launcher["probe_models_endpoint"](
                        endpoint + "/v1/models", "qwen4-35B", timeout=1,
                    ):
                        assert proc.poll() is None and time.monotonic() < limit
                        time.sleep(0.02)
                    live = {"process": proc, "endpoint": endpoint, "started_utc": started}
                    if diagnostic:
                        live["profile_capture"] = capture()
                    yield live
                finally:
                    proc.terminate()
                    proc.wait(timeout=10)
            route = {
                "mode": "warm_restart", "requested": "restart", "resident_reused": False,
                "launch_route": {"mode": "zygote"}, "cleanup_verified": True,
                "disposition": "absent", "evidence": {"cold_loaded": True}, "pid": proc.pid,
                "workers": [{"rank": i, "pid": proc.pid + i + 1, "prefix_cache_enabled": False}
                            for i in (0, 1)],
                "audit": {"stage": "profile-active" if diagnostic else "measure-benchmark",
                          "verified": True, "requests_required": requests,
                          "completed_requests_delta": requests, "activation_id": "window"},
            }
            live["receipt"] = {
                "version": 1, "adapter": "ascend_ttft", "mode": "warm_restart",
                "cleanup_verified": True, "requests": requests, "pid": proc.pid,
                "candidate_sha256": _sha256(candidate), "commit": commit, "tree": tree,
                "routes": [route],
            }

    api = runpy.run_path(str(fx["task_dir"] / "benchmark.py"), init_globals={"task_box": StandIn()})
    status = api["main"](protocol["arguments"](candidate, measurement, settings))
    assert status == 0
    receipt_file = measurement / "checkout-receipt.json"
    receipt = json.loads(receipt_file.read_bytes())
    assert receipt["schema_version"] == 2
    assert {"launcher_exit_code", "cleanup_confirmed"}.isdisjoint(receipt)
    proof_file = measurement / "box-receipt.json"
    proof = json.loads(proof_file.read_bytes())
    execution = {"status": "completed", "returncode": 0, "box_execution": proof}
    if diagnostic:
        assert calls == ["start", "stop"]
        assert not (measurement / "candidate/result.json").exists()
        assert not (measurement / "result.json").exists()
        path = measurement / "candidate/profile.json"
        sample = json.loads(path.read_bytes())
        assert sample["finish_reason"] == "length" and sample["usage"]["completion_tokens"] == 1
        assert sample["success"] is True and sample["cached_tokens"] == 0
        verify = protocol["evaluate_measurement"]
        assert verify(measurement, candidate, settings, proof=proof, diagnostic=True) == {
            "status": "profiled", "devices": 2,
        }
        assert protocol["assess"](directory, settings, execution)["score"] is None
        sample["usage"]["completion_tokens"] = 2
        path.write_text(json.dumps(sample))
        with pytest.raises(ValueError, match="single-token"):
            verify(measurement, candidate, settings, proof=proof, diagnostic=True)
        return
    assert calls == []
    result = protocol["assess"](directory, settings, execution)
    assert result["status"] == "completed" and result["quality_passed"]
    with pytest.raises(ValueError, match="Box proof"):
        protocol["assess"](directory, settings, {**execution, "box_execution": None})
    for key in ("worker", "requests", "route", "cleanup", "extra"):
        altered = json.loads(json.dumps(proof))
        route = altered["routes"][0]
        if key == "worker":
            route["workers"][1]["prefix_cache_enabled"] = True
        elif key == "requests":
            route["audit"]["completed_requests_delta"] -= 1
        elif key == "route":
            route["launch_route"]["mode"] = "cold_exec"
        elif key == "cleanup":
            route["cleanup_verified"] = False
        else:
            altered["routes"].append(route)
        _write_json(proof_file, altered)
        _write_json(receipt_file, {**receipt, "box_sha256": _sha256(proof_file)})
        with pytest.raises(ValueError, match="Box"):
            protocol["assess"](directory, settings, {**execution, "box_execution": altered})


def test_ttft_hot_graph_proof_binds_every_participant_and_mtp_recapture():
    verify = runpy.run_path(str(TTFT_TASK_DIR / "optimization.py"))["_verify_graph_workers"]
    pids = {0: 101, 1: 202}
    events = {}
    for stage in ("install", "evaluation_reset", "check", "uninstall", "idle_reset"):
        workers = {}
        identity = {"generation": 1, "activation_id": stage, "instance_id": "resident"}
        receipt = {"code": "ok", "phase": "observed" if stage == "check" else "committed",
                   "operation_id": stage, "transaction_id": "tx-" + stage}
        events[stage] = {**receipt, "identity": identity,
                         "details": {"participants": workers, "source_hashes": {"module": stage}}}
        for rank, pid in pids.items():
            worker = {**receipt, **identity, "rank": rank, "pid": pid, "abstain": False,
                      "source_hashes": {"module": stage}}
            if stage in ("install", "uninstall"):
                worker["graphs"] = {
                    "release_old": True, "freed_graphs_count": 4, "captured_sizes": [4, 8],
                    "eager_sizes": [], "managed_graphs": {
                        name: {"captured_sizes": [1], "eager_sizes": []}
                        for name in ("speculator_decode", "speculator_prefill")
                    },
                }
            workers[f"workers/rank{rank}"] = worker
    verify(events, pids)
    for stage, field, value in (
        ("install", "source_hashes", {}), ("evaluation_reset", "transaction_id", "replayed"),
        ("check", "pid", 999), ("uninstall", "abstain", True), ("idle_reset", "generation", 3),
        ("install", "graphs.managed_graphs", {}), ("install", "graphs.eager_sizes", [4]),
        ("uninstall", "graphs.captured_sizes", [4]), ("uninstall", "graphs.release_old", False),
    ):
        changed = json.loads(json.dumps(events))
        target = changed[stage]["details"]["participants"]["workers/rank1"]
        for part in field.split(".")[:-1]:
            target = target[part]
        target[field.split(".")[-1]] = value
        with pytest.raises(ValueError):
            verify(changed, pids)


def test_ttft_cold_launcher_exclusively_leases_the_physical_pair(tmp_path, monkeypatch):
    from inferrsi.harness.executor.device_lease import DeviceLease
    from inferrsi.harness.executor.serving.packaged_runtime import (
        assess_packaged_task,
        execute_ordinary,
    )
    from inferrsi.harness.records.artifact_primitives import digest, sha256

    fx = _build_ttft_fixture(tmp_path, monkeypatch, profile="a2-box")
    root = tmp_path / "cold"
    locks = tmp_path / "locks"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(locks))
    lease = DeviceLease(locks)
    manifest = registry.describe_task("qwen4-35b-ttft-npu")["manifest"]
    policy = manifest["round_execution"]
    plan = {
        "task_source": "benchmark", "python": sys.executable, "evaluation_prefix": [],
        "evaluation_timeout_seconds": 60, "round_execution": policy,
        **prepare_task_protocol(fx["task_dir"], root / "frozen", [
            "--prepared", str(fx["prepared"]), "--repo", str(fx["repo"]),
            "--model-path", str(fx["model"]), "--reference-trial", str(fx["base_trial"]),
            "--reference-identity", str(fx["base_ident"]),
        ]),
    }
    patch = _make_patch_from_repo(fx["repo"], fx["commit"], {
        "vllm_ascend/tune.py": "PREFILL_DELAY_S = 0.03\nCHUNK_DELAY_S = 0.005\n",
    })
    # The stand-in itself observes both live quarantine markers before opening its port.
    log = tmp_path / "launched"
    _install_fake_vllm(tmp_path / "bin-ttft", f"""
from pathlib import Path
assert all((Path({str(locks)!r}) / f"npu-{{n}}.quarantined").exists() for n in (6, 7))
with Path({str(log)!r}).open("a") as stream:
    stream.write("served\\n")
""" + _FAKE_TTFT_VLLM)

    def attempt(kind, name, expected):
        path = "final" if kind == "final" else "rounds/round-01"
        directory = root / path / f"attempt-{name}"
        directory.mkdir(parents=True)
        candidate = directory / "candidate.py"
        candidate.write_text(repr(patch))
        pending = {
            "kind": kind, "attempt_id": name, "candidate_sha256": sha256(candidate),
            "path": directory.relative_to(root).as_posix(), "evaluation_deadline": time.time() + 60,
        }
        (root / "plan.json").write_text(json.dumps(plan))
        state = {"pending": pending, "plan_digest": digest(plan)}
        (root / "state.json").write_text(json.dumps(state))
        execution = execute_ordinary(root, directory, plan, time.time() + 60)
        if not expected:
            assert execution["returncode"] != 0
            assert not (directory / "measurement/server.log").exists()
            assert not (directory / "box-execution.json").exists()
            return
        assert execution["returncode"] == 0
        proof = json.loads((directory / "box-execution.json").read_bytes())
        assert proof["lease_devices"] == ["npu-6", "npu-7"] and proof["cleanup_verified"]
        result = assess_packaged_task(root, directory, plan, execution)
        assert result["eligible"] and result["box_mode"] == expected
        with lease.guard_many(("npu-6", "npu-7")) as guard:
            guard.confirm_cleanup()

    with lease.acquire("npu-7"):
        attempt("final", "busy", None)
    assert not log.exists()
    with lease.acquire("npu-8"):
        attempt("final", "free", "independent_final")
    plan["round_execution"] = {**policy, "ineligible_reason": "ordinary_launcher"}
    with lease.acquire("npu-6"):
        attempt("round", "blocked", None)
    attempt("round", "eligible", "cold")
    lease.quarantine("npu-6", "unconfirmed cleanup")
    attempt("final", "unsafe", None)
    assert log.read_text().splitlines() == ["served", "served"]
    assert (locks / "npu-6.quarantined").is_file()


_NATIVE_SETUP_PY = """
import json
import os
import re
import sys
from pathlib import Path

assert os.environ.get("COMPILE_CUSTOM_KERNELS") == "1", "COMPILE_CUSTOM_KERNELS=1 required"
root = Path(__file__).resolve().parent
src = (root / "csrc/kernels/decode_fast.cpp").read_text(encoding="utf-8")
header = root / "csrc/third_party/catlass/include/catlass.h"
assert header.is_file(), "missing staged third_party catlass header"

if "INFRA_DISK_FULL" in src:
    print("fatal error: No space left on device", file=sys.stderr)
    raise SystemExit(1)
if "MISSING_TOOLCHAIN" in src:
    raise FileNotFoundError(2, "No such file or directory", "bisheng")
if "CMAKE_MISSING_CXX" in src:
    print(
        "CMake Error at CMakeLists.txt:2 (project):\\n"
        "  The CMAKE_CXX_COMPILER:\\n"
        "    /nonexistent/g++\\n"
        "  is not a full path to an existing compiler tool.\\n"
        "  No CMAKE_CXX_COMPILER could be found.",
        file=sys.stderr,
    )
    raise SystemExit(1)
if "OPAQUE_BUILD_ERROR" in src:
    print("unexpected setup.py internal failure without compiler location", file=sys.stderr)
    raise SystemExit(1)
if "VERSION_INFO_ONLY" in src:
    info = root / "vllm_ascend/cann_ops_custom/version.info"
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text("version=1.0\\n", encoding="utf-8")
    print("wrote version.info only without compiled kernels")
    raise SystemExit(0)
if "NOOP_EXIT_ZERO" in src:
    print("no-op build exited 0 without producing extensions")
    raise SystemExit(0)
if "HUGE_COMPILE_LOG" in src:
    chunk = ("compiling AscendC kernel translation unit " + ("x" * 200) + "\\n") * 200
    for _ in range(45):
        sys.stdout.write(chunk)
    sys.stdout.flush()
    print(f"{root}/csrc/kernels/decode_fast.cpp:9:1: error: expected ';' before '}}'",
          file=sys.stderr)
    raise SystemExit(1)
if "HUGE_TIMEOUT_LOG" in src:
    import time
    chunk = ("slow build progress " + ("y" * 200) + "\\n") * 200
    for _ in range(20):
        sys.stdout.write(chunk)
    sys.stdout.flush()
    time.sleep(10)
    raise SystemExit(0)
if "BROKEN_CPP_SYNTAX" in src:
    print(f"{root}/csrc/kernels/decode_fast.cpp:4:1: error: expected ';' before '}}'",
          file=sys.stderr)
    raise SystemExit(1)

m = re.search(r"DECODE_DELAY_MS\\s*=\\s*([0-9]+(?:\\.[0-9]+)?)", src)
if not m:
    print("csrc/kernels/decode_fast.cpp: error: missing DECODE_DELAY_MS", file=sys.stderr)
    raise SystemExit(1)
delay_s = float(m.group(1)) / 1000.0
(root / "build/temp").mkdir(parents=True, exist_ok=True)
(root / "build/temp/obj.o").write_bytes(b"obj")
(root / "csrc/build").mkdir(parents=True, exist_ok=True)
(root / "csrc/build/tmp.o").write_bytes(b"obj")
(root / "csrc/output").mkdir(parents=True, exist_ok=True)
(root / "csrc/output/pkg.run").write_bytes(b"run")
(root / "vllm_ascend/_C_decode_speed.so").write_text(
    json.dumps({"chunk_delay_s": delay_s}) + "\\n", encoding="utf-8"
)
print("built vllm_ascend/_C_decode_speed.so successfully")
"""


_FAKE_PD_VLLM_NATIVE_AND_PROFILE = """
import json
import os
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from vllm_ascend import decode_tuning

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
host = args[args.index("--host") + 1]
model_name = args[args.index("--served-model-name") + 1]
max_len = int(args[args.index("--max-model-len") + 1])
trace_dir = None
if "--profiler-config" in args:
    cfg = json.loads(args[args.index("--profiler-config") + 1])
    trace_dir = cfg.get("torch_profiler_dir")

so_path = Path(decode_tuning.__file__).with_name("_C_decode_speed.so")
native_delay = None
if so_path.is_file():
    native_delay = float(json.loads(so_path.read_text(encoding="utf-8"))["chunk_delay_s"])

lock = threading.Lock()
stats = {"prompt": 0.0, "gen": 0.0, "ext_q": 0.0, "ext_h": 0.0, "drafts": 0.0, "acc": 0.0}
profile_events = []


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({
                "object": "list",
                "data": [{"id": model_name, "object": "model", "max_model_len": max_len}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/_tuning":
            delay = native_delay if native_delay is not None else float(decode_tuning.CHUNK_DELAY_S)
            body = json.dumps({"chunk_delay_s": delay}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/metrics":
            with lock:
                lbl = f'engine="0",model_name="{model_name}"'
                lines = [
                    f'vllm:prompt_tokens_total{{{lbl}}} {stats["prompt"]}',
                    f'vllm:generation_tokens_total{{{lbl}}} {stats["gen"]}',
                    f'vllm:external_prefix_cache_queries_total{{{lbl}}} {stats["ext_q"]}',
                    f'vllm:external_prefix_cache_hits_total{{{lbl}}} {stats["ext_h"]}',
                    f'vllm:spec_decode_num_drafts_total{{{lbl}}} {stats["drafts"]}',
                    f'vllm:spec_decode_num_accepted_tokens_total{{{lbl}}} {stats["acc"]}',
                    f'vllm:num_preemptions_total{{{lbl}}} 0.0',
                ]
            body = ("\\n".join(lines) + "\\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        if self.path == "/_record":
            req = json.loads(raw.decode("utf-8"))
            with lock:
                for k, v in req.items():
                    stats[k] = stats.get(k, 0.0) + float(v)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if self.path == "/start_profile":
            profile_events.append("start")
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if self.path == "/stop_profile":
            profile_events.append("stop")
            if trace_dir:
                root = Path(trace_dir)
                custom_devs = os.environ.get("INFERRSI_TEST_DECODE_TRACE_DEVICES", "").strip()
                if custom_devs:
                    devs = [int(tok.strip()) for tok in custom_devs.split(",") if tok.strip()]
                else:
                    ranks = int(os.environ.get("INFERRSI_TEST_DECODE_TRACE_RANKS", "2"))
                    devs = list(range(ranks))
                for idx, dev_id in enumerate(devs):
                    dev_dir = root / f"worker{idx}_ascend_pt/PROF_{dev_id}/device_{dev_id}"
                    dev_dir.mkdir(parents=True, exist_ok=True)
                    (dev_dir / f"info.json.{dev_id}").write_text(
                        json.dumps({"pid": os.getpid() + idx + 1, "devices": dev_id}),
                        encoding="utf-8",
                    )
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *a):
        return


class ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 64


server = ReusableServer((host, port), Handler)


def _stop(*_a):
    threading.Thread(target=server.shutdown, daemon=True).start()


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
timer = threading.Timer(60.0, server.shutdown)
timer.daemon = True
timer.start()
server.serve_forever(poll_interval=0.02)
timer.cancel()
server.server_close()
"""


def _build_native_pd_fixture(tmp_path: Path, monkeypatch) -> dict:
    extra = {
        ".gitignore": (
            "vllm_ascend/*.so\n"
            "build/\n"
            "csrc/build/\n"
            "csrc/output/\n"
            "csrc/build_out/\n"
            "csrc/build_cache/\n"
            "csrc/third_party/\n"
            "__pycache__/\n"
        ),
        "setup.py": _NATIVE_SETUP_PY,
        "CMakeLists.txt": "project(vllm_ascend_C)\n",
        "cmake/utils.cmake": "# utils\n",
        "csrc/kernels/decode_fast.cpp": "constexpr double DECODE_DELAY_MS = 150.0;\n",
    }
    fx = _build_pd_fixture(tmp_path, monkeypatch, extra_repo_files=extra)
    catlass = fx["repo"] / "csrc/third_party/catlass/include/catlass.h"
    catlass.parent.mkdir(parents=True, exist_ok=True)
    catlass.write_text("#pragma once\n", encoding="utf-8")
    (fx["repo"] / "vllm_ascend/_C_decode_speed.so").write_text(
        json.dumps({"chunk_delay_s": 0.15}) + "\n", encoding="utf-8"
    )
    _install_fake_vllm(tmp_path / "bin-pd", _FAKE_PD_VLLM_NATIVE_AND_PROFILE)
    return fx


def test_pd_decode_ascendc_cpp_rebuild_failure_and_tamper_guards(tmp_path, monkeypatch):
    fx = _build_native_pd_fixture(tmp_path, monkeypatch)
    mod = runpy.run_path(str(fx["task_dir"] / "optimization.py"))
    eval_args = [
        "--prepared", str(fx["prepared"]),
        "--repo", str(fx["repo"]),
        "--model-path", str(fx["model"]),
        "--reference-trial", str(fx["base_trial"]),
        "--reference-identity", str(fx["base_ident"]),
        "--local-ip", "127.0.0.1",
        "--build-timeout-seconds", "30",
    ]
    settings = mod["validate_arguments"](eval_args)
    assert settings["decode_profile"] == "pd-decode-span-v1"
    assert settings["decode_device_count"] == 2

    csrc_build_patch = (
        "diff --git a/csrc/build/generated.cpp b/csrc/build/generated.cpp\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/csrc/build/generated.cpp\n"
        "@@ -0,0 +1 @@\n"
        "+// bad\n"
    )
    prebuilt_run_patch = (
        "diff --git a/vllm_ascend/prebuilt.run b/vllm_ascend/prebuilt.run\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/vllm_ascend/prebuilt.run\n"
        "@@ -0,0 +1 @@\n"
        "+bin\n"
    )
    bad_patches = (
        _make_patch_from_repo(fx["repo"], fx["commit"], {"setup.py": _NATIVE_SETUP_PY + "\n# x\n"}),
        csrc_build_patch,
        prebuilt_run_patch,
    )
    for idx, bad_patch in enumerate(bad_patches):
        assert bad_patch.startswith("diff --git ")
        attempt = tmp_path / f"bad-scope-{idx}"
        attempt.mkdir()
        cand = attempt / "candidate.py"
        cand.write_text(repr(bad_patch), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(fx["task_dir"] / "benchmark.py"),
             *mod["arguments"](cand, attempt / "measurement", settings)],
            capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 2
        res = run_task_protocol(
            fx["task_dir"], _sha256(fx["task_dir"] / "optimization.py"), "assess",
            directory=attempt, settings=settings,
            execution={"status": "failed", "returncode": 2},
        )
        assert res["reason"] == "patch_scope_violation"

    cpp_patch = _make_patch_from_repo(
        fx["repo"], fx["commit"],
        {
            "csrc/kernels/decode_fast.cpp": "constexpr double DECODE_DELAY_MS = 30.0;\n",
            "CMakeLists.txt": "project(vllm_ascend_C)\n# optimized\n",
            "cmake/utils.cmake": "# utils updated\n",
        },
    )
    ok_attempt = tmp_path / "cpp-ok"
    ok_attempt.mkdir()
    ok_cand = ok_attempt / "candidate.py"
    ok_cand.write_text(repr(cpp_patch), encoding="utf-8")
    ok_out = ok_attempt / "measurement"
    proc = subprocess.run(
        [sys.executable, str(fx["task_dir"] / "benchmark.py"),
         *mod["arguments"](ok_cand, ok_out, settings)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    receipt = json.loads((ok_out / "checkout-receipt.json").read_bytes())
    assert receipt["native_rebuild"] is True
    assert re.fullmatch(r"[0-9a-f]{64}", receipt["built_artifacts_sha256"])
    assert receipt["built_artifacts_sha256"] != receipt["staged_artifacts_sha256"]
    assert receipt["build_log_sha256"] == _sha256(ok_out / "build.log")
    assert "built vllm_ascend/_C_decode_speed.so successfully" in (ok_out / "build.log").read_text()

    assessed = run_task_protocol(
        fx["task_dir"], _sha256(fx["task_dir"] / "optimization.py"), "assess",
        directory=ok_attempt, settings=settings,
        execution={"status": "completed", "returncode": 0},
    )
    assert assessed["status"] == "completed"
    assert assessed["verdict"] == "PASS"
    assert assessed["eligible"] is True
    assert assessed["speedup"] > 1.5

    _write_json(ok_out / "checkout-receipt.json", {**receipt, "native_rebuild": False})
    with pytest.raises(ValueError, match="Native AscendC C\\+\\+ patch lacks verified rebuild"):
        mod["evaluate_measurement"](ok_out, ok_cand, settings)
    _write_json(ok_out / "checkout-receipt.json", {**receipt, "built_artifacts_sha256": "0" * 64})
    with pytest.raises(ValueError, match="built_artifacts_sha256 disagrees"):
        mod["evaluate_measurement"](ok_out, ok_cand, settings)
    _write_json(ok_out / "checkout-receipt.json", receipt)

    for empty_case, empty_marker in (
        ("noop", "NOOP_EXIT_ZERO"),
        ("version-info-only", "VERSION_INFO_ONLY"),
    ):
        noop_patch = _make_patch_from_repo(
            fx["repo"], fx["commit"],
            {"csrc/kernels/decode_fast.cpp": f"// {empty_marker}\n"},
        )
        noop_attempt = tmp_path / f"cpp-{empty_case}"
        noop_attempt.mkdir()
        noop_cand = noop_attempt / "candidate.py"
        noop_cand.write_text(repr(noop_patch), encoding="utf-8")
        noop_proc = subprocess.run(
            [sys.executable, str(fx["task_dir"] / "benchmark.py"),
             *mod["arguments"](noop_cand, noop_attempt / "measurement", settings)],
            capture_output=True, text=True, timeout=60,
        )
        assert noop_proc.returncode == 1, (empty_case, noop_proc.stdout, noop_proc.stderr)
        assert "produced no compiled extensions" in noop_proc.stderr
    meta_only = {"vllm_ascend/cann_ops_custom/version.info": "a" * 64}
    meta_sha = mod["sha_bytes"](
        json.dumps(meta_only, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    _write_json(
        ok_out / "checkout-receipt.json",
        {**receipt, "built_artifacts": meta_only, "built_artifacts_sha256": meta_sha},
    )
    with pytest.raises(ValueError, match="no compiled extension artifacts"):
        mod["evaluate_measurement"](ok_out, ok_cand, settings)
    _write_json(ok_out / "checkout-receipt.json", receipt)

    same_patch = _make_patch_from_repo(
        fx["repo"], fx["commit"],
        {"csrc/kernels/decode_fast.cpp": "constexpr double DECODE_DELAY_MS = 150.0; // same\n"},
    )
    same_attempt = tmp_path / "cpp-same-bytes"
    same_attempt.mkdir()
    same_cand = same_attempt / "candidate.py"
    same_cand.write_text(repr(same_patch), encoding="utf-8")
    same_out = same_attempt / "measurement"
    same_proc = subprocess.run(
        [sys.executable, str(fx["task_dir"] / "benchmark.py"),
         *mod["arguments"](same_cand, same_out, settings)],
        capture_output=True, text=True, timeout=60,
    )
    assert same_proc.returncode == 0, (same_proc.stdout, same_proc.stderr)
    same_receipt = json.loads((same_out / "checkout-receipt.json").read_bytes())
    assert same_receipt["native_rebuild"] is True
    assert same_receipt["built_artifacts_sha256"] == same_receipt["staged_artifacts_sha256"]
    assert "vllm_ascend/_C_decode_speed.so" in same_receipt["built_artifacts"]

    broken_patch = _make_patch_from_repo(
        fx["repo"], fx["commit"],
        {"csrc/kernels/decode_fast.cpp": "BROKEN_CPP_SYNTAX\n"},
    )
    fail_attempt = tmp_path / "cpp-compile-fail"
    fail_attempt.mkdir()
    fail_cand = fail_attempt / "candidate.py"
    fail_cand.write_text(repr(broken_patch), encoding="utf-8")
    fail_out = fail_attempt / "measurement"
    fail_proc = subprocess.run(
        [sys.executable, str(fx["task_dir"] / "benchmark.py"),
         *mod["arguments"](fail_cand, fail_out, settings)],
        capture_output=True, text=True, timeout=60,
    )
    assert fail_proc.returncode == 3, (fail_proc.stdout, fail_proc.stderr)
    assert str(tmp_path) not in (fail_out / "build.log").read_text()
    fail_assessed = run_task_protocol(
        fx["task_dir"], _sha256(fx["task_dir"] / "optimization.py"), "assess",
        directory=fail_attempt, settings=settings,
        execution={"status": "failed", "returncode": 3},
    )
    assert fail_assessed["status"] == "candidate_failure"
    assert fail_assessed["reason"] == "native_build_failed"
    assert "expected ';'" in fail_assessed["diagnostic"]
    assert str(tmp_path) not in fail_assessed["diagnostic"]

    catlass = fx["repo"] / "csrc/third_party/catlass/include/catlass.h"
    orig_catlass = catlass.read_text(encoding="utf-8")
    catlass.write_text("#pragma once\n#define DRIFTED 1\n", encoding="utf-8")
    try:
        drift_attempt = tmp_path / "cpp-third-party-drift"
        drift_attempt.mkdir()
        drift_cand = drift_attempt / "candidate.py"
        drift_cand.write_text(repr(cpp_patch), encoding="utf-8")
        drift_proc = subprocess.run(
            [sys.executable, str(fx["task_dir"] / "benchmark.py"),
             *mod["arguments"](drift_cand, drift_attempt / "measurement", settings)],
            capture_output=True, text=True, timeout=60,
        )
        assert drift_proc.returncode == 1
        assert "third_party_sha256" in drift_proc.stderr
        with pytest.raises(ValueError, match="csrc/third_party native headers"):
            mod["evaluate_measurement"](ok_out, ok_cand, settings)
        with pytest.raises(ValueError, match="csrc/third_party native headers"):
            mod["assess"](
                fail_attempt, settings, {"status": "failed", "returncode": 3}
            )
    finally:
        catlass.write_text(orig_catlass, encoding="utf-8")
    assert receipt["third_party_sha256"] == settings["third_party_sha256"]
    fail_res_doc = json.loads((fail_out / "result.json").read_bytes())
    assert fail_res_doc["third_party_sha256"] == settings["third_party_sha256"]

    huge_patch = _make_patch_from_repo(
        fx["repo"], fx["commit"],
        {"csrc/kernels/decode_fast.cpp": "HUGE_COMPILE_LOG\n"},
    )
    huge_attempt = tmp_path / "cpp-huge-log"
    huge_attempt.mkdir()
    huge_cand = huge_attempt / "candidate.py"
    huge_cand.write_text(repr(huge_patch), encoding="utf-8")
    huge_out = huge_attempt / "measurement"
    huge_proc = subprocess.run(
        [sys.executable, str(fx["task_dir"] / "benchmark.py"),
         *mod["arguments"](huge_cand, huge_out, settings)],
        capture_output=True, text=True, timeout=60,
    )
    assert huge_proc.returncode == 3, (huge_proc.stdout, huge_proc.stderr)
    huge_log_path = huge_out / "build.log"
    assert huge_log_path.stat().st_size <= 256 * 1024 + 4096
    huge_log_text = huge_log_path.read_text(encoding="utf-8")
    assert "build output truncated: omitted" in huge_log_text
    assert "expected ';'" in huge_log_text
    huge_assessed = run_task_protocol(
        fx["task_dir"], _sha256(fx["task_dir"] / "optimization.py"), "assess",
        directory=huge_attempt, settings=settings,
        execution={"status": "failed", "returncode": 3},
    )
    assert huge_assessed["reason"] == "native_build_failed"

    timeout_settings = {**settings, "build_timeout_seconds": 1.0}
    timeout_patch = _make_patch_from_repo(
        fx["repo"], fx["commit"],
        {"csrc/kernels/decode_fast.cpp": "HUGE_TIMEOUT_LOG\n"},
    )
    timeout_attempt = tmp_path / "cpp-timeout-log"
    timeout_attempt.mkdir()
    timeout_cand = timeout_attempt / "candidate.py"
    timeout_cand.write_text(repr(timeout_patch), encoding="utf-8")
    timeout_out = timeout_attempt / "measurement"
    timeout_proc = subprocess.run(
        [sys.executable, str(fx["task_dir"] / "benchmark.py"),
         *mod["arguments"](timeout_cand, timeout_out, timeout_settings)],
        capture_output=True, text=True, timeout=30,
    )
    assert timeout_proc.returncode == 1
    assert (timeout_out / "build.log").is_file()
    assert (timeout_out / "build.log").stat().st_size <= 256 * 1024 + 4096
    assert "build output truncated: omitted" in (timeout_out / "build.log").read_text()

    for case_name, marker in (
        ("disk-full", "INFRA_DISK_FULL"),
        ("missing-compiler", "MISSING_TOOLCHAIN"),
        ("cmake-missing-cxx", "CMAKE_MISSING_CXX"),
        ("opaque-crash", "OPAQUE_BUILD_ERROR"),
    ):
        infra_patch = _make_patch_from_repo(
            fx["repo"], fx["commit"],
            {"csrc/kernels/decode_fast.cpp": f"{marker}\n"},
        )
        infra_attempt = tmp_path / f"cpp-infra-{case_name}"
        infra_attempt.mkdir()
        infra_cand = infra_attempt / "candidate.py"
        infra_cand.write_text(repr(infra_patch), encoding="utf-8")
        infra_out = infra_attempt / "measurement"
        infra_proc = subprocess.run(
            [sys.executable, str(fx["task_dir"] / "benchmark.py"),
             *mod["arguments"](infra_cand, infra_out, settings)],
            capture_output=True, text=True, timeout=60,
        )
        assert infra_proc.returncode == 1, (case_name, infra_proc.stdout, infra_proc.stderr)
        infra_assessed = run_task_protocol(
            fx["task_dir"], _sha256(fx["task_dir"] / "optimization.py"), "assess",
            directory=infra_attempt, settings=settings,
            execution={"status": "failed", "returncode": 1},
        )
        assert infra_assessed["status"] == "infrastructure_failure"
        assert infra_assessed["verdict"] == "INCONCLUSIVE"
        forged_log = (infra_out / "build.log").read_text(encoding="utf-8")
        _write_json(
            infra_out / "result.json",
            {
                **mod["candidate_failure_result"](infra_cand, "native_build_failed"),
                "diagnostic": mod["_extract_build_diagnostic"](forged_log),
                "build_returncode": 1,
                "build_log_sha256": _sha256(infra_out / "build.log"),
                "third_party_sha256": settings["third_party_sha256"],
                "patch_sha256": _sha256(infra_out / "engine.patch"),
                "commit": fx["commit"],
                "tree": receipt["tree"],
            },
        )
        with pytest.raises(ValueError, match="not attributable to candidate native source"):
            mod["assess"](
                infra_attempt, settings, {"status": "failed", "returncode": 3}
            )


def test_pd_decode_search_profile_replays_decode_span_and_rejects_missing_rank(
    tmp_path, monkeypatch,
):
    from inferrsi.harness.manager import _search_profile as profile_manager
    from inferrsi.harness.profiler import search as search_policy
    from inferrsi.harness.profiler import search_evidence
    from inferrsi.harness.records.artifact_primitives import digest, sha256

    fx = _build_native_pd_fixture(tmp_path, monkeypatch)
    msprof_path = tmp_path / "bin-pd/msprof"
    msprof_path.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "out = Path([a for a in sys.argv[1:] if a.startswith('--output=')][0].split('=', 1)[1])\n"
        "prof = json.loads((out.parent / 'measurement/candidate/profile.json').read_bytes())\n"
        "win = prof['window']\n"
        "start_ns = win['start_ns'] + win['epoch_offset_ns']\n"
        "end_ns = win['end_ns'] + win['epoch_offset_ns']\n"
        "mid_ns = (start_ns + end_ns) // 2\n"
        "fmt = lambda ns: f'{ns // 1000}.{ns % 1000:03d}'\n"
        "for cap in sorted(out.glob('PROF_*')):\n"
        "    dev = int(cap.name.split('_')[1])\n"
        "    ms = cap / 'mindstudio_profiler_output'\n"
        "    ms.mkdir(parents=True, exist_ok=True)\n"
        "    (ms / 'op_summary.csv').write_text(\n"
        "        'Device_id,OP Type,Task Type,Task ID,Task Start Time(us),Task Duration(us)\\n'\n"
        "        f'{dev},MatMulV2,AI_CORE,1,{fmt(start_ns)},20\\n'\n"
        "        f'{dev},BeforePrefill,AI_CORE,2,{fmt(start_ns - 5_000_000)},5\\n'\n"
        "        f'{dev},hcom_allReduce_,COMMUNICATION,N/A,{fmt(mid_ns)},10\\n'\n"
        "        f'{dev},hcom_allReduce_,COMMUNICATION,3,{fmt(mid_ns)},10\\n',\n"
        "        encoding='utf-8',\n"
        "    )\n"
        "    (ms / 'op_statistic.csv').write_text(\n"
        "        'Device_id,OP Type,Count,Total Time(us)\\n'\n"
        "        f'{dev},MatMulV2,1,20\\n{dev},BeforePrefill,1,5\\n',\n"
        "        encoding='utf-8',\n"
        "    )\n"
        "    (ms / 'communication_statistic.csv').write_text(\n"
        "        'Device_id,OP Type,Count,Total Time(us)\\n'\n"
        "        f'{dev},hcom_allReduce_,1,10\\n',\n"
        "        encoding='utf-8',\n"
        "    )\n",
        encoding="utf-8",
    )
    msprof_path.chmod(msprof_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    session = tmp_path / "session-pd-profile"
    frozen = session / "frozen"
    shutil.copytree(fx["task_dir"], frozen)
    eval_args = [
        "--prepared", str(fx["prepared"]),
        "--repo", str(fx["repo"]),
        "--model-path", str(fx["model"]),
        "--reference-trial", str(fx["base_trial"]),
        "--reference-identity", str(fx["base_ident"]),
        "--local-ip", "127.0.0.1",
    ]
    settings = run_task_protocol(
        frozen, sha256(frozen / "optimization.py"), "validate_arguments", arguments=eval_args,
    )
    files = {p.relative_to(frozen).as_posix(): sha256(p)
             for p in frozen.rglob("*") if p.is_file()}
    best_rel = "baseline.py"
    shutil.copyfile(frozen / "baseline.py", session / best_rel)
    best_sha = sha256(session / best_rel)
    plan = {
        "schema_version": 2,
        "task_source": "benchmark",
        "candidate_name": "candidate.py",
        "python": sys.executable,
        "baseline_sha256": best_sha,
        "round_limit": 3,
        "evaluation_prefix": [],
        "evaluation_timeout_seconds": 60,
        "final_reserve_seconds": 10,
        "evaluation_settings": settings,
        "frozen_files": files,
        **search_policy.freeze("auto"),
    }
    (session / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    state = {
        "plan_digest": digest(plan),
        "state": "active",
        "deadline": time.time() + 120,
        "best": {"path": best_rel, "sha256": best_sha},
        "rounds": [],
    }
    (session / "state.json").write_text(json.dumps(state), encoding="utf-8")

    profile_manager.capture(session, plan, state)
    receipt = state["search_profiles"][0]
    assert receipt["available"] is True, receipt
    assert receipt["formal_evidence"] is False
    assert receipt["backend"] == "torch_npu"
    assert receipt["decoder"] == search_evidence.MSPROF_PD_DECODE
    assert receipt["coverage"] == "decode_span_first_to_last_token"
    assert receipt["devices"] == [0, 1]
    assert receipt["communication"] is True
    assert receipt["decode_span_ns"] > 0
    assert receipt["operators"] == [
        {"name": "MatMulV2", "calls": 2, "total_us": 40.0},
        {"name": "hcom_allReduce_", "calls": 2, "total_us": 20.0},
    ]
    cap_dir = search_policy.directory(session, receipt["binding"])
    assert (cap_dir / "decode-operators.json").is_file()
    assert not (cap_dir / "measurement/result.json").exists()
    assert not (cap_dir / "measurement/candidate/result.json").exists()
    assert (cap_dir / "measurement/candidate/profile.json").is_file()
    protocol = runpy.run_path(str(frozen / "optimization.py"))
    assert protocol["assess"](
        cap_dir, settings, {"status": "completed", "returncode": 0}
    )["score"] is None
    with pytest.raises(ValueError, match="Checkout receipt"):
        protocol["evaluate_measurement"](
            cap_dir / "measurement", cap_dir / "candidate.py", settings
        )
    receipt_copy = json.loads((cap_dir / "measurement/checkout-receipt.json").read_bytes())
    receipt_copy["diagnostic"] = False
    (cap_dir / "measurement/checkout-receipt.json").write_text(
        json.dumps(receipt_copy), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="diagnostic profile artifacts"):
        protocol["evaluate_measurement"](
            cap_dir / "measurement", cap_dir / "candidate.py", settings
        )
    receipt_copy["diagnostic"] = True
    (cap_dir / "measurement/checkout-receipt.json").write_text(
        json.dumps(receipt_copy), encoding="utf-8"
    )
    prof_path = cap_dir / "measurement/candidate/profile.json"
    prof_orig = json.loads(prof_path.read_bytes())
    assert protocol["evaluate_measurement"](
        cap_dir / "measurement", cap_dir / "candidate.py", settings, diagnostic=True
    )["status"] == "profiled"
    prof_path.write_text(json.dumps({**prof_orig, "pd_metrics": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing prefill/decode sections in pd_metrics"):
        protocol["evaluate_measurement"](
            cap_dir / "measurement", cap_dir / "candidate.py", settings, diagnostic=True
        )
    prof_path.write_text(
        json.dumps({
            **prof_orig,
            "pd_summary": {**prof_orig["pd_summary"], "external_kv_hit_ratio": 0.99999},
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pd_summary mismatch"):
        protocol["evaluate_measurement"](
            cap_dir / "measurement", cap_dir / "candidate.py", settings, diagnostic=True
        )
    prof_path.write_text(json.dumps(prof_orig), encoding="utf-8")
    for field in ("challenge", "launch_pids", "attestation_sha256"):
        mutated_before = dict(prof_orig["session_continuity"]["before"])
        mutated_before.pop(field)
        prof_path.write_text(
            json.dumps({
                **prof_orig,
                "session_continuity": {
                    **prof_orig["session_continuity"],
                    "before": mutated_before,
                },
            }),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Session attestation"):
            protocol["evaluate_measurement"](
                cap_dir / "measurement", cap_dir / "candidate.py", settings, diagnostic=True
            )
    prof_path.write_text(json.dumps(prof_orig), encoding="utf-8")

    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.setenv("INFERRSI_TEST_DECODE_TRACE_DEVICES", "40,41")
    state_wrong_dev = {
        **state,
        "rounds": [{"kind": "round", "selection": {"outcome": "adopted", "score": 1.15,
                    "best_score_before": 1.0}, "assessment": {"verdict": "PASS"},
                    "best_after": {"sha256": best_sha}}],
        "search_profiles": [],
    }
    profile_manager.capture(session, plan, state_wrong_dev, before_round=2)
    wrong_dev_receipt = state_wrong_dev["search_profiles"][0]
    assert wrong_dev_receipt["available"] is False
    assert wrong_dev_receipt["reason"] == "incomplete_device_coverage"
    monkeypatch.delenv("INFERRSI_TEST_DECODE_TRACE_DEVICES", raising=False)

    monkeypatch.setenv("INFERRSI_TEST_DECODE_TRACE_RANKS", "1")
    state_miss = {
        **state,
        "rounds": [
            {"kind": "round", "selection": {"outcome": "adopted", "score": 1.15,
             "best_score_before": 1.0}, "assessment": {"verdict": "PASS"},
             "best_after": {"sha256": best_sha}},
            {"kind": "round", "selection": {"outcome": "adopted", "score": 1.2,
             "best_score_before": 1.15}, "assessment": {"verdict": "PASS"},
             "best_after": {"sha256": best_sha}},
        ],
        "search_profiles": [],
    }
    profile_manager.capture(session, plan, state_miss, before_round=3)
    miss_receipt = state_miss["search_profiles"][0]
    assert miss_receipt["available"] is False
    assert miss_receipt["reason"] == "incomplete_device_coverage"


def test_pd_decode_cross_proxy_assess_is_inconclusive_and_box_reference_enables_box(
    tmp_path, monkeypatch
):
    fx = _build_pd_fixture(tmp_path, monkeypatch, profile="a2-box")
    bench = load_task_module("qwen4-35b-pd-decode-npu", "benchmark")
    opt = runpy.run_path(str(fx["task_dir"] / "optimization.py"))

    def _clone_trial_as_box(src_trial: Path, src_ident: Path, dst_prefix: str, *, session_id: str):
        dst_trial = tmp_path / f"{dst_prefix}-trial"
        shutil.copytree(src_trial, dst_trial)
        ident = json.loads(src_ident.read_bytes())
        ident["launch_session_id"] = session_id
        ident["service_lifetime"] = "box"
        ident["proxy_mode"] = "box_pd_proxy"
        ident["proxy_implementation"] = "inferrsi.box.repos.vllm_common.pd_proxy.PDProxy"
        ident["box_proxy_sha256"] = "c" * 64
        ident["proxy_concurrency_model"] = "threading_http_server_backlog_128"
        ident["proxy_workers"] = None
        dst_ident = tmp_path / f"{dst_prefix}-ident.json"
        raw_ident = json.dumps(ident, indent=2).encode("utf-8")
        dst_ident.write_bytes(raw_ident)
        ident_sha = hashlib.sha256(raw_ident).hexdigest()

        result_path = dst_trial / "result.json"
        doc = json.loads(result_path.read_bytes())
        doc["service_identity_sha256"] = ident_sha
        doc["trial_nonce"] = f"nonce-{dst_prefix}"
        for phase_rows in (
            doc["warmups"],
            doc["quality_probe"]["requests"],
            *(c["requests"] for c in doc["cohorts"]),
        ):
            for row in phase_rows:
                prefix_parts = row["prefix_nonce"].split(":")
                new_nonce = f"{prefix_parts[0]}:{prefix_parts[1]}:{doc['trial_nonce']}"
                row["prefix_nonce"] = new_nonce
                row["prompt_head_preview"] = (
                    f"PREFIX_NONCE::{new_nonce}\n"
                    + row["prompt_head_preview"].split("\n", 1)[1]
                )
                row["prompt_head_sha256"] = hashlib.sha256(
                    f"{dst_prefix}:{row['id']}".encode("utf-8")
                ).hexdigest()
                (dst_trial / f"{row['id']}.json").write_text(json.dumps(row), encoding="utf-8")
        for att_key in ("before", "after"):
            att = doc["session_continuity"][att_key]
            att["launch_session_id"] = session_id
            payload = (
                f"{session_id}:{att['launch_pids']['prefill']}:{att['launch_pids']['decode']}:"
                f"{att['launch_pids']['proxy']}:{att['proxy_port']}:{att['prefill_port']}:"
                f"{att['decode_port']}:{att['challenge']}"
            ).encode("utf-8")
            att["attestation_sha256"] = hashlib.sha256(payload).hexdigest()
        result_path.write_text(json.dumps(doc), encoding="utf-8")
        return dst_trial, dst_ident

    box_base_trial, box_base_ident = _clone_trial_as_box(
        fx["base_trial"], fx["base_ident"], "box-base", session_id="1" * 32
    )
    box_cand_trial, box_cand_ident = _clone_trial_as_box(
        fx["base_trial"], fx["base_ident"], "box-cand", session_id="2" * 32
    )
    _set_trial_timings(box_cand_trial, ttft_ms=100, tpot_ms=8, decode_span_s=0.3)

    cross = bench.assess(
        fx["prepared"],
        [fx["base_trial"]],
        [box_cand_trial],
        baseline_identity=[fx["base_ident"]],
        candidate_identity=[box_cand_ident],
    )
    assert cross["verdict"] == "INCONCLUSIVE"
    assert cross["speedup"] is None
    assert any("proxy_mode differ" in r for r in cross["reasons"])

    same_box = bench.assess(
        fx["prepared"],
        [box_base_trial],
        [box_cand_trial],
        baseline_identity=[box_base_ident],
        candidate_identity=[box_cand_ident],
    )
    assert same_box["verdict"] == "PASS"
    assert same_box["speedup"] > 1.0

    cold_only_settings = opt["validate_arguments"](
        [
            "--prepared", str(fx["prepared"]),
            "--repo", str(fx["repo"]),
            "--model-path", str(fx["model"]),
            "--reference-trial", str(fx["base_trial"]),
            "--reference-identity", str(fx["base_ident"]),
            "--local-ip", "127.0.0.1",
        ]
    )
    assert cold_only_settings["box_ineligible_reason"] == "missing_box_proxy_baseline"
    assert "box_reference_files" not in cold_only_settings

    box_settings = opt["validate_arguments"](
        [
            "--prepared", str(fx["prepared"]),
            "--repo", str(fx["repo"]),
            "--model-path", str(fx["model"]),
            "--reference-trial", str(fx["base_trial"]),
            "--reference-identity", str(fx["base_ident"]),
            "--box-reference-trial", str(box_base_trial),
            "--box-reference-identity", str(box_base_ident),
            "--local-ip", "127.0.0.1",
        ]
    )
    assert "box_ineligible_reason" not in box_settings
    assert "box_reference_files" in box_settings
    cli_args = opt["arguments"](tmp_path / "c.py", tmp_path / "out", box_settings)
    assert "--box-reference-trial" in cli_args
    assert "--box-reference-identity" in cli_args

    with pytest.raises(ValueError, match="external_script proxy"):
        opt["validate_arguments"](
            [
                "--prepared", str(fx["prepared"]),
                "--repo", str(fx["repo"]),
                "--model-path", str(fx["model"]),
                "--reference-trial", str(box_base_trial),
                "--reference-identity", str(box_base_ident),
                "--local-ip", "127.0.0.1",
            ]
        )


def test_pd_decode_service_failure_attribution_interleaved_ops_and_vetoes(tmp_path):
    protocol = runpy.run_path(str(PD_TASK_DIR / "optimization.py"))
    rel = "vllm_ascend/ops/decode_op.py"
    base_source = (
        "import torch\n"
        "\n"
        "def run_decode_op(x, flag=False):\n"
        "    return torch.ops._C_ascend.mega_moe(\n"
        "        x,\n"
        "        flag=flag,\n"
        "    )\n"
        "\n"
        "def run_single_op(x, mask=None):\n"
        "    if mask is None:\n"
        "        return torch.ops._C_ascend.single_op(x, mask=mask)\n"
        "    return torch.ops._C_ascend.single_op(x, mask=True)\n"
        "\n"
        "class DecodeLayer:\n"
        "    def forward(self, x, mask=None):\n"
        "        return x\n"
        "\n"
        "def unrelated_helper(x):\n"
        "    return x\n"
    )
    repo = tmp_path / "repo"
    commit = _init_git_repo(repo, {"vllm_ascend/__init__.py": "", rel: base_source})

    def run_case(name, edited_source, log_text, offset=0):
        case_dir = tmp_path / name
        case_dir.mkdir()
        patch = _make_patch_from_repo(repo, commit, {rel: edited_source})
        (case_dir / "engine.patch").write_text(patch, encoding="utf-8")
        (case_dir / "server.log").write_bytes(log_text.encode("utf-8"))
        return protocol["service_failure"](case_dir, repo, commit, offset), case_dir

    direct_edit = base_source.replace("flag=flag,", "flag=x.missing_flag,")
    tp0 = "(Worker_TP0_EP0 pid=101) ERROR 01-02 09:00:00 [multiproc_executor.py:1] "
    tp1 = "(Worker_TP1_EP1 pid=102) ERROR 01-02 09:00:00 [multiproc_executor.py:1] "
    interleaved_log = "".join(
        [
            tp0 + "Traceback (most recent call last):\n",
            tp0 + f'  File "{repo / rel}", line 6, in run_decode_op\n',
            tp1 + "Traceback (most recent call last):\n",
            tp1 + '  File "/pkg/vllm/v1/worker/worker.py", line 10, in execute\n',
            tp1 + "    self.model_runner.execute_model()\n",
            tp1 + '  File "/pkg/vllm/v1/worker/worker.py", line 20, in execute\n',
            tp1 + "    self.model_runner.execute_model()\n",
            tp1 + '  File "/pkg/vllm/v1/worker/worker.py", line 30, in execute\n',
            tp0 + "    flag=x.missing_flag,\n",
            tp0 + "AttributeError: 'Tensor' object has no attribute 'missing_flag'\n",
        ]
    )
    direct_res, direct_dir = run_case("interleaved", direct_edit, interleaved_log)
    assert direct_res is not None
    assert direct_res["diagnostic"] == f"AttributeError at {rel}:6"
    assert direct_res["log"] == "server.log"
    assert direct_res["log_sha256"] == _sha256(direct_dir / "server.log")
    assert direct_res["patch_sha256"] == _sha256(direct_dir / "engine.patch")

    spliced_log = "".join(
        [
            tp1 + "Traceback (most recent call last):\n",
            tp1 + f'  File "{repo / rel}", line 6, in run_decode_op\n',
            tp0 + "AttributeError: 'Tensor' object has no attribute 'missing_flag'\n",
        ]
    )
    assert run_case("spliced", direct_edit, spliced_log)[0] is None

    multiline_edit = base_source.replace("flag=flag,", "flag=True,")
    ops_trace = "".join(
        [
            tp0 + "Traceback (most recent call last):\n",
            tp0 + f'  File "{repo / rel}", line 4, in run_decode_op\n',
            tp0 + "    return torch.ops._C_ascend.mega_moe(\n",
            tp0 + '  File "/pkg/torch/_ops.py", line 1209, in __call__\n',
            tp0 + "    return self._op(*args, **kwargs)\n",
            tp0 + "RuntimeError: call aclnnMegaMoe failed: weight1 shape dim mismatch\n",
        ]
    )
    multiline_res, _ = run_case("multiline-ops", multiline_edit, ops_trace)
    assert multiline_res is not None
    assert multiline_res["diagnostic"] == f"RuntimeError at {rel}:4"

    single_line_edit = base_source.replace(
        "return torch.ops._C_ascend.mega_moe(",
        "return torch.ops._C_ascend.mega_moe_v2(",
    )
    single_res, _ = run_case("single-ops", single_line_edit, ops_trace)
    assert single_res is not None
    assert single_res["diagnostic"] == f"RuntimeError at {rel}:4"

    aclnn_param_trace = "".join(
        [
            tp0 + "Traceback (most recent call last):\n",
            tp0 + f'  File "{repo / rel}", line 4, in run_decode_op\n',
            tp0 + "    return torch.ops._C_ascend.mega_moe(\n",
            tp0 + '  File "/pkg/torch/_ops.py", line 1209, in __call__\n',
            tp0 + "    return self._op(*args, **kwargs)\n",
            tp0 + "RuntimeError: call aclnnOp failed, "
            "AclNN_Parameter_Error(EZ1001): invalid mode\n",
        ]
    )
    aclnn_param_res, _ = run_case("aclnn-param", multiline_edit, aclnn_param_trace)
    assert aclnn_param_res is not None
    assert aclnn_param_res["diagnostic"] == f"RuntimeError at {rel}:4"
    cosmetic_param = base_source.replace("flag=flag,", "flag = flag,")
    assert run_case("aclnn-param-cosmetic", cosmetic_param, aclnn_param_trace)[0] is None

    validation_trace = "".join(
        [
            tp0 + "Traceback (most recent call last):\n",
            tp0 + f'  File "{repo / rel}", line 4, in run_decode_op\n',
            tp0 + "    return torch.ops._C_ascend.mega_moe(\n",
            tp0 + "pydantic_core._pydantic_core.ValidationError: "
            "1 validation error for ModelConfig\n",
        ]
    )
    val_res, _ = run_case("validation-err", multiline_edit, validation_trace)
    assert val_res is not None
    assert val_res["diagnostic"] == f"ValidationError at {rel}:4"

    sig_edit = base_source.replace("def run_decode_op(x, flag=False):", "def run_decode_op(x):")
    sig_trace = "".join(
        [
            tp0 + "Traceback (most recent call last):\n",
            tp0 + '  File "/pkg/vllm/v1/worker/model_runner.py", line 99, in execute\n',
            tp0 + "    return model.run_decode_op(x, flag=True)\n",
            tp0 + "TypeError: run_decode_op() got an unexpected keyword argument 'flag'\n",
        ]
    )
    sig_res, _ = run_case("sig-type-error", sig_edit, sig_trace)
    assert sig_res is not None
    assert sig_res["diagnostic"] == f"TypeError at {rel}:3"
    sig_cosmetic = base_source.replace(
        "def run_decode_op(x, flag=False):", "def run_decode_op(x,  flag=False):"
    )
    assert run_case("sig-cosmetic", sig_cosmetic, sig_trace)[0] is None

    single_op_trace = "".join(
        [
            tp0 + "Traceback (most recent call last):\n",
            tp0 + f'  File "{repo / rel}", line 11, in run_single_op\n',
            tp0 + "    return torch.ops._C_ascend.single_op(x, mask=mask)\n",
            tp0 + '  File "/pkg/torch/_ops.py", line 1209, in __call__\n',
            tp0 + "    return self._op(*args, **kwargs)\n",
            tp0 + "RuntimeError: single_op shape mismatch on mask tensor\n",
        ]
    )
    single_cosmetic = base_source.replace(
        "return torch.ops._C_ascend.single_op(x, mask=mask)",
        "return torch.ops._C_ascend.single_op(x, mask = mask)  # note",
    ).replace("return x\n", "return x + 1\n", 1)
    assert run_case("single-line-cosmetic", single_cosmetic, single_op_trace)[0] is None

    cross_branch_edit = base_source.replace(
        "return torch.ops._C_ascend.single_op(x, mask=mask)",
        "return torch.ops._C_ascend.single_op(x, mask = mask)",
    ).replace(
        "return torch.ops._C_ascend.single_op(x, mask=True)",
        "return torch.ops._C_ascend.single_op(x, mask=mask)",
    )
    assert run_case("cross-branch-cosmetic", cross_branch_edit, single_op_trace)[0] is None

    cond_and_sibling_edit = base_source.replace(
        "    if mask is None:\n"
        "        return torch.ops._C_ascend.single_op(x, mask=mask)\n"
        "    return torch.ops._C_ascend.single_op(x, mask=True)\n",
        "    if None is mask:\n"
        "        return torch.ops._C_ascend.single_op(x, mask = mask)\n"
        "    fallback = True\n"
        "    return torch.ops._C_ascend.single_op(x, mask=fallback)\n",
    )
    assert run_case("cond-and-sibling-cosmetic", cond_and_sibling_edit, single_op_trace)[0] is None

    cond_sibling_pos_trace = single_op_trace.replace("line 11", "line 13")
    cond_sibling_pos, _ = run_case(
        "cond-and-sibling-positive", cond_and_sibling_edit, cond_sibling_pos_trace
    )
    assert cond_sibling_pos is not None
    assert cond_sibling_pos["diagnostic"] == f"RuntimeError at {rel}:13"

    multi_if_repo = tmp_path / "repo-multi-if"
    multi_if_base = (
        "def run_branches(x, a, b):\n"
        "    if a:\n"
        "        return int(x, base=10)\n"
        "    if b:\n"
        "        return int(x, base=16)\n"
        "    return 0\n"
    )
    multi_if_commit = _init_git_repo(
        multi_if_repo, {"vllm_ascend/__init__.py": "", rel: multi_if_base}
    )
    multi_if_cand = (
        "def run_branches(x, a, b):\n"
        "    if not (not a):\n"
        "        return int(x, base = 10)\n"
        "    if not (not b):\n"
        "        return int(x, base = 16)\n"
        "    extra = 1\n"
        "    return extra\n"
    )
    multi_if_dir = tmp_path / "ambiguous-multi-if"
    multi_if_dir.mkdir()
    (multi_if_dir / "engine.patch").write_text(
        _make_patch_from_repo(multi_if_repo, multi_if_commit, {rel: multi_if_cand}),
        encoding="utf-8",
    )
    (multi_if_dir / "server.log").write_text(
        "".join(
            [
                tp0 + "Traceback (most recent call last):\n",
                tp0 + f'  File "{multi_if_repo / rel}", line 3, in run_branches\n',
                tp0 + "    return int(x, base = 10)\n",
                tp0 + "ValueError: invalid literal for int() with base 10: 'xx'\n",
            ]
        ),
        encoding="utf-8",
    )
    assert protocol["service_failure"](multi_if_dir, multi_if_repo, multi_if_commit, 0) is None

    reordered_try_base = (
        "def run_try(x):\n"
        "    try:\n"
        "        return int(x, base=10)\n"
        "    except ValueError:\n"
        "        return int(x, base=16)\n"
        "    except TypeError:\n"
        "        return int(x, base=8)\n"
    )
    reordered_try_repo = tmp_path / "repo-reordered-try"
    reordered_try_commit = _init_git_repo(
        reordered_try_repo, {"vllm_ascend/__init__.py": "", rel: reordered_try_base}
    )
    reordered_try_cand = (
        "def run_try(x):\n"
        "    try:\n"
        "        return int(x, base=10)\n"
        "    except TypeError:\n"
        "        return int(x, base = 8)\n"
        "    except ValueError:\n"
        "        return int(x, base = 16)\n"
    )
    reordered_try_dir = tmp_path / "reordered-try"
    reordered_try_dir.mkdir()
    (reordered_try_dir / "engine.patch").write_text(
        _make_patch_from_repo(reordered_try_repo, reordered_try_commit, {rel: reordered_try_cand}),
        encoding="utf-8",
    )
    (reordered_try_dir / "server.log").write_text(
        "".join(
            [
                tp0 + "Traceback (most recent call last):\n",
                tp0 + f'  File "{reordered_try_repo / rel}", line 5, in run_try\n',
                tp0 + "    return int(x, base = 8)\n",
                tp0 + "ValueError: invalid literal for int() with base 8: 'xx'\n",
            ]
        ),
        encoding="utf-8",
    )
    assert (
        protocol["service_failure"](reordered_try_dir, reordered_try_repo, reordered_try_commit, 0)
        is None
    )

    matrix_base = (
        "def run_two_if(x, mask):\n"
        "    if mask is None:\n"
        "        return int(x, base=10)\n"
        "    if mask is not None:\n"
        "        return int(x, base=16)\n"
    )
    matrix_repo = tmp_path / "repo-two-if-matrix"
    matrix_commit = _init_git_repo(
        matrix_repo, {"vllm_ascend/__init__.py": "", rel: matrix_base}
    )
    for rw1 in (False, True):
        for rw2 in (False, True):
            for swap in (False, True):
                cond1 = "None is mask" if rw1 else "mask is None"
                cond2 = "None is not mask" if rw2 else "mask is not None"
                b1 = [f"    if {cond1}:", "        return int(x, base=10)"]
                b2 = [f"    if {cond2}:", "        return int(x, base=16)"]
                lines = ["def run_two_if(x, mask):", *(b2 + b1 if swap else b1 + b2)]
                cand_src = "\n".join(lines) + "\n"
                if cand_src == matrix_base:
                    cand_src = cand_src.replace("base=10", "base = 10")
                call_line = 5 if swap else 3
                case_dir = tmp_path / f"two-if-{int(rw1)}{int(rw2)}{int(swap)}"
                case_dir.mkdir()
                (case_dir / "engine.patch").write_text(
                    _make_patch_from_repo(matrix_repo, matrix_commit, {rel: cand_src}),
                    encoding="utf-8",
                )
                (case_dir / "server.log").write_text(
                    "".join(
                        [
                            tp0 + "Traceback (most recent call last):\n",
                            tp0
                            + f'  File "{matrix_repo / rel}", line {call_line}, in run_two_if\n',
                            tp0 + "    return int(x, base=10)\n",
                            tp0 + "ValueError: invalid literal for int() with base 10: 'xx'\n",
                        ]
                    ),
                    encoding="utf-8",
                )
                assert (
                    protocol["service_failure"](case_dir, matrix_repo, matrix_commit, 0) is None
                )
    for label, rw1, swap in (("plain", False, False), ("rw1-swap", True, True)):
        cond1 = "None is mask" if rw1 else "mask is None"
        b1 = [f"    if {cond1}:", "        return int(x, base=2)"]
        b2 = ["    if mask is not None:", "        return int(x, base=16)"]
        cand_src = "\n".join(["def run_two_if(x, mask):", *(b2 + b1 if swap else b1 + b2)]) + "\n"
        call_line = 5 if swap else 3
        pos_dir = tmp_path / f"two-if-pos-{label}"
        pos_dir.mkdir()
        (pos_dir / "engine.patch").write_text(
            _make_patch_from_repo(matrix_repo, matrix_commit, {rel: cand_src}),
            encoding="utf-8",
        )
        (pos_dir / "server.log").write_text(
            "".join(
                [
                    tp0 + "Traceback (most recent call last):\n",
                    tp0 + f'  File "{matrix_repo / rel}", line {call_line}, in run_two_if\n',
                    tp0 + "    return int(x, base=2)\n",
                    tp0 + "ValueError: invalid literal for int() with base 2: 'xx'\n",
                ]
            ),
            encoding="utf-8",
        )
        pos_res = protocol["service_failure"](pos_dir, matrix_repo, matrix_commit, 0)
        assert pos_res is not None
        assert pos_res["diagnostic"] == f"ValueError at {rel}:{call_line}"

    moved_base = (
        "def run_moved(x, mask):\n"
        "    if mask.shape[0] > 0:\n"
        "        return x\n"
        "    y = 1\n"
        "    return y\n"
    )
    moved_repo = tmp_path / "repo-moved-block"
    moved_commit = _init_git_repo(moved_repo, {"vllm_ascend/__init__.py": "", rel: moved_base})
    moved_cand = (
        "def run_moved(x, mask):\n"
        "    y = 1\n"
        "    if mask.shape[0] > 0:\n"
        "        return x\n"
        "    return y\n"
    )
    moved_dir = tmp_path / "moved-block-unchanged"
    moved_dir.mkdir()
    (moved_dir / "engine.patch").write_text(
        _make_patch_from_repo(moved_repo, moved_commit, {rel: moved_cand}),
        encoding="utf-8",
    )
    (moved_dir / "server.log").write_text(
        "".join(
            [
                tp0 + "Traceback (most recent call last):\n",
                tp0 + f'  File "{moved_repo / rel}", line 3, in run_moved\n',
                tp0 + "    if mask.shape[0] > 0:\n",
                tp0 + "AttributeError: 'NoneType' object has no attribute 'shape'\n",
            ]
        ),
        encoding="utf-8",
    )
    assert protocol["service_failure"](moved_dir, moved_repo, moved_commit, 0) is None

    wrapped_cand = (
        "def run_moved(x, mask):\n"
        "    y = 1\n"
        "    with ctx():\n"
        "        if mask.shape[0] > 0:\n"
        "            return x\n"
        "    return y\n"
    )
    wrapped_dir = tmp_path / "moved-block-wrapped"
    wrapped_dir.mkdir()
    (wrapped_dir / "engine.patch").write_text(
        _make_patch_from_repo(moved_repo, moved_commit, {rel: wrapped_cand}),
        encoding="utf-8",
    )
    (wrapped_dir / "server.log").write_text(
        "".join(
            [
                tp0 + "Traceback (most recent call last):\n",
                tp0 + f'  File "{moved_repo / rel}", line 4, in run_moved\n',
                tp0 + "        if mask.shape[0] > 0:\n",
                tp0 + "AttributeError: 'NoneType' object has no attribute 'shape'\n",
            ]
        ),
        encoding="utf-8",
    )
    assert protocol["service_failure"](wrapped_dir, moved_repo, moved_commit, 0) is None

    moved_pos_cand = (
        "def run_moved(x, mask):\n"
        "    y = 1\n"
        "    if mask.bad_attr > 0:\n"
        "        return x\n"
        "    return y\n"
    )
    moved_pos_dir = tmp_path / "moved-block-pos"
    moved_pos_dir.mkdir()
    (moved_pos_dir / "engine.patch").write_text(
        _make_patch_from_repo(moved_repo, moved_commit, {rel: moved_pos_cand}),
        encoding="utf-8",
    )
    (moved_pos_dir / "server.log").write_text(
        "".join(
            [
                tp0 + "Traceback (most recent call last):\n",
                tp0 + f'  File "{moved_repo / rel}", line 3, in run_moved\n',
                tp0 + "    if mask.bad_attr > 0:\n",
                tp0 + "AttributeError: 'NoneType' object has no attribute 'bad_attr'\n",
            ]
        ),
        encoding="utf-8",
    )
    moved_pos_res = protocol["service_failure"](moved_pos_dir, moved_repo, moved_commit, 0)
    assert moved_pos_res is not None
    assert moved_pos_res["diagnostic"] == f"AttributeError at {rel}:3"

    elif_base = (
        "def run_elif(x, mask):\n"
        "    if mask is None:\n"
        "        return int(x, base=10)\n"
        "    elif mask == 1:\n"
        "        return int(x, base=16)\n"
        "    else:\n"
        "        return int(x, base=8)\n"
    )
    elif_repo = tmp_path / "repo-elif-swap"
    elif_commit = _init_git_repo(elif_repo, {"vllm_ascend/__init__.py": "", rel: elif_base})
    elif_cand = (
        "def run_elif(x, mask):\n"
        "    if mask == 1:\n"
        "        return int(x, base=16)\n"
        "    elif mask is None:\n"
        "        return int(x, base=10)\n"
        "    else:\n"
        "        return int(x, base=8)\n"
    )
    elif_dir = tmp_path / "elif-swap"
    elif_dir.mkdir()
    (elif_dir / "engine.patch").write_text(
        _make_patch_from_repo(elif_repo, elif_commit, {rel: elif_cand}),
        encoding="utf-8",
    )
    (elif_dir / "server.log").write_text(
        "".join(
            [
                tp0 + "Traceback (most recent call last):\n",
                tp0 + f'  File "{elif_repo / rel}", line 5, in run_elif\n',
                tp0 + "    return int(x, base=10)\n",
                tp0 + "ValueError: invalid literal for int() with base 10: 'xx'\n",
            ]
        ),
        encoding="utf-8",
    )
    assert protocol["service_failure"](elif_dir, elif_repo, elif_commit, 0) is None

    replaced_def_base = (
        "def old_helper():\n"
        "    return 1\n\n"
        "def entry(x):\n"
        "    return x\n"
    )
    replaced_def_repo = tmp_path / "repo-replaced-def"
    replaced_def_commit = _init_git_repo(
        replaced_def_repo, {"vllm_ascend/__init__.py": "", rel: replaced_def_base}
    )
    replaced_def_cand = (
        "def new_kernel(x):\n"
        "    return 1 / 0\n\n"
        "def entry(x):\n"
        "    return new_kernel(x)\n"
    )
    replaced_def_dir = tmp_path / "replaced-def"
    replaced_def_dir.mkdir()
    (replaced_def_dir / "engine.patch").write_text(
        _make_patch_from_repo(replaced_def_repo, replaced_def_commit, {rel: replaced_def_cand}),
        encoding="utf-8",
    )
    (replaced_def_dir / "server.log").write_text(
        "".join(
            [
                tp0 + "Traceback (most recent call last):\n",
                tp0 + f'  File "{replaced_def_repo / rel}", line 5, in entry\n',
                tp0 + "    return new_kernel(x)\n",
                tp0 + f'  File "{replaced_def_repo / rel}", line 2, in new_kernel\n',
                tp0 + "    return 1 / 0\n",
                tp0 + "ZeroDivisionError: division by zero\n",
            ]
        ),
        encoding="utf-8",
    )
    replaced_def_res = protocol["service_failure"](
        replaced_def_dir, replaced_def_repo, replaced_def_commit, 0
    )
    assert replaced_def_res is not None
    assert replaced_def_res["diagnostic"] == f"ZeroDivisionError at {rel}:2"

    other_branch_trace = single_op_trace.replace("line 11", "line 12")
    other_branch_res, _ = run_case("other-branch-semantic", cross_branch_edit, other_branch_trace)
    assert other_branch_res is not None
    assert other_branch_res["diagnostic"] == f"RuntimeError at {rel}:12"

    single_semantic = base_source.replace(
        "return torch.ops._C_ascend.single_op(x, mask=mask)",
        "return torch.ops._C_ascend.single_op(x, mask=x)",
    )
    single_sem_res, _ = run_case("single-line-semantic", single_semantic, single_op_trace)
    assert single_sem_res is not None
    assert single_sem_res["diagnostic"] == f"RuntimeError at {rel}:11"

    arity_fixed = tp0 + "TypeError: Layer.forward() takes 3 positional arguments but 5 were given\n"
    arity_range = (
        tp1 + "TypeError: Layer.forward() takes from 2 to 3 positional arguments but 5 were given\n"
    )
    mixed_fwd, _ = run_case(
        "mixed-arity-fwd", direct_edit, interleaved_log + arity_fixed + arity_range
    )
    assert mixed_fwd is not None
    assert mixed_fwd["diagnostic"] == f"AttributeError at {rel}:6"
    mixed_rev, _ = run_case(
        "mixed-arity-rev", direct_edit, interleaved_log + arity_range + arity_fixed
    )
    assert mixed_rev is not None
    assert mixed_rev["diagnostic"] == f"AttributeError at {rel}:6"

    optional_edit = base_source.replace(
        "def forward(self, x, mask=None):",
        "def forward(self, x, mask=None, extra=False):",
    )
    for cname, msg in (
        (
            "other-class-kw",
            "TypeError: UnrelatedLayer.forward() got an unexpected keyword argument 'mask'",
        ),
        (
            "same-class-still-accepts",
            "TypeError: DecodeLayer.forward() got an unexpected keyword argument 'mask'",
        ),
        (
            "same-class-arity-mismatch",
            "TypeError: DecodeLayer.forward() takes 2 positional arguments but 3 were given",
        ),
    ):
        trace = tp0 + "Traceback (most recent call last):\n" + tp0 + msg + "\n"
        assert run_case(f"sig-opt-{cname}", optional_edit, trace)[0] is None

    removed_mask_edit = base_source.replace(
        "def forward(self, x, mask=None):",
        "def forward(self, x):",
    )
    wrong_class_trace = (
        tp0 + "Traceback (most recent call last):\n"
        + tp0 + "TypeError: UnrelatedLayer.forward() got an unexpected keyword argument 'mask'\n"
    )
    assert run_case("sig-wrong-class", removed_mask_edit, wrong_class_trace)[0] is None

    right_class_kw_trace = (
        tp0 + "Traceback (most recent call last):\n"
        + tp0 + "TypeError: DecodeLayer.forward() got an unexpected keyword argument 'mask'\n"
    )
    right_kw_res, _ = run_case("sig-right-class-kw", removed_mask_edit, right_class_kw_trace)
    assert right_kw_res is not None
    assert right_kw_res["diagnostic"] == f"TypeError at {rel}:15"

    right_class_arity_trace = (
        tp0 + "Traceback (most recent call last):\n"
        + tp0 + "TypeError: DecodeLayer.forward() takes 2 positional arguments but 3 were given\n"
    )
    right_arity_res, _ = run_case(
        "sig-right-class-arity", removed_mask_edit, right_class_arity_trace
    )
    assert right_arity_res is not None
    assert right_arity_res["diagnostic"] == f"TypeError at {rel}:15"

    required_mask_edit = base_source.replace(
        "def forward(self, x, mask=None):",
        "def forward(self, x, mask):",
    )
    missing_mask_trace = (
        tp0 + "Traceback (most recent call last):\n"
        + tp0 + "TypeError: DecodeLayer.forward() missing 1 required positional argument: 'mask'\n"
    )
    missing_mask_res, _ = run_case("sig-missing-mask", required_mask_edit, missing_mask_trace)
    assert missing_mask_res is not None
    assert missing_mask_res["diagnostic"] == f"TypeError at {rel}:15"
    missing_old_req_trace = (
        tp0 + "Traceback (most recent call last):\n"
        + tp0 + "TypeError: DecodeLayer.forward() missing 1 required positional argument: 'x'\n"
    )
    assert run_case("sig-old-required", required_mask_edit, missing_old_req_trace)[0] is None

    cosmetic_edit = base_source.replace("flag=flag,", "flag = flag,")
    assert run_case("cosmetic", cosmetic_edit, ops_trace)[0] is None

    unrelated_edit = base_source.replace("return x\n", "return x + 1\n")
    assert run_case("unrelated", unrelated_edit, ops_trace)[0] is None

    empty_dir = tmp_path / "empty-patch"
    empty_dir.mkdir()
    (empty_dir / "engine.patch").write_bytes(b"")
    (empty_dir / "server.log").write_bytes(ops_trace.encode("utf-8"))
    assert protocol["service_failure"](empty_dir, repo, commit, 0) is None

    for idx, infra_line in enumerate(
        (
            "ERROR HCCL operation timed out; connection lost\n",
            "ERROR: RPC request timed out waiting for worker response\n",
            "ERROR: worker timeout exceeded\n",
            "ERROR runtime: ACL_ERROR_RT_MEMORY_ALLOCATION failed\n",
            tp0 + "OutOfMemoryError: NPU memory exhausted\n",
            tp0 + "RuntimeError: device unavailable\n",
            tp0 + "OSError: no space left on device\n",
        )
    ):
        assert run_case(f"veto-before-{idx}", direct_edit, infra_line + interleaved_log)[0] is None
        assert run_case(f"veto-after-{idx}", direct_edit, interleaved_log + infra_line)[0] is None

    prefix = "ERROR HCCL operation timed out; connection lost\n"
    after_offset, _ = run_case(
        "after-offset", direct_edit, prefix + interleaved_log, offset=len(prefix.encode("utf-8"))
    )
    assert after_offset is not None
    assert after_offset["diagnostic"] == f"AttributeError at {rel}:6"
    assert after_offset["log_offset"] == len(prefix.encode("utf-8"))

    benign_info = "INFO HCCL timeout configured\nERROR plugin configuration: HCCL timeout=30\n"
    benign_res, _ = run_case("benign-info", direct_edit, benign_info + interleaved_log)
    assert benign_res is not None
    assert benign_res["diagnostic"] == f"AttributeError at {rel}:6"

    if os.name == "posix":
        sym_dir = tmp_path / "symlink-log"
        sym_dir.mkdir()
        target_log = tmp_path / "outside.log"
        target_log.write_bytes(interleaved_log.encode("utf-8"))
        (sym_dir / "engine.patch").write_text(
            _make_patch_from_repo(repo, commit, {rel: direct_edit}), encoding="utf-8"
        )
        os.symlink(target_log, sym_dir / "server.log")
        assert protocol["service_failure"](sym_dir, repo, commit, 0) is None


def test_pd_decode_candidate_crashes_spend_round_and_continue_session(
    tmp_path, monkeypatch, capsys
):
    fx = _build_pd_fixture(tmp_path, monkeypatch)
    real_resources = registry.task_resources
    monkeypatch.setattr(
        registry,
        "task_resources",
        lambda name: fx["task_dir"] if name == "qwen4-35b-pd-decode-npu" else real_resources(name),
    )

    session = tmp_path / "session-pd-crash"
    eval_args = shlex.join(
        [
            "--prepared",
            str(fx["prepared"]),
            "--repo",
            str(fx["repo"]),
            "--model-path",
            str(fx["model"]),
            "--reference-trial",
            str(fx["base_trial"]),
            "--reference-identity",
            str(fx["base_ident"]),
            "--local-ip",
            "127.0.0.1",
        ]
    )
    assert (
        cli_main(
            [
                "session",
                "start",
                "benchmark",
                "qwen4-35b-pd-decode-npu",
                "--session",
                str(session),
                "--rounds",
                "4",
                "--max-minutes",
                "10",
                "--evaluation-timeout-seconds",
                "60",
                "--condition",
                "software-control",
                "--knowledge",
                "off",
                "--python",
                sys.executable,
                "--evaluation-args",
                eval_args,
            ]
        )
        == 0
    )
    capsys.readouterr()

    shared_helper = PD_TASK_DIR.parents[1] / "candidate_errors.py"
    plan = json.loads((session / "plan.json").read_bytes())
    assert plan["frozen_files"]["candidate_errors.py"] == _sha256(shared_helper)
    assert _sha256(session / "frozen/candidate_errors.py") == _sha256(shared_helper)

    assert cli_main(diagnosis_args(session, "session")) == 0
    capsys.readouterr()

    def submit(source: str, hypothesis: str) -> dict:
        patch = _make_patch_from_repo(
            fx["repo"], fx["commit"], {"vllm_ascend/decode_tuning.py": source}
        )
        cand = session / "work/candidate.py"
        cand.write_text(repr(patch), encoding="utf-8")
        assert (
            cli_main(
                [
                    "session",
                    "round",
                    "--session",
                    str(session),
                    "--candidate",
                    str(cand),
                    "--hypothesis",
                    hypothesis,
                ]
            )
            == 0
        )
        return _wait_ttft_round(session, capsys)

    r1 = submit("CHUNK_DELAY_S = object().missing\n", "Startup AttributeError candidate")
    assert r1["state"] == "active"
    assert r1["completed_rounds"] == 1
    assert r1["best"]["kind"] == "baseline"
    a1 = r1["latest_observation"]["assessment"]
    assert a1["status"] == "candidate_failure"
    assert a1["verdict"] == "FAIL"
    assert a1["reason"] == "candidate_code_error"
    assert a1["diagnostic"] == "AttributeError at vllm_ascend/decode_tuning.py:1"
    assert a1["score"] is None and a1["eligible"] is False

    r2 = submit("import missing_pd_candidate_backend\n", "Startup ModuleNotFoundError candidate")
    assert r2["state"] == "active"
    assert r2["completed_rounds"] == 2
    assert r2["best"]["kind"] == "baseline"
    a2 = r2["latest_observation"]["assessment"]
    assert a2["status"] == "candidate_failure"
    assert a2["reason"] == "candidate_code_error"
    assert a2["diagnostic"] == "ModuleNotFoundError at vllm_ascend/decode_tuning.py:1"

    request_crash_source = (
        "import sys, traceback\n"
        "try:\n"
        "    raise ValueError('handled startup check')\n"
        "except ValueError:\n"
        "    traceback.print_exc(file=sys.stderr)\n"
        "class BrokenDecodeDelay:\n"
        "    def __float__(self):\n"
        "        return self.missing_runtime_attr\n"
        "CHUNK_DELAY_S = BrokenDecodeDelay()\n"
    )
    r3 = submit(request_crash_source, "Request-phase AttributeError candidate")
    assert r3["state"] == "active"
    assert r3["completed_rounds"] == 3
    assert r3["best"]["kind"] == "baseline"
    a3 = r3["latest_observation"]["assessment"]
    assert a3["status"] == "candidate_failure"
    assert a3["reason"] == "candidate_code_error"
    assert a3["diagnostic"] == "AttributeError at vllm_ascend/decode_tuning.py:8"
    assert a3["score"] is None and a3["eligible"] is False

    r4 = submit("CHUNK_DELAY_S = 0.03\n", "Valid decode step speedup")
    assert r4["state"] == "active"
    assert r4["completed_rounds"] == 4
    assert r4["best"]["candidate_id"] == "candidate-004"
    assert r4["best"]["score"] > 1.5

    assert cli_main(["session", "final", "--session", str(session)]) == 0
    final_status = json.loads(capsys.readouterr().out)
    assert final_status["state"] == "completed"
    summary = json.loads((session / "summary.json").read_bytes())
    assert summary["optimization_speedup"] > 1.5
    state = json.loads((session / "state.json").read_bytes())
    assert [row["assessment"]["reason"] for row in state["rounds"][:3]] == [
        "candidate_code_error",
        "candidate_code_error",
        "candidate_code_error",
    ]
    assert state["rounds"][3]["assessment"]["verdict"] == "PASS"
    assert state["final"]["assessment"]["verdict"] == "PASS"


def test_pd_decode_candidate_crash_tamper_guards_box_and_cleanup_priority(tmp_path, monkeypatch):
    fx = _build_pd_fixture(tmp_path, monkeypatch)
    mod = runpy.run_path(str(fx["task_dir"] / "optimization.py"))
    eval_args = [
        "--prepared",
        str(fx["prepared"]),
        "--repo",
        str(fx["repo"]),
        "--model-path",
        str(fx["model"]),
        "--reference-trial",
        str(fx["base_trial"]),
        "--reference-identity",
        str(fx["base_ident"]),
        "--local-ip",
        "127.0.0.1",
    ]
    settings = mod["validate_arguments"](eval_args)

    oom_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {"vllm_ascend/decode_tuning.py": "raise RuntimeError('NPU out of memory')\n"},
    )
    oom_attempt = tmp_path / "oom-attempt"
    oom_attempt.mkdir()
    oom_cand = oom_attempt / "candidate.py"
    oom_cand.write_text(repr(oom_patch), encoding="utf-8")
    oom_out = oom_attempt / "measurement"
    oom_proc = subprocess.run(
        [
            sys.executable,
            str(fx["task_dir"] / "benchmark.py"),
            *mod["arguments"](oom_cand, oom_out, settings),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert oom_proc.returncode == 1
    assert not (oom_out / "result.json").exists()
    oom_assessed = mod["assess"](oom_attempt, settings, {"status": "failed", "returncode": 1})
    assert oom_assessed["status"] == "infrastructure_failure"
    assert oom_assessed["verdict"] == "INCONCLUSIVE"
    assert oom_assessed["reason"] == "missing_or_failed_evaluation"

    _write_json(
        oom_out / "result.json",
        {
            "diagnostic": "RuntimeError at vllm_ascend/decode_tuning.py:1",
            "log": "server.log",
            "patch_sha256": _sha256(oom_out / "engine.patch"),
            "log_sha256": _sha256(oom_out / "server.log"),
        },
    )
    with pytest.raises(ValueError, match="Invalid candidate failure evidence"):
        mod["assess"](oom_attempt, settings, {"status": "failed", "returncode": 3})

    attr_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {"vllm_ascend/decode_tuning.py": "CHUNK_DELAY_S = object().missing\n"},
    )
    attr_attempt = tmp_path / "attr-attempt"
    attr_attempt.mkdir()
    attr_cand = attr_attempt / "candidate.py"
    attr_cand.write_text(repr(attr_patch), encoding="utf-8")
    attr_out = attr_attempt / "measurement"
    attr_proc = subprocess.run(
        [
            sys.executable,
            str(fx["task_dir"] / "benchmark.py"),
            *mod["arguments"](attr_cand, attr_out, settings),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert attr_proc.returncode == 3, (attr_proc.stdout, attr_proc.stderr)
    attr_assessed = mod["assess"](attr_attempt, settings, {"status": "failed", "returncode": 3})
    assert attr_assessed["status"] == "candidate_failure"
    assert attr_assessed["reason"] == "candidate_code_error"
    assert attr_assessed["diagnostic"] == "AttributeError at vllm_ascend/decode_tuning.py:1"

    original_result = json.loads((attr_out / "result.json").read_bytes())

    (attr_out / "checkout-receipt.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid candidate failure evidence"):
        mod["assess"](attr_attempt, settings, {"status": "failed", "returncode": 3})
    (attr_out / "checkout-receipt.json").unlink()

    (attr_out / "box-receipt.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid candidate failure evidence"):
        mod["assess"](attr_attempt, settings, {"status": "failed", "returncode": 3})
    (attr_out / "box-receipt.json").unlink()

    with pytest.raises(ValueError, match="Invalid candidate failure evidence"):
        mod["assess"](
            attr_attempt,
            settings,
            {"status": "failed", "returncode": 3, "box_execution": {"cleanup_verified": False}},
        )

    for bad_offset in (True, -1, (attr_out / "server.log").stat().st_size):
        _write_json(attr_out / "result.json", {**original_result, "log_offset": bad_offset})
        with pytest.raises(ValueError, match="Invalid candidate failure evidence"):
            mod["assess"](attr_attempt, settings, {"status": "failed", "returncode": 3})
    _write_json(attr_out / "result.json", original_result)

    saved_log = (attr_out / "server.log").read_bytes()
    (attr_out / "server.log").write_bytes(saved_log + b"\nextra\n")
    with pytest.raises(ValueError, match="Invalid candidate failure evidence"):
        mod["assess"](attr_attempt, settings, {"status": "failed", "returncode": 3})
    (attr_out / "server.log").write_bytes(saved_log)

    (attr_out / "build.log").write_text("csrc/a.cpp:1:1: error: boom\n", encoding="utf-8")
    _write_json(
        attr_out / "result.json",
        {
            **mod["candidate_failure_result"](attr_cand, "native_build_failed"),
            "diagnostic": "csrc/a.cpp:1:1: error: boom",
            "build_returncode": 1,
            "build_log_sha256": _sha256(attr_out / "build.log"),
            "third_party_sha256": settings["third_party_sha256"],
            "patch_sha256": _sha256(attr_out / "engine.patch"),
            "commit": fx["commit"],
            "tree": "0" * 40,
        },
    )
    with pytest.raises(ValueError, match="Invalid native build failure evidence"):
        mod["assess"](attr_attempt, settings, {"status": "failed", "returncode": 3})
    (attr_out / "build.log").unlink()
    _write_json(attr_out / "result.json", original_result)

    out_of_scope_patch = _make_patch_from_repo(
        fx["repo"],
        fx["commit"],
        {
            "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py": (
                _FAKE_PD_PROXY + "\nZ = 1\n"
            ),
            "vllm_ascend/decode_tuning.py": "CHUNK_DELAY_S = object().missing\n",
        },
    )
    oos_attempt = tmp_path / "oos-exit3"
    oos_attempt.mkdir()
    oos_cand = oos_attempt / "candidate.py"
    oos_cand.write_text(repr(out_of_scope_patch), encoding="utf-8")
    oos_out = oos_attempt / "measurement"
    shutil.copytree(attr_out, oos_out)
    (oos_out / "engine.patch").write_text(out_of_scope_patch, encoding="utf-8")
    _write_json(
        oos_out / "result.json",
        {**original_result, "patch_sha256": _sha256(oos_out / "engine.patch")},
    )
    with pytest.raises(ValueError, match="outside allowed scope"):
        mod["assess"](oos_attempt, settings, {"status": "failed", "returncode": 3})

    bench = runpy.run_path(str(fx["task_dir"] / "benchmark.py"))
    bench_globals = bench["main"].__globals__
    orig_stop = bench_globals["_stop_launcher_process"]

    def _fail_cleanup(proc, timeout=30.0, **kwargs):
        orig_stop(proc, timeout=timeout, **kwargs)
        raise bench_globals["_CleanupFailureError"]("simulated unconfirmed 1P1D cleanup")

    bench_globals["_stop_launcher_process"] = _fail_cleanup
    cleanup_attempt = tmp_path / "cleanup-attempt"
    cleanup_attempt.mkdir()
    cleanup_cand = cleanup_attempt / "candidate.py"
    cleanup_cand.write_text(repr(attr_patch), encoding="utf-8")
    cleanup_out = cleanup_attempt / "measurement"
    rc_cleanup = bench["main"](mod["arguments"](cleanup_cand, cleanup_out, settings))
    assert rc_cleanup == 86
    assert not (cleanup_out / "result.json").exists()
    cleanup_assessed = mod["assess"](
        cleanup_attempt, settings, {"status": "failed", "returncode": 86}
    )
    assert cleanup_assessed["status"] == "infrastructure_failure"
    assert cleanup_assessed["reason"] == "launcher_cleanup_failed"

    bench_globals["_stop_launcher_process"] = orig_stop
    diag_attempt = tmp_path / "diag-attempt"
    diag_attempt.mkdir()
    diag_cand = diag_attempt / "candidate.py"
    diag_cand.write_text(repr(attr_patch), encoding="utf-8")
    diag_out = diag_attempt / "measurement"
    with pytest.raises(bench_globals["_ServiceFailure"]):
        bench["main"](
            [
                *mod["arguments"](diag_cand, diag_out, settings),
                "--diagnostic-profile",
                "--profile-trace-dir",
                str(diag_attempt / "traces"),
            ]
        )
    assert not (diag_out / "result.json").exists()

    box_ref_trial = tmp_path / "box-ref-trial"
    shutil.copytree(fx["base_trial"], box_ref_trial)
    box_ident = json.loads(fx["base_ident"].read_bytes())
    box_ident["launch_session_id"] = "2" * 32
    box_ident["service_lifetime"] = "box"
    box_ident["proxy_mode"] = "box_pd_proxy"
    box_ident["proxy_implementation"] = "inferrsi.box.repos.vllm_common.pd_proxy.PDProxy"
    box_ident["box_proxy_sha256"] = "c" * 64
    box_ident["proxy_concurrency_model"] = "threading_http_server_backlog_128"
    box_ident["proxy_workers"] = None
    box_ref_ident = tmp_path / "box-ref-ident.json"
    raw_box_ident = json.dumps(box_ident, indent=2).encode("utf-8")
    box_ref_ident.write_bytes(raw_box_ident)
    box_doc = json.loads((box_ref_trial / "result.json").read_bytes())
    box_doc["service_identity_sha256"] = hashlib.sha256(raw_box_ident).hexdigest()
    for att_key in ("before", "after"):
        att = box_doc["session_continuity"][att_key]
        att["launch_session_id"] = "2" * 32
        payload = (
            f"{'2' * 32}:{att['launch_pids']['prefill']}:{att['launch_pids']['decode']}:"
            f"{att['launch_pids']['proxy']}:{att['proxy_port']}:{att['prefill_port']}:"
            f"{att['decode_port']}:{att['challenge']}"
        ).encode("utf-8")
        att["attestation_sha256"] = hashlib.sha256(payload).hexdigest()
    (box_ref_trial / "result.json").write_text(json.dumps(box_doc), encoding="utf-8")

    box_attempt = tmp_path / "box-service-failure"
    box_attempt.mkdir()
    box_cand = box_attempt / "candidate.py"
    box_cand.write_text(repr(attr_patch), encoding="utf-8")
    box_out = box_attempt / "measurement"

    class _FailingBox:
        profiling = False

        @staticmethod
        def open(*, service_failure=None, **_kwargs):
            class _Ctx:
                def __enter__(self):
                    (box_out / "server.log").write_bytes(saved_log)
                    raise service_failure("Box candidate failed to start")

                def __exit__(self, *_exc):
                    return False

            return _Ctx()

    box_bench = runpy.run_path(
        str(fx["task_dir"] / "benchmark.py"), init_globals={"task_box": _FailingBox()}
    )
    box_globals = box_bench["main"].__globals__

    def _fake_measure_box(box, *_args, **_kwargs):
        with box.open(service_failure=box_globals["_ServiceFailure"]):
            return None

    box_globals["_measure_box"] = _fake_measure_box
    rc_box = box_bench["main"](
        [
            *mod["arguments"](box_cand, box_out, settings),
            "--box-reference-trial",
            str(box_ref_trial),
            "--box-reference-identity",
            str(box_ref_ident),
        ]
    )
    assert rc_box == 3
    assert (box_out / "baseline-identity.json").is_file()
    box_assessed = mod["assess"](
        box_attempt,
        settings,
        {"status": "failed", "returncode": 3, "box_execution": {"cleanup_verified": True}},
    )
    assert box_assessed["status"] == "candidate_failure"
    assert box_assessed["reason"] == "candidate_code_error"
    assert box_assessed["diagnostic"] == "AttributeError at vllm_ascend/decode_tuning.py:1"
