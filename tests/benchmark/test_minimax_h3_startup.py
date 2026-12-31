"""CPU-only startup checks with real sockets, processes and the packaged H3 launcher."""

import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from tests.benchmark.engineering_task_support import load_task_module

TASK = "minimax-h3-t2va"


class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.paths.append(self.path)
        if self.path == "/health" and self.server.redirect:
            self.send_response(302)
            self.send_header("Location", "/another-service")
        else:
            self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


# In worker mode only the child binds. Its parent reaps it when the group stops.
SERVICE = """
import os, signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

if sys.argv[2] == "worker" and os.fork():
    signal.signal(signal.SIGTERM, lambda *_: None)
    os.wait()
    sys.exit()

class Ready(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

HTTPServer(("127.0.0.1", int(sys.argv[1])), Ready).serve_forever()
"""


class TestH3Startup(unittest.TestCase):
    def setUp(self):
        with patch.dict(sys.modules, optimization=load_task_module(TASK, "optimization")):
            self.bench = load_task_module(TASK, "benchmark")

    def serve(self, port):
        server = HTTPServer(("127.0.0.1", port), Health)
        self.addCleanup(server.server_close)
        server.paths = []
        server.redirect = False
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)
        return server

    def test_health_is_direct_and_never_follows_redirects(self):
        target, proxy = self.serve(0), self.serve(0)
        env = {"http_proxy": f"http://127.0.0.1:{proxy.server_port}", "no_proxy": "localhost"}
        with patch.dict(os.environ, env, clear=True):
            target.redirect = True
            self.assertFalse(self.bench._healthy(target.server_port))
            target.redirect = False
            self.assertTrue(self.bench._healthy(target.server_port))
        self.assertEqual(target.paths, ["/health", "/health"])
        self.assertEqual(proxy.paths, [])

    @unittest.skipUnless(sys.platform == "linux", "requires Linux procfs")
    def test_leader_or_worker_in_the_launched_group_can_serve(self):
        for role in ("leader", "worker"):
            with self.subTest(role=role):
                self.launch(role)

    @unittest.skipUnless(sys.platform == "linux", "requires Linux procfs")
    def test_foreign_listener_after_preflight_survives_rejection(self):
        self.launch("foreign")

    def launch(self, role):
        foreign = role == "foreign"
        with socket.socket() as holder:
            holder.bind(("127.0.0.1", 0))
            port = holder.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc = root / "ipc"
            ipc.mkdir()
            bench = self.bench
            spawned = []
            popen, killpg = subprocess.Popen, os.killpg

            def cleanup(proc):
                if proc.poll() is None:
                    killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)

            def spawn(*args, **kwargs):
                proc = popen(*args, **kwargs)
                spawned.append(proc)
                self.addCleanup(cleanup, proc)
                return proc

            def signal_group(group, sig):
                self.assertEqual(group, spawned[0].pid)
                killpg(group, sig)

            def prepare(*args):
                if foreign:
                    self.other = self.serve(port)

            program = "import time; time.sleep(30)" if foreign else SERVICE
            argv = [sys.executable, "-IB", "-c", program, str(port), role]
            with (
                patch.object(bench, "verify_engine_import", prepare),
                patch.object(bench, "serve_argv", return_value=(argv, {})),
                patch.object(bench, "_short_ipc_root", return_value=ipc),
                patch.object(bench.subprocess, "Popen", spawn),
                patch.object(bench.os, "killpg", signal_group),
            ):
                def start():
                    return bench.start_server(sys.executable, root, root, port, root / "log",
                                              timeout_s=10, backend="ascend", overrides={})

                if foreign:
                    with self.assertRaisesRegex(bench.InfrastructureError, "listener"):
                        start()
                    self.assertEqual(self.other.paths, [])
                    self.assertTrue(bench._healthy(port))
                else:
                    proc, _ = start()
                    try:
                        self.assertIsNone(proc.poll())
                    finally:
                        bench.stop_server(proc)
                    bench.require_free_port(port)
            self.assertEqual(len(spawned), 1)
            self.assertIsNotNone(spawned[0].poll())
            with self.assertRaises(ProcessLookupError):
                os.killpg(spawned[0].pid, 0)
            self.assertFalse(ipc.exists())
