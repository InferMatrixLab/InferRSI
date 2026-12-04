"""Host-side launch and collection controls for installed vendor profilers."""

import errno
import os
import subprocess
import sys
import time


class WrapBackend:
    def __init__(self, backend, decoder, directory, identity):
        supported = {"nsys": "nsys-sqlite-v1", "msprof": "msprof-tar-v1"}
        if backend not in supported or supported[backend] != decoder:
            raise ValueError("backend requires its matching export decoder")
        self.backend = backend
        self.directory = directory
        self.session = "inferrsi-" + identity
        self.report = directory / "report"
        self.control = directory / "control"

    def launch(self, command):
        self.directory.mkdir(mode=0o700)
        if self.backend == "nsys":
            return [
                "nsys",
                "profile",
                "--trace=cuda,nvtx",
                "--sample=none",
                "--cpuctxsw=none",
                "--kill=none",
                "--start-later=true",
                "--session-new=" + self.session,
                "--output=" + str(self.report),
                *command,
            ]
        os.mkfifo(self.control, 0o600)
        return [
            sys.executable,
            "-m",
            __name__,
            str(self.control),
            "msprof",
            "--dynamic=on",
            "--output=" + str(self.directory),
            *command,
        ]

    def _run_control(self, command, timeout):
        with (self.directory / "control.log").open("ab") as log:
            subprocess.run(command, check=True, timeout=timeout,
                           stdout=log, stderr=subprocess.STDOUT)

    def signal(self, action, timeout):
        if self.backend == "nsys":
            self._run_control(["nsys", action, "--session=" + self.session], timeout)
        else:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fd = os.open(self.control, os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                    break
                except OSError as error:
                    if error.errno != errno.ENXIO or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.02)
            with os.fdopen(fd, "wb") as control:
                control.write((action + "\n").encode())

    def export(self, timeout):
        if self.backend == "nsys":
            output = self.report.with_suffix(".sqlite")
            self._run_control(
                [
                    "nsys",
                    "export",
                    "--type=sqlite",
                    "--output=" + str(output),
                    str(self.report.with_suffix(".nsys-rep")),
                ],
                timeout,
            )
            return output, None
        self._run_control(["msprof", "--export=on", "--output=" + str(self.directory)], timeout)
        return self.directory, "msprof_*.json"


if __name__ == "__main__":
    # Keep an open writer across control operations so the interactive collector
    # cannot see EOF in the gap between start and stop.
    fd = os.open(sys.argv[1], os.O_RDWR | os.O_NOFOLLOW)
    os.dup2(fd, 0)
    os.close(fd)
    os.execvp(sys.argv[2], sys.argv[2:])
