"""Relay fixed InferRSI measurement actions from the agent sandbox to pytest."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4


def _measurement_args(request, project):
    action = request["action"]
    if action == "round":
        hypothesis = request.get("hypothesis")
        if isinstance(hypothesis, str) and hypothesis.strip():
            return ["--candidate", str(project), f"--hypothesis={hypothesis}"]
    elif action == "final":
        reason = request.get("reason")
        if isinstance(reason, str) and reason.strip():
            return [f"--reason={reason}"]
    raise ValueError("Invalid measurement action or missing declaration")


def run_agent(command, prompt, log, project, environment, sandbox_env, timeout, cli, campaign):
    mailbox = campaign.parent / "agent-measurement"
    mailbox.mkdir()
    with prompt.open("rb") as stdin, log.open("wb") as output, subprocess.Popen(
        command, stdin=stdin, stdout=output, stderr=subprocess.STDOUT,
        cwd=project, env=sandbox_env,
    ) as agent:
        deadline = time.monotonic() + timeout
        try:
            while agent.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                for request in sorted(mailbox.glob("*.request.json")):
                    response = request.with_name(request.name.replace(".request.", ".response."))
                    if response.exists():
                        continue
                    try:
                        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                        with os.fdopen(os.open(request, flags), "rb") as stream:
                            data = json.loads(stream.read(16_384))
                        action = data["action"]
                        extra = _measurement_args(data, project)
                    except (OSError, ValueError, KeyError, TypeError):
                        result = {"returncode": 2, "stdout": "", "stderr": "Invalid request"}
                    else:
                        completed = subprocess.run(
                            [*cli, "session", action, "--directory", str(campaign), *extra],
                            cwd=project, env=environment, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=remaining, check=False,
                        )
                        result = {"returncode": completed.returncode,
                                  "stdout": completed.stdout, "stderr": completed.stderr}
                    with tempfile.NamedTemporaryFile(dir=mailbox, delete=False, mode="w",
                                                     encoding="utf-8") as stream:
                        json.dump(result, stream)
                    Path(stream.name).replace(response)
                time.sleep(0.25)
        finally:
            if agent.poll() is None:
                agent.kill()
        if agent.returncode:
            raise subprocess.CalledProcessError(agent.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mailbox", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("round").add_argument("--hypothesis", required=True)
    actions.add_parser("final").add_argument("--reason", required=True)
    args = parser.parse_args()
    request_id = uuid4().hex
    request = args.mailbox / f"{request_id}.request.json"
    temporary = request.with_suffix(".tmp")
    request_data = {key: value for key, value in vars(args).items() if key != "mailbox"}
    temporary.write_text(json.dumps(request_data), encoding="utf-8")
    temporary.replace(request)
    response = args.mailbox / f"{request_id}.response.json"
    while not response.is_file():
        time.sleep(0.25)
    result = json.loads(response.read_text(encoding="utf-8"))
    print(result["stdout"], end="")
    if result["stderr"]:
        parser.exit(result["returncode"], result["stderr"])
    return result["returncode"]


if __name__ == "__main__":
    raise SystemExit(main())
