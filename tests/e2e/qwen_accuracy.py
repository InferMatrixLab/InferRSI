"""Run the frozen Turbo reference test against the final engine snapshot."""

import json
import os
import shutil
import subprocess
from pathlib import Path

from agent_measurement import save_redacted_log

CASE = Path("tests/e2e/accuracy/qwen_image_21")


def check_turbo(snapshot, model, work, artifact, timeout, *,
                suite=Path("/opt/inferrsi/turbo-suite")):
    """Keep the measured engine separate from the trusted tests and reference."""
    result = {"case": "t2i", "verdict": "INCONCLUSIVE"}
    server_log = None
    try:
        if timeout <= 0:
            raise TimeoutError("No time left for independent Turbo accuracy")
        result["suite_revision"] = (suite / "revision").read_text().strip()
        runner = work / "runner"
        shutil.copytree(suite / "tests", runner / "tests")
        shutil.copytree(snapshot / "vllm_omni", runner / "vllm_omni")
        # The upstream server checks the real path of the engine import. A
        # symlink to the candidate would fail that check. Only the independent
        # reference process needs the older Diffusers version.
        (runner / "sitecustomize.py").write_text(
            "import sys\n"
            "if sys.argv[0].endswith('/qwen_image_21/run_reference.py'):\n"
            "    sys.path.insert(0, '/opt/inferrsi/turbo-reference')\n",
            encoding="utf-8",
        )
        output = work / "results"
        # run_ci.sh requires a fresh path and creates the directory itself.
        if os.path.lexists(output):
            raise FileExistsError("Turbo accuracy output already exists")
        env = {k: v for k, v in os.environ.items() if not any(
            word in k.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "POLICY_JSON")
        )}
        env.update(PYTHONPATH=str(runner), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="")
        server_log = output / "accuracy/native/server.log"
        proc = subprocess.run(
            ["bash", str(CASE / "run_ci.sh"), str(model), str(output), "accuracy"],
            cwd=runner, env=env, timeout=timeout, check=False,
        )
        result["returncode"] = proc.returncode
        report = json.loads((output / "accuracy/accuracy.json").read_bytes())
        if report["case"] != "t2i" or report["model"] != "Qwen/Qwen-Image-2.1-Turbo":
            raise ValueError("Unexpected reference case or model")
        # Upstream owns the quality gates. A skipped or incomplete run cannot pass.
        evidence = {key: report[key] for key in ("metrics", "thresholds")}
        json.dumps(evidence, allow_nan=False)
        result.update(evidence)
        if report["accuracy_passed"] is False:
            result["verdict"] = "FAIL"
        elif report["accuracy_passed"] is True and proc.returncode == 0:
            result["verdict"] = "PASS"
    except (OSError, KeyError, ValueError, TypeError, subprocess.TimeoutExpired) as error:
        result["error"] = type(error).__name__
    if result["verdict"] != "PASS" and server_log is not None:
        # The server can exit before the upstream accuracy report exists.
        destination = artifact.with_name(f"{artifact.stem}-server.log")
        try:
            if save_redacted_log(server_log, destination):
                result["server_log"] = destination.name
            else:
                result["server_log_error"] = "unavailable"
        except (OSError, ValueError, RuntimeError) as error:
            result["server_log_error"] = type(error).__name__
    artifact.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Turbo T2I accuracy", result, flush=True)
    return result["verdict"]
