"""Launch the local foreground service from the selected task profile."""

import json
import os
import sys
from pathlib import Path


def launch(config, receipt):
    profile = config["hardware_profile"]
    port = config["port"]
    env = {**os.environ, **profile.get("env", {})}
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(Path(__file__).resolve().parent), env.get("PYTHONPATH")) if part
    )
    argv = [
        config.get("vllm", "vllm"), "serve", config["model_path"],
        *profile["serve_args"], "--host", "127.0.0.1", "--port", str(port),
    ]
    receipt.write_text(json.dumps({"endpoint": f"http://127.0.0.1:{port}"}))
    os.execvpe(argv[0], argv, env)


if __name__ == "__main__":
    launch(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
