"""Exec the managed native ``vllm serve --omni`` service with opt-in Box hooks."""

import json
import os
import sys
from pathlib import Path

from ..engine_hook import SOCKET_ENV

config_path = Path(sys.argv[1])
launch = json.loads(config_path.read_text(encoding="utf-8"))
environment = {**os.environ, **launch["env"]}
location = Path(__file__).resolve()
paths = [str(location.parent), str(location.parents[5]), environment.get("PYTHONPATH")]
environment["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
environment[SOCKET_ENV] = str(config_path.with_name("control.sock"))
environment["VLLM_SERVER_DEV_MODE"] = "0"
environment["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "0"
os.execvpe(sys.argv[2], sys.argv[2:], environment)
