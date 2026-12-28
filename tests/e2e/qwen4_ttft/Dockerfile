# The shared agent stage installs Git, Node and Codex on the Ascend runtime.
ARG AGENT_IMAGE
FROM ${AGENT_IMAGE}

USER root
WORKDIR /workspace/vllm-ascend
ENV PYTHONPATH=/workspace/inferrsi/src \
    SOC_VERSION=ascend910b4 \
    PYTHONDONTWRITEBYTECODE=1

# Resolve before replacing the reference installation. Never infer a commit from a tag.
RUN python3 - <<'PY'
import json
import re
import subprocess
from importlib.metadata import distribution
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

dist = distribution("vllm-ascend")
direct = json.loads(dist.read_text("direct_url.json") or "{}")
revisions = set()
info = Path("/usr/share/vllm-ascend/build-info.json")
if info.is_file():
    revision = json.loads(info.read_bytes())["components"]["vllm_ascend"].get("commit_sha")
    if revision:
        revisions.add(revision)
if direct.get("vcs_info", {}).get("vcs") == "git":
    revisions.add(direct["vcs_info"]["commit_id"])
source = urlsplit(direct.get("url", ""))
if source.scheme == "file":
    repo = Path(unquote(source.path))
    if (repo / ".git").exists():
        revisions.add(subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"], text=True
        ).strip())
match = re.search(r"(?:[+.])g([0-9a-f]{7,40})(?:[.]|$)", dist.version)
if match:
    short = match[1]
    if not revisions:
        if len(short) == 40:
            revisions.add(short)
        else:
            url = "https://api.github.com/repos/vllm-project/vllm-ascend/commits/" + short
            with urlopen(url, timeout=30) as response:
                revisions.add(json.load(response)["sha"])
    if any(not rev.startswith(short) for rev in revisions):
        raise SystemExit("vllm-ascend package version disagrees with source commit")
if len(revisions) != 1 or not re.fullmatch("[0-9a-f]{40}", next(iter(revisions))):
    raise SystemExit(f"Cannot identify a unique vllm-ascend commit in reference image ({dist.version})")
revision = revisions.pop()
print("Qwen4 vllm-ascend baseline:", revision)
Path("/opt/inferrsi").mkdir(exist_ok=True)
Path("/opt/inferrsi/vllm-ascend.commit").write_text(revision + "\n")
PY

RUN --mount=type=cache,id=inferrsi-pip-qwen4,target=/root/.cache/pip \
    --mount=type=secret,id=pipconf,target=/etc/pip.conf \
    python3 -m pip install 'pytest>=7.4' 'PyYAML>=6'

RUN --mount=type=bind,source=git-retry.sh,target=/tmp/git-retry.sh set -eu; \
    VLLM_ASCEND_COMMIT=$(cat /opt/inferrsi/vllm-ascend.commit); \
    git init -q .; \
    git remote add origin https://github.com/vllm-project/vllm-ascend.git; \
    sh /tmp/git-retry.sh fetch --no-tags --depth=1 origin "$VLLM_ASCEND_COMMIT"; \
    git checkout --detach "$VLLM_ASCEND_COMMIT"; \
    test "$(git rev-parse HEAD)" = "$VLLM_ASCEND_COMMIT"

# Keep the reference image's torch and torch-npu wheels, including nightly builds.
# Install missing build tools in that same environment before the editable build.
RUN --mount=type=cache,id=inferrsi-pip-qwen4,target=/root/.cache/pip \
    --mount=type=secret,id=pipconf,target=/etc/pip.conf python3 - <<'PY'
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

requires = tomllib.loads(Path("pyproject.toml").read_text())["build-system"]["requires"]
runtime = {name: version(name) for name in ("torch", "torch-npu")}
print("Reference runtime:", runtime, flush=True)
missing = []
for spec in requires:
    req = Requirement(spec)
    if req.marker and not req.marker.evaluate():
        continue
    name = canonicalize_name(req.name)
    try:
        installed = version(name)
    except PackageNotFoundError:
        installed = None
    if installed and req.specifier.contains(installed, prereleases=True):
        continue
    if name in runtime:
        raise SystemExit(f"Reference image has {name} {installed}, source requires {spec}")
    missing.append(spec)
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)
    if any(version(name) != expected for name, expected in runtime.items()):
        raise SystemExit("Build dependencies changed the reference torch runtime")
PY

# Non-interactive builds do not read the reference image's .bashrc.
# Keep the HAL development library on the build path only, never at runtime.
SHELL ["/bin/bash", "-c"]
RUN --mount=type=cache,id=inferrsi-pip-qwen4,target=/root/.cache/pip \
    --mount=type=secret,id=pipconf,target=/etc/pip.conf set -e; \
    source /usr/local/Ascend/ascend-toolkit/set_env.sh; \
    source /usr/local/Ascend/nnal/atb/set_env.sh; \
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib"; \
    if ! python3 -c 'import ctypes; ctypes.CDLL("libascend_hal.so")' 2>/dev/null; then \
        hal=$(find /usr/local/Ascend -path '*/devlib/*' -name libascend_hal.so -print -quit); \
        test -n "$hal" || { echo 'Missing CANN devlib/libascend_hal.so' >&2; exit 1; }; \
        export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$(dirname "$hal")"; \
        python3 -c 'import ctypes; ctypes.CDLL("libascend_hal.so")'; \
    fi; \
    python3 -m pip install --no-deps --no-build-isolation -e .; \
    test -n "$(find vllm_ascend -name '*.so' -print -quit)"; \
    test -z "$(git status --porcelain)"; \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS="" OMP_NUM_THREADS=1 python3 -c \
        'import yaml, transformers, vllm_ascend.patch.platform; \
from vllm.reasoning import ReasoningParserManager; \
from vllm.tool_parsers import ToolParserManager; \
from vllm.transformers_utils.config import _CONFIG_REGISTRY; \
print("Qwen4 A2 frontend:", ToolParserManager.get_tool_parser("qwen4"), \
ReasoningParserManager.get_reasoning_parser("qwen4"), _CONFIG_REGISTRY["qwen4_moe"])'; \
    codex --version

# The worker starts in a fresh shell without set_env.sh. Persist CANN's Python
# packages for spawned processes, keeping the driver stub local to this check.
RUN --network=none set -eu; \
    cann="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}"; \
    site=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))'); \
    printf '%s\n' "$cann/python/site-packages" "$cann/opp/built-in/op_impl/ai_core/tbe" \
        > "$site/inferrsi-cann.pth"; \
    LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$cann/aarch64-linux/devlib" \
        python3 -I -c 'from acl.rt import memcpy; assert callable(memcpy)'

WORKDIR /workspace/inferrsi
RUN --mount=type=bind,source=install-git.sh,target=/tmp/install-git.sh \
    sh /tmp/install-git.sh
ENTRYPOINT []
