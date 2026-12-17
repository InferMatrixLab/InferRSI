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

RUN set -eu; \
    VLLM_ASCEND_COMMIT=$(cat /opt/inferrsi/vllm-ascend.commit); \
    git init -q .; \
    git remote add origin https://github.com/vllm-project/vllm-ascend.git; \
    for attempt in 1 2 3; do \
        git -c http.version=HTTP/1.1 fetch --no-tags --depth=1 origin "$VLLM_ASCEND_COMMIT" && break; \
        test "$attempt" -lt 3; sleep "$((attempt * 5))"; \
    done; \
    git checkout --detach "$VLLM_ASCEND_COMMIT"; \
    test "$(git rev-parse HEAD)" = "$VLLM_ASCEND_COMMIT"; \
    python3 -m pip install --no-cache-dir --no-deps -e .; \
    test -n "$(find vllm_ascend -name '*.so' -print -quit)"; \
    test -z "$(git status --porcelain)"; \
    python3 -m pip install --no-cache-dir 'pytest>=7.4' 'PyYAML>=6'; \
    python3 -c 'import yaml, transformers; from importlib.util import find_spec; assert find_spec("vllm")'; \
    codex --version

WORKDIR /workspace/inferrsi
ENTRYPOINT []
