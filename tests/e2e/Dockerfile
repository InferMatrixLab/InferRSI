ARG ASCEND_BASE_IMAGE=quay.io/atlas-ci/vllm-ascend:v0.35.0
FROM ${ASCEND_BASE_IMAGE}

USER root
ARG NODE_VERSION=22.23.5
ARG CODEX_VERSION=0.174.0
ENV PATH="/opt/node/bin:${PATH}"
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bubblewrap ca-certificates curl ffmpeg gh git xz-utils \
    && rm -rf /var/lib/apt/lists/*

RUN set -eu; \
    case "$(uname -m)" in \
        aarch64) node_arch=arm64 ;; \
        x86_64) node_arch=x64 ;; \
        *) echo "Unsupported Node.js architecture" >&2; exit 1 ;; \
    esac; \
    archive="node-v${NODE_VERSION}-linux-${node_arch}.tar.xz"; \
    url="https://nodejs.org/dist/v${NODE_VERSION}"; \
    cd /tmp; \
    curl -fsSLO "${url}/${archive}"; \
    curl -fsSL "${url}/SHASUMS256.txt" | grep " ${archive}$" | sha256sum -c -; \
    mkdir -p /opt/node; \
    tar -xJf "$archive" -C /opt/node --strip-components=1; \
    rm "$archive"; \
    npm install --global --no-audit --no-fund "@openai/codex@${CODEX_VERSION}"; \
    npm cache clean --force

ENV PYTHONPATH=/workspace/inferrsi/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

WORKDIR /workspace/inferrsi
ARG PIP_INDEX_URL
ARG RSI_TEST_IMAGE=0
COPY direct-codex-constraints.txt /opt/inferrsi/direct-codex-constraints.txt
# Upstream runtime fixtures import pytest_asyncio even with autoload disabled.
# The Omni packages below follow upstream requirements/common.txt for the Qwen image path.
RUN set -eu; \
    set -- diffusers==0.42.1 'accelerate>=1.13.0,<2'; \
    if [ "${RSI_TEST_IMAGE}" = 1 ]; then \
        set -- --constraint /opt/inferrsi/direct-codex-constraints.txt \
            transformers diffusers accelerate kernels; \
    fi; \
    python3 -m pip install --no-cache-dir "$@" \
        'pytest>=7.4' 'pytest-asyncio==1.4.0' 'PyYAML>=6.0' 'tomli>=2.0; python_version < "3.11"' \
        'aenum==3.1.16' 'omegaconf>=2.3.0' 'janus>=1.0.0' 'prettytable>=3.8.0' \
        'cache-dit==1.5.0' \
        huggingface_hub requests prometheus-client jiwer zhon \
    && node --version \
    && codex --version \
    && python3 -m pytest --noconftest --version

# Check the fixture and the lazy Ascend RoPE import without loading torch_npu
# on the CPU build worker. Test collection alone never executes the latter.
RUN if [ "$RSI_TEST_IMAGE" = 1 ]; then \
        python3 -c 'import ast, sys; from importlib.util import find_spec; from pathlib import Path; \
            (Path(find_spec("vllm").origin).parent / "v1/sample/sampler.py").stat(); \
            rope = Path(find_spec("diffusers").origin).parent / "models/transformers/transformer_qwenimage21.py"; \
            tree = ast.parse(rope.read_bytes(), filename=str(rope)); \
            any(isinstance(n, ast.FunctionDef) and n.name == "apply_rotary_emb_qwen" for n in tree.body) \
                or sys.exit("Missing Qwen-Image 2.1 apply_rotary_emb_qwen")'; \
    fi

RUN set -eu; \
    tbe=$(find /usr/local/Ascend -type d -path '*/python/site-packages/tbe' -print -quit); \
    test -n "$tbe"; \
    site=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))'); \
    dirname "$tbe" > "$site/inferrsi-cann.pth"

RUN <<'SH'
set -eu
if [ "$RSI_TEST_IMAGE" = 1 ]; then exit 0; fi
python3 -m pip install --no-cache-dir --only-binary=:all: --no-deps \
    'cann-shmem==1.9.0.post20261214' 'mindiesd==3.3.4'
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS="" OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/Ascend/cann/aarch64-linux/devlib"
python3 - <<'PY'
import ctypes
import os
from importlib.metadata import distribution

# Match Omni's load order without calling torch.npu.get_device_name() during build.
package = distribution("cann-shmem")
backend = package.locate_file("shmem/backends/910")
ctypes.CDLL("libascendcl.so", mode=os.RTLD_LOCAL)
mode = os.RTLD_LOCAL | os.RTLD_DEEPBIND
ctypes.CDLL(str(backend / "libshmem_utils.so"), mode=mode)
shmem = ctypes.CDLL(str(backend / "libshmem.so"), mode=mode)
if not hasattr(shmem, "aclshmemx_barrier_all_on_stream"):
    raise RuntimeError("910 SHMEM runtime lacks aclshmemx_barrier_all_on_stream")
print(f"HunyuanImage SP4 SHMEM check passed (cann-shmem {package.version})")
PY

python3 - <<'PY'
from mindiesd import fused_moe
from mindiesd.quantization.config import QuantConfig
from mindiesd.quantization.mode import QuantAlgorithm
from mindiesd.utils.get_platform import get_npu_device

QuantConfig(quant_algo=QuantAlgorithm.W8A8_DYNAMIC)
if not callable(fused_moe) or not callable(get_npu_device):
    raise RuntimeError("MindIE-SD lacks NPU platform detection or fused MoE")
print("HunyuanImage INT8 MindIE-SD import and quantization check passed")
PY
SH

ARG VLLM_OMNI_COMMIT
ARG VLLM_OMNI_TRACK_MAIN=0
ARG VLLM_OMNI_BRANCH=main
ENV VLLM_OMNI_BRANCH=$VLLM_OMNI_BRANCH
ARG VLLM_OMNI_GIT_URL=https://github.com/vllm-project/vllm-omni.git
RUN set -eu; \
    if [ -n "$VLLM_OMNI_COMMIT" ]; then \
        checkout=/workspace/vllm-omni; \
        git init -q "$checkout"; \
        git -C "$checkout" remote add origin "$VLLM_OMNI_GIT_URL"; \
        fetch_upstream() { \
            for attempt in 1 2 3; do \
                if git -C "$checkout" -c http.version=HTTP/1.1 \
                    fetch --no-tags "$@"; then return 0; fi; \
                if [ "$attempt" -eq 3 ]; then return 1; fi; \
                printf 'vLLM-Omni fetch attempt %s failed; retrying\n' "$attempt" >&2; \
                sleep "$((attempt * 5))"; \
            done; \
        }; \
        if [ "$VLLM_OMNI_TRACK_MAIN" = 1 ]; then \
            fetch_upstream origin "$VLLM_OMNI_COMMIT"; \
            git -C "$checkout" update-ref refs/remotes/origin/main "$VLLM_OMNI_COMMIT"; \
        else \
            refspec="refs/heads/$VLLM_OMNI_BRANCH:refs/remotes/origin/$VLLM_OMNI_BRANCH"; \
            fetch_upstream origin "$refspec"; \
            git -C "$checkout" merge-base --is-ancestor "$VLLM_OMNI_COMMIT" "refs/remotes/origin/$VLLM_OMNI_BRANCH"; \
        fi; \
        git -C "$checkout" checkout --detach "$VLLM_OMNI_COMMIT"; \
        git -C "$checkout" fsck --connectivity-only --no-dangling; \
        test "$(git -C "$checkout" rev-parse HEAD)" = "$VLLM_OMNI_COMMIT"; \
    fi

ENTRYPOINT []
CMD ["python3", "-m", "pytest", "tests/e2e/test_agent_optimization.py", "-v"]
