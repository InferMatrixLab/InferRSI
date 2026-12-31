ARG ASCEND_BASE_IMAGE=quay.io/atlas-ci/vllm-ascend:v0.36.0rc0
FROM ${ASCEND_BASE_IMAGE} AS agent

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

RUN --mount=type=cache,id=inferrsi-pip-agent,target=/root/.cache/pip \
    --mount=type=secret,id=pipconf,target=/etc/pip.conf \
    python3 -m pip install 'ruff>=0.11,<1' && ruff --version

FROM agent AS qwen-http
RUN --mount=type=bind,source=install-git.sh,target=/tmp/install-git.sh \
    sh /tmp/install-git.sh
ARG QWEN_REPOSITORY
ARG QWEN_REVISION
ENV PYTHONPATH=/workspace/inferrsi/src:/opt/qwen/deps:/opt/qwen \
    HF_HUB_OFFLINE=0
RUN --mount=type=bind,source=git-retry.sh,target=/tmp/git-retry.sh set -eu; \
    git init -q /opt/source; \
    sh /tmp/git-retry.sh -C /opt/source fetch --depth=1 --no-tags "$QWEN_REPOSITORY" "$QWEN_REVISION"; \
    git -C /opt/source checkout --detach "$QWEN_REVISION"; \
    test -f /opt/source/tests/e2e/accuracy/qwen_image_21/run_ci.sh; \
    codex --version
ENTRYPOINT []

FROM agent AS omni
ENV PYTHONPATH=/workspace/inferrsi/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

WORKDIR /workspace/inferrsi
# Upstream runtime fixtures import pytest_asyncio even with autoload disabled.
# MiniCPM Code2Wav loads the speaker model with ONNX Runtime's CPU provider.
RUN --mount=type=cache,id=inferrsi-pip-omni,target=/root/.cache/pip \
    --mount=type=secret,id=pipconf,target=/etc/pip.conf set -eu; \
    python3 -m pip install \
        diffusers==0.42.1 'accelerate>=1.13.0,<2' 'soundfile>=0.12,<1' scipy \
        'pytest>=7.4' 'pytest-asyncio==1.4.0' 'PyYAML>=6.0' 'tomli>=2.0; python_version < "3.11"' \
        'aenum==3.1.16' 'omegaconf>=2.3.0' 'janus>=1.0.0' 'prettytable>=3.8.0' \
        'cache-dit==1.5.0' 'onnxruntime>=1.23.2' \
        'PyJWT[crypto]>=2.10.1,<3' huggingface_hub requests prometheus-client jiwer zhon \
    && python3 -c 'import onnxruntime as ort; assert "CPUExecutionProvider" in ort.get_available_providers()' \
    && node --version \
    && codex --version \
    && python3 -m pytest --noconftest --version

RUN set -eu; \
    tbe=$(find /usr/local/Ascend -type d -path '*/python/site-packages/tbe' -print -quit); \
    test -n "$tbe"; \
    site=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))'); \
    dirname "$tbe" > "$site/inferrsi-cann.pth"

# Keep the reference worker's required version out of the performance runtime.
RUN --mount=type=cache,id=inferrsi-pip-omni,target=/root/.cache/pip \
    --mount=type=secret,id=pipconf,target=/etc/pip.conf \
    python3 -m pip install --no-deps torchmetrics==1.8.2 lightning-utilities==0.15.2 \
    && python3 -m pip install --no-deps --target /opt/inferrsi/turbo-reference diffusers==0.42.0

# step-audio2 provides the cosyvoice2 classes referenced by MiniCPM's flow.yaml.
# Keep the Ascend image's NumPy when resolving the audio and ONNX dependencies.
RUN --mount=type=cache,id=inferrsi-pip-omni,target=/root/.cache/pip \
    --mount=type=secret,id=pipconf,target=/etc/pip.conf \
    python3 -m pip install \
    "numpy==$(python3 -c 'import numpy; print(numpy.__version__)')" \
    's3tokenizer==0.3.0' 'hyperpyyaml>=1.2.0' 'onnx>=1.16.0' 'step-audio2==1.0.0'

RUN --mount=type=bind,source=install-git.sh,target=/tmp/install-git.sh \
    sh /tmp/install-git.sh

RUN --mount=type=cache,id=inferrsi-pip-omni,target=/root/.cache/pip \
    --mount=type=secret,id=pipconf,target=/etc/pip.conf <<'SH'
set -eu
python3 -m pip install --cache-dir /root/.cache/pip --only-binary=:all: --no-deps \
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

ARG TURBO_TEST_URL
ARG QWEN_REVISION
RUN --mount=type=bind,source=git-retry.sh,target=/tmp/git-retry.sh \
    --mount=type=bind,source=fetch-omni-main.sh,target=/tmp/fetch-omni-main.sh \
    --mount=type=tmpfs,target=/tmp/turbo-source \
    --mount=type=cache,id=inferrsi-omni-turbo,target=/tmp/omni-turbo,sharing=locked \
    set -eu; \
    if [ -n "$QWEN_REVISION" ]; then \
        source=/tmp/turbo-source; \
        git init -q "$source"; \
        git -C "$source" remote add origin "$TURBO_TEST_URL"; \
        sh /tmp/fetch-omni-main.sh "$source" "$QWEN_REVISION" /tmp/omni-turbo; \
        suite=/opt/inferrsi/turbo-suite; \
        mkdir -p "$suite"; \
        git -C "$source" archive "$QWEN_REVISION" tests > /tmp/turbo-tests.tar; \
        tar -xf /tmp/turbo-tests.tar -C "$suite"; \
        rm /tmp/turbo-tests.tar; \
        test -f "$suite/tests/e2e/accuracy/qwen_image_21/run_accuracy.py"; \
        printf '%s\n' "$QWEN_REVISION" > "$suite/revision"; \
    fi

ARG VLLM_OMNI_COMMIT
ARG VLLM_OMNI_TRACK_MAIN=0
ARG VLLM_OMNI_BRANCH=main
ARG VLLM_OMNI_GIT_URL=https://github.com/vllm-project/vllm-omni.git
RUN --mount=type=bind,source=git-retry.sh,target=/tmp/git-retry.sh \
    --mount=type=bind,source=fetch-omni-main.sh,target=/tmp/fetch-omni-main.sh \
    --mount=type=cache,id=inferrsi-omni-main,target=/tmp/omni-main,sharing=locked \
    set -eu; \
    if [ -n "$VLLM_OMNI_COMMIT" ]; then \
        checkout=/workspace/vllm-omni; \
        git init -q "$checkout"; \
        git -C "$checkout" remote add origin "$VLLM_OMNI_GIT_URL"; \
        fetch_upstream() { sh /tmp/git-retry.sh -C "$checkout" fetch --no-tags "$@"; }; \
        if [ "$VLLM_OMNI_TRACK_MAIN" = 1 ]; then \
            sh /tmp/fetch-omni-main.sh "$checkout" "$VLLM_OMNI_COMMIT" /tmp/omni-main; \
        else \
            refspec="refs/heads/$VLLM_OMNI_BRANCH:refs/remotes/origin/$VLLM_OMNI_BRANCH"; \
            fetch_upstream origin "$refspec"; \
            git -C "$checkout" merge-base --is-ancestor "$VLLM_OMNI_COMMIT" "refs/remotes/origin/$VLLM_OMNI_BRANCH"; \
        fi; \
        git -C "$checkout" checkout --detach "$VLLM_OMNI_COMMIT"; \
        git -C "$checkout" fsck --connectivity-only --no-dangling; \
        test "$(git -C "$checkout" rev-parse HEAD)" = "$VLLM_OMNI_COMMIT"; \
    fi

# Check Code2Wav and English Seed-TTS without an NPU or weights.
RUN --network=none <<'SH'
set -e
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 VLLM_PLUGINS="" OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/Ascend/cann/aarch64-linux/devlib"
if [ -z "$VLLM_OMNI_COMMIT" ]; then exit 0; fi
cd /workspace/vllm-omni
python3 - <<'PY'
from importlib.metadata import PackageNotFoundError, version

try:
    version("stepaudio2-minicpmo")
except PackageNotFoundError:
    pass
else:
    raise RuntimeError("stepaudio2-minicpmo conflicts with step-audio2")

from cosyvoice2.flow.flow import CausalMaskedDiffWithXvec
from cosyvoice2.flow.decoder_dit import DiT
from cosyvoice2.flow.flow_matching import CausalConditionalCFM
from cosyvoice2.transformer.upsample_encoder_v2 import UpsampleConformerEncoderV2
from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import StepAudio2Token2WavCore
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav
from vllm_omni.model_executor.models.cosyvoice3.speaker_embedding_torch import get_campplus_torch
from transformers import AutoFeatureExtractor, WavLMModel, WhisperForConditionalGeneration, WhisperProcessor
from vllm_omni.benchmarks.data_modules.seed_tts_eval import process_one_official

if process_one_official("hello", "hello world", "en")[0] != 0.5:
    raise RuntimeError("Seed-TTS English WER self-check failed")
print("Code2Wav, speaker embedding, English WER and WavLM import checks passed")
PY
SH

ENTRYPOINT []
CMD ["python3", "-m", "pytest", "tests/e2e/test_agent_optimization.py", "-v"]
