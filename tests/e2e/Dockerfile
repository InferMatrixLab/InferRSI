ARG ASCEND_BASE_IMAGE=quay.io/atlas-ci/vllm-ascend:v0.35.0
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

FROM agent AS qwen-http
ARG QWEN_REPOSITORY
ARG QWEN_REVISION
ENV PYTHONPATH=/workspace/inferrsi/src:/opt/qwen/deps:/opt/qwen \
    HF_HUB_OFFLINE=0
RUN set -eu; \
    git init -q /opt/source; \
    git -C /opt/source -c http.version=HTTP/1.1 fetch --depth=1 --no-tags "$QWEN_REPOSITORY" "$QWEN_REVISION"; \
    git -C /opt/source checkout --detach "$QWEN_REVISION"; \
    test -f /opt/source/tests/e2e/accuracy/qwen_image_21/run_ci.sh; \
    codex --version
ENTRYPOINT []

FROM agent AS omni
ENV PYTHONPATH=/workspace/inferrsi/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

WORKDIR /workspace/inferrsi
ARG PIP_INDEX_URL
# Upstream runtime fixtures import pytest_asyncio even with autoload disabled.
# The Omni packages below follow upstream requirements/common.txt for the Qwen image path.
RUN set -eu; \
    set -- diffusers==0.42.1 'accelerate>=1.13.0,<2' 'soundfile>=0.12,<1' scipy; \
    python3 -m pip install --no-cache-dir "$@" \
        'pytest>=7.4' 'pytest-asyncio==1.4.0' 'PyYAML>=6.0' 'tomli>=2.0; python_version < "3.11"' \
        'aenum==3.1.16' 'omegaconf>=2.3.0' 'janus>=1.0.0' 'prettytable>=3.8.0' \
        'cache-dit==1.5.0' \
        'PyJWT[crypto]>=2.10.1,<3' huggingface_hub requests prometheus-client jiwer zhon \
    && node --version \
    && codex --version \
    && python3 -m pytest --noconftest --version

RUN set -eu; \
    tbe=$(find /usr/local/Ascend -type d -path '*/python/site-packages/tbe' -print -quit); \
    test -n "$tbe"; \
    site=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))'); \
    dirname "$tbe" > "$site/inferrsi-cann.pth"

# Keep the reference worker's required version out of the performance runtime.
RUN python3 -m pip install --no-cache-dir --no-deps torchmetrics==1.8.2 lightning-utilities==0.15.2 \
    && python3 -m pip install --no-cache-dir --no-deps --target /opt/inferrsi/turbo-reference diffusers==0.42.0

ARG TURBO_TEST_URL
ARG QWEN_REVISION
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
        if [ -n "$QWEN_REVISION" ]; then \
            if [ "$QWEN_REVISION" != "$VLLM_OMNI_COMMIT" ]; then \
                fetch_upstream --depth=1 "$TURBO_TEST_URL" "$QWEN_REVISION"; \
            fi; \
            suite=/opt/inferrsi/turbo-suite; \
            mkdir -p "$suite"; \
            git -C "$checkout" archive "$QWEN_REVISION" tests > /tmp/turbo-tests.tar; \
            tar -xf /tmp/turbo-tests.tar -C "$suite"; \
            rm /tmp/turbo-tests.tar; \
            test -f "$suite/tests/e2e/accuracy/qwen_image_21/run_accuracy.py"; \
            printf '%s\n' "$QWEN_REVISION" > "$suite/revision"; \
        fi; \
    fi

ENTRYPOINT []
CMD ["python3", "-m", "pytest", "tests/e2e/test_agent_optimization.py", "-v"]
