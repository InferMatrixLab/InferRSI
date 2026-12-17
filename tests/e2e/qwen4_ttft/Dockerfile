# The shared agent stage installs Git, Node and Codex on the Ascend runtime.
ARG AGENT_IMAGE
FROM ${AGENT_IMAGE}

USER root
WORKDIR /workspace/vllm-ascend
ARG VLLM_ASCEND_COMMIT
ENV PYTHONPATH=/workspace/inferrsi/src \
    SOC_VERSION=ascend910b4 \
    PYTHONDONTWRITEBYTECODE=1

RUN set -eu; \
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
