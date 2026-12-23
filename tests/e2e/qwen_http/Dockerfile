# ARM64 Ascend A2. The tag identifies the release and the digest fixes its bytes.
ARG QWEN_INPUTS=offline
FROM quay.io/ascend/vllm-omni:v0.34.0@sha256:333cf2cc24da537be6b8bb7f6b740f375dce2efdc78194e900e3ba8b6eeb1fd6 AS runtime

USER root
WORKDIR /opt/qwen
COPY SHA256SUMS /opt/qwen/

# Preserve the standalone, fully offline build with pre-staged inputs.
FROM runtime AS offline
COPY vllm.tar.gz /opt/qwen/
COPY wheels/ /opt/qwen/wheels/

# Buildkite caches the verified downloads as part of the runtime image.
FROM runtime AS download
RUN curl -fsSL --retry 3 -o vllm.tar.gz \
        https://codeload.github.com/vllm-project/vllm/tar.gz/db9527a46873454610df6dbedf79a36d6bf1a7f6 \
    && grep '  vllm.tar.gz$' SHA256SUMS | sha256sum -c -
RUN --mount=type=cache,id=inferrsi-pip-qwen-http,target=/root/.cache/pip \
    --mount=type=secret,id=pipconf,target=/etc/pip.conf \
    python3 -m pip download --no-deps --only-binary=:all: --python-version 312 \
        --implementation cp --abi cp312 --platform manylinux_2_34_aarch64 \
        -d wheels vllm-ascend==0.31.0rc1 torchmetrics==1.8.2 \
        lightning-utilities==0.15.2 pytest-asyncio==1.3.0 \
    && sha256sum -c SHA256SUMS

FROM ${QWEN_INPUTS}
RUN --network=none set -eu; \
    test "$(uname -m)" = aarch64; \
    sha256sum -c SHA256SUMS; \
    tar xzf vllm.tar.gz --strip-components=1 \
        vllm-db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm; \
    printf '%s\n' '__version__="0.31.0"' '__version_tuple__=(0,31,0)' > vllm/_version.py; \
    python -m pip install --no-index --no-deps --no-compile --target=/opt/qwen/deps \
        $(awk '$2 ~ /^wheels\// { print $2 }' SHA256SUMS); \
    file=deps/vllm_ascend/patch/platform/patch_swa_bounded_replay.py; \
    grep -Fq 'dataclasses.field(default_factory=factory)' "$file"; \
    sed -i 's/dataclasses.field(default_factory=factory)/dataclasses.field(default_factory=factory, kw_only=True)/' "$file"; \
    site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))'); \
    test -d /usr/local/Ascend/cann-9.3.0/python/site-packages/tbe; \
    echo /usr/local/Ascend/cann-9.3.0/python/site-packages > "$site/qwen-cann.pth"; \
    git config --system --add safe.directory /opt/source

ENV PYTHONPATH=/opt/qwen/deps:/opt/qwen \
    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
WORKDIR /work
ENTRYPOINT []
CMD ["sleep", "infinity"]
