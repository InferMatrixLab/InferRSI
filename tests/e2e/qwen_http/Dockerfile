# ARM64 Ascend A2. The tag identifies the release and the digest fixes its bytes.
FROM quay.io/ascend/vllm-omni:v0.34.0@sha256:333cf2cc24da537be6b8bb7f6b740f375dce2efdc78194e900e3ba8b6eeb1fd6

USER root
WORKDIR /opt/qwen
COPY vllm.tar.gz /opt/qwen/
COPY wheels/ /opt/qwen/wheels/
COPY SHA256SUMS /opt/qwen/
RUN set -eu; \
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
