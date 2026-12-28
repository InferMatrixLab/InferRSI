# Ascend A2 runtime only. Engine, weights and InferRSI are mounted read-only.
FROM quay.io/ascend/vllm-omni:v0.35.0rc1@sha256:cb5812d9363863473c7a78c7a9036d53c1306c8fc7614981cbdc18f004a3419a

USER root
WORKDIR /work
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    VLLM_NO_USAGE_STATS=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
    VLLM_TARGET_DEVICE=npu VLLM_OMNI_TARGET_DEVICE=npu \
    MINDIE_SD_FA_TYPE=ascend_laser_attention HCCL_NPU_SOCKET_PORT_RANGE=auto \
    HCCL_HOST_SOCKET_PORT_RANGE=auto ASCEND_CACHE_PATH=/work/ascend-cache

# Verify codecs without weights, a driver or a card lease. Never fetch packages at runtime.
RUN set -eu; test "$(uname -m)" = aarch64; \
    for cmd in git curl ffprobe setpriv useradd groupadd; do command -v "$cmd"; done; \
    python3 -c 'from importlib.metadata import version; print({p: version(p) for p in ("torch", "torch-npu", "vllm", "vllm-ascend", "mindiesd", "PyYAML")})'; \
    ffmpeg -nostdin -v error -f lavfi -i testsrc2=s=64x64:r=10:d=0.5 \
      -f lavfi -i sine=d=0.5 -c:v libx264 -c:a aac /tmp/check.mp4; \
    ffprobe -v error -show_streams /tmp/check.mp4 >/dev/null; \
    ffmpeg -nostdin -xerror -v error -i /tmp/check.mp4 -i /tmp/check.mp4 \
      -filter_complex '[0:v][1:v]psnr,split[a][b];[a][b]ssim[v]' -map '[v]' -f null - \
      -map 0:a:0 -c:a pcm_f64le -f f64le pipe:1 >/dev/null; \
    unlink /tmp/check.mp4

ENTRYPOINT []
CMD ["sleep", "infinity"]
