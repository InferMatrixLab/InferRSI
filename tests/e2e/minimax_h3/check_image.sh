#!/usr/bin/env bash
# Optional dependency check for a pinned vLLM-Omni image (Ascend A2 or CUDA).
# Usage: check_image.sh IMAGE
set -euo pipefail
image=${1:?usage: check_image.sh IMAGE}
docker run --rm --network=none --entrypoint bash "$image" -ec '
    for command in git curl ffmpeg ffprobe python3; do
        command -v "$command"
    done
    ffmpeg -version | head -n 1
    ffprobe -version | head -n 1
    filters=$(ffmpeg -hide_banner -filters)
    grep -qw psnr <<< "$filters"
    grep -qw ssim <<< "$filters"
    ffmpeg -hide_banner -encoders | grep -w pcm_f64le
    python3 -c "import importlib.metadata as m; print(m.version(\"PyYAML\"), m.version(\"vllm\"))"
'
