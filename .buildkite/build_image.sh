#!/usr/bin/env bash
set -euo pipefail

: "${INFERRSI_E2E_IMAGE_REPOSITORY:?Set the writable registry image repository}"
: "${BUILDKITE_BUILD_ID:?Buildkite build ID is required}"
image="$INFERRSI_E2E_IMAGE_REPOSITORY:$BUILDKITE_BUILD_ID"
cache_image="$INFERRSI_E2E_IMAGE_REPOSITORY:build-cache-arm64"
export DOCKER_BUILDKIT=1
dockerfile=tests/e2e/Dockerfile

build_and_push() {
    docker build --progress=plain --platform linux/arm64 \
        --file "$dockerfile" "${args[@]}" \
        --cache-from "type=registry,ref=$cache_image" --build-arg BUILDKIT_INLINE_CACHE=1 \
        --tag "$image" --tag "$cache_image" tests/e2e
    if [[ $dockerfile == tests/e2e/qwen4_ttft/Dockerfile ]]; then
        local digest receipt
        receipt=$(docker push "$image")
        printf '%s\n' "$receipt"
        digest=$(awk '$2 == "digest:" {print $3}' <<< "$receipt")
        [[ $digest =~ ^sha256:[0-9a-f]{64}$ ]] || { echo 'No SWR digest' >&2; return 1; }
        buildkite-agent meta-data set qwen4-ttft-image-digest "$digest"
    else
        docker push "$image"
    fi
    docker push "$cache_image"
}

if [[ ${1:-} == --qwen4-ttft ]]; then
    : "${QWEN4_TTFT_COMMIT:?Set the vLLM-Ascend baseline SHA}"
    [[ $QWEN4_TTFT_COMMIT =~ ^[0-9a-f]{40}$ ]] || exit 2
    [[ ${INFERRSI_E2E_IMAGE_SUFFIX:-} == -qwen4-ttft ]] || exit 2
    image+=$INFERRSI_E2E_IMAGE_SUFFIX
    cache_image+=$INFERRSI_E2E_IMAGE_SUFFIX
    base_image="inferrsi-qwen4-agent:$BUILDKITE_BUILD_ID"
    trap 'docker image rm --no-prune "$base_image" >/dev/null 2>&1 || true' EXIT
    docker build --platform linux/arm64 --progress=plain --target agent \
        --build-arg "ASCEND_BASE_IMAGE=quay.io/ascend/vllm-ascend:nightly-releases-v0.34.0" \
        --file tests/e2e/Dockerfile --tag "$base_image" tests/e2e
    dockerfile=tests/e2e/qwen4_ttft/Dockerfile
    args=(--build-arg "AGENT_IMAGE=$base_image" --build-arg "VLLM_ASCEND_COMMIT=$QWEN4_TTFT_COMMIT")
    build_and_push
    exit 0
fi

manifest=src/inferrsi/benchmark/tasks/vllm-omni-qwen-image-npu/task.json
source_config=$(python3 - "$manifest" <<'PYTHON'
import json
import sys
from urllib.parse import urlsplit

with open(sys.argv[1], encoding="utf-8") as stream:
    task = json.load(stream)
url = task["repository"]
parsed = urlsplit(url)
if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
        or parsed.query or parsed.fragment or any(c.isspace() for c in url)):
    raise SystemExit("Expected a public HTTPS repository in the Turbo task")
print(task["revision"], url, sep="\t")
PYTHON
)
IFS=$'\t' read -r qwen_revision accuracy_url <<< "$source_config"
[[ $qwen_revision =~ ^[0-9a-f]{40}$ ]] || exit 2
if [[ ${1:-} == --rsi-test ]]; then
    suffix=${INFERRSI_E2E_IMAGE_SUFFIX:?Set a separate image suffix for RSI Test}
    [[ $suffix =~ ^-[a-z0-9][a-z0-9._-]{0,90}$ ]] || exit 2
    image="$image$suffix"
    cache_image="$cache_image$suffix"
    # Reuse the packaged offline runtime and its verified dependency set.
    context=$(mktemp -d)
    base_image="inferrsi-qwen-http:$BUILDKITE_BUILD_ID"
    trap 'rm -rf -- "$context"; docker image rm --no-prune "$base_image" >/dev/null 2>&1 || true' EXIT
    cp tests/e2e/qwen_http/{Dockerfile,SHA256SUMS} "$context/"
    curl -fsSL --retry 3 -o "$context/vllm.tar.gz" \
        https://codeload.github.com/vllm-project/vllm/tar.gz/db9527a46873454610df6dbedf79a36d6bf1a7f6
    python3 -m pip download --no-deps --only-binary=:all: --python-version 312 \
        --implementation cp --abi cp312 --platform manylinux_2_34_aarch64 \
        -d "$context/wheels" vllm-ascend==0.31.0rc1 torchmetrics==1.8.2 \
        lightning-utilities==0.15.2 pytest-asyncio==1.3.0
    docker build --platform linux/arm64 --progress=plain --network=none -t "$base_image" "$context"
    args=(--target qwen-http --build-arg "ASCEND_BASE_IMAGE=$base_image"
          --build-arg "QWEN_REPOSITORY=$accuracy_url")
else
    omni_git_url=https://github.com/vllm-project/vllm-omni.git
    revision=${INFERRSI_E2E_OMNI_COMMIT:-}
    base_image=${ASCEND_BASE_IMAGE:-quay.io/atlas-ci/vllm-ascend:v0.35.0}
    track_main=0
    if [[ -z $revision ]]; then
      main_ref=$(git -c http.version=HTTP/1.1 ls-remote --exit-code "$omni_git_url" refs/heads/main)
      revision=${main_ref%%$'\t'*}
      track_main=1
    fi
    revision=${revision,,}
    if [[ ! $revision =~ ^[0-9a-fA-F]{40}$ ]]; then
      echo 'Expected a full vLLM-Omni commit SHA' >&2
      exit 2
    fi
    printf 'vLLM-Omni baseline: %s\n' "$revision"

    args=(
      --build-arg "ASCEND_BASE_IMAGE=$base_image"
      --build-arg "VLLM_OMNI_COMMIT=$revision"
      --build-arg "VLLM_OMNI_TRACK_MAIN=$track_main"
      --build-arg "VLLM_OMNI_GIT_URL=$omni_git_url"
      --build-arg "TURBO_TEST_URL=$accuracy_url"
    )
    if [[ -n ${PIP_INDEX_URL:-} ]]; then
      args+=(--build-arg "PIP_INDEX_URL=$PIP_INDEX_URL")
    fi

fi
args+=(--build-arg "QWEN_REVISION=$qwen_revision")
build_and_push
