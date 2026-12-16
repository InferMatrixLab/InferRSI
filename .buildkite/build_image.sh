#!/usr/bin/env bash
set -euo pipefail

: "${INFERRSI_E2E_IMAGE_REPOSITORY:?Set the writable registry image repository}"
: "${BUILDKITE_BUILD_ID:?Buildkite build ID is required}"
image="$INFERRSI_E2E_IMAGE_REPOSITORY:$BUILDKITE_BUILD_ID"
cache_image="$INFERRSI_E2E_IMAGE_REPOSITORY:build-cache-arm64"
omni_git_url=${INFERRSI_E2E_OMNI_GIT_URL:-https://github.com/vllm-project/vllm-omni.git}

revision=${INFERRSI_E2E_OMNI_COMMIT:-}
base_image=${ASCEND_BASE_IMAGE:-quay.io/atlas-ci/vllm-ascend:v0.35.0}
direct_codex=0
if [[ ${1:-} == --direct-codex ]]; then
    direct_codex=1
    image="$image-rsi-test"
    cache_image="$cache_image-rsi-test"
    base_image=quay.io/atlas-ci/vllm-ascend:v0.34.0
    if [[ ! $revision =~ ^[0-9a-f]{40}$ ]]; then
        echo "Direct Codex requires INFERRSI_E2E_OMNI_COMMIT to be a full SHA." >&2
        exit 2
    fi
fi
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
  --build-arg "DIRECT_CODEX_IMAGE=$direct_codex"
  --build-arg "VLLM_OMNI_COMMIT=$revision"
  --build-arg "VLLM_OMNI_TRACK_MAIN=$track_main"
  --build-arg "VLLM_OMNI_GIT_URL=$omni_git_url"
)
if [[ -n ${PIP_INDEX_URL:-} ]]; then
  args+=(--build-arg "PIP_INDEX_URL=$PIP_INDEX_URL")
fi

DOCKER_BUILDKIT=1 docker build --progress=plain --platform linux/arm64 \
  --file tests/e2e/Dockerfile "${args[@]}" \
  --cache-from "type=registry,ref=$cache_image" --build-arg BUILDKIT_INLINE_CACHE=1 \
  --tag "$image" --tag "$cache_image" tests/e2e
docker push "$image"
docker push "$cache_image"
