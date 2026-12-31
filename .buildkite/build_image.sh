#!/usr/bin/env bash
set -euo pipefail

: "${INFERRSI_E2E_IMAGE_REPOSITORY:?Set the writable registry image repository}"
: "${BUILDKITE_BUILD_ID:?Buildkite build ID is required}"
image="$INFERRSI_E2E_IMAGE_REPOSITORY:$BUILDKITE_BUILD_ID"
cache_image="$INFERRSI_E2E_IMAGE_REPOSITORY:build-cache-arm64"
export DOCKER_BUILDKIT=1

# Forward an optional package mirror without writing its URL into image history.
pip_options=()
if [[ -n ${PIP_INDEX_URL:-} ]]; then
    printf -v pip_config '[global]\nindex-url = %s\n' "$PIP_INDEX_URL"
    export pip_config
    pip_options=(--secret id=pipconf,env=pip_config)
fi

# Give each build its own local input. Only cache tags are shared between builds.
build_cached() {
    local target=$1 cache=$2
    shift 2
    docker build --progress=plain --platform linux/arm64 \
        --cache-from "type=registry,ref=$cache" --build-arg BUILDKIT_INLINE_CACHE=1 \
        "${pip_options[@]}" --tag "$target" --tag "$cache" "$@"
    docker push "$cache"
}

case ${1:-} in
    --hunyuan)
        suffix=${INFERRSI_E2E_IMAGE_SUFFIX:-}
        [[ $suffix == -hunyuan ]] || exit 2
        build_cached "$image$suffix" "$cache_image$suffix" --pull \
            --build-arg "OMNI_IMAGE=$image" --file tests/e2e/hunyuan/Dockerfile tests/e2e
        docker push "$image$suffix"
        exit 0
        ;;
    --qwen4-ttft|--rsi-test)
        suffix=${INFERRSI_E2E_IMAGE_SUFFIX:?Set a separate image suffix for RSI Test}
        [[ $suffix =~ ^-[a-z0-9][a-z0-9._-]{0,90}$ ]] || exit 2
        [[ $1 != --qwen4-ttft || $suffix == -qwen4-ttft ]] || exit 2
        image+=$suffix
        cache_image+=$suffix
        intermediate="inferrsi-base:$BUILDKITE_BUILD_ID$suffix"
        trap 'docker image rm --no-prune "$intermediate" >/dev/null 2>&1 || true' EXIT
        ;;
    "") ;;
    *) echo "Unknown build target: $1" >&2; exit 2 ;;
esac

if [[ ${1:-} == --qwen4-ttft ]]; then
    build_cached "$intermediate" "${cache_image}-base" --target agent \
        --build-arg "ASCEND_BASE_IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b" \
        --file tests/e2e/Dockerfile tests/e2e
    build_cached "$image" "$cache_image" --build-arg "AGENT_IMAGE=$intermediate" \
        --file tests/e2e/qwen4_ttft/Dockerfile tests/e2e
    receipt=$(docker push "$image")
    printf '%s\n' "$receipt"
    digest=$(awk '$2 == "digest:" {print $3}' <<< "$receipt")
    [[ $digest =~ ^sha256:[0-9a-f]{64}$ ]] || { echo 'No SWR digest' >&2; exit 1; }
    buildkite-agent meta-data set qwen4-ttft-image-digest "$digest"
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
    build_cached "$intermediate" "${cache_image}-base" --build-arg QWEN_INPUTS=download \
        tests/e2e/qwen_http
    args=(--target qwen-http --build-arg "ASCEND_BASE_IMAGE=$intermediate"
          --build-arg "QWEN_REPOSITORY=$accuracy_url")
else
    omni_git_url=https://github.com/vllm-project/vllm-omni.git
    revision=${INFERRSI_E2E_OMNI_COMMIT:-}
    base_image=${ASCEND_BASE_IMAGE:-quay.io/atlas-ci/vllm-ascend:v0.36.0rc0}
    track_main=0
    if [[ -z $revision ]]; then
      main_ref=$(sh tests/e2e/git-retry.sh ls-remote --exit-code "$omni_git_url" refs/heads/main)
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
fi
args+=(--build-arg "QWEN_REVISION=$qwen_revision")
build_cached "$image" "$cache_image" --file tests/e2e/Dockerfile "${args[@]}" tests/e2e
docker push "$image"
