#!/usr/bin/env bash
set -euo pipefail

: "${INFERRSI_E2E_IMAGE_REPOSITORY:?Set the writable registry image repository}"
: "${BUILDKITE_BUILD_ID:?Buildkite build ID is required}"
image="$INFERRSI_E2E_IMAGE_REPOSITORY:$BUILDKITE_BUILD_ID"
cache_image="$INFERRSI_E2E_IMAGE_REPOSITORY:build-cache-arm64"
source_config=$(python3 - <<'PYTHON'
import json
import os
from urllib.parse import urlsplit

try:
    policy = json.loads(os.environ["INFERRSI_E2E_CI_POLICY_JSON"])
    rule = policy["rules"][os.environ["INFERRSI_E2E_CI_RULE"]]
    url = rule["upstream_repository"]
    ref = rule.get("upstream_ref", "refs/heads/main")
    if not ref.startswith("refs/heads/") or any(c.isspace() for c in ref):
        raise ValueError
    parsed = urlsplit(url)
    if (policy["schema_version"] != 1 or rule["enabled"] is not True
            or parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or any(c.isspace() for c in url)):
        raise ValueError
except (KeyError, TypeError, ValueError, AttributeError):
    raise SystemExit("Expected an enabled CI rule with a public HTTPS upstream_repository and a branch ref") from None
print(url, ref, sep="\t")
PYTHON
)
unset INFERRSI_E2E_CI_POLICY_JSON
IFS=$'\t' read -r omni_git_url upstream_ref <<< "$source_config"
git check-ref-format "$upstream_ref"
branch=${upstream_ref#refs/heads/}

revision=${INFERRSI_E2E_OMNI_COMMIT:-}
base_image=${ASCEND_BASE_IMAGE:-quay.io/atlas-ci/vllm-ascend:v0.35.0}
rsi_test=0
if [[ ${1:-} == --rsi-test ]]; then
    rsi_test=1
    suffix=${INFERRSI_E2E_IMAGE_SUFFIX:?Set a separate image suffix for RSI Test}
    [[ $suffix =~ ^-[a-z0-9][a-z0-9._-]{0,90}$ ]] || exit 2
    image="$image$suffix"
    cache_image="$cache_image$suffix"
    base_image=quay.io/atlas-ci/vllm-ascend:v0.31.0
    if [[ ! $revision =~ ^[0-9a-f]{40}$ ]]; then
        echo "RSI Test requires INFERRSI_E2E_OMNI_COMMIT to be a full SHA." >&2
        exit 2
    fi
elif [[ $branch != main ]]; then
    echo "The rolling build requires refs/heads/main." >&2
    exit 2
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
  --build-arg "RSI_TEST_IMAGE=$rsi_test"
  --build-arg "VLLM_OMNI_BRANCH=$branch"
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
