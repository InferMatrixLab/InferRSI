#!/usr/bin/env bash
# Ascend A2: H3_MODEL=/path/to/model bash tools/experiments/minimax_h3_container.sh OUTPUT
set -euo pipefail
die() { echo "$1" >&2; exit 2; }
root=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd -P)
recipe="$root/tests/e2e/minimax_h3/Dockerfile"
: "${H3_RUNTIME:=$root/src}"
if [[ ${1:-} == --help ]]; then
    echo 'Usage: H3_MODEL=MODEL_ROOT bash minimax_h3_container.sh OUTPUT [(--session|--shell|CANDIDATE.py) BASELINE]'
    echo '       bash minimax_h3_container.sh --prepare | --check-image IMAGE'
    echo 'Defaults: build inferrsi-minimax-h3:local and fetch the pinned engine once.'
    echo 'Offline overrides: H3_REPO=CHECKOUT H3_IMAGE=sha256:...'
    exit 0
fi
check_image='
    for command in git curl ffmpeg ffprobe python3; do command -v "$command"; done
    ffprobe -version >/dev/null
    filters=$(ffmpeg -hide_banner -filters)
    grep -qw psnr <<< "$filters"
    grep -qw ssim <<< "$filters"
    ffmpeg -hide_banner -encoders | grep -w pcm_f64le
    python3 -c "import importlib.metadata as m; print(m.version(\"PyYAML\"), m.version(\"vllm\"))"
'
check_digest() {
    [[ $1 =~ ^[^-[:space:]][^[:space:]]*@sha256:[0-9a-f]{64}$ || $1 =~ ^sha256:[0-9a-f]{64}$ ]] ||
        die 'Expected an image with an @sha256:... digest or a sha256:... image ID'
}
if [[ ${1:-} == --check-image ]]; then
    [[ $# == 2 ]] || die 'Expected --check-image IMAGE'
    check_digest "$2"
    docker run --rm --network=none --entrypoint bash "$2" -ec "$check_image"
    exit 0
fi
if [[ -n ${H3_DEADLINE:-} ]]; then
    # Keep a device-side deadline even if a remote controller disconnects.
    if [[ ! $H3_DEADLINE =~ ^[0-9]+$ || ! ${H3_RUN_ID:-} =~ ^[0-9a-f]{32}$ ]]; then
        echo 'Expected a Unix timestamp in H3_DEADLINE and 32 lowercase hex digits in H3_RUN_ID' >&2
        exit 2
    fi
    remaining=$((H3_DEADLINE - $(date +%s)))
    (( remaining > 0 )) || exit 124
    unset H3_DEADLINE
    exec timeout --kill-after=45s "${remaining}s" bash "$0" "$@"
fi
[[ $# == 1 || $# == 3 ]] || die 'Expected OUTPUT [(--session|--shell|CANDIDATE) BASELINE] or --prepare'
mode=baseline
if [[ $1 == --prepare ]]; then
    [[ $# == 1 ]] || die 'Expected --prepare without arguments'
    mode=prepare
else
    : "${H3_MODEL:?Set H3_MODEL to the model root containing FL2VA/}"
    [[ -f "$H3_MODEL/FL2VA/model_index.json" ]] || die 'Missing model: expected FL2VA/model_index.json'
    [[ ! -e $1 && ! -L $1 ]] || die 'Expected a new output directory'
    if [[ $# == 3 ]]; then
        [[ -s $3/reference.json && -d $3/reference ]] || die 'Expected a baseline result directory'
        case $2 in
            --shell|--session) mode=${2#--} ;;
            *) [[ -f $2 ]] || die 'Expected a candidate file'; mode=candidate ;;
        esac
    fi
fi
if [[ -n ${H3_IMAGE:-} ]]; then check_digest "$H3_IMAGE"; fi
timeout_budget=${H3_TIMEOUT:-90m}
wait_budget=${H3_WAIT:-60m}
if [[ $mode == session && ( $timeout_budget != 90m || $wait_budget != 60m ) ]]; then
    die '--session uses 90m runtime and 60m wait. For custom budgets, use --shell.'
fi
if [[ -z ${H3_HOST_ID:-} ]]; then
    daemon=$(docker info --format '{{.ID}}')
    [[ -n $daemon ]] || die 'Set H3_HOST_ID to a stable host alias'
    H3_HOST_ID="h3-$(printf '%s' "$daemon" | sha256sum | cut -c1-24)"
fi
[[ $H3_HOST_ID =~ ^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$ ]] || die 'Expected a lowercase DNS label'
[[ $timeout_budget =~ ^[1-9][0-9]*[smh]$ && $wait_budget =~ ^[1-9][0-9]*[smh]$ ]] ||
    die 'Expected positive H3_TIMEOUT and H3_WAIT like 90m and 60m'
# Ask the scheduler for the reference devices, not any four cards on the host.
gpu_ids=$(python3 -I - "${H3_GPU_IDS:-}" "${3:-}" <<'PY'
import json
import re
import sys
from pathlib import Path

requested, baseline = sys.argv[1:]
if baseline:
    try:
        devices = json.loads((Path(baseline) / 'reference.json').read_bytes())['devices']
        if not isinstance(devices, list) or any(not isinstance(d, str) or not d.startswith('npu:')
                                                for d in devices):
            raise ValueError
        ids = ','.join(d[4:] for d in devices)
        if len(devices) != 4 or not ids or (requested and requested != ids):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        sys.exit('Expected four distinct ordered npu:<id> entries matching H3_GPU_IDS')
    requested = ids
if requested:
    parts = requested.split(',')
    if (len(parts) != 4 or len(set(parts)) != 4
            or any(not re.fullmatch(r'0|[1-9][0-9]*', part) for part in parts)):
        sys.exit('Expected four distinct ordered npu:<id> entries')
print(requested)
PY
) || exit 2
manifest="$H3_RUNTIME/inferrsi/benchmark/tasks/minimax-h3-t2va/task.json"
[[ -f $manifest && -f $H3_RUNTIME/inferrsi/__main__.py ]] || die 'Missing InferRSI runtime'
rev=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$manifest")
[[ $rev =~ ^[0-9a-f]{40}$ ]] || die 'Invalid pinned engine revision'
umask 077
if [[ -z ${H3_REPO:-} ]]; then
    cache=${XDG_CACHE_HOME:-$HOME/.cache}/inferrsi/minimax-h3
    H3_REPO="$cache/$rev"
    mkdir -p "$cache"
    (
        flock 9
        if [[ ! -e $H3_REPO ]]; then git init -q "$H3_REPO"; fi
        [[ -d $H3_REPO/.git && ! -L $H3_REPO/.git ]] || die 'Invalid engine cache'
        if ! git -C "$H3_REPO" rev-parse --verify -q HEAD >/dev/null; then
            echo "Fetching pinned vLLM-Omni $rev (one revision)" >&2
            GIT_TERMINAL_PROMPT=0 git -C "$H3_REPO" -c http.version=HTTP/1.1 \
                -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=60 fetch --depth=1 --no-tags \
                https://github.com/vllm-project/vllm-omni.git "$rev" ||
                die 'Engine download failed; retry or set H3_REPO to an offline checkout'
            git -C "$H3_REPO" checkout -q --detach "$rev"
        fi
    ) 9>"$cache/prepare.lock"
fi
[[ -d "$H3_REPO/.git" && ! -L "$H3_REPO/.git" ]] || die 'Expected a standalone engine checkout'
changes=$(git -C "$H3_REPO" status --porcelain)
[[ -z $changes ]] || die 'Expected a clean engine checkout'
if git -C "$H3_REPO" config --local --name-only --get-regexp '^credential\.|^http\..*extraheader$' >/dev/null; then
    die 'Use a checkout without local Git authentication settings'
fi
[[ $(git -C "$H3_REPO" rev-parse HEAD) == "$rev" ]] || die 'Engine revision mismatch'
if [[ -z ${H3_IMAGE:-} ]]; then
    H3_IMAGE=$(docker build --network=none --quiet -t inferrsi-minimax-h3:local - < "$recipe")
    check_digest "$H3_IMAGE"
fi
if [[ $mode == prepare ]]; then
    docker run --rm --network=none --entrypoint bash "$H3_IMAGE" -ec "$check_image"
    printf 'Engine: %s\nImage: %s\n' "$H3_REPO" "$H3_IMAGE"
    exit 0
fi
[[ -S /run/canhazgpu/host.sock && -x /usr/local/bin/canhazgpu && -c /dev/davinci_manager ]] || die 'Missing scheduler or Ascend driver'
mkdir -- "$1"
out=$(realpath "$1")
echo "H3 $mode: follow $out/runner.log for progress" >&2
exec 3>&1 4>&2
exec >"$out/runner.log" 2>&1
args=(--label "canhazgpu.owner=$(whoami)" --hostname "$H3_HOST_ID" --network=none --shm-size=32g --init
      --entrypoint /bin/sleep
      -e CANHAZGPU_HOST_SOCKET=/run/canhazgpu/host.sock -e VLLM_HOST_IP=127.0.0.1
      -e H3_HOST_ID="$H3_HOST_ID" -e H3_MODEL=/weights -e ASCEND_CACHE_PATH=/work/ascend-cache
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
      --mount type=bind,src=/run/canhazgpu,dst=/run/canhazgpu,readonly
      --mount type=bind,src=/usr/local/bin/canhazgpu,dst=/usr/local/bin/npu,readonly
      --mount "type=bind,src=$(realpath "$H3_MODEL"),dst=/weights,readonly"
      --mount "type=bind,src=$(realpath "$H3_REPO"),dst=/opt/source,readonly"
      --mount "type=bind,src=$(realpath "$H3_RUNTIME"),dst=/opt/runtime,readonly")
if [[ -n ${H3_RUN_ID:-} ]]; then
    args+=(--label "inferrsi.run=$H3_RUN_ID")
    echo "$H3_RUN_ID" > "$out/run-id"
fi
for path in /usr/local/Ascend/driver /usr/local/dcmi /usr/local/bin/npu-smi /etc/ascend_install.info; do
    args+=(--mount "type=bind,src=$path,dst=$path,readonly")
done
privileged=${H3_PRIVILEGED:-0}
if [[ $privileged == 1 ]]; then
    # Opt-in only: the A2 driver reports -8020 if the scheduled process drops its capabilities.
    echo 'WARNING: H3_PRIVILEGED=1 grants the container host privileges; prefer H3_PRIVILEGED=0.' >&2
    args+=(--privileged=true)
elif [[ $privileged == 0 ]]; then
    for device in /dev/davinci[0-9]* /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
        [[ -c "$device" ]] && args+=(--device "$device")
    done
else
    echo "Expected H3_PRIVILEGED=0 or 1" >&2
    exit 2
fi
if [[ $mode != baseline ]]; then
    args+=(--mount "type=bind,src=$(realpath "$3"),dst=/input/baseline,readonly")
    if [[ $mode == candidate ]]; then
        args+=(--mount "type=bind,src=$(realpath "$2"),dst=/input/candidate.py,readonly")
    fi
fi
run_args=(--gpus 4)
[[ -n $gpu_ids ]] && run_args+=(--gpu-ids "$gpu_ids")
cid=
cleanup() {
    local status=$?
    trap - EXIT INT TERM HUP
    if (( status != 0 )); then
        echo "H3 $mode failed (exit $status). Check $out/runner.log" >&4
    fi
    if [[ -z $cid && -s "$out/container-id" ]]; then
        cid=$(cat "$out/container-id")
    fi
    if [[ $cid =~ ^[0-9a-f]{64}$ ]]; then
        if [[ ! -e "$out/copy-pending" ]]; then
            timeout 30s docker rm -f "$cid" || status=1
        else
            echo "Retained $cid after artifact copy failure" >&2
        fi
    fi
    echo "$status" > "$out/exit-code"
    if (( status == 0 )); then echo "H3 $mode: $out/result" >&3; fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
cid=$(docker create --cidfile "$out/container-id" "${args[@]}" "$H3_IMAGE" infinity)
[[ $cid =~ ^[0-9a-f]{64}$ ]]
docker start "$cid"
runtime_id=$(docker inspect --format '{{.Image}}' "$cid")
[[ $runtime_id =~ ^sha256:[0-9a-f]{64}$ ]]
if [[ -n ${H3_RUNTIME_ID:-} && $H3_RUNTIME_ID != "$runtime_id" ]]; then
    echo "H3_RUNTIME_ID $H3_RUNTIME_ID does not match the started container image $runtime_id" >&2
    exit 1
fi
printf '%s\n' "$runtime_id" > "$out/image-id"
docker inspect --format '{{.HostConfig.Privileged}}' "$cid" > "$out/privileged"
docker exec "$cid" git config --system --add safe.directory /opt/source
docker exec "$cid" git config --system --add safe.directory /opt/source/.git
docker exec "$cid" mkdir -p /work/ascend-cache
docker exec "$cid" bash -ec "$check_image"
identity=(setpriv --no-new-privs)
if [[ $privileged == 0 ]]; then
    driver_gid=$(stat -c %g /dev/davinci_manager)
    # Match the host UID for private model directories and the read-only shallow checkout.
    uid=$(id -u)
    [[ $uid != 0 ]] || uid=65534
    docker exec "$cid" bash -ec '
        getent group "$1" >/dev/null || groupadd -g "$1" benchmark-driver
        getent passwd "$2" >/dev/null || useradd -M -d /work/home -g "$1" -u "$2" -N benchmark
        chown "$2:$1" /work /work/ascend-cache' bash "$driver_gid" "$uid"
    identity+=(--reuid="$uid" --regid="$driver_gid" --clear-groups --bounding-set=-all)
fi
# Do not copy other users' scheduler details to the output directory.
docker exec "$cid" npu status --json >/dev/null
docker exec "$cid" "${identity[@]}" -- bash -ec '
    export HOME=/work/home PYTHONPATH="/opt/runtime:$PYTHONPATH"
    mkdir -p "$HOME"
    test -w "$ASCEND_CACHE_PATH"
    test -r /weights/FL2VA/model_index.json
    git -C /opt/source cat-file -e "$1^{commit}"
    python3 -B -m inferrsi benchmarks run minimax-h3-t2va --help >/dev/null' bash "$rev"
rc=0
if [[ $mode == shell || $mode == session ]]; then
    # The Agent drives the regular CLI. Only an evaluation requests a device.
    tty=()
    if [[ -t 0 && -t 3 ]]; then tty=(-t); fi
    prefix="npu run ${run_args[*]} --user $(id -un) --timeout $timeout_budget --wait $wait_budget"
    prefix+=" --note h3-t2va-session -- setpriv --no-new-privs --"
    touch "$out/copy-pending"
    docker exec -i ${tty[@]+"${tty[@]}"} -e "H3_EVAL_PREFIX=$prefix" -e "H3_RUNTIME_ID=$runtime_id" "$cid" "${identity[@]}" -- bash -ec '
        export HOME=/work/home PYTHONPATH="/opt/runtime:$PYTHONPATH"
        export work=/work/result engine=/work/engine session=/work/result/session
        export source=/opt/source model=/weights reference=/input/baseline
        mkdir -p "$work"
        cd "$work"
        if [[ $1 == session ]]; then
            git clone --quiet --no-local "$source" "$engine"
            git -C "$engine" switch --detach "$2"
            python3 -B -m inferrsi session start benchmark minimax-h3-t2va \
                --session "$session" --rounds 2 --condition current-agent-with-rsi \
                --max-minutes 540 --evaluation-timeout-seconds 9300 --final-reserve-seconds 9300 \
                --evaluation-prefix "$H3_EVAL_PREFIX" \
                --evaluation-args "--repo $source --model $model --reference $reference"
            echo "Next: inspect $reference, diagnose, then edit $engine. Session: $session"
        fi
        exec bash --noprofile --norc
    ' bash "$mode" "$rev" >&3 2>&4 || rc=$?
else
    docker exec -e "H3_RUNTIME_ID=$runtime_id" "$cid" npu run "${run_args[@]}" --user "$(id -un)" --timeout "$timeout_budget" --wait "$wait_budget" \
        --note "h3-t2va-$mode" -- "${identity[@]}" -- bash -ec '
        [[ $ASCEND_RT_VISIBLE_DEVICES =~ ^[0-9]+(,[0-9]+){3}$ ]]
        [[ $2 == 1 || $EUID != 0 ]]
        echo "allocated_devices=$ASCEND_RT_VISIBLE_DEVICES"
        export HOME=/work/home
        mkdir -p "$HOME"
        export PYTHONPATH="/opt/runtime:$PYTHONPATH"
        extra=()
        if [[ $1 == candidate ]]; then
            extra=(--reference /input/baseline --candidate /input/candidate.py)
        fi
        python3 -B -m inferrsi benchmarks run minimax-h3-t2va --repo /opt/source \
            --model /weights --output-dir /work/result "${extra[@]}"
    ' bash "$mode" "$privileged" || rc=$?
fi
if docker exec "$cid" test -d /work/result; then
    touch "$out/copy-pending"
    docker cp "$cid:/work/result" "$out/result"
    unlink "$out/copy-pending"
elif [[ $rc == 0 ]]; then
    rc=1
fi
exit "$rc"
