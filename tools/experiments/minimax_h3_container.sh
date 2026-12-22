#!/usr/bin/env bash
# On an ARM64 Ascend A2 Docker host, measure a MiniMax-H3 T2VA snapshot or open an isolated session workspace.
# Arguments: OUTPUT [CANDIDATE.py|--shell BASELINE] or --check-image IMAGE.
set -euo pipefail
check_image='
    for command in git curl ffmpeg ffprobe python3; do command -v "$command"; done
    ffprobe -version >/dev/null
    filters=$(ffmpeg -hide_banner -filters)
    grep -qw psnr <<< "$filters"
    grep -qw ssim <<< "$filters"
    ffmpeg -hide_banner -encoders | grep -w pcm_f64le
    python3 -c "import importlib.metadata as m; print(m.version(\"PyYAML\"), m.version(\"vllm\"))"
'
if [[ ${1:-} == --check-image ]]; then
    [[ $# == 2 ]] || { echo 'Expected --check-image IMAGE' >&2; exit 2; }
    H3_IMAGE=$2
fi
[[ ${H3_IMAGE:-} =~ ^[^-[:space:]][^[:space:]]*@sha256:[0-9a-f]{64}$ || ${H3_IMAGE:-} =~ ^sha256:[0-9a-f]{64}$ ]] || {
    echo 'Expected H3_IMAGE with an @sha256:... digest or a sha256:... image ID' >&2
    exit 2
}
if [[ ${1:-} == --check-image ]]; then
    docker run --rm --network=none --entrypoint bash "$H3_IMAGE" -ec "$check_image"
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
[[ $# == 1 || $# == 3 ]] || { echo 'Expected OUTPUT [CANDIDATE|--shell BASELINE]' >&2; exit 2; }
: "${H3_IMAGE:?Set the pinned Ascend image}" "${H3_REPO:?Set the pinned checkout}"
: "${H3_MODEL:?Set the model directory}" "${H3_RUNTIME:?Set the Python source root}"
: "${H3_HOST_ID:?Set the stable non-sensitive host id}"
[[ $H3_HOST_ID =~ ^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$ ]] || {
    echo 'Expected H3_HOST_ID to be a lowercase DNS label' >&2
    exit 2
}
timeout_budget=${H3_TIMEOUT:-90m}
wait_budget=${H3_WAIT:-60m}
die() { echo "$1" >&2; exit 2; }
[[ $timeout_budget =~ ^[1-9][0-9]*[smh]$ && $wait_budget =~ ^[1-9][0-9]*[smh]$ ]] ||
    die 'Expected positive H3_TIMEOUT and H3_WAIT like 90m and 60m'
mode=baseline
if [[ $# == 3 ]]; then
    [[ -s $3/reference.json && -d $3/reference ]] || die 'Expected a baseline result directory'
    if [[ $2 == --shell ]]; then
        mode=shell
    else
        [[ -f $2 ]] || die 'Expected a candidate file'
        mode=candidate
    fi
fi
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
[[ -d "$H3_REPO/.git" && ! -L "$H3_REPO/.git" ]] || die 'Expected a standalone engine checkout'
changes=$(git -C "$H3_REPO" status --porcelain)
[[ -z $changes ]] || die 'Expected a clean engine checkout'
if git -C "$H3_REPO" config --local --name-only --get-regexp '^credential\.|^http\..*extraheader$' >/dev/null; then
    die 'Use a checkout without local Git authentication settings'
fi
manifest="$H3_RUNTIME/inferrsi/benchmark/tasks/minimax-h3-t2va/task.json"
rev=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$manifest")
[[ $(git -C "$H3_REPO" rev-parse HEAD) == "$rev" ]] || die 'Engine revision mismatch'
[[ -f "$H3_MODEL/FL2VA/model_index.json" && -f "$H3_RUNTIME/inferrsi/__main__.py" ]] || die 'Missing model or runtime'
[[ -S /run/canhazgpu/host.sock && -x /usr/local/bin/canhazgpu && -c /dev/davinci_manager ]] || die 'Missing scheduler or Ascend driver'
umask 077
mkdir -- "$1"
out=$(realpath "$1")
exec 3>&1 4>&2
exec >"$out/runner.log" 2>&1
args=(--label "canhazgpu.owner=$(whoami)" --hostname "$H3_HOST_ID" --network=none --shm-size=32g --init
      --entrypoint /bin/sleep
      -e CANHAZGPU_HOST_SOCKET=/run/canhazgpu/host.sock -e VLLM_HOST_IP=127.0.0.1
      -e H3_HOST_ID="$H3_HOST_ID" -e H3_MODEL=/weights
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
docker exec "$cid" mkdir -p /work
docker exec "$cid" bash -ec "$check_image"
identity=(setpriv --no-new-privs)
if [[ $privileged == 0 ]]; then
    driver_gid=$(stat -c %g /dev/davinci_manager)
    docker exec "$cid" bash -ec '
        getent group "$1" >/dev/null || groupadd -g "$1" benchmark-driver
        useradd -m -d /work/home -g "$1" -N benchmark
        chown benchmark /work' bash "$driver_gid"
    identity+=(--reuid=benchmark --regid="$driver_gid" --clear-groups --bounding-set=-all)
fi
docker exec "$cid" npu status
rc=0
if [[ $mode == shell ]]; then
    # The Agent drives the regular CLI. Only an evaluation requests a device.
    tty=()
    if [[ -t 0 && -t 3 ]]; then tty=(-t); fi
    prefix="npu run ${run_args[*]} --user $(id -un) --timeout $timeout_budget --wait $wait_budget"
    prefix+=" --note h3-t2va-session -- setpriv --no-new-privs --"
    touch "$out/copy-pending"
    docker exec -i ${tty[@]+"${tty[@]}"} -e "H3_EVAL_PREFIX=$prefix" -e "H3_RUNTIME_ID=$runtime_id" "$cid" "${identity[@]}" -- bash -ec '
        export HOME=/work/home PYTHONPATH="/opt/runtime:$PYTHONPATH"
        mkdir -p "$HOME" /work/result
        cd /work/result
        exec bash --noprofile --norc
    ' >&3 2>&4 || rc=$?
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
