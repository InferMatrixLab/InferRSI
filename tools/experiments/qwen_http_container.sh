#!/usr/bin/env bash
# On the ARM64 Docker host, measure a snapshot or open an isolated session workspace.
# Arguments: OUTPUT [CANDIDATE.py|--shell BASELINE_CI]. See engineering-benchmarks.md.
set -euo pipefail
if [[ -n ${QWEN_DEADLINE:-} ]]; then
    # Keep a device-side deadline even if a remote controller disconnects.
    if [[ ! $QWEN_DEADLINE =~ ^[0-9]+$ || ! ${QWEN_RUN_ID:-} =~ ^[0-9a-f]{32}$ ]]; then
        echo 'Expected a Unix timestamp in QWEN_DEADLINE and 32 lowercase hex digits in QWEN_RUN_ID' >&2
        exit 2
    fi
    remaining=$((QWEN_DEADLINE - $(date +%s)))
    (( remaining > 0 )) || exit 124
    unset QWEN_DEADLINE
    exec timeout --kill-after=45s "${remaining}s" bash "$0" "$@"
fi
[[ $# == 1 || $# == 3 ]] || { echo 'Expected OUTPUT [CANDIDATE|--shell BASELINE]' >&2; exit 2; }
: "${QWEN_IMAGE:?Set the built image}" "${QWEN_REPO:?Set the pinned checkout}"
: "${QWEN_MODEL:?Set the model directory}" "${QWEN_RUNTIME:?Set the Python source root}"
rev=7b509700456d6e58bd5bebd61dd150de287458ba
[[ $(git -C "$QWEN_REPO" rev-parse HEAD) == "$rev" ]]
[[ -f "$QWEN_MODEL/model_index.json" && -f "$QWEN_RUNTIME/inferrsi/__main__.py" ]]
[[ -S /run/canhazgpu/host.sock && -x /usr/local/bin/canhazgpu && -c /dev/davinci_manager ]]
umask 077
mkdir -- "$1"
out=$(realpath "$1")
exec 3>&1 4>&2
exec >"$out/runner.log" 2>&1
args=(--label "canhazgpu.owner=$(whoami)" --network=none --shm-size=32g --init
      -e CANHAZGPU_HOST_SOCKET=/run/canhazgpu/host.sock -e VLLM_HOST_IP=127.0.0.1
      --mount type=bind,src=/run/canhazgpu,dst=/run/canhazgpu,readonly
      --mount type=bind,src=/usr/local/bin/canhazgpu,dst=/usr/local/bin/npu,readonly
      --mount "type=bind,src=$(realpath "$QWEN_MODEL"),dst=/weights,readonly"
      --mount "type=bind,src=$(realpath "$QWEN_REPO"),dst=/opt/source,readonly"
      --mount "type=bind,src=$(realpath "$QWEN_RUNTIME"),dst=/opt/runtime,readonly")
if [[ -n ${QWEN_RUN_ID:-} ]]; then
    args+=(--label "inferrsi.run=$QWEN_RUN_ID")
    echo "$QWEN_RUN_ID" > "$out/run-id"
fi
for path in /usr/local/Ascend/driver /usr/local/dcmi /usr/local/bin/npu-smi /etc/ascend_install.info; do
    args+=(--mount "type=bind,src=$path,dst=$path,readonly")
done
privileged=${QWEN_PRIVILEGED:-0}
if [[ $privileged == 1 ]]; then
    # The A2 driver reports -8020 if the scheduled process drops its capabilities.
    args+=(--privileged=true)
elif [[ $privileged == 0 ]]; then
    for device in /dev/davinci[0-9]* /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
        [[ -c "$device" ]] && args+=(--device "$device")
    done
else
    echo "Expected QWEN_PRIVILEGED=0 or 1" >&2
    exit 2
fi
if [[ $# == 3 ]]; then
    [[ -s $3/pytest.xml && -s $3/receipt.json ]]
    args+=(--mount "type=bind,src=$(realpath "$3"),dst=/input/baseline,readonly")
    if [[ $2 == --shell ]]; then
        mode=shell
    else
        [[ -f $2 ]]
        args+=(--mount "type=bind,src=$(realpath "$2"),dst=/input/candidate.py,readonly")
        mode=candidate
    fi
else
    mode=baseline
fi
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
cid=$(docker create --cidfile "$out/container-id" "${args[@]}" "$QWEN_IMAGE")
[[ $cid =~ ^[0-9a-f]{64}$ ]]
docker start "$cid"
docker inspect --format '{{.Image}}' "$cid" > "$out/image-id"
docker inspect --format '{{.HostConfig.Privileged}}' "$cid" > "$out/privileged"
docker exec "$cid" git config --system --add safe.directory /opt/source/.git
identity=(setpriv --no-new-privs)
if [[ $privileged == 0 ]]; then
    driver_gid=$(stat -c %g /dev/davinci_manager)
    docker exec "$cid" bash -ec '
        getent group "$1" >/dev/null || groupadd -g "$1" benchmark-driver
        useradd -m -d /work/home -g "$1" -N benchmark
        chown benchmark /work' bash "$driver_gid"
    identity+=(--reuid=benchmark --regid="$driver_gid" --clear-groups --bounding-set=-all)
fi
docker exec "$cid" npu status --no-schedule
rc=0
if [[ $mode == shell ]]; then
    # The Agent drives the regular CLI. Only an evaluation requests a device.
    tty=()
    if [[ -t 0 && -t 3 ]]; then tty=(-t); fi
    prefix="npu run --gpus 1 --user $(id -un) --timeout 20m --wait 60m"
    prefix+=" --note q21-http-session -- setpriv --no-new-privs --"
    touch "$out/copy-pending"
    docker exec -i "${tty[@]}" -e "QWEN_EVAL_PREFIX=$prefix" "$cid" "${identity[@]}" -- bash -ec '
        export HOME=/work/home PYTHONPATH="/opt/runtime:$PYTHONPATH"
        mkdir -p "$HOME" /work/result
        cd /work/result
        exec bash --noprofile --norc
    ' >&3 2>&4 || rc=$?
else
    docker exec "$cid" npu run --gpus 1 --user "$(id -un)" --timeout 20m --wait 60m \
        --note "q21-http-$mode" -- "${identity[@]}" -- bash -ec '
        [[ $ASCEND_RT_VISIBLE_DEVICES =~ ^[0-9]+$ ]]
        [[ $2 == 1 || $EUID != 0 ]]
        echo "allocated_devices=$ASCEND_RT_VISIBLE_DEVICES"
        export HOME=/work/home
        mkdir -p "$HOME"
        export PYTHONPATH="/opt/runtime:$PYTHONPATH"
        extra=()
        if [[ $1 == candidate ]]; then
            extra=(--reference /input/baseline --candidate /input/candidate.py)
        fi
        python -B -m inferrsi benchmarks run vllm-omni-qwen-image-npu --repo /opt/source \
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
