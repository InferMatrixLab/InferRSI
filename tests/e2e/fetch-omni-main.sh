#!/bin/sh
# The host already resolved main. Use the previous shallow tip only as a
# negotiation starting point, never as a substitute for the requested commit.
set -eu
retry=$(cd "$(dirname "$0")" && pwd)/git-retry.sh
checkout=$1
revision=$2
cache=$3
cd "$checkout"
case "$revision" in *[!0-9a-f]*) exit 2 ;; esac
[ "${#revision}" = 40 ] || exit 2

restore_tip() {
    tip=$(cat "$cache/tip") || return 1
    case "$tip" in *[!0-9a-f]*) return 1 ;; esac
    [ "${#tip}" = 40 ] || return 1
    pack=$(git index-pack --stdin < "$cache/main.pack") || return 1
    if printf '%s\n' "$tip" > .git/shallow &&
        git cat-file -e "$tip^{commit}" &&
        git fsck --full --no-dangling "$tip" &&
        git update-ref refs/remotes/origin/main "$tip"; then
        return 0
    fi
    # A build may have stopped between replacing the pack and writing its tip.
    base=".git/objects/pack/pack-${pack##*[!0-9a-f]}"
    rm -f "$base.pack" "$base.idx" "$base.rev" .git/shallow
    return 1
}

if [ -f "$cache/tip" ] && restore_tip; then
    echo "Using cached Omni objects from $tip"
    if [ "$tip" = "$revision" ]; then exit 0; fi
fi

fetch_snapshot() {
    # Only proxy public, immutable objects. The host resolves main on GitHub.
    url=$(git config --get remote.origin.url)
    case "$url" in
        https://github.com/vllm-project/vllm-omni.git|https://github.com/Bounty-hunter/vllm-omni)
            for proxy in https://gh-proxy.com/ https://gh-proxy.org/; do
                echo "Fetching Omni snapshot $revision via $proxy"
                if timeout 120 git -c http.version=HTTP/1.1 -c credential.helper= \
                    -c http.extraHeader= -c transfer.fsckObjects=true \
                    fetch --no-tags --no-recurse-submodules --depth=1 "$proxy$url" "$revision" &&
                    git cat-file -e "$revision^{commit}"; then
                    return 0
                fi
            done
            echo "Omni mirrors unavailable, falling back to origin" >&2
            ;;
    esac
    sh "$retry" -c http.lowSpeedLimit=128 -c http.lowSpeedTime=180 \
        fetch --no-tags --depth=1 origin "$revision"
}
fetch_snapshot
git fsck --full --no-dangling "$revision"
git update-ref refs/remotes/origin/main "$revision"

# Store only the latest snapshot, without Git config, hooks or shared alternates.
if printf '%s\n' "$revision" | git pack-objects --stdout --revs > "$cache/main.tmp"; then
    mv "$cache/main.tmp" "$cache/main.pack"
    printf '%s\n' "$revision" > "$cache/tip"
fi
