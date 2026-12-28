#!/bin/sh
set -eu

# Jammy's Git lacks --no-lazy-fetch, required for checkout knowledge reads.
# Limit the additional signing key and apt source to this upgrade.
key=F911AB184317630C59970973E363C90F8F1B6217
curl -fsSL --retry 3 --connect-timeout 15 --max-time 60 \
    "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x$key" \
    -o /tmp/git-core.asc
. /etc/os-release
echo "deb [signed-by=/tmp/git-core.asc,$key] https://ppa.launchpadcontent.net/git-core/ppa/ubuntu $VERSION_CODENAME main" \
    > /tmp/git-core.list
set -- -o Dir::Etc::sourcelist=/tmp/git-core.list -o Dir::Etc::sourceparts=- -o Acquire::Retries=3
apt-get "$@" update -o APT::Update::Error-Mode=any
apt-get "$@" install -y --no-install-recommends git
rm -f /tmp/git-core.asc /tmp/git-core.list
rm -rf /var/lib/apt/lists/*
git --no-replace-objects --no-lazy-fetch --version
git config --system --add safe.directory /workspace/inferrsi
