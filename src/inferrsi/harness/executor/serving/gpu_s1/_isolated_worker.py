"""Bootstrap a trusted driver before the host exposes any submitted code."""

import json
import os
import resource
import sys
from pathlib import Path
from time import monotonic


def _limit(kind, value):
    resource.setrlimit(kind, (value, value))


def main():
    wire = sys.stdout
    sys.stdout = sys.stderr

    def reply(value):
        print(json.dumps(value, allow_nan=False, separators=(",", ":")), file=wire, flush=True)

    _limit(resource.RLIMIT_CORE, 0)
    reply("isolated")
    shape = json.loads(sys.stdin.readline())
    sys.path.insert(0, "/work")
    from driver import prepare, run

    before = monotonic()
    state, imported = prepare(shape)
    elapsed = imported - before
    _limit(resource.RLIMIT_CPU, int(os.times().user + os.times().system) + 2)
    virtual = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    _limit(resource.RLIMIT_AS, virtual + (256 << 20))
    _limit(resource.RLIMIT_FSIZE, 65536)
    _limit(resource.RLIMIT_NOFILE, max(32, len(os.listdir("/proc/self/fd")) + 16))
    _limit(resource.RLIMIT_NPROC, 0)
    reply({"ready": True, "import_seconds": elapsed})
    run(state, json.loads(sys.stdin.readline()), reply)


if __name__ == "__main__":
    try:
        main()
    except (Exception, SystemExit):
        # Signal an invalid response before slow library teardown consumes the step deadline.
        os.write(1, b"null\n")
        raise
