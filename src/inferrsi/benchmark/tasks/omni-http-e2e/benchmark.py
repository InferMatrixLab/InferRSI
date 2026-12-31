"""Run an Omni HTTP evaluation against a frozen project snapshot."""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    if sys.argv[1:2] == ["iterate"]:
        protocol = runpy.run_path(str(Path(__file__).with_name("optimization.py")))
        raise SystemExit(protocol["run"](sys.argv[2:]))

    from inferrsi.benchmark.omni_http.trial import main

    main()
