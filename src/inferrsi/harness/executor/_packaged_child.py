"""Direct-file entry for a managed Box benchmark, selected by the session supervisor."""

import sys
from contextlib import nullcontext
from pathlib import Path


def main():
    if len(sys.argv) < 4 or sys.argv[1] != "--session-launch-directory":
        raise ValueError("A packaged Box benchmark requires a session launch directory")
    runner = Path(__file__).resolve().parent
    sys.path[:] = [path for path in sys.path if Path(path).resolve() != runner]
    runtime_root = str(runner.parents[2])
    sys.path.insert(0, runtime_root)
    try:
        from inferrsi.harness.executor._benchmark_child import _run_entry
        from inferrsi.harness.executor.serving.packaged import prepare_entry
    finally:
        sys.path.remove(runtime_root)

    _run_entry(sys.argv[3], sys.argv[4:], launch_directory=Path(sys.argv[2]),
               prepare_entry=lambda *args: nullcontext(prepare_entry(*args)))


if __name__ == "__main__":
    main()
