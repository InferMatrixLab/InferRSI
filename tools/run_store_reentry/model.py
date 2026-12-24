"""Run TLC and check for complete paths through the observed calls."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

MODEL = Path(__file__).parent
MODULE = "RunStoreReentry"
CONFIG = f"{MODULE}.cfg"
SPEC = f"{MODULE}.tla"
TRACE_MODULE = "RunStoreTrace"
SEARCH_ARGS = ("-workers", "1", "-seed", "1", "-fp", "0")
PROJECTION_FIELDS = (
    "checkpoint", "latest_kind", "lock", "digest", "outcome",
    "before_version", "ref_version", "after_version",
    "before_registrations", "after_registrations", "owner",
)


def run_tlc(
    directory: Path, jar: Path, module: str, *,
    violation: str | None = None, user_file: Path | None = None,
) -> dict:
    extra_args = [] if user_file is None else ["-userFile", str(user_file)]
    result = subprocess.run(
        ["java", f"-Djava.io.tmpdir={directory}", "-XX:+UseParallelGC", "-cp", str(jar),
         "tlc2.TLC", *SEARCH_ARGS, *extra_args, module],
        cwd=directory, capture_output=True, text=True, timeout=90,
    )
    output = result.stdout + result.stderr
    invariant = re.search(r"^Error: Invariant (\w+) is violated\.", output, re.MULTILINE)
    counts = re.search(r"(\d+) states generated, (\d+) distinct states found", output)
    depth = re.search(r"The depth of the complete state graph search is (\d+)", output)
    if violation is None:
        finished = result.returncode == 0 and "Model checking completed." in output
    else:
        finished = result.returncode != 0
    detected = invariant[1] if invariant else None
    if not finished or detected != violation or not counts:
        raise RuntimeError(
            f"TLC did not produce the expected {directory.name} result:\n{output[-4000:]}"
        )
    return {
        "tool": output.splitlines()[0],
        "generated_states": int(counts[1]),
        "distinct_states": int(counts[2]),
        "depth": int(depth[1]) if depth else None,
        "violated_invariant": detected,
        "counterexample_actions": re.findall(r"^State \d+: <([^>]+)>", output, re.MULTILINE),
    }


def run_model(root: Path, jar: Path, mode: str, violation: str | None = None) -> dict:
    directory = root / mode
    directory.mkdir()
    shutil.copyfile(MODEL / SPEC, directory / SPEC)
    config = (MODEL / CONFIG).read_text(encoding="utf-8")
    (directory / CONFIG).write_text(
        config.replace('Mode = "Reference"', f'Mode = "{mode}"'), encoding="utf-8",
    )
    return run_tlc(directory, jar, MODULE, violation=violation)


def trace_inputs(traces: list[list[dict]]) -> str:
    def row(observation: dict) -> str:
        return "<<" + ", ".join(json.dumps(observation[key]) for key in PROJECTION_FIELDS) + ">>"

    cases = ["<<\n    " + ",\n    ".join(map(row, trace)) + "\n  >>" for trace in traces]
    body = ",\n  ".join(cases)
    return f"---- MODULE ObservedTraces ----\nTraces == <<\n  {body}\n>>\n====\n"


def check_traces(root: Path, jar: Path, traces: list[list[dict]]) -> tuple[dict, set[int]]:
    directory = root / "trace-conformance"
    directory.mkdir()
    shutil.copyfile(MODEL / SPEC, directory / SPEC)
    shutil.copyfile(MODEL / f"{TRACE_MODULE}.tla", directory / f"{TRACE_MODULE}.tla")
    config = (MODEL / CONFIG).read_text(encoding="utf-8").replace(
        "SPECIFICATION Spec", "SPECIFICATION TraceSpec",
    )
    (directory / f"{TRACE_MODULE}.cfg").write_text(config + "    TraceWitness\n", encoding="utf-8")
    inputs = trace_inputs(traces).encode("utf-8")
    (directory / "ObservedTraces.tla").write_bytes(inputs)
    witnesses = directory / "witnesses"
    report = run_tlc(directory, jar, TRACE_MODULE, user_file=witnesses)
    matches = set()
    for line in witnesses.read_text(encoding="utf-8").splitlines():
        if not line.isascii() or not line.isdecimal() or not 1 <= int(line) <= len(traces):
            raise ValueError("invalid TLC trace witness")
        matches.add(int(line))
    return {**report, "trace_input_sha256": hashlib.sha256(inputs).hexdigest()}, matches
