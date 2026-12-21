"""Run the offline CPU admission example. Synthetic feedback is not a hardware result."""

import argparse
import base64
import csv
import importlib.metadata
import io
import json
import platform
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from inferrsi.apps.integrations.stream_pool import host
from inferrsi.harness.manager.stream_pool.admission import require
from inferrsi.harness.records.artifact_primitives import sha256

if __package__:
    from . import task
else:
    import task


def inventory(inputs, profile):
    """Bind the installed CPU runtime to the archived wheel, not just its version label."""
    wheel = inputs / profile["wheel"]
    require(sha256(wheel) == profile["wheel_sha256"], "wheel mismatch")
    site = inputs / "cpu/lib/python3.12/site-packages"
    require(site.is_dir(), "missing CPU environment")
    with zipfile.ZipFile(wheel) as archive:
        record, = [p for p in archive.namelist() if p.endswith(".dist-info/RECORD")]
        for path, checksum, _ in csv.reader(io.StringIO(archive.read(record).decode())):
            if path.startswith("torch/") and checksum:
                raw = bytes.fromhex(sha256(site / path))
                value = base64.urlsafe_b64encode(raw).decode().rstrip("=")
                require(checksum == "sha256=" + value, "installed torch differs from wheel")
    return {
        "system": platform.system(), "kernel": platform.release(), "arch": platform.machine(),
        "packages": {d.name: d.version for d in importlib.metadata.distributions(path=[str(site)])},
    }


def assess(runs, cases):
    """Negative controls must fail for the intended reason at an identifiable request."""
    normal = ("original", "candidate")
    if any(row["verdict"] == "FAIL" for name in normal if name in runs
           for row in runs[name]["observations"]["cases"]):
        return "FAIL"
    if not {*normal, *task.FAULTS} <= runs.keys():
        return "INCONCLUSIVE"
    for name in normal:
        actual = runs[name]["observations"]["cases"]
        expected = cases[name]
        if [r["case"] for r in actual] != [r["id"] for r in expected]:
            return "INCONCLUSIVE"
        for row in actual:
            if row["case"] == "untriggered":
                if (row["verdict"], row.get("reason")) != ("INCONCLUSIVE", "trigger not exercised"):
                    return "INCONCLUSIVE"
            elif row["verdict"] != "PASS":
                return "INCONCLUSIVE"
    for name, expected in task.FAULTS.items():
        row, = runs[name]["observations"]["cases"]
        if (row["case"] != name or row["verdict"] != "FAIL"
                or (row["reason"], row["request"], row["batch"]) != expected):
            return "INCONCLUSIVE"
    return "PASS"


def execute(inputs, profile_path, root, report, fixture_roots=()):
    frozen = root / "frozen"
    profile = task.load(profile_path, frozen)
    spec = json.loads((frozen / "scenarios.json").read_bytes())
    cases = {name: task.scenarios(name, spec) for name in ("original", "candidate", *task.FAULTS)}
    report["profile"] = profile
    work, session, pool = (root / name for name in ("work", "session", "pool"))
    for directory in (work, session, pool):
        directory.mkdir()
    (session / "marker").write_text("Synthetic contract data, not a hardware result\n")
    original, candidate = work / "original", work / "candidate"
    task.unpack(inputs / "vllm.tar.gz", original, profile)
    shutil.copytree(original, candidate)
    task.edit_source(candidate, profile, "order")
    identity = {"candidate_id": "order", "source_revision": profile["revision"],
                "manifest_id": sha256(frozen / "profile.json")}
    order = profile["edits"]["order"]
    original_file = profile["sources"][order["file"]]
    report.update(host.prepare(pool, work, session, identity, order["file"],
                               original_file, order["result"], fixture_roots=fixture_roots))
    environment = inputs / "cpu"
    report["environment"] = inventory(inputs, profile)
    timeout = profile["timeout_seconds"]
    report["controls"] = host.verify_isolation(environment, session, timeout)
    runs = report["runs"] = {}
    for name, suite in cases.items():
        source = work / name
        files = dict(profile["sources"])
        if name != "original":
            files[order["file"]] = order["result"]
        if name in task.FAULTS:
            shutil.copytree(candidate, source)
            task.edit_source(source, profile, name)
            edit = profile["edits"][name]
            files[edit["file"]] = edit["result"]
        report["current"] = name
        expected = dict(stage="loaded", files=files, cpu=True, torch=profile["torch"],
                        python=profile["python"])
        runs[name] = host.replay(
            environment, session, source, frozen / "adapter.py", frozen / "model",
            timeout, suite, expected,
            {"VLLM_TARGET_DEVICE": "cpu", "VLLM_LOGGING_LEVEL": "ERROR", "HF_HUB_OFFLINE": "1"},
        )
        report["S2"] = assess(runs, cases)
        if report["S2"] == "FAIL":
            report["not_run"] = [key for key in cases if key not in runs]
            break
    del report["current"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--fixture-root", type=Path, action="append", default=[],
                        help="Existing fixture pool to exclude from registration (repeatable)")
    args = parser.parse_args()
    report = {"S2": "INCONCLUSIVE", "notice": "Synthetic contract data, not a hardware result"}
    try:
        with tempfile.TemporaryDirectory() as directory:
            execute(args.inputs.resolve(), args.profile, Path(directory), report,
                    tuple(args.fixture_root))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            tarfile.TarError, zipfile.BadZipFile) as error:
        report["error"] = str(error) if isinstance(error, ValueError) else type(error).__name__
        if hasattr(error, "audit"):
            report["incomplete_run"] = error.audit
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[report["S2"]]


if __name__ == "__main__":
    sys.exit(main())
