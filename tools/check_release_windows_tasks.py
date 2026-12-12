"""Replay the public Windows Task CLI against the wheel produced by this release run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
import venv
import zipfile
from pathlib import Path

ATOMIC = "inferrsi/_atomic/"
SEAL = "knowledge/generation.json"
ROUTER = "inference-task-router"
TASK_ROUTES = {
    "task-accuracy": "accuracy",
    "task-day-0": "day0-model",
    "task-debug": "debug",
    "task-derived-engine": "derived-engine",
    "task-independent-engine": "independent-engine",
    "task-performance": "performance",
    "task-version-alignment": "version-align",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def release_wheel(distributions: Path) -> tuple[Path, str]:
    wheels = list(distributions.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("Expected exactly one release wheel")
    (wheel,) = wheels
    sums = distributions.joinpath("SHA256SUMS").read_text(encoding="ascii").splitlines()
    matches = [line.split()[0] for line in sums if line[66:] == wheel.name]
    digest = sha256(wheel.read_bytes())
    if matches != [digest]:
        raise ValueError("Release wheel does not match SHA256SUMS")
    return wheel, digest


def procedure_body(text: str) -> str:
    parts = re.split(r"^---[ \t]*$", text, maxsplit=2, flags=re.MULTILINE)
    if len(parts) != 3 or parts[0] or not parts[2].strip():
        raise ValueError("Task instructions must contain frontmatter and a procedure")
    return parts[2]


def run_tasks(wheel: zipfile.ZipFile, cli: Path, outside: Path, atomic: Path, env: dict) -> dict:
    def invoke(*arguments):
        argv = list(arguments)
        result = subprocess.run([str(cli), *argv], cwd=outside, env=env,
                                capture_output=True, timeout=90)
        if result.returncode or result.stderr:
            raise ValueError(f"Task CLI failed: {' '.join(argv)} (exit {result.returncode})")
        return json.loads(result.stdout), {"argv": argv, "exit": result.returncode}

    cases = {}
    for task, route in TASK_ROUTES.items():
        entry, entry_receipt = invoke("read", "--task", task)
        instructions = entry["instructions"]
        guide = wheel.read(f"{ATOMIC}skills/{task}/SKILL.md")
        packaged = guide.decode("utf-8").replace("\r\n", "\n")
        if (entry["name"] != task
                or procedure_body(instructions) != procedure_body(packaged)):
            raise ValueError(f"Installed Task instructions differ from the release wheel: {task}")
        entry_receipt["instructions_sha256"] = sha256(instructions.encode("utf-8"))
        entry_receipt["guide_sha256"] = sha256(guide)

        card = f"references/routes/{route}.json"
        resource, card_receipt = invoke("skills", "resource", ROUTER, card)
        # The Windows CLI can report a drive path with the extended-length prefix.
        resolved = Path(resource["path"].removeprefix("\\\\?\\")).resolve()
        member = resolved.relative_to(atomic).as_posix()
        actual = resolved.read_bytes()
        if (actual != wheel.read(f"{ATOMIC}{member}")
                or actual != wheel.read(f"{ATOMIC}skills/{ROUTER}/{card}")
                or json.loads(actual)["task"] != route):
            raise ValueError(f"Installed route card differs from the release wheel: {card}")
        card_receipt.update(path=card, bytes=len(actual), sha256=sha256(actual))
        cases[task] = {"entry": entry_receipt, "card": card_receipt}
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--generation", required=True)
    parser.add_argument("--artifact-id", required=True, type=int)
    parser.add_argument("--distributions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], text=True).strip()
    if commit != args.commit or not re.fullmatch(r"sha256:[0-9a-f]{64}", args.generation):
        raise ValueError("Expected the planned release checkout and a sealed Knowledge generation")
    if platform.system() != "Windows" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise ValueError("The Task release replay requires Windows x64")
    wheel_path, wheel_sha256 = release_wheel(args.distributions.resolve())

    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("PYTHON", "INFERRSI_"))}
    env["PYTHONUTF8"] = "1"
    # Keep the Windows install prefix short for the release's nested Knowledge paths.
    with (zipfile.ZipFile(wheel_path) as wheel,
          tempfile.TemporaryDirectory(prefix="", dir=wheel_path.parent.parent) as scratch):
        seal = wheel.read(ATOMIC + SEAL)
        if json.loads(seal)["generation"] != args.generation:
            raise ValueError("Release wheel does not contain the planned Knowledge generation")
        outside = Path(scratch)
        env.update(TEMP=str(outside), TMP=str(outside))
        runtime = outside / "v"
        venv.EnvBuilder(with_pip=True).create(runtime)
        scripts = runtime / "Scripts"
        pip_report = outside / "pip.json"
        subprocess.run([str(scripts / "python.exe"), "-I", "-m", "pip", "install",
                        str(wheel_path), "--report", str(pip_report)],
                       cwd=outside, env=env, check=True)
        pip = json.loads(pip_report.read_text(encoding="utf-8"))
        packages = {
            item["metadata"]["name"]: {
                "version": item["metadata"]["version"],
                "sha256": item["download_info"]["archive_info"]["hashes"]["sha256"],
            } for item in pip["install"]
        }
        atomic = (runtime / "Lib/site-packages" / ATOMIC).resolve()
        if packages["inferrsi"]["sha256"] != wheel_sha256 or (atomic / SEAL).read_bytes() != seal:
            raise ValueError("Installed wheel or Knowledge seal differs from the release artifact")
        cases = run_tasks(wheel, scripts / "inferrsi.exe", outside, atomic, env)

    receipt = {
        "release_run_id": os.environ.get("GITHUB_RUN_ID"),
        "release_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "release_artifact_id": args.artifact_id,
        "commit": commit,
        "tree": tree,
        "generation": args.generation,
        "manifest_sha256": sha256(seal),
        "wheel": wheel_path.name,
        "wheel_sha256": wheel_sha256,
        "windows": platform.release(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "pip": pip["pip_version"],
        "packages": packages,
        "calls_passed": 2 * len(cases),
        "cases": cases,
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as stream:
            stream.write(f"wheel_sha256={wheel_sha256}\n")
    print(f"Windows Task replay passed {receipt['calls_passed']} calls for {wheel_sha256}")


if __name__ == "__main__":
    main()
