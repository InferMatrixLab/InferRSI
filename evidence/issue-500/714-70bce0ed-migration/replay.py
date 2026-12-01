"""Rebuild and replay #714's seven installed Task routes in a fresh directory."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
CANDIDATE = "70bce0ed2072bb985110df877571c0c5d9d89d0d"
RELEASE = "e2f3be102c66c358803ed2186ed67bf627ebcbdf"
INTAKE = "7626c58f8158986770f0515888572ebb550d1751"
TREES = {
    CANDIDATE: "6a6e1f08ea29d5550ad014de133adaa4c218ec78",
    RELEASE: "f043f05e75521f907523d4e98fe0d53258842cb1",
    INTAKE: "ae10b0f91cab0b69cdb560964df7e1912cad283c",
}
GENERATION = "sha256:88d4dc31bff5f44bc148be214a14c97bef9e33d15c3f22791e48c4ae3b88882e"
MANIFEST_SHA = "559d98d154afe96926302b8d5c0694d831ba098282e413bbe944b8a5418d0d8e"
AUTHOR_WHEEL_SHA = "48a12208bce75c2361bd88fe9f9dce0797aaa0b3e2f78b27f914bfaa3d4ba5ad"
LEGACY = "src/inferrsi/knowledge/data/skill_library"
PACKAGE = "inferrsi/_atomic/"
MANIFEST = "knowledge/generation.json"
ROUTER = "inference-task-router"
RUNTIME_DEP = "PyYAML==6.0.4"
WHEELHOUSE_LOCK = HERE / "wheelhouse-lock.json"


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def run(argv, **kwargs):
    return subprocess.run(argv, check=True, **kwargs)


def output(argv, **kwargs):
    return run(argv, stdout=subprocess.PIPE, **kwargs).stdout


def git(repo, *args):
    return output(["git", "-C", repo, "--no-replace-objects", *args]).decode().strip()


def archive(repo, work, commit, target, paths, *, exclude=None):
    zip_path = work / (target.name + ".zip")
    git(repo, "archive", "--format=zip", "--output=" + str(zip_path), commit, *paths)
    count = 0
    with ZipFile(zip_path) as source:
        require(source.comment.decode() == commit, f"archive commit for {target.name}")
        for entry in source.infolist():
            if entry.is_dir():
                continue
            if exclude and entry.filename.startswith(exclude + "/"):
                count += 1
                continue
            source.extract(entry, target)
    return count


def install_locked(work, phase, env, wheels, *, python=None, target=None):
    requirements = work / f"{phase}-requirements.txt"
    report = work / f"{phase}-pip-report.json"
    lines = []
    for pin, (path, checksum) in wheels.items():
        require(path.is_file() and sha256(path.read_bytes()).hexdigest() == checksum,
                f"locked wheel missing or SHA-256 mismatch: {path.name}")
        name = pin.split("==", 1)[0]
        lines.append(f"{name} @ {path.as_uri()} --hash=sha256:{checksum}")
    requirements.write_text("\n".join(lines) + "\n", encoding="utf-8")
    command = [sys.executable, "-I", "-m", "pip", "--disable-pip-version-check"]
    if python is not None:
        command.extend(["--python", python])
    command.extend(["install", "--no-index", "--no-cache-dir", "--only-binary=:all:",
                    "--require-hashes", "--report", report, "-r", requirements])
    if target is not None:
        command.extend(["--target", target])
    run(command, cwd=work, env=env)
    selected = {}
    for entry in json.loads(report.read_bytes())["install"]:
        info = entry["download_info"]
        url = urlsplit(info["url"])
        require(url.scheme == "file", f"{phase} dependency is not a local wheel")
        name = Path(unquote(url.path)).name
        selected[name] = info["archive_info"]["hashes"]["sha256"]
    require(selected == {path.name: checksum for path, checksum in wheels.values()},
            f"{phase} pip report does not match the locked wheels")
    return selected


def rebuild(repo, work, env, wheels):
    for commit, tree in TREES.items():
        require(git(repo, "rev-parse", commit + "^{tree}") == tree, f"tree for {commit}")
    stage, frozen, intake, dist = (work / name for name in ("s", "f", "i", "d"))
    count = archive(repo, work, CANDIDATE, stage, (
        "src/inferrsi", "pyproject.toml", "README.md", "LICENSE", "MANIFEST.in",
        "plugins", "docs/guides/plugins",
    ), exclude=LEGACY)
    require(count == 770, "candidate legacy source exclusion")
    archive(repo, work, RELEASE, frozen, (LEGACY,))
    archive(repo, work, INTAKE, intake, (
        f"{LEGACY}/tasks/{task}/{name}"
        for task in ("task-day-0", "task-performance")
        for name in ("SKILL.md", "intake.json")
    ))
    deps = work / "deps"
    selected = install_locked(work, "build", env, wheels, target=deps)
    stage_src = stage / "src"
    build_env = dict(env, PYTHONPATH=str(deps), PYTHONDONTWRITEBYTECODE="1",
                     SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INFERRSI="0.3.5",
                     SOURCE_DATE_EPOCH=git(repo, "show", "-s", "--format=%ct", CANDIDATE))
    versions = (
        "from importlib.metadata import version; import sys; "
        "print(*[version(name) for name in sys.argv[1:]], sep=chr(10))"
    )
    expected = dict(pin.split("==") for pin in wheels)
    actual = output([sys.executable, "-B", "-c", versions, *expected],
                    cwd=work, env=build_env).decode().splitlines()
    require(actual == list(expected.values()), "build dependency versions")
    # Isolated rehearsal of these exact Git inputs. The builder still checks authored rights.
    seal = """
from pathlib import Path
import sys
from inferrsi.knowledge.atomic_build import build_generation

package, release, frozen, intake_rev, intake = sys.argv[1:]
package = Path(package)
print(build_generation(package / 'knowledge', package / '_atomic',
                       source_roots={release: Path(frozen), intake_rev: Path(intake)},
                       permits=lambda _pin, action: action in {'read', 'retain', 'redistribute'}))
"""
    generation = output([sys.executable, "-B", "-c", seal, stage_src / "inferrsi",
                         RELEASE, frozen, INTAKE, intake], cwd=work,
                        env=dict(build_env, PYTHONPATH=os.pathsep.join(map(str, (stage_src, deps)))))
    require(generation.decode().strip() == GENERATION, "locally rebuilt knowledge generation")
    verify_manifest((stage_src / PACKAGE / MANIFEST).read_bytes())
    print("Matched frozen generation and manifest", flush=True)
    dist.mkdir()
    extracted = work / "e"
    for kind, cwd in [("sdist", stage), ("wheel", extracted)]:
        step = f"from setuptools import build_meta; import sys; build_meta.build_{kind}(sys.argv[1])"
        with (work / f"{kind}.log").open("wb") as log:
            run([sys.executable, "-B", "-c", step, dist], cwd=cwd, env=build_env,
                stdout=log, stderr=subprocess.STDOUT)
        if kind == "sdist":
            with tarfile.open(dist / "inferrsi-0.3.5.tar.gz") as source:
                source.extractall(path=work / "x", filter="data")
            # Keep the working path short for setuptools' nested staging paths on Windows.
            (work / "x/inferrsi-0.3.5").rename(extracted)
    [wheel] = dist.glob("*.whl")
    return wheel, selected


def verify_manifest(data):
    require(sha256(data).hexdigest() == MANIFEST_SHA, "generation manifest SHA-256")
    manifest = json.loads(data)
    require(manifest["generation"] == GENERATION, "installed generation")


def replay(wheel, work, env, *, author_wheel, runtime_wheel):
    wheel_sha = sha256(wheel.read_bytes()).hexdigest()
    if author_wheel:
        require(wheel_sha == AUTHOR_WHEEL_SHA, "provided wheel SHA-256 differs from author wheel")
    with ZipFile(wheel) as package:
        verify_manifest(package.read(PACKAGE + MANIFEST))
        require(not any(name.startswith(LEGACY.removeprefix("src/") + "/")
                        for name in package.namelist()), "legacy tree embedded in the wheel")
    venv, outside = work / "v", work / "outside"
    outside.mkdir()
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    launcher = scripts / ("inferrsi.exe" if os.name == "nt" else "inferrsi")
    run([sys.executable, "-I", "-m", "venv", "--without-pip", venv], cwd=outside, env=env)
    selected = install_locked(outside, "runtime", env, {
        RUNTIME_DEP: runtime_wheel, "inferrsi": (wheel, wheel_sha),
    }, python=python)
    package = Path(output([python, "-I", "-c",
                           "from pathlib import Path; import inferrsi; "
                           "print(Path(inferrsi.__file__).parent)"], cwd=outside,
                          env=env).decode().strip()).resolve()
    require(package.is_relative_to(venv), "runtime package is outside fresh environment")
    atomic = package / "_atomic"
    verify_manifest((atomic / MANIFEST).read_bytes())
    run([python, "-I", "-c", "from inferrsi.knowledge.atomic_generation import InstalledGeneration;"
         "from pathlib import Path; import sys; "
         "InstalledGeneration(Path(sys.argv[1]), expected=sys.argv[2])", atomic, GENERATION],
        cwd=outside, env=env)
    skills = atomic / "skills"
    results = {}
    expected = json.loads((HERE / "expected-replay.json").read_bytes())
    cli_env = dict(env, INFERRSI_KNOWLEDGE_GENERATION=GENERATION)

    def call(*argv):
        result = run([launcher, "skills", "--root", skills, *argv], cwd=outside,
                     env=cli_env, capture_output=True, timeout=60)
        require(not result.stderr, f"unexpected stderr for {argv}: {result.stderr!r}")
        return json.loads(result.stdout)

    for task, reference in expected.items():
        entry = call("enter", task)
        require(entry["name"] == task, f"entry name for {task}")
        instructions_sha = sha256(entry["instructions"].encode()).hexdigest()
        resource = call("resource", ROUTER, reference["card_path"])
        card = skills / ROUTER / reference["card_path"]
        require(Path(resource["path"]).samefile(card), f"installed resource for {task}")
        body = card.read_bytes()
        observed = dict(card_path=reference["card_path"], card_bytes=len(body),
                        card_sha256=sha256(body).hexdigest(), instructions_sha256=instructions_sha)
        require(observed == reference, f"{task}: {observed}")
        results[task] = observed
        print(task + " entry and card matched", flush=True)
    return dict(candidate=CANDIDATE, code_tree=TREES[CANDIDATE], generation=GENERATION,
                manifest_sha256=MANIFEST_SHA, wheel_sha256=wheel_sha,
                author_wheel_sha256_match=wheel_sha == AUTHOR_WHEEL_SHA,
                scope="local_reproducibility", per_pin_publication_permissions_verified=False,
                public_cli_calls=2 * len(results), tasks=results,
                runtime_wheels=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh directory outside the repository")
    parser.add_argument("--repo", type=Path, default=HERE.parents[2])
    parser.add_argument("--wheel", type=Path, help="optional authorized author-wheel copy")
    parser.add_argument("--wheelhouse", type=Path, required=True, help="directory of hash-locked wheels")
    args = parser.parse_args()
    require(sys.version_info >= (3, 12), "Python 3.12 or later is required")
    for field in ("output", "repo", "wheel", "wheelhouse"):
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.resolve())
    repo_root = Path(git(args.repo, "rev-parse", "--show-toplevel")).resolve()
    require(not args.output.is_relative_to(repo_root), "use a scratch directory outside the checkout")
    args.output.mkdir()
    scratch = args.output / "tmp"
    scratch.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("PYTHON", "INFERRSI_", "SETUPTOOLS_SCM_", "PIP_"))}
    env.update(PYTHONUTF8="1", TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch),
               PIP_CONFIG_FILE=os.devnull)
    lock_bytes = WHEELHOUSE_LOCK.read_bytes()
    wheels = {pin: (args.wheelhouse / name, checksum)
              for pin, (name, checksum) in json.loads(lock_bytes).items()}
    wheel, build_wheels = (args.wheel, {}) if args.wheel else rebuild(repo_root, args.output, env, wheels)
    result = replay(wheel, args.output, env, author_wheel=args.wheel is not None,
                    runtime_wheel=wheels[RUNTIME_DEP])
    result["input"] = "author_wheel" if args.wheel else "independent_rebuild"
    result["environment"] = {
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "pip": version("pip"), "platform": platform.platform(), "architecture": platform.machine(),
    }
    result["wheelhouse_lock_sha256"] = sha256(lock_bytes).hexdigest()
    result["build_wheels"] = build_wheels
    (args.output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Local reproducibility: {result['public_cli_calls']} public CLI calls matched; "
          f"{args.output / 'receipt.json'}")


if __name__ == "__main__":
    main()
