"""Run the pinned HTTP and independent image accuracy CI on an allocated Ascend A2."""

import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from optimization import (
    CI_FILES,
    FILES,
    SPEC,
    evaluate,
    inspect_ci,
    parser,
    read_patch,
    rejection,
    sha,
    validate_arguments,
)


def checkout(repo, engine, patch):
    # Trust only the pinned Git objects. Never run a test from the editable agent tree.
    subprocess.run(["git", "clone", "-q", "--no-local", "--no-checkout", "--", repo, engine],
                   check=True)

    def git(*args, data=None):
        return subprocess.check_output(["git", *args], cwd=engine, input=data)

    git("checkout", "--quiet", "--detach", SPEC["revision"])
    if patch:
        git("apply", "--index", "--whitespace=nowarn", "-", data=patch)
        names = git("diff", "--cached", "--no-renames", "--name-only", "-z").split(b"\0")[:-1]
        if not names or any(not name.startswith(SPEC["scope"].encode()) for name in names):
            raise ValueError("Only engine changes are permitted")
        if any((engine / os.fsdecode(name)).is_symlink() for name in names):
            raise ValueError("Symlinks are not permitted")
    return git("write-tree")


def verify_model(model):
    for name, expected in SPEC["model_sha256"].items():
        h = hashlib.sha256()
        with (model / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f"Model digest mismatch for {name}")


def adapt_910b4(engine):
    """Adapt only placement in the isolated pinned suite, never the candidate patch."""
    suite = engine / Path(SPEC["entrypoint"]).parent
    edits = {
        "http_server.py": [
            ('    source = {"checkout":', '    cmd.append("--enable-cpu-offload")\n'
             '    source = {"checkout":'),
        ],
        "run_reference.py": [
            ('local_files_only=True).to("npu")', 'local_files_only=True)'),
            ('device = pipe.text_encoder.device', 'device = torch.device("npu:0")'),
            ('    with real_rope_on_npu(pipe.transformer):',
             '    pipe.enable_model_cpu_offload(device="npu", gpu_id=0)\n'
             '    metadata["cpu_offload"] = True\n'
             '    with real_rope_on_npu(pipe.transformer):'),
        ],
    }
    for name, replacements in edits.items():
        path = suite / name
        source = path.read_text(encoding="utf-8")
        for old, new in replacements:
            if source.count(old) != 1:
                raise ValueError(f"Unexpected pinned suite layout in {name}")
            source = source.replace(old, new)
        path.write_text(source, encoding="utf-8")


def measure(repo, model, output, patch, *, cpu_offload=False):
    verify_model(model)
    with tempfile.TemporaryDirectory(prefix="q21-") as folder:
        engine = Path(folder) / "engine"
        tree = checkout(repo, engine, patch)
        status = subprocess.check_output(["git", "status", "--short"], cwd=engine).decode().strip()
        if bool(patch) != bool(status):
            raise ValueError("Unexpected checkout changes")
        if cpu_offload:
            adapt_910b4(engine)
            status = subprocess.check_output(
                ["git", "status", "--short"], cwd=engine, text=True).strip()
        harness = subprocess.check_output(["git", "diff", "--binary"], cwd=engine)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("PYTEST_ADDOPTS", None)
        proc = subprocess.run(["bash", SPEC["entrypoint"], model, output], cwd=engine, env=env)
        if subprocess.check_output(["git", "write-tree"], cwd=engine) != tree:
            raise ValueError("Index changed during measurement")
        if subprocess.check_output(["git", "diff", "--binary"], cwd=engine) != harness:
            raise ValueError("Unstaged changes during measurement")
        if all((output / f).is_file() for f in CI_FILES):
            receipt = {"checkout": str(engine), "tree": tree.decode().strip(), "status": status,
                       "patch_sha256": hashlib.sha256(patch).hexdigest(),
                       "files": {name: sha(output / name) for name in CI_FILES}}
            (output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        return proc


def run(args):
    output = args.output_dir.resolve()
    repo, model = args.repo.resolve(strict=True), args.model.resolve(strict=True)
    if args.candidate is None:
        measure(repo, model, output, b"", cpu_offload=args.cpu_offload).check_returncode()
        baseline = inspect_ci(output, baseline=True, cpu_offload=args.cpu_offload)
        print(json.dumps(baseline), flush=True)
        return
    settings = validate_arguments(["--repo", str(repo), "--model", str(model),
                                   "--reference", str(args.reference),
                                   *(["--cpu-offload"] if args.cpu_offload else [])])
    output.mkdir(parents=True)
    try:
        patch = read_patch(args.candidate)
    except ValueError as error:
        result = rejection(args.candidate, "invalid_patch_encoding")
        (output / "result.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
        print(error, file=sys.stderr)
        raise SystemExit(2) from None
    for name in FILES:
        target = output / "baseline" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.reference / name, target)
    (output / "engine.patch").write_bytes(patch)
    proc = measure(repo, model, output / "ci", patch, cpu_offload=args.cpu_offload)
    if proc.returncode == 1 and not (output / "ci/receipt.json").exists():
        # Standalone launches use the package. Managed trials replay the frozen code.
        helper = Path(__file__).with_name("candidate_errors.py")
        if helper.is_file():
            startup_failure = runpy.run_path(str(helper))["startup_failure"]
        else:
            from inferrsi.benchmark.candidate_errors import startup_failure

        failure = startup_failure(output, patch, SPEC["scope"], (
            "ci/performance/server.log", "ci/accuracy/native/server.log",
        ))
        if failure:
            (output / "result.json").write_text(json.dumps(failure), encoding="utf-8")
            print(failure["diagnostic"], file=sys.stderr)
            raise SystemExit(3)
        raise RuntimeError("Candidate CI failed before producing a receipt. Inspect server logs.")
    result = evaluate(output, args.candidate, settings)
    # pytest exits 1 on a measured image-quality rejection. Other failures are not scores.
    if proc.returncode != (0 if result["quality_passed"] else 1):
        raise ValueError("Unexpected CI exit code")
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    cli = parser(require_reference=False)
    cli.description = __doc__
    cli.add_argument("--candidate", type=Path, help="Encoded cumulative patch with --reference")
    cli.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args()
    if bool(args.candidate) != bool(args.reference):
        cli.error("Supply both --candidate and --reference, or omit both for a clean baseline")
    run(args)
