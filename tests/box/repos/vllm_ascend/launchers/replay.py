"""Replay the Box Ascend device cases from a committed InferRSI checkout."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

from container import bind, command, create_args, lock_cards, run_container
from results import audit, check_case

SCRIPTS = Path(__file__).resolve().parents[1]
REPO = SCRIPTS.parents[3]
CONTAINER_REPOS = "/work/tests/box/repos"
CONTAINER_SCRIPTS = f"{CONTAINER_REPOS}/vllm_ascend"
ASCEND = "/vllm-workspace/vllm-ascend"
IMAGE = (
    "quay.io/ascend/vllm-ascend@sha256:"
    "e26453a9d1f56373e0450267f73fc62fd2231d0ecaf8b897c9072ed242b698ce"
)
QWEN_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
QWEN_FILES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
COLD = ("cold-parent", "cold-candidate")
STANDARD = ("hot", *COLD)
CASES = {
    "legacy": (
        *STANDARD,
        "zero-witness",
        "config-variety",
        "graph-refusal",
        "fault-recovery",
        "activation-before",
        "activation-partial",
    ),
    "native-single": STANDARD,
    "native-tp4": STANDARD,
    "aclgraph": (*STANDARD, "resource"),
    "triton-eager": STANDARD,
    "triton-full": STANDARD,
}
SINGLE = {"legacy", "native-single"}
MODEL_RUNNER = "worker/v2/model_runner.py"
CANDIDATE_FILES = {
    "legacy": (("sample_visible.py", MODEL_RUNNER),),
    "native-single": (("candidate.py", MODEL_RUNNER),),
    "native-tp4": (
        ("candidate-worker.py", MODEL_RUNNER),
        ("candidate-core.py", "patch/platform/patch_balance_schedule.py"),
    ),
    "aclgraph": (("candidate-graph.py", "models/hy_v4_flash/vl_model.py"),),
    "triton-eager": (("candidate-graph.py", "models/hy_v4_flash/ihc.py"),),
    "triton-full": (("candidate-graph.py", "models/hy_v4_flash/ihc.py"),),
}
VALIDATORS = {
    "native-single": "verify.py",
    "native-tp4": "verify_tp4.py",
    "aclgraph": "verify_aclgraph.py",
    "triton-eager": "verify_triton.py",
    "triton-full": "verify_triton.py",
}
FIXTURES = {
    ("native-tp4", "hot"): ("tp4", {"BOX_TEST_RANK_STALL": "1"}),
    ("aclgraph", "hot"): ("aclgraph", {"BOX_TEST_GRAPH_FAULT": "1"}),
    ("aclgraph", "resource"): ("aclgraph_resource", {"BOX_TEST_RESOURCE": "1"}),
    ("triton-eager", "hot"): (
        "triton",
        {
            "BOX_TEST_GRAPH_FAULT": "1",
            "BOX_TEST_TRITON_TRACE": "1",
            "BOX_TEST_RESOURCE": "1",
            "BOX_TEST_EP_PROBE": "1",
        },
    ),
    ("triton-full", "hot"): (
        "triton",
        {
            "BOX_TEST_GRAPH_FAULT": "1",
            "BOX_TEST_TRITON_TRACE": "1",
            "BOX_TEST_RESOURCE": "1",
        },
    ),
}


def legacy_command(arm, lease, manifest_sha):
    mode = arm.removeprefix("activation-") if arm.startswith("activation-") else None
    script = f"{CONTAINER_REPOS}/run_ascend_eager.py"
    if mode:
        script = f"{CONTAINER_SCRIPTS}/fixtures/legacy/run_activation_fault.py"
    legacy_arm = "fault-recovery" if mode else "cold" if arm in COLD else arm
    args = [
        script,
        "--arm",
        legacy_arm,
        "--output",
        "/result/output",
        "--model",
        "/model",
        "--vllm-root",
        "/vllm-workspace/vllm",
        "--ascend-root",
        ASCEND,
        "--version",
        "vllm",
        "0.1.dev1+g478dc119f.empty",
        "--version",
        "vllm-ascend",
        "0.1.dev21+gd4501f307",
        "--version",
        "torch",
        "2.10.0+cpu",
        "--version",
        "torch-npu",
        "2.10.0.post7",
        "--lease",
        lease,
        "--timeout",
        "240",
        "--max-tokens",
        "8",
        "--input-attestation",
        "/input/manifest.json",
        "--attestation-sha256",
        manifest_sha,
        "--owner-proof",
        f"/input/{arm}-owner.json",
    ]
    if arm != "hot":
        args.extend(("--reference", "/reference/evidence.json"))
    if arm in COLD:
        args.extend(("--candidate", arm.removeprefix("cold-")))
    return args


def build_arm(suite, arm, cards, workspace, stage, model, spec):
    args = create_args(cards, workspace, model, stage)
    hot = stage.parent / "hot" / "output"
    if arm in COLD or (suite == "legacy" and arm != "hot"):
        args += bind(hot, "/reference")
    if arm == "cold-candidate":
        for source, destination in CANDIDATE_FILES[suite]:
            args += bind(hot / source, f"{ASCEND}/vllm_ascend/{destination}")

    # The image uses an editable engine install, and the replay directory has the same name.
    python_paths = ["/work/src", ASCEND, CONTAINER_REPOS, f"{CONTAINER_SCRIPTS}/fixtures/common"]
    env = {
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, range(len(cards)))),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_HOST_IP": "127.0.0.1",
        "VLLM_SERVER_DEV_MODE": "0",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    before_start = None
    if suite == "legacy":
        inputs = stage.parents[1] / "input"
        args += bind(inputs, "/input")
        validator = legacy_command(arm, spec["lease"], spec["model_attestation_sha256"])
        seconds = 750
        if arm.startswith("activation-"):
            python_paths.insert(0, f"{CONTAINER_SCRIPTS}/fixtures/legacy")
            env["INFERRSI_ACTIVATION_FIXTURE_MODE"] = arm.removeprefix("activation-")

        def before_start(cid):
            command(
                sys.executable,
                str(SCRIPTS.parent / "ascend_eager_attestation.py"),
                "--container",
                cid,
                "--model-mount",
                "/model",
                "--input-attestation",
                str(inputs / "manifest.json"),
                "--attestation-sha256",
                spec["model_attestation_sha256"],
                "--output",
                str(inputs / f"{arm}-owner.json"),
            )
    else:
        env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        if (suite, arm) in FIXTURES:
            fixture, settings = FIXTURES[suite, arm]
            python_paths.insert(0, f"{CONTAINER_SCRIPTS}/fixtures/{fixture}")
            env.update(settings)
        single = suite == "native-single"
        seconds = 1000 if single else 2400
        validator = [
            f"{CONTAINER_SCRIPTS}/{VALIDATORS[suite]}",
            arm,
            "--model",
            "/model",
            "--output",
            "/result/output",
            "--lease",
            spec["lease"],
            "--deadline",
            "240" if single else "900",
        ]
        if suite.startswith("triton-"):
            validator.extend(("--profile", suite.removeprefix("triton-")))
    env["PYTHONPATH"] = ":".join(python_paths)
    for name, value in env.items():
        args.extend(("-e", f"{name}={value}"))
    return (
        args + [spec["image"], "timeout", "-k", "20s", f"{seconds}s", "python", "-u", *validator],
        seconds,
        before_start,
    )


def attest(model, single, image_id):
    if single:
        files = {}
        for name, expected in QWEN_FILES.items():
            digest = hashlib.sha256()
            with (model / name).open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
                size = stream.tell()
            if digest.hexdigest() != expected:
                raise RuntimeError(f"Qwen snapshot digest mismatch for {name}")
            files[name] = {"sha256": expected, "size": size}
        return (
            json.dumps(
                {
                    "image_id": image_id,
                    "oci_manifest": [IMAGE],
                    "model_revision": QWEN_REVISION,
                    "files": files,
                },
                sort_keys=True,
            )
            + "\n"
        )
    proof = json.loads(
        command(sys.executable, str(SCRIPTS / "attest_shard_extents.py"), str(model)).stdout
    )
    if proof["manifest_files"] != 148:
        raise RuntimeError("expected the complete 148-shard HY-Flash snapshot")
    # Temporary partial downloads are irrelevant if all indexed shard extents match.
    proof.pop("excluded_parts")
    return json.dumps(proof, sort_keys=True, indent=2) + "\n"


def prepare_suite(root, manifest, revision, image_id, cards, profile):
    inputs = root / "input"
    inputs.mkdir(parents=True, exist_ok=True)
    spec_path = root / "runspec.json"
    previous = json.loads(spec_path.read_text()) if spec_path.is_file() else {}
    spec = {
        "revision": revision,
        "profile": profile,
        "image": IMAGE,
        "image_id": image_id,
        "cards": cards,
        "model_attestation_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
        "lease": previous.get("lease") or f"box-ascend-{uuid.uuid4().hex}",
    }
    if previous and previous != spec:
        raise RuntimeError(f"{root} already holds evidence for different inputs")
    (inputs / "manifest.json").write_text(manifest)
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    return spec


def retain_legacy_fixtures(workspace, root):
    source = workspace / SCRIPTS.relative_to(REPO) / "fixtures" / "legacy"
    retained = root / "activation-fixture"
    retained.mkdir(exist_ok=True)
    for name in ("sitecustomize.py", "run_activation_fault.py"):
        data = (source / name).read_bytes()
        target = retained / name
        if not target.exists():
            target.write_bytes(data)
        elif target.read_bytes() != data:
            raise RuntimeError(f"retained activation fixture differs from the checkout: {name}")


def run_suite(args, suite, workspace, spec, model, npu_smi):
    root = args.output / suite
    cards = spec["cards"]
    selected = (args.arm,) if args.arm else CASES[suite]
    with lock_cards(cards, args.lock_prefix):
        if suite == "legacy":
            retain_legacy_fixtures(workspace, root)
        for arm in selected:
            stage = root / "results" / arm
            if stage.exists():
                if check_case(root, suite, arm)["verified"]:
                    print(f"{suite}/{arm}: retained verified evidence", flush=True)
                    continue
                raise RuntimeError(
                    f"prior incomplete evidence at {stage}. Move it aside before retrying"
                )
            needs_hot = arm in COLD or (suite == "legacy" and arm != "hot")
            if needs_hot and not check_case(root, suite, "hot")["verified"]:
                raise RuntimeError(f"{suite}/{arm} requires a verified hot arm in the same output")
            stage.mkdir(parents=True)
            (stage / "runspec.json").write_text(json.dumps({**spec, "arm": arm}, indent=2) + "\n")
            if needs_hot:
                reference = stage.parent / "hot" / "output" / "evidence.json"
                (stage / "hot-reference.sha256").write_text(
                    hashlib.sha256(reference.read_bytes()).hexdigest() + "\n"
                )
            container_args, deadline, before_start = build_arm(
                suite, arm, cards, workspace, stage, model, spec
            )
            print(f"{suite}/{arm}: starting on {cards}", flush=True)
            try:
                run_container(container_args, stage, cards, npu_smi, deadline, before_start)
            finally:
                audit(args.output, {suite: (arm,)}, filename=f"{suite}-latest-arm.json")
            if not check_case(root, suite, arm)["verified"]:
                raise RuntimeError(f"validator evidence failed audit for {suite}/{arm}")
            print(f"{suite}/{arm}: verified", flush=True)


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", choices=("all", *CASES), default="all")
    parser.add_argument(
        "--list", action="store_true", help="list cases without Docker or NPU access"
    )
    parser.add_argument(
        "--audit", action="store_true", help="audit existing evidence without starting a container"
    )
    parser.add_argument("--arm", help="run or audit one arm of one profile")
    parser.add_argument("--qwen-model", type=Path)
    parser.add_argument("--hy4-model", type=Path)
    parser.add_argument("--single-card", type=int)
    parser.add_argument("--tp-cards", type=int, nargs=4, metavar="CARD")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--lock-prefix",
        type=Path,
        default=Path(f"/tmp/inferrsi-ascend-replay-{os.getuid()}/card-"),
        help="common path prefix for device locks shared by cooperating launchers",
    )
    parser.add_argument("--direct-npu-smi", action="store_true", help="query npu-smi without sudo")
    args = parser.parse_args()
    if args.arm and (args.profile == "all" or args.arm not in CASES[args.profile]):
        parser.error("--arm needs a named profile and a matching arm (see --list)")
    if not args.list and args.output is None:
        parser.error("--output is required to run or audit")
    if not (args.list or args.audit):
        profiles = CASES if args.profile == "all" else (args.profile,)
        if set(profiles) & SINGLE and (
            args.qwen_model is None or args.single_card is None or args.single_card < 0
        ):
            parser.error("single-card profiles need --qwen-model and a nonnegative --single-card")
        if set(profiles) - SINGLE and (
            not args.hy4_model
            or not args.tp_cards
            or len(set(args.tp_cards)) != 4
            or min(args.tp_cards) < 0
        ):
            parser.error(
                "four-card profiles need --hy4-model and four distinct nonnegative --tp-cards"
            )
    return args


def main():
    args = get_args()
    selected = (
        CASES
        if args.profile == "all"
        else {
            args.profile: (args.arm,) if args.arm else CASES[args.profile],
        }
    )
    if args.list:
        for suite, arms in selected.items():
            for arm in arms:
                print(f"{suite}/{arm}")
        return 0
    args.output = args.output.resolve()
    filename = "evidence-index.json" if args.profile == "all" else f"{args.profile}-index.json"
    if args.arm:
        filename = f"{args.profile}-{args.arm}-index.json"
    if args.audit:
        return int(not audit(args.output, selected, filename=filename))
    revision = command("git", "-C", str(REPO), "rev-parse", "HEAD").stdout.strip()
    tracked = ("pyproject.toml", "src", "tests/box")
    diff = command("git", "-C", str(REPO), "diff", "--quiet", revision, "--", *tracked, check=False)
    untracked = command(
        "git", "-C", str(REPO), "ls-files", "--others", "--exclude-standard", "--", *tracked
    )
    if diff.returncode or untracked.stdout:
        raise RuntimeError("commit changes to the runtime and validators before replaying")
    image_id = command("docker", "image", "inspect", "-f", "{{.Id}}", IMAGE).stdout.strip()
    npu_smi = ("npu-smi",) if args.direct_npu_smi else ("sudo", "-n", "npu-smi")
    args.output.mkdir(parents=True, mode=0o700, exist_ok=True)
    manifests = {}
    with tempfile.TemporaryDirectory(prefix="inferrsi-ascend-replay-") as directory:
        workspace = Path(directory)
        # Docker may read these files as a different user. They come from the Git checkout.
        workspace.chmod(0o755)
        with subprocess.Popen(
            ("git", "-C", str(REPO), "archive", revision, "--", *tracked),
            stdout=subprocess.PIPE,
        ) as archive:
            with tarfile.open(fileobj=archive.stdout, mode="r|") as stream:
                stream.extractall(workspace, filter="data")
            if archive.wait():
                raise RuntimeError("git archive failed")
        try:
            for suite in selected:
                single = suite in SINGLE
                model = (args.qwen_model if single else args.hy4_model).resolve(strict=True)
                if (single, model) not in manifests:
                    manifests[single, model] = attest(model, single, image_id)
                cards = [args.single_card] if single else args.tp_cards
                spec = prepare_suite(
                    args.output / suite, manifests[single, model], revision, image_id, cards, suite
                )
                run_suite(args, suite, workspace, spec, model, npu_smi)
        finally:
            passed = audit(args.output, selected, filename=filename)
    return int(not passed)


def interrupted(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, file=sys.stderr)
        print(f"Ascend replay: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Ascend replay interrupted", file=sys.stderr)
        sys.exit(130)
