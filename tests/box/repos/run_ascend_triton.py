"""Calibrate and qualify the registered HY4 iHC binary under an owned Ascend lease."""

import argparse
import ast
import json
import os
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

from ascend_eager_attestation import load_inputs, require, verify_mounted_inputs

from inferrsi.box.group_protocol import CompoundPatch, ScopedPatch
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import MAX_MESSAGE_BYTES, decode, encode, fields, identifier, source_hash
from inferrsi.box.repos.vllm_ascend.aclgraph_group import validate_inventory
from inferrsi.box.repos.vllm_ascend.aclgraph_hot_qualification import (
    HOT_LAUNCH,
    RESOURCES,
    HotQualification,
)
from inferrsi.box.repos.vllm_ascend.aclgraph_profile import DEVICE
from inferrsi.box.repos.vllm_ascend.aclgraph_qualification import validate_qualification_options
from inferrsi.box.repos.vllm_ascend.group_adapter import AscendGroupLab
from inferrsi.box.repos.vllm_ascend.group_profile import (
    DISTRIBUTIONS,
    GroupProfile,
    matches_device_name,
)
from inferrsi.box.repos.vllm_ascend.triton_profile import (
    IHC_CALL,
    IHC_KERNEL,
    IHC_MODULE,
    IHC_PROMPT,
    IHC_SOURCE,
    POINTERS,
    TritonProfile,
    kernel_source,
    output_hash,
)
from inferrsi.box.repos.vllm_ascend.triton_runtime import NativeTriton, measure_triton_runtime
from inferrsi.harness.executor.local_process import supervised_service

MODES = ("eager", "aclgraph")
RANKS = tuple(f"worker-{rank}" for rank in range(8))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def parent_path(root):
    return root.joinpath(*IHC_MODULE.split(".")).with_suffix(".py")


def marker_candidate(parent, marker):
    """Preserve the native output and add the one registered device marker."""
    require(type(marker) is int and 0 < marker < 2**31, "marker is outside the i32 range")
    target = next(
        node
        for node in ast.parse(parent).body
        if isinstance(node, ast.FunctionDef) and node.name == IHC_KERNEL
    )
    output = target.args.args[len(POINTERS) - 1]
    require(output.arg == "output", "unexpected native iHC argument order")
    lines = parent.splitlines(keepends=True)
    line = lines[output.end_lineno - 1].encode("utf-8")
    pos = output.end_col_offset
    lines[output.end_lineno - 1] = (line[:pos] + b", marker" + line[pos:]).decode("utf-8")
    indent = " " * target.body[-1].col_offset
    lines.insert(
        target.end_lineno,
        f"{indent}if token == 0 and channel == 0 and tl.program_id(2) == 0:\n"
        f"{indent}    tl.store(marker, {marker})\n",
    )
    candidate = "".join(lines)
    kernel_source(parent, candidate, marker)
    return candidate


def token_counts(tokens):
    require(
        isinstance(tokens, list)
        and 1 in tokens
        and all(type(token) is int and token > 0 for token in tokens)
        and len(set(tokens)) == len(tokens),
        "calibration needs distinct positive token extents including single-token decode",
    )
    return tuple(tokens)


def measured_binaries(runtime, jit, tokens, cache, *, candidate):
    row = runtime.caches(jit, initialize=True)
    kernels, keys, *_ = row
    marker = runtime.empty_marker() if candidate else None
    results = {}
    with runtime.compilation_cache(cache):
        for count in tokens:
            _, args, grid = runtime.arguments(*runtime.example(count), marker)
            binding = runtime.binding(jit, row, args, candidate=candidate)
            selector = binding[0]
            if selector in results:
                continue
            compiled = kernels.get(keys.get(selector)) or runtime.warmup(jit, grid, args)
            require(
                compiled is not None and kernels.get(keys.get(selector)) is compiled,
                "calibration specialization did not enter the native cache",
            )
            runtime.verify_disk_binary(compiled)
            binary = runtime.binary(jit, compiled, binding)
            binary.validate()
            results[selector] = binary
    return [asdict(binary) for binary in results.values()]


def calibration_device(torch, index):
    device = torch.device(f"npu:{index}")
    torch.npu.set_device(device)
    torch.empty(1, device=device)
    observed = torch.npu.get_device_name(device)
    require(
        matches_device_name(observed, DEVICE, hy4=True),
        "calibration requires an enrolled Ascend950DT device",
    )
    return device, observed


def calibrate(args):
    """Collect live binder and compiler identities without serving the model."""
    identifier(args.lease)
    tokens = token_counts(args.tokens)
    require(args.device >= 0, "provide a mapped logical NPU index")
    source_file = parent_path(args.ascend_root)
    source = source_file.read_bytes().decode("utf-8")
    require(source_hash(source) == IHC_SOURCE, "native iHC parent source differs from its pin")
    candidate = marker_candidate(source, args.marker)
    args.output.mkdir(mode=0o700, parents=True)
    (args.output / "candidate.py").write_bytes(candidate.encode("utf-8"))
    with TemporaryDirectory(prefix="box-ihc-calibration-") as directory:
        temporary = Path(directory)
        os.environ["TRITON_CACHE_DIR"] = str(temporary / "runtime")
        import torch
        import torch_npu  # noqa: F401 - registers the NPU backend
        from vllm_ascend.models.hy_v4_flash import ihc

        require(
            Path(ihc.__file__).resolve() == source_file.resolve(),
            "calibration imported iHC outside its pinned source tree",
        )
        device, device_name = calibration_device(torch, args.device)
        worker = SimpleNamespace(
            device=device, synchronize_device=lambda: torch.npu.synchronize(device)
        )
        actual = measure_triton_runtime()
        runtime = NativeTriton(worker, SimpleNamespace(runtime=actual, token_counts=tokens))
        _, private_jit = runtime.clone(
            temporary / "ihc.py",
            kernel_source(source, candidate, args.marker),
            "_inferrsi_ihc_calibration",
        )
        records = {}
        for name, text, marker, jit in (
            ("parent", source, 0, getattr(ihc, IHC_KERNEL)),
            ("candidate", candidate, args.marker, private_jit),
        ):
            records[name] = {
                "source_sha256": source_hash(text),
                "marker": marker,
                "binaries": measured_binaries(
                    runtime, jit, tokens, temporary / name, candidate=bool(marker)
                ),
            }
        runtime.synchronize()
        write_json(
            args.output / "calibration.json",
            {
                "scope": "native_binder_and_compiler_preflight",
                "lease_id": args.lease,
                "device_index": args.device,
                "device_name": device_name,
                "runtime": asdict(actual),
                "versions": {dist: version(dist) for dist in sorted(DISTRIBUTIONS)},
                "token_counts": tokens,
                **records,
            },
        )


def load_plan(path, digest):
    with path.open("rb") as stream:
        raw = stream.read(MAX_MESSAGE_BYTES + 1)
    require(sha256(raw).hexdigest() == digest, "qualification plan digest differs")
    plan = fields(
        decode(raw),
        {
            "schema_version",
            "lease_id",
            "attestation_sha256",
            "versions",
            "engine_options",
            "sources",
            "triton",
            "cycles",
            "prompt",
        },
    )
    identifier(plan["lease_id"])
    require(plan["prompt"] == IHC_PROMPT, "qualification needs the fixed iHC request")
    require(
        type(plan["cycles"]) is int and plan["cycles"] >= 2,
        "qualification needs at least two complete install and undo cycles",
    )
    fields(plan["sources"], set(MODES))
    versions = fields(plan["versions"], DISTRIBUTIONS)
    require(
        all(isinstance(value, str) and value for value in versions.values()),
        "qualification requires exact installed versions",
    )
    fields(plan["triton"], set(TritonProfile.__dataclass_fields__) - {"mode", "references"})
    require(
        len(token_counts(plan["triton"]["token_counts"])) > 1,
        "iHC qualification needs the frozen eager prefill and decode extents",
    )
    validate_qualification_options(plan["engine_options"])
    return plan


def group_profiles(args, plan, inputs, candidate):
    verified_image_ids = {
        inputs["image_id"].removeprefix("sha256:"),
        *(item.rsplit("@sha256:", 1)[-1] for item in inputs["oci_manifest"]),
    }
    model = inputs["model_revision"].removeprefix("sha256:")
    parent = parent_path(args.ascend_root).read_bytes().decode("utf-8")
    profiles = {}
    for mode in MODES:
        triton = TritonProfile.parse({**plan["triton"], "mode": mode, "references": []})
        require(
            triton.image_sha256 in verified_image_ids and triton.model_sha256 == model,
            "Triton enrollment does not identify the attested image and model",
        )
        require(len(triton.candidates) == 1, "qualification enrolls one reviewed iHC candidate")
        require(
            source_hash(parent) == triton.parent.source_sha256,
            "loaded iHC parent does not match frozen source pin",
        )
        artifact = triton.cold_artifact(candidate)
        kernel_source(parent, candidate, artifact.marker)
        profile = GroupProfile(
            str(args.model),
            str(args.vllm_root),
            str(args.ascend_root),
            plan["versions"],
            DEVICE,
            8,
            True,
            plan["engine_options"],
            aclgraph=mode == "aclgraph",
            triton=triton,
        )
        profile.validate()
        require(profile.expected_sources() == plan["sources"][mode], "owned source pins differ")
        profiles[mode] = profile
    return profiles


def owned_lab(args, plan, profile, arm, *, cold=False, source=None):
    mode = profile.triton.mode

    def launch(argv, attempt):
        environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        environment.pop(HOT_LAUNCH, None)
        if not cold and profile.aclgraph:
            selection = HotQualification(RESOURCES, plan["lease_id"], args.plan_sha256)
            environment[HOT_LAUNCH] = encode(
                {"schema_version": 1, "parent": os.getpid(), "selection": asdict(selection)}
            ).decode("ascii")
        return supervised_service(
            argv,
            args.output,
            environment,
            args.output / f"owner-{mode}-{arm}-{attempt}",
            {"kind": "box_hy4_ihc_qualification", "mode": mode, "arm": arm},
        )

    return AscendGroupLab(profile, plan["lease_id"], launch, cold=cold, cold_source=source)


def clean_lab(lab, box, args, record):
    record["startup"] = lab.startup
    try:
        clean = box.close() if box is not None else lab.cleanup(monotonic() + args.timeout)
    finally:
        record["cleanup"] = lab.cleanup_proof
    require(
        clean
        and lab.cleanup_proof is not None
        and lab.cleanup_proof["domain_empty"] is True
        and (
            lab.startup is None
            or lab.startup["process_group_id"] == lab.cleanup_proof["process_group_id"]
        ),
        "iHC qualification lacks matching process cleanup",
    )


def receipt_rows(reply):
    rows = reply["details"]["participants"]
    require(set(rows) == {"core", *RANKS}, "iHC request proof does not cover all eight ranks")
    return {key: rows[key] for key in RANKS}


def check_result(reply, plan, mode, artifact, reference, instances=None):
    identity = reply["identity"]
    output = reply["details"]["output"]
    require(
        reply["code"] == "ok"
        and identity["lease_id"] == plan["lease_id"]
        and identity["participant"] == f"ascend-hy4-ihc-{mode}"
        and output_hash(output) == reference.output_sha256
        and len(output["token_ids"]) == (2 if mode == "aclgraph" else 4)
        and all(
            row["triton"]["source_sha256"] == artifact.source_sha256
            and row["triton"]["marker"] == artifact.marker
            for row in receipt_rows(reply).values()
        ),
        "iHC request differed from its selected binary or independent native output",
    )
    if instances is not None:
        require(identity["instance_id"] not in instances, "iHC launch reused an owned instance")
        instances.add(identity["instance_id"])


def cold_reference(args, plan, profile, record, arm, artifact, instances, source=None):
    lab = owned_lab(args, plan, profile, arm, cold=True, source=source)
    try:
        reference, result = lab.cold_reference(timeout=args.timeout)
        record.update(reference=asdict(reference), request=result)
        check_result(result, plan, profile.triton.mode, artifact, reference, instances)
        require(
            reference.instance_id == result["identity"]["instance_id"]
            and reference.profile_sha256 == profile.triton.reference_key(artifact),
            "cold iHC reference does not bind its native profile and instance",
        )
        return reference
    finally:
        clean_lab(lab, None, args, record)


def transitions(mode, before, result, after, graph_history):
    require(
        result["code"] == "ok" and result["identity"] == after["identity"],
        "iHC binding transition did not settle the checked activation",
    )
    name = "aclgraph_probe" if mode == "aclgraph" else "triton_probe"
    before_rows, after_rows = receipt_rows(before), receipt_rows(after)
    for rank, key in enumerate(RANKS):
        previous, current = before_rows[key], after_rows[key]
        probe = result["details"]["apply"][key]["details"][name]
        require(
            probe["triton"]["generation_id"] == current["triton"]["generation_id"]
            and probe["triton"]["source_sha256"] == current["triton"]["source_sha256"]
            and probe["triton"]["marker"] == current["triton"]["marker"],
            "iHC transition probe did not prove the settled executable",
        )
        if mode == "aclgraph":
            prior = validate_inventory(previous["graph"])
            graph = validate_inventory(current["graph"])
            release = probe["release"]
            pool, graph_id = tuple(graph["pool"]), graph["graph_id"]
            pools, graphs = graph_history[key]
            require(
                validate_inventory(probe["graph"]) == graph
                and graph["generation"] == prior["generation"] + 1
                and pool not in pools
                and graph_id not in graphs
                and validate_inventory(release["retired_graph"]) == prior
                and release["remaining_graphs"] == 0
                and release["reserved_pool"] == graph["pool"]
                and release["resources"]["device_index"]
                == current["resources"]["device_index"]
                == rank,
                "iHC rank did not prove release, fresh graph replay, and resource ownership",
            )
            pools.add(pool)
            graphs.add(graph_id)


def generation_ids(receipt):
    return {key: row["triton"]["generation_id"] for key, row in receipt_rows(receipt).items()}


def hot_cycles(args, plan, profile, candidate, record, instances):
    triton = profile.triton
    parent, artifact = triton.parent, triton.candidates[0]
    lab = owned_lab(args, plan, profile, "hot")
    box = None
    checks, mutations = record["checks"], record["mutations"]
    try:
        box = lab.box(timeout=args.timeout)

        def observe(label, expected, new=False):
            view = box.source(IHC_MODULE)
            require(
                view["code"] == "ok" and view["details"]["source_hash"] == expected.source_sha256,
                "live iHC source differs from the frozen artifact",
            )
            reply = checks[label] = box.check("generate", {"prompt": IHC_PROMPT})
            require(box.accept_evidence(reply), "iHC request was rejected by its native controller")
            check_result(
                reply,
                plan,
                triton.mode,
                expected,
                triton.reference_for(expected),
                instances if new else None,
            )
            return reply

        baseline = observe("parent", parent, new=True)
        graph_history = {}
        if profile.aclgraph:
            graph_history = {
                key: ({tuple(row["graph"]["pool"])}, {row["graph"]["graph_id"]})
                for key, row in receipt_rows(baseline).items()
            }
        restored = baseline
        parent_ids = generation_ids(baseline)
        seen = {key: {generation} for key, generation in parent_ids.items()}
        for cycle in range(1, plan["cycles"] + 1):
            tag = f"cycle-{cycle}"
            identity = box.identity
            patch = PatchSpec(
                tag,
                IHC_MODULE,
                identity.instance_id,
                identity.generation,
                parent.source_sha256,
                (IHC_CALL, IHC_KERNEL),
                candidate,
                parent.revision,
                artifact.revision,
            )
            installed = mutations[f"{tag}-install"] = box.install(
                CompoundPatch((ScopedPatch("worker", patch),))
            )
            require(installed["code"] == "ok", "iHC candidate installation did not commit")
            active = observe(f"{tag}-candidate", artifact)
            transitions(triton.mode, restored, installed, active, graph_history)
            require(not box.accept_evidence(restored), "old iHC evidence survived installation")
            for key, generation in generation_ids(active).items():
                require(generation not in seen[key], "iHC install reused a retired JIT generation")
                seen[key].add(generation)

            undo = mutations[f"{tag}-undo"] = box.uninstall(tag)
            require(undo["code"] == "ok", "iHC candidate uninstall did not commit")
            restored = observe(f"{tag}-parent", parent)
            transitions(triton.mode, active, undo, restored, graph_history)
            require(
                generation_ids(restored) == parent_ids
                and not box.accept_evidence(active)
                and baseline["identity"]["instance_id"] == box.identity.instance_id,
                "iHC uninstall did not recover the original resident generation",
            )
    finally:
        clean_lab(lab, box, args, record)


def run_qualification(args, plan, profiles, candidate, evidence):
    instances = set()
    for mode, profile in profiles.items():
        triton = profile.triton
        attempts = evidence["modes"][mode] = {"status": "started"}
        try:
            artifact = triton.candidates[0]
            parent = cold_reference(
                args,
                plan,
                profile,
                attempts.setdefault("cold-parent", {}),
                "parent",
                triton.parent,
                instances,
            )
            reference = cold_reference(
                args,
                plan,
                profile,
                attempts.setdefault("cold-candidate", {}),
                "candidate",
                artifact,
                instances,
                candidate,
            )
            require(
                reference.output_sha256 == parent.output_sha256,
                "marked iHC candidate changed the fixed native output",
            )
            hot = replace(profile, triton=replace(triton, references=(parent, reference)))
            hot_record = attempts["hot"] = {"checks": {}, "mutations": {}}
            hot_cycles(args, plan, hot, candidate, hot_record, instances)
            attempts["status"] = "completed"
        except BaseException:
            attempts["status"] = "failed"
            raise


def qualify(args):
    require(isfinite(args.timeout) and args.timeout > 0, "timeout must be finite and positive")
    for name in ("model", "vllm_root", "ascend_root", "output"):
        setattr(args, name, getattr(args, name).resolve())
    plan = load_plan(args.plan, args.plan_sha256)
    inputs = load_inputs(args.input_attestation, plan["attestation_sha256"], sharded=True)
    owner = verify_mounted_inputs(inputs, args.owner_proof, args.model, sharded=True)
    candidate = args.candidate.read_bytes().decode("utf-8")
    profiles = group_profiles(args, plan, inputs, candidate)
    args.output.mkdir(mode=0o700, parents=True)
    evidence = {
        "plan_sha256": args.plan_sha256,
        "lease_id": plan["lease_id"],
        "container": owner,
        "inputs": inputs,
        "verdict": "INCONCLUSIVE",
        "modes": {},
    }
    try:
        run_qualification(args, plan, profiles, candidate, evidence)
    finally:
        write_json(args.output / "evidence.json", evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    calibration = commands.add_parser("calibrate", help="observe native compiler identities")
    calibration.add_argument("--ascend-root", type=Path, required=True)
    calibration.add_argument("--lease", required=True)
    calibration.add_argument("--device", type=int, required=True)
    calibration.add_argument("--marker", type=int, required=True)
    calibration.add_argument("--tokens", type=int, action="append", required=True)
    calibration.add_argument("--output", type=Path, required=True)
    calibration.set_defaults(run=calibrate)
    qualification = commands.add_parser("qualify", help="run owned eager and ACLGraph comparisons")
    for name in (
        "plan",
        "input-attestation",
        "owner-proof",
        "model",
        "vllm-root",
        "ascend-root",
        "candidate",
        "output",
    ):
        qualification.add_argument(f"--{name}", type=Path, required=True)
    qualification.add_argument("--plan-sha256", required=True)
    qualification.add_argument("--timeout", type=float, required=True)
    qualification.set_defaults(run=qualify)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
