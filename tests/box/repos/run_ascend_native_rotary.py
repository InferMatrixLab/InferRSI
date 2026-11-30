"""Operator qualification in serial cold and hot Executor-owned process domains."""

import argparse
import json
import os
import sys
from hashlib import sha256
from math import prod
from pathlib import Path
from time import monotonic
from uuid import uuid4

from inferrsi.box.protocol import BoxError, Identity, decode, fields
from inferrsi.box.repos.vllm_ascend import (
    ACLNNRegistration,
    CannRotaryRuntime,
    NativeABI,
    NativeCatalog,
    NativeRotary,
)
from inferrsi.box.repos.vllm_ascend.native_artifact import MAX_ARTIFACT_BYTES
from inferrsi.harness.executor.local_process import supervised_service


def _read(path, max_bytes):
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise BoxError("oversize", "rotary qualification input exceeds its limit")
    return data


def _profile(args):
    data = _read(args.profile, 2 * 1024 * 1024)
    if sha256(data).hexdigest() != args.profile_sha256:
        raise BoxError("binding_mismatch", "qualification profile differs from its frozen hash")
    return fields(
        decode(data),
        {
            "schema_version",
            "image_sha256",
            "rank",
            "device",
            "abi",
            "ascend_root",
            "adaptor_sha256",
            "runtime_path",
            "soc_runtime_path",
            "opapi",
            "registrations",
            "existing_op_types",
            "artifacts",
        },
    )


def _catalog(profile, root):
    manifests, bundles = {}, {}
    for version, row in profile["artifacts"].items():
        fields(row, {"manifest", "source", "binary", "sha256"})
        manifests[version] = row["sha256"]
        bundles[version] = tuple(
            _read(root / row[name], MAX_ARTIFACT_BYTES) for name in ("manifest", "source", "binary")
        )
    return NativeCatalog(NativeABI(**profile["abi"]), manifests, bundles)


def _workload(torch, torch_npu, device, invoke):
    outputs = []
    start, end = 32, 64
    # Exact integers and unit sine/cosine test both directions without a tolerance.
    for shape in ((2, 64), (2, 2, 64), (2, 1, 2, 64)):
        x_cpu = (torch.arange(prod(shape)) % 47 - 23).reshape(shape)
        cos_cpu = torch.ones((2, 1, 1, end - start))
        cos_cpu[..., :16] = 0
        sin_cpu = 1 - cos_cpu
        for inverse in (False, True):
            x = torch_npu.npu_format_cast(x_cpu.to(device, torch.bfloat16), 2)
            cos = torch_npu.npu_format_cast(cos_cpu.to(device), 2)
            sin = torch_npu.npu_format_cast(sin_cpu.to(device), 2)
            address = x.data_ptr()
            if invoke(x, cos, sin, start=start, end=end, inverse=inverse) is not x:
                raise BoxError("binding_mismatch", "rotary work did not return the exact input")
            if x.data_ptr() != address:
                raise BoxError("binding_mismatch", "rotary work relocated its destination")
            observed = x.cpu().float()
            expected = x_cpu.clone()
            even = x_cpu[..., start : start + 16 : 2]
            odd = x_cpu[..., start + 1 : start + 16 : 2]
            sign = -1 if inverse else 1
            expected[..., start : start + 16 : 2] = -sign * odd
            expected[..., start + 1 : start + 16 : 2] = sign * even
            if not torch.equal(observed, expected.float()):
                raise BoxError("binding_mismatch", "native output differed from the integer oracle")
            outputs.append(observed.to(torch.int64).flatten().tolist())
    return outputs


def _run_worker(args):
    """Own the only device, stream, and request boundary within this process."""
    import torch
    import torch_npu
    from vllm_ascend.device import device_op
    from vllm_ascend.utils import enable_custom_op

    profile = _profile(args)
    catalog = _catalog(profile, args.profile.parent)
    device = f"npu:{profile['device']}"
    results, outputs = {}, {}
    observed = None
    with torch.npu.device(device), torch.npu.stream(torch.npu.Stream(device=device)):
        if enable_custom_op() is not True:
            raise BoxError("restart_required", "fixed image did not register its original operator")
        runtime = CannRotaryRuntime(
            catalog,
            runtime_path=profile["runtime_path"],
            soc_runtime_path=profile["soc_runtime_path"],
            opapi=profile["opapi"],
            registrations=tuple(ACLNNRegistration(**row) for row in profile["registrations"]),
            existing_op_types=tuple(profile["existing_op_types"]),
            image_sha256=profile["image_sha256"],
            rank=profile["rank"],
            device=profile["device"],
        )

        def probe(_version, invoke):
            nonlocal observed
            observed = _workload(torch, torch_npu, device, invoke)
            return True

        owner = NativeRotary(
            device_op,
            profile["ascend_root"],
            profile["adaptor_sha256"],
            catalog,
            runtime,
            Identity(uuid4().hex, args.lease, f"rank-{profile['rank']}", 0, uuid4().hex),
            graph_scope="owned-eager",
            probe=probe,
        )
        deadline = monotonic() + args.timeout

        def transition(version, label):
            result = owner.transition(owner.identity, uuid4().hex, version, deadline)
            if result["code"] != "ok":
                raise BoxError("binding_mismatch", "native version failed its device probe")
            results[label], outputs[label] = result, observed

        if args.worker in ("hot", "parent"):
            probe(None, owner.invoke)
            results["parent"], outputs["parent"] = owner.last_receipt, observed
        if args.worker == "hot":
            for index, version in enumerate([*args.versions, args.versions[0]]):
                transition(version, f"hot:{index}")
        elif args.worker.startswith("cold:"):
            transition(args.worker.split(":", 1)[1], "cold")
        if args.worker != "parent":
            transition(None, "restored")
        owner.close()
    args.output.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "arm": args.worker,
                "profile_sha256": args.profile_sha256,
                "transitions": results,
                "outputs": outputs,
                "native_owner_closed": True,
            }
        ),
        encoding="utf-8",
    )


def _run_parent(args):
    profile = _profile(args)
    catalog = _catalog(profile, args.profile.parent)
    if len(set(args.versions)) != len(args.versions) or len(args.versions) < 2:
        raise ValueError("choose at least two different enrolled version IDs")
    for version in args.versions:
        catalog.artifact(version)
    args.output.mkdir(parents=True, exist_ok=False)
    arms = {}
    for index, name in enumerate(["parent", "hot", *(f"cold:{v}" for v in args.versions)]):
        output = args.output / f"arm-{index}.json"
        argv = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--profile",
            str(args.profile),
            "--profile-sha256",
            args.profile_sha256,
            "--lease",
            args.lease,
            "--timeout",
            str(args.timeout),
            "--output",
            str(output),
            "--worker",
            name,
            *args.versions,
        ]
        with supervised_service(
            argv,
            args.output,
            os.environ.copy(),
            args.output / f"owner-{index}",
            {"kind": "box_ascend_native_rotary"},
        ) as (process, ownership):
            if process.wait(timeout=args.timeout) != 0:
                raise RuntimeError("native qualification arm did not complete")
            arm = json.loads(output.read_text(encoding="utf-8"))
            if (
                arm["pid"] != process.pid
                or arm["arm"] != name
                or arm["profile_sha256"] != args.profile_sha256
                or arm["native_owner_closed"] is not True
            ):
                raise RuntimeError("native qualification does not match its owned process")
        if ownership.get("domain_empty") is not True:
            raise RuntimeError("native qualification process domain could not be verified empty")
        arms[name] = arm
    reference = arms["parent"]["outputs"]["parent"]
    hot = arms["hot"]
    if hot["outputs"]["parent"] != reference or any(
        arm["outputs"]["restored"] != reference for name, arm in arms.items() if name != "parent"
    ):
        raise RuntimeError("original or restored output differed from the cold parent")
    previous = None
    binding_ids, activation_ids = set(), set()
    for index, version in enumerate([*args.versions, args.versions[0]]):
        artifact = catalog.artifact(version)
        cold = arms[f"cold:{version}"]
        name = f"hot:{index}"
        if hot["outputs"][name] != cold["outputs"]["cold"]:
            raise RuntimeError("hot and independent cold candidate outputs differ")
        transition = hot["transitions"][name]
        for observed in (transition["proof"], cold["transitions"]["cold"]["proof"]):
            if (
                observed["version"] != version
                or observed["route"] != artifact.route
                or observed["entry"] != artifact.entry
                or observed["manifest_sha256"] != artifact.manifest_sha256
                or observed["binary_sha256"] != artifact.binary_sha256
                or observed["device_marker"] != artifact.device_marker
                or observed["rank"] != profile["rank"]
                or observed["device"] != profile["device"]
            ):
                raise RuntimeError("native candidate witness differs from its enrollment")
        proof = transition["proof"]
        if (
            transition["released_version"] != previous
            or proof["binding_id"] in binding_ids
            or proof["activation_id"] in activation_ids
            or proof["instance_id"] == cold["transitions"]["cold"]["proof"]["instance_id"]
        ):
            raise RuntimeError("hot activation did not prove predecessor release and isolation")
        binding_ids.add(proof["binding_id"])
        activation_ids.add(proof["activation_id"])
        previous = version
    restore = hot["transitions"]["restored"]
    if restore["released_version"] != previous or restore["proof"]["route"] != "original":
        raise RuntimeError("hot worker did not prove final release and original callable")
    (args.output / "comparison.json").write_text(
        json.dumps(
            {
                "profile_sha256": args.profile_sha256,
                "output_equal": True,
                "cleanup_domain_empty": True,
                "arms": list(arms),
            }
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--profile-sha256", required=True)
    parser.add_argument("--lease", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("versions", nargs="+")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.profile = args.profile.resolve(strict=True)
    args.output = args.output.resolve()
    if not 0 < args.timeout < float("inf"):
        parser.error("--timeout must be positive and finite")
    if args.worker is None:
        _run_parent(args)
    else:
        _run_worker(args)


if __name__ == "__main__":
    main()
