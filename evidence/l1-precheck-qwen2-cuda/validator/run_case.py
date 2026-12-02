"""Run a single CUDA acceptance case in its own scheduler allocation."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def stale_graph_controls(manifest, adapter):
    """Latch an old input inside a real CUDA graph, leaving eager calls correct."""
    import torch
    from safetensors import safe_open
    from transformers.models.qwen2 import modeling_qwen2 as qwen2

    from inferrsi.harness.evaluator import _device_probes as probes

    corpus = json.loads(manifest["assets"]["op_shape_corpus"].read_bytes())
    results = {}
    archive = manifest["assets"]["layer_slice_2l"]
    with torch.inference_mode(), safe_open(archive, framework="pt") as ar:
        row, x, ops, reference = next(probes._op_cases(
            torch, qwen2, ar, adapter, corpus, {"required_probes": ["L1_A"]},
            manifest["thresholds"], "cuda", {}))
        for fault, fail_at in (("capture_input", 1), ("first_replay_input", 2)):
            saved = x.clone()
            latched = torch.tensor(fail_at == 1, device="cuda")
            replays = torch.zeros((), dtype=torch.int64, device="cuda")

            def fused(tensor):
                if torch.cuda.is_current_stream_capturing():
                    saved.copy_(torch.where(latched, saved, tensor))
                    latched.fill_(True)
                    replays.add_(1)
                    tensor = saved
                return torch.nn.functional.rms_norm(
                    tensor, (tensor.shape[-1],), ops[1].weight, ops[1].variance_epsilon)

            try:
                probes._graph_check(torch, torch.cuda, [ops[0], fused], x, reference,
                                    adapter["tolerances"]["L1_A"][row["dtype"]], "cuda")
            except probes.GateFailure as error:
                update = int(replays.item())
                if str(error) != "graph_replay_ok" or update != fail_at:
                    raise AssertionError(f"{fault} failed at unexpected replay {update}") from error
                results[fault] = {"graph_replay_ok": False, "rejected_at_update": update}
            else:
                raise AssertionError(f"{fault} was accepted")
    return results


def run(args):
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Use a new output path to retain all measurements")
    if args.submitted is None:
        capture = json.loads((args.assets / "asset-capture.json").read_bytes())
        for name, expected in capture["asset_sha256"].items():
            with (args.assets / name).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError(f"Captured acceptance asset changed: {name}")
        subprocess.run(
            [
                "gpu",
                "run",
                "--gpus",
                "1",
                "--note",
                f"issue-883-{args.probe}-{args.case}",
                "--",
                sys.executable,
                "-P",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
                "--submitted",
                str(time.time()),
            ],
            check=True,
        )
        return
    entered = time.time()
    from inferrsi.harness.evaluator import _device_probes
    from inferrsi.harness.evaluator._l1_gate import evaluate_probe_evidence, probe_source_hashes
    from inferrsi.harness.manager import _l1_manifest

    assets = args.assets.resolve()
    baseline = assets / "baseline"
    manifest = _l1_manifest.prepare(assets / "manifest.json", (baseline,))
    adapter = json.loads(manifest["assets"]["adapter"].read_bytes())
    entry = adapter["entries"][args.probe]
    with tempfile.TemporaryDirectory() as scratch:
        if args.case == "matched_async":
            baseline = Path(scratch) / "baseline"
            shutil.copytree(assets / "baseline", baseline)
            shutil.copyfile(assets / "async_event" / entry, baseline / entry)
        candidate = Path(scratch) / "candidate"
        shutil.copytree(baseline, candidate)
        if args.case == "fused_rmsnorm":
            (candidate / entry).write_text(
                "import torch\n\ndef forward(op, x):\n"
                "    return torch.nn.functional.rms_norm(x, (x.shape[-1],), op.weight, "
                "op.variance_epsilon)\n", encoding="utf-8")
        elif args.case == "matched_async":
            source = (baseline / entry).read_text(encoding="utf-8")
            (candidate / entry).write_text(
                source.replace("return y, side.record_event()", "return (y, side.record_event())"),
                encoding="utf-8",
            )
        else:
            shutil.copy2(assets / args.case / entry, candidate / entry)
        plan = {
            "required_probes": [args.probe, "multistream_fork_join", "stream_resource_50x"],
            "cache_invalidation": [],
            "lookup_integers": [],
            "complexity_spike": False,
        }
        sources = probe_source_hashes()
        evidence = _device_probes.run_device_probes(
            manifest, plan, baseline, candidate, time.time() + 180
        )
        verdict = evaluate_probe_evidence(
            plan,
            evidence,
            candidate_files={entry},
            candidate_root=candidate,
            thresholds=manifest["thresholds"],
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "case": args.case,
        "probe": args.probe,
        "path": "direct_backend",
        "source_sha256": sources,
        "queue_and_launch_seconds": entered - args.submitted,
        "decision": verdict,
        "evidence": evidence,
    }
    if args.case == "fused_rmsnorm":
        result["stale_graph_controls"] = stale_graph_controls(manifest, adapter)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        args.probe,
        args.case,
        verdict["verdict"],
        evidence.get("coverage_gaps", []),
        verdict["private_reason"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--probe", choices=["L1_A", "L1_B"], required=True)
    parser.add_argument(
        "--case",
        choices=[
            "identity",
            "async_event",
            "matched_async",
            "fused_rmsnorm",
            "precision_failure",
            "missing_fork",
            "missing_join",
        ],
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--submitted", type=float, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.case == "fused_rmsnorm" and options.probe != "L1_A":
        parser.error("The fused RMSNorm control requires L1_A")
    if options.submitted is None and os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("Launch from outside a GPU reservation")
    run(options)
