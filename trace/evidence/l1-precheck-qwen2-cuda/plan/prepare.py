"""Capture Qwen2 RMSNorm shapes, decoder inputs, real weights and calibration on one GPU."""

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModel, AutoTokenizer

LAYERS = (0, 14)
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PROMPTS_REVISION = "2e273f43f40eb831091bf6a6d126fb95639dd0fc"
WEIGHT_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
ENTRIES = {"L1_A": "kernels/rms_norm.py", "L1_B": "models/qwen2_decoder.py"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prompt_tokens(repo, tokenizer):
    git = ["git", "-C", str(repo)]
    paths = subprocess.check_output(
        [*git, "ls-tree", "-r", "--name-only", PROMPTS_REVISION, "--", "docs/guides/prompt-cases"],
        text=True,
    ).splitlines()
    prompts = {}
    for path in paths:
        name = Path(path).name
        if name.startswith("_") or name == "README.md" or not name.endswith(".md"):
            continue
        doc = subprocess.check_output([*git, "show", f"{PROMPTS_REVISION}:{path}"], text=True)
        section = doc.split("## Prompt\n", 1)[1].split("\n## ", 1)[0]
        for line in section.splitlines():
            line = line.strip()
            if not line or line.startswith(("```", "|")):
                continue
            ids = tokenizer.encode(line, add_special_tokens=False)
            if 8 <= len(ids) <= 192:
                prompts.setdefault(len(ids), ids)
    if len(prompts) < 23:
        raise ValueError("Need 23 distinct prompt lengths for calibration and replay")
    return list(prompts.values())[:23]


def endpoint_source(mode):
    if mode in ("baseline", "identity", "precision_failure"):
        expression = {
            "baseline": "op(x)",
            "identity": "(op(x))",
            "precision_failure": "op(x) * 0.0",
        }
        return "def forward(op, x):\n    return " + expression[mode] + "\n"
    lines = ["import torch", "", "", "def forward(op, x):", "    side = torch.cuda.Stream()"]
    if mode != "missing_fork":
        lines.append("    side.wait_stream(torch.cuda.current_stream())")
    lines.extend(["    with torch.cuda.stream(side):", "        y = op(x)"])
    if mode == "async_event":
        lines.append("    return y, side.record_event()")
    else:
        if mode != "missing_join":
            lines.append("    torch.cuda.current_stream().wait_stream(side)")
        lines.append("    return y")
    return "\n".join(lines) + "\n"


def capture_inputs(model, tokens):
    args = {}

    def observe(layer):
        def hook(module, inputs, kwargs):
            args[layer] = (inputs[0], kwargs)

        return hook

    hooks = [
        model.layers[i].register_forward_pre_hook(observe(i), with_kwargs=True) for i in LAYERS
    ]
    try:
        model(torch.tensor([tokens], device="cuda"), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return args


def calibrate(model, calibration_prompts):
    rtol = 2 * torch.finfo(torch.bfloat16).eps
    samples = {"L1_A": [], "L1_B": []}

    def observe(probe, output, reference):
        actual, ref = output.float().flatten(), reference.float().flatten()
        if not torch.isfinite(actual).all() or not torch.isfinite(ref).all():
            raise ValueError(f"Nonfinite {probe} calibration output")
        error = (abs(actual - ref) - rtol * abs(ref)).clamp_min(0).max().item()
        cosine = torch.nn.functional.cosine_similarity(actual, ref, dim=0).item()
        samples[probe].append((error, cosine))

    rotary = copy.deepcopy(model.rotary_emb).float()
    oracles = {idx: copy.deepcopy(model.layers[idx]).float() for idx in LAYERS}
    for tokens in calibration_prompts:
        for layer, (original, kwargs) in capture_inputs(model, tokens).items():
            norm = model.layers[layer].input_layernorm
            positions = kwargs["position_ids"]
            fp32_args = {**kwargs, "position_embeddings": rotary(original.float(), positions)}
            if kwargs["attention_mask"] is not None:
                fp32_args["attention_mask"] = kwargs["attention_mask"].float()
            for scale, offset in (
                (1, 0),
                (1.125, 1 / 7),
                (1.25, 2 / 7),
                (1.375, 3 / 7),
                (0.7, 0),
                (1.3, 0),
            ):
                x = original * scale + offset
                xf = x.double()
                observe(
                    "L1_A",
                    norm(x),
                    xf
                    * torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm.variance_epsilon)
                    * norm.weight.double(),
                )
                observe(
                    "L1_B", model.layers[layer](x, **kwargs), oracles[layer](x.float(), **fp32_args)
                )
    # Freeze headroom for rounding on independent prompts before running any candidate.
    limits = {}
    for probe, rows in samples.items():
        errors, cosines = zip(*rows)
        distance = max(1e-4, (1 - min(cosines)) * 4)
        atol = 2 ** math.ceil(math.log2(max(2**-12, 2 * max(errors))))
        limits[probe] = {"bfloat16": {"atol": atol, "rtol": rtol, "cosine_min": 1 - distance}}
    return limits


def kernel_fragments(model, tokens):
    x, kwargs = capture_inputs(model, tokens)[0]
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    fingerprints = {}
    for probe, invoke, fragments in (
        ("L1_A", lambda: model.layers[0].input_layernorm(x), ("reduce_kernel",)),
        ("L1_B", lambda: model.layers[0](x, **kwargs), ("gemm", "Gemm", "xmma")),
    ):
        with torch.profiler.profile(activities=activities) as trace:
            invoke()
            torch.cuda.synchronize()
        names = [e.name for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        matched = next((f for f in fragments if any(f in name for name in names)), None)
        if matched:
            fingerprints[probe] = [matched]
    return fingerprints


def measure_share(model, ids):
    norm = model.layers[0].input_layernorm
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    handles = [
        norm.register_forward_pre_hook(lambda *args: events[1].record()),
        norm.register_forward_hook(lambda *args: events[2].record()),
    ]
    shares = []
    try:
        for _ in range(4):
            events[0].record()
            model(ids, use_cache=False)
            events[3].record()
            events[3].synchronize()
            shares.append(events[1].elapsed_time(events[2]) / events[0].elapsed_time(events[3]))
    finally:
        for handle in handles:
            handle.remove()
    return statistics.median(shares[1:])


@torch.inference_mode()
def prepare(snapshot, repo, out):
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise RuntimeError("Run under a single gpu scheduler reservation")
    if snapshot.name != REVISION:
        raise ValueError("Qwen checkpoint revision mismatch")
    start = perf_counter()
    with (snapshot / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHT_SHA256:
            raise ValueError("Qwen checkpoint bytes changed")
    out.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = (
        AutoModel.from_pretrained(
            snapshot,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .eval()
        .to("cuda")
    )
    torch.cuda.synchronize()
    loaded = perf_counter()
    prompts = prompt_tokens(repo, tokenizer)
    torch.backends.cuda.matmul.allow_tf32 = False
    tolerances = calibrate(model, prompts[20:])
    kernels = kernel_fragments(model, prompts[20])
    prompts = prompts[:20]
    inputs = capture_inputs(model, prompts[-1])
    tensors = {f"layers.{i}.input": x.cpu().contiguous() for i, (x, _) in inputs.items()}
    if not all(torch.isfinite(x).all() for x in tensors.values()):
        raise ValueError("Captured decoder inputs must be finite")
    with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as weights:
        for layer in LAYERS:
            for key in model.layers[layer].state_dict():
                name = f"layers.{layer}.{key}"
                tensors[name] = weights.get_tensor("model." + name)
    save_file(tensors, out / "layer_slice_2l.safetensors", metadata={"revision": REVISION})

    hidden = model.config.hidden_size
    corpus = {"schema_version": 1, "real": [], "non_aligned": [], "holdout": []}
    used = {len(ids) for ids in prompts}
    extra = [s for s in range(5, 192) if s not in used and s % 8][:30]
    held = [s for s in range(9, 192) if s not in used and s not in extra][:10]
    for group, sequences in (
        ("real", prompts),
        ("non_aligned", [list(range(s)) for s in extra]),
        ("holdout", [list(range(s)) for s in held]),
    ):
        for sequence in sequences:
            length = len(sequence)
            share = measure_share(model, torch.tensor([sequence], device="cuda"))
            corpus[group].append(
                {
                    "shape": [1, length, hidden],
                    "stride": [length * hidden, hidden, 1],
                    "dtype": "bfloat16",
                    "quantization": "none",
                    "tp_local_width": hidden,
                    "baseline_time_share": share,
                }
            )
    write_json(out / "op_shape_corpus.json", corpus)
    write_json(
        out / "adapter.json",
        {
            "schema_version": 1,
            "model": "qwen2",
            "config": json.loads((snapshot / "config.json").read_bytes()),
            "layers": LAYERS,
            "l2_flush_bytes": 134217728,
            "graph_required": True,
            "alignment_multiple": None,
            "tolerances": tolerances,
            "expected_kernels": kernels,
            "entries": ENTRIES,
        },
    )
    for mode in (
        "baseline",
        "identity",
        "async_event",
        "precision_failure",
        "missing_join",
        "missing_fork",
    ):
        for relative in ENTRIES.values():
            path = out / mode / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(endpoint_source(mode), encoding="utf-8")
    write_json(
        out / "manifest.json",
        {
            "schema_version": 1,
            "backend": "cuda",
            "device_model": torch.cuda.get_device_name(0),
            "probes": [
                "L1_A",
                "L1_B",
                "multistream_fork_join",
                "stream_resource_50x",
                "cache_content_aliasing",
                "shape_domain_sweep",
                "graph_and_trace_attribution",
                "precision_reference",
                "scope_attribution",
            ],
            "assets": {
                "adapter": "adapter.json",
                "op_shape_corpus": "op_shape_corpus.json",
                "layer_slice_2l": "layer_slice_2l.safetensors",
            },
        },
    )
    write_json(
        out / "asset-capture.json",
        {
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "revision": REVISION,
            "prompt_corpus_revision": PROMPTS_REVISION,
            "checkpoint_sha256": WEIGHT_SHA256,
            "layers": LAYERS,
            "replay_input_shapes": [list(inputs[i][0].shape) for i in LAYERS],
            "shape_counts": {key: len(corpus[key]) for key in ("real", "non_aligned", "holdout")},
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": version("transformers"),
            "safetensors": version("safetensors"),
            "python": platform.python_version(),
            "os": platform.system(),
            "driver": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            ).splitlines()[0],
            "fixture_load_seconds": loaded - start,
            "asset_preparation_seconds": perf_counter() - loaded,
            "tolerances": tolerances,
            "asset_sha256": {
                name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                for name in ("adapter.json", "op_shape_corpus.json", "layer_slice_2l.safetensors")
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    prepare(options.snapshot, options.repo, options.output)
