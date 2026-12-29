# SPDX-License-Identifier: Apache-2.0
"""Single-process, one-device OneRec Beam inference for a single trial.

The caller selects the vLLM-GR checkout before starting this process. The
candidate does not supply either the reference outputs or the timing samples.
"""

import hashlib
import json
import math
import time
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

WIDTH = 128
BEGIN = "<|sid_begin|>"
END = "<|sid_end|>"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _inputs(config):
    """Use logical names so the two arms may have different mount points."""
    model = Path(config["model"])
    files = {k: Path(config[k]) for k in ("prompts", "catalog", "constraint_table")}
    weights = sorted(model.glob("*.safetensors"))
    if not weights:
        raise ValueError("A local OneRec checkpoint with safetensors weights is required")
    for item in [
        model / "config.json",
        model / "tokenizer.json",
        *weights,
        *model.glob("*.json"),
        *model.glob("*.txt"),
        *model.glob("*.model"),
    ]:
        files[f"model/{item.name}"] = item
    hashes = {key: _sha(path) for key, path in files.items()}
    gr = _read(config["gr_config"])["gr"]
    table = gr["constraint_table"]
    if table["digests"]["artifact"] != "sha256:" + hashes["constraint_table"]:
        raise ValueError("The constraint table does not match the GR artifact digest")
    if gr.get("constraint_mode") != "table" or gr.get("max_decode_steps") != 3:
        raise ValueError("Expected a three-stage constrained OneRec deployment")
    if any(gr.get(k) != [WIDTH] * 3 for k in ("beam_width", "candidate_width")):
        raise ValueError("This workload requires fixed width 128 at all three SID stages")
    table.pop("path", None)
    hashes["gr_config"] = _digest(gr)
    table.update(backend="platform", path=str(files["constraint_table"].resolve(strict=True)))
    rows = _read(files["prompts"])["prompts"]
    if (
        not isinstance(rows, list)
        or not rows
        or any(
            not isinstance(row, list) or not row or any(type(t) is not int or t < 0 for t in row)
            for row in rows
        )
    ):
        raise ValueError("Expected a nonempty list of token ID sequences in prompts")
    return gr, rows, hashes


def _options(config, gr):
    """Budget BF16 KV for 28 layers and eight 128-wide heads, including tail pages."""
    shapes = config["shapes"]
    if not shapes or any(
        type(b) is not int or type(n) is not int or b < 1 or n < 8 for b, n in shapes
    ):
        raise ValueError("Expected positive batches and at least eight tokens per prompt")
    if len({(b, n) for b, n in shapes}) != len(shapes):
        raise ValueError("Repeated shape")
    batches = sorted({b for b, _ in shapes})
    buckets = sorted({b * n for b, n in shapes})
    max_len = max(4096, ((max(n for _, n in shapes) + 4 + 1023) // 1024) * 1024)
    pages = math.ceil(buckets[-1] / 128) + 3 * batches[-1] + 1
    gr.update(
        beam_graph_enabled=True,
        beam_batch_sizes=batches,
        decode_graph_batch_size=batches[-1],
        decode_graph_widths=[WIDTH],
        prefill_graph_enabled=True,
        prefill_token_buckets=buckets,
        npu_bsnd_capture_specs="",
    )
    return dict(
        model=str(Path(config["model"]).resolve(strict=True)),
        dtype="bfloat16",
        gr=gr,
        async_scheduling=True,
        attention_config={"backend": "CUSTOM"},
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        block_size=128,
        max_model_len=max_len,
        max_num_batched_tokens=max(8192, max_len, buckets[-1]),
        max_num_seqs=batches[-1],
        max_logprobs=WIDTH,
        gpu_memory_utilization=0.84,
        kv_cache_memory_bytes=max(4 * 1024**3, pages * 128 * 28 * 8 * 128 * 4),
        enforce_eager=False,
        seed=config["seed"],
    )


def _prompt_ids(rows, batch, tokens, index):
    """Vary prompts while reserving one token for the SID marker appended by vLLM-GR."""
    result = []
    for j in range(batch):
        row = rows[j % len(rows)]
        ids = (row * math.ceil((tokens - 1) / len(row)))[: tokens - 1]
        ids[1] = 3010 + j + 101 * index
        ids[-4] = 5000 + 17 * j + 101 * index
        result.append(ids)
    return result


def _trial(llm, prompts, params, tokenizer, sync):
    sync()
    start = time.perf_counter_ns()
    outputs = llm.beam_search(prompts, params, use_tqdm=False, output_mode="compact")
    consumed = []
    for output in outputs:
        candidates = []
        for seq in output.sequences:
            ids = list(seq.token_ids)
            score = float(seq.cumulative_logprob)
            text = tokenizer.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            candidates.append((ids, score, text))
        consumed.append(candidates)
    sync()
    return outputs, consumed, (time.perf_counter_ns() - start) / 1e6


def _record(index, ids, outputs, consumed, elapsed, valid):
    if len(consumed) != len(ids) or not all(
        list(out.prompt_token_ids) == row for out, row in zip(outputs, ids, strict=True)
    ):
        raise ValueError("Missing or reordered OneRec requests")
    for row in consumed:
        if len(row) != WIDTH or len({tuple(seq) for seq, _, _ in row}) != WIDTH:
            raise ValueError("Every request must return 128 distinct candidates")
        for seq, score, text in row:
            if tuple(seq) not in valid or not math.isfinite(score) or not isinstance(text, str):
                raise ValueError("Invalid candidate, score, or decoded text")
    return dict(
        i=index,
        ms=elapsed,
        inputs=_digest(ids),
        raw_lengths=[len(row) for row in ids],
        effective_lengths=[len(row) + 1 for row in ids],
        ranked=[[[seq, score] for seq, score, _ in row] for row in consumed],
        texts=_digest([[text for _, _, text in row] for row in consumed]),
    )


def _snapshot(llm):
    (stats,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
    return json.loads(json.dumps(stats, allow_nan=False))


def public_options(opts, hashes):
    """Record deployment settings without local model and artifact paths."""
    gr = opts["gr"]
    public = {k: v for k, v in opts.items() if k not in ("model", "gr")}
    public["gr"] = _digest({**gr, "constraint_table": hashes["constraint_table"]})
    return public


def _runtime_versions():
    versions = {name: version(name) for name in ("vllm", "torch", "torch-npu", "transformers")}
    try:
        versions["vllm-ascend"] = version("vllm-ascend")
    except PackageNotFoundError:
        versions["vllm-ascend"] = "absent"
    return versions


def collect(config: dict) -> dict:
    """Collect raw evidence. Read graph counters between timed batches."""
    import torch
    import torch_npu
    from torch_npu.utils import get_cann_version
    from vllm.inputs import tokens_input
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    if torch_npu.npu.device_count() != 1:
        raise ValueError("Expose exactly one NPU to this process")
    warmup, repeats = config["warmup"], config["repeats"]
    if type(warmup) is not int or type(repeats) is not int or warmup < 1 or repeats < 1:
        raise ValueError("Both warmup and repeats must be positive integers")
    gr, rows, hashes = _inputs(config)
    opts = _options(config, gr)
    params = BeamSearchParams(
        beam_width=WIDTH,
        max_tokens=5,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
        begin_token=BEGIN,
        end_token=END,
        length_penalty=1.0,
    )
    env = {
        "device": torch.npu.get_device_name(0),
        "cann": get_cann_version("CANN"),
        "versions": _runtime_versions(),
        "inputs": hashes,
    }
    public = public_options(opts, hashes)
    result = dict(uid=uuid.uuid4().hex, start=time.time_ns(), env=env, opts=public, cases={})
    start = time.perf_counter()
    with GRLLM(**opts) as llm:
        result["init"] = time.perf_counter() - start
        tokenizer = llm.get_tokenizer()
        vocab = tokenizer.get_vocab()
        valid = {
            (vocab[BEGIN], vocab[triple["a"]], vocab[triple["b"]], vocab[triple["c"]], vocab[END])
            for triple in _read(config["catalog"])["triples"]
        }

        def call(batch, tokens, index):
            ids = _prompt_ids(rows, batch, tokens, index)
            prompts = [tokens_input(row.copy()) for row in ids]
            trial = _trial(llm, prompts, params, tokenizer, torch.npu.synchronize)
            return _record(index, ids, *trial, valid)

        for b, n in config["shapes"]:
            warm = [call(b, n, i) for i in range(warmup)]
            before = _snapshot(llm)
            torch.npu.reset_peak_memory_stats()
            samples = []
            for i in range(warmup, warmup + repeats):
                sample = call(b, n, i)
                sample["graph_after"] = _snapshot(llm)
                samples.append(sample)
            result["cases"][f"b{b}n{n}"] = dict(
                warmup=warm,
                samples=samples,
                before=before,
                after=samples[-1]["graph_after"],
                peak=torch.npu.max_memory_allocated(),
            )
        if llm.llm_engine.has_unfinished_requests():
            raise ValueError("Unfinished requests after the final measured batch")
    result["end"] = time.time_ns()
    return result
