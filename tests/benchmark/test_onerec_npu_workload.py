"""CPU controls for the native OneRec offline trial. No accelerator runtime is imported."""

import hashlib
import json
import sys
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace

import pytest

from tests.benchmark.engineering_task_support import load_task_module

workload = load_task_module("vllm-gr-onerec-npu", "baseline")


@pytest.fixture
def config(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    for name in ("config.json", "tokenizer.json", "part-1.safetensors", "part-2.safetensors"):
        (model / name).write_bytes(b"fixture")
    table = tmp_path / "table.safetensors"
    table.write_bytes(b"table")
    deployment = {
        "constraint_mode": "table",
        "max_decode_steps": 3,
        "beam_width": [128] * 3,
        "candidate_width": [128] * 3,
        "constraint_table": {
            "backend": "auto",
            "path": "original-location",
            "digests": {"artifact": "sha256:" + hashlib.sha256(table.read_bytes()).hexdigest()},
        },
    }

    def write(name, contents):
        path = tmp_path / name
        path.write_text(json.dumps(contents), encoding="utf-8")
        return path

    triples = [{"a": str(i), "b": "B", "c": "C"} for i in range(128)]
    return {
        "model": model,
        "gr_config": write("deployment.json", {"gr": deployment}),
        "constraint_table": table,
        "catalog": write("catalog.json", {"triples": triples}),
        "prompts": write("rows.json", {"prompts": [[12, 34, 56]]}),
        "seed": 11,
        "shapes": [[2, 128]],
        "warmup": 1,
        "repeats": 2,
    }


def test_relocated_table_and_checkpoint_identity(config):
    gr, _, original = workload._inputs(config)
    table = gr["constraint_table"]
    assert table["path"] == str(config["constraint_table"].resolve())
    assert table["backend"] == "platform"
    (config["model"] / "part-2.safetensors").write_bytes(b"changed")
    assert workload._inputs(config)[2] != original
    config["constraint_table"].write_bytes(b"unrelated table")
    with pytest.raises(ValueError, match="digest"):
        workload._inputs(config)


@pytest.mark.parametrize("rows", [[], [[]], [[True]], [[-1]], [["1"]]])
def test_bad_prompt_rows(config, rows):
    config["prompts"].write_text(json.dumps({"prompts": rows}), encoding="utf-8")
    with pytest.raises(ValueError):
        workload._inputs(config)


def test_buckets_count_the_whole_batch_including_the_sid_marker(config):
    config["shapes"] = [[4, 1024], [1, 1024], [8, 128], [8, 1024]]
    gr, rows, _ = workload._inputs(config)
    opts = workload._options(config, gr)
    assert opts["gr"]["beam_batch_sizes"] == [1, 4, 8]
    assert opts["gr"]["prefill_token_buckets"] == [1024, 4096, 8192]
    assert opts["gr"]["decode_graph_widths"] == [128]
    assert opts["gr"]["beam_graph_enabled"] and opts["gr"]["prefill_graph_enabled"]
    assert not opts["enable_chunked_prefill"] and not opts["enable_prefix_caching"]
    assert opts["max_num_batched_tokens"] >= 8192
    ids = workload._prompt_ids(rows, 4, 1024, 1)
    assert len({tuple(row) for row in ids}) == 4
    assert all(len(row) == 1023 for row in ids)
    assert ids == workload._prompt_ids(rows, 4, 1024, 1)
    assert ids != workload._prompt_ids(rows, 4, 1024, 2)
    assert rows == [[12, 34, 56]]


@pytest.mark.parametrize("ascend", ["0.36.0", "absent"])
def test_measure_full_consumption_then_synchronize_and_isolate_warmup(config, monkeypatch, ascend):
    events = []
    stats = {"replays": {"TND": 0, "decode": 0}}
    vocab = {str(i): i for i in range(128)}
    vocab.update({"<|sid_begin|>": 200, "B": 201, "C": 202, "<|sid_end|>": 203})

    def clock():
        events.append("time")
        return len(events) * 1_000_000

    def decode(tokens, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        events.append(tokens[1])
        return str(tokens[1])

    class Engine:
        def __init__(self, **opts):
            self.llm_engine = SimpleNamespace(has_unfinished_requests=lambda: False)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append("close")

        def get_tokenizer(self):
            return SimpleNamespace(get_vocab=lambda: vocab, decode=decode)

        def collective_rpc(self, method):
            assert method == "get_gr_beam_graph_runtime_stats"
            events.append("snapshot")
            return [stats]

        def beam_search(self, prompts, params, *, use_tqdm, output_mode):
            assert params.beam_width == 128 and params.max_tokens == 5
            assert not use_tqdm and output_mode == "compact"
            events.append("search")
            stats["replays"]["TND"] += 1
            stats["replays"]["decode"] += 2
            return [
                SimpleNamespace(
                    prompt_token_ids=row,
                    sequences=(
                        SimpleNamespace(token_ids=[200, i, 201, 202, 203], cumulative_logprob=-i)
                        for i in range(128)
                    ),
                )
                for row in prompts
            ]

    npu = SimpleNamespace(
        device_count=lambda: 1,
        get_device_name=lambda index: "test",
        synchronize=lambda: events.append("sync"),
        reset_peak_memory_stats=lambda: events.append("reset"),
        max_memory_allocated=lambda: 100,
    )
    for name, members in {
        "torch": {"npu": npu},
        "torch_npu": {"npu": npu},
        "torch_npu.utils": {"get_cann_version": lambda key: "fixture"},
        "vllm.inputs": {"tokens_input": list},
        "vllm_gr.entrypoints.gr": {"GRLLM": Engine},
        "vllm_gr.sampling_params": {"BeamSearchParams": SimpleNamespace},
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**members))

    def version(name):
        if name == "vllm-ascend":
            if ascend == "absent":
                raise PackageNotFoundError(name)
            return ascend
        return "fixture"

    monkeypatch.setattr(workload, "version", version)
    monkeypatch.setattr(
        workload,
        "time",
        SimpleNamespace(perf_counter_ns=clock, perf_counter=lambda: 0, time_ns=lambda: 1),
    )
    raw = workload.collect(config)
    assert raw["env"]["versions"]["vllm-ascend"] == ascend
    case = raw["cases"]["b2n128"]
    trial = ["sync", "time", "search", *range(128), *range(128), "sync", "time"]
    assert events == [*trial, "snapshot", "reset", *trial, "snapshot", *trial, "snapshot", "close"]
    assert case["before"]["replays"] == {"TND": 1, "decode": 2}
    assert case["samples"][0]["graph_after"]["replays"] == {"TND": 2, "decode": 4}
    assert case["after"]["replays"] == {"TND": 3, "decode": 6}
    assert [s["i"] for s in case["samples"]] == [1, 2]
    for sample in case["samples"]:
        assert sample["ms"] == 259
        assert sample["ranked"][1][-1] == [[200, 127, 201, 202, 203], -127.0]


@pytest.mark.parametrize("fault", ["order", "missing", "duplicate", "illegal", "infinite", "nan"])
def test_reject_corrupt_results_in_any_row(fault):
    ids = [[1], [2]]
    outputs = [SimpleNamespace(prompt_token_ids=row) for row in ids]
    valid = {(200, i, 201, 202, 203) for i in range(128)}
    consumed = [[(list(seq), -1.0, "sid") for seq in sorted(valid)] for _ in ids]
    last = consumed[-1]
    if fault == "order":
        outputs.reverse()
    elif fault == "missing":
        last.pop()
    elif fault == "duplicate":
        last[-1] = last[0]
    elif fault == "illegal":
        last[-1][0][2] = 999
    else:
        last[-1] = (last[-1][0], float("inf" if fault == "infinite" else "nan"), "sid")
    with pytest.raises(ValueError):
        workload._record(0, ids, outputs, consumed, 1.0, valid)


def test_single_text_edit_in_final_beam_changes_only_the_text_digest():
    ids = [[1], [2]]
    outputs = [SimpleNamespace(prompt_token_ids=row) for row in ids]
    valid = {(200, i, 201, 202, 203) for i in range(128)}
    beams = [[(list(seq), -1.0, "sid") for seq in sorted(valid)] for _ in ids]
    original = workload._record(0, ids, outputs, beams, 1.0, valid)
    tokens, score, _ = beams[-1][-1]
    beams[-1][-1] = tokens, score, "changed"
    edited = workload._record(0, ids, outputs, beams, 1.0, valid)
    assert edited.pop("texts") != original.pop("texts")
    assert edited == original


def test_worker_checks_selected_checkout_and_preserves_raw_observations(
    tmp_path, monkeypatch, config
):
    """An editable install must not silently supply part of the selected checkout."""
    grader = load_task_module("vllm-gr-onerec-npu", "grader")
    monkeypatch.setitem(sys.modules, "grader", grader)
    monkeypatch.setitem(sys.modules, "baseline", workload)
    worker = load_task_module("vllm-gr-onerec-npu", "worker")
    runner = load_task_module("vllm-gr-onerec-npu", "benchmark")
    source = tmp_path / "clean"
    package = source / "vllm_gr"
    package.mkdir(parents=True)
    init = package / "__init__.py"
    init.touch()
    plan = runner.prepare(
        SimpleNamespace(warmup=1, samples=2, pairs=2, timeout_seconds=60, min_improvement_pct=1),
        {arm: source for arm in grader.ARMS},
        config,
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    digest = grader.sha256(plan_path)
    monkeypatch.chdir(source)
    monkeypatch.setenv("INFERRSI_ONEREC_ASSETS", "{}")
    monkeypatch.setenv("INFERRSI_RESULT_PATH", str(tmp_path / "result.json"))
    monkeypatch.setitem(sys.modules, "vllm_gr", SimpleNamespace(__file__=str(init)))
    version = SimpleNamespace(__file__=str(tmp_path / "other" / "_version.py"))
    monkeypatch.setitem(sys.modules, "vllm_gr._version", version)

    def collect(settings):
        assert settings["shapes"] == grader.SHAPES and settings["repeats"] == 2
        return {
            "cases": {f"b{b}n{n}": {"samples": [{"ms": 2}, {"ms": 4}]} for b, n in grader.SHAPES}
        }

    monkeypatch.setattr(worker, "collect", collect)
    with pytest.raises(ValueError, match="vllm_gr._version"):
        worker.main(plan_path, digest, "001-baseline", "baseline")
    assert not (tmp_path / "result.json").exists()
    version.__file__ = str(package / "_version.py")
    worker.main(plan_path, digest, "001-baseline", "baseline")
    data = tmp_path / "observations.json.gz"
    assert grader.read(data)["plan_sha256"] == digest
    assert grader.read(tmp_path / "result.json") == {
        "metrics": {"cycle_ms": 18.0},
        "sha256": grader.sha256(data),
    }
    init.write_text("# changed during the run", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        worker.main(plan_path, digest, "002-candidate", "candidate")
