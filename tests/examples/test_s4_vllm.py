"""CPU contract checks for the retained vLLM protocol and its engine counters."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.harness.evaluator._s4_matrix import matrix
from inferrsi.harness.executor.serving.hardware import configure_hardware

PROTOCOL = Path(__file__).resolve().parents[2] / "trace/s4_vllm"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, PROTOCOL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_foreground_launch_uses_only_the_preselected_profile(tmp_path, monkeypatch):
    task = json.loads((PROTOCOL / "task.json").read_text())
    config = {"model_path": "/local/model", "port": 8081}
    configure_hardware({"conditions": {"effective_config": config}}, task)
    launch = _module("launch")
    invoked = []
    monkeypatch.setattr(launch.os, "execvpe", lambda *args: invoked.append(args))
    receipt = tmp_path / "service.json"
    launch.launch(config, receipt)
    executable, args, env = invoked[0]
    assert args[:3] == [executable, "serve", "/local/model"]
    assert args[3:-4] == task["hardware_profiles"]["single_gpu"]["serve_args"]
    assert args[-4:] == ["--host", "127.0.0.1", "--port", "8081"]
    assert env["HF_HUB_OFFLINE"] == "1"
    assert json.loads(receipt.read_text())["endpoint"] == "http://127.0.0.1:8081"


def _prompts():
    prompts = []
    for req in matrix("short"):
        ids = [req.ordinal] * req.input_tokens
        if req.kind == "P":
            ids[:req.prefix_tokens] = prompts[-2][:req.prefix_tokens]
        prompts.append(ids)
    return prompts


def test_frozen_prefix_boundary():
    client, prompts = _module("client"), _prompts()
    client.validate_inputs("short", prompts)
    prompts[2][256] = prompts[0][256]
    with pytest.raises(ValueError, match="prefix boundary"):
        client.validate_inputs("short", prompts)
    prompts = _prompts()
    for i in (4, 6):
        prompts[i][:256] = prompts[0][:256]
    with pytest.raises(ValueError, match="Repeated S4 prefix"):
        client.validate_inputs("short", prompts)


def _stream(key, prompt, tokens):
    choice = {
        "index": 0, "prompt_token_ids": prompt, "token_ids": tokens, "finish_reason": "length",
        "logprobs": {"tokens": ["token_id:7"], "token_logprobs": [-0.1],
                     "top_logprobs": [{"token_id:7": -0.1, "token_id:8": -3.0}]},
    }
    usage = {"prompt_tokens": len(prompt), "completion_tokens": len(tokens)}
    for item in ({"choices": [choice]}, {"choices": [], "usage": usage}):
        yield b"data: " + json.dumps({"id": "cmpl-" + key, **item}).encode()
    yield b"data: [DONE]"


def test_stream_binds_prompt_probabilities_and_terminal_usage():
    client = _module("client")
    events = list(_stream("key", [2], [7]))
    output = []
    client.consume(events, "key", [2], 1, 2, lambda *args: output.append(args))
    assert output == [(7, [[7, -0.1], [8, -3.0]])]
    for invalid in (events[:-1], events[::2], events[:1] + events,
                    _stream("other", [2], [7]), _stream("key", [3], [7]),
                    _stream("key", [2], [8])):
        with pytest.raises(ValueError):
            client.consume(invalid, "key", [2], 1, 2, lambda *_: None)


def test_resident_launch_and_observed_counts(tmp_path, monkeypatch):
    client, requests = _module("client"), matrix("short")
    prompts = _prompts()
    launch = dict(service_id="owner", revision="parent", conditions={}, effective_config={})
    scope = {"config": {"profile": "short"}, "binding": dict(launch, revision="patch")}
    context = tmp_path / "context.json"
    context.write_text(json.dumps(scope))
    monkeypatch.setenv("INFERRSI_S4_CONTEXT", str(context))
    monkeypatch.setenv("INFERRSI_BOX_STAGE", "measure")
    monkeypatch.setenv("S4_VLLM_TELEMETRY", str(tmp_path))
    receipt = tmp_path / "service.json"
    receipt.write_text('{"endpoint":"http://127.0.0.1:8000"}')
    salts = []
    telemetry = {"launch": launch, "preemptions": 0}

    class Connection(list):
        status = 200

        def request(self, method, path, data, headers):
            assert (method, path) == ("POST", "/v1/completions")
            body = json.loads(data)
            key = headers["X-Request-Id"]
            assert body["request_id"] == key
            salts.append(body["cache_salt"])
            count = body["max_tokens"]
            self.extend(_stream(key, body["prompt"], [7] * count))
            facts = dict(telemetry, request_id=key, output_tokens=count, cached_tokens=0)
            (tmp_path / f"{key}.json").write_text(json.dumps(facts))

        def getresponse(self):
            return self

        def close(self):
            pass

    def measure(_, send):
        for req in requests[:3]:
            tokens = []
            assert send(req, 0, tokens.append)["binding"] == scope["binding"]
            assert tokens == [7] * req.output_tokens

    monkeypatch.setattr(client, "HTTPConnection", lambda *_: Connection())
    monkeypatch.setattr(client, "measure", measure)
    workload = {"model": "model", "prompts": prompts}
    client.run(receipt, None, workload)
    assert salts[0] == salts[2] != salts[1]
    for telemetry in (dict(launch=launch, preemptions=1),
                      dict(launch=dict(launch, service_id="foreign"), preemptions=0)):
        with pytest.raises(ValueError, match="engine telemetry"):
            client.run(receipt, None, workload)


def test_scheduler_counts_only_committed_decode_overlap(tmp_path, monkeypatch):
    class Scheduler:
        def __init__(self):
            self.scheduler_config = SimpleNamespace(async_scheduling=False)
            self.vllm_config = SimpleNamespace(
                speculative_config=None, kv_transfer_config=None,
                model_config=SimpleNamespace(logprobs_mode="raw_logprobs"),
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=1, data_parallel_size=1, pipeline_parallel_size=1,
                    enable_expert_parallel=False,
                ),
            )

        def update_from_output(self, step, outputs):
            return {0: SimpleNamespace(outputs=outputs)}

    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler",
                        SimpleNamespace(Scheduler=Scheduler))
    launch = tmp_path / "launch.json"
    monkeypatch.setenv("INFERRSI_ATTEMPT_REQUEST", str(launch))
    monkeypatch.setenv("S4_VLLM_TELEMETRY", str(tmp_path))
    scheduler_type = _module("s4_scheduler").S4Scheduler
    profile = json.loads((PROTOCOL / "task.json").read_text())["hardware_profiles"]["single_gpu"]
    binding = {"service_id": "local", "effective_config": {"hardware_profile": profile}}
    profile["parallelism"]["dp"] = 2
    launch.write_text(json.dumps(binding))
    with pytest.raises(ValueError, match="parallelism"):
        scheduler_type()
    profile["parallelism"]["dp"] = 1
    launch.write_text(json.dumps(binding))
    scheduler = scheduler_type()
    keys = [f"cmpl-{'a' * 32}-0", f"cmpl-{'b' * 32}-0-0123abcd"]
    step = SimpleNamespace(num_scheduled_tokens=keys, finished_req_ids=[])
    for computed, emitted in ((4, 0), (8, 1), (9, 2)):
        scheduler.requests = {
            key: SimpleNamespace(
                num_computed_tokens=computed, num_prompt_tokens=8, num_output_tokens=emitted,
                is_finished=lambda: emitted == 2, num_cached_tokens=0, num_preemptions=0,
                sampling_params=SimpleNamespace(logprobs=5),
            ) for key in keys
        }
        outputs = [SimpleNamespace(request_id=k, new_token_ids=[7]) for k in keys if emitted]
        scheduler.update_from_output(step, outputs)
    for key in keys:
        facts = json.loads((tmp_path / f"{key[5:37]}.json").read_text())
        assert (facts["chunks"], facts["overlap_steps"], facts["kv_tokens"]) == (2, 1, 9)
        assert facts["launch"] == binding


def test_isolated_client_resets_and_primes_only_p(tmp_path, monkeypatch):
    client = _module("client")
    receipt = tmp_path / "service.json"
    receipt.write_text('{"endpoint":"http://127.0.0.1:8000"}')
    binding = {"service_id": "fixture"}
    monkeypatch.setenv("INFERRSI_S4_LOAD", json.dumps({"binding": binding, "isolated_mixed": {}}))
    monkeypatch.setenv("S4_VLLM_TELEMETRY", str(tmp_path))
    calls = []
    success = True
    hits = 1024

    class Connection(list):
        status = 200

        def request(self, method, path, data=None, headers=None):
            if data is None:
                assert method == "POST"
                assert path == "/reset_prefix_cache?reset_running_requests=false"
                calls.append("reset")
                return
            body = json.loads(data)
            key = body["request_id"]
            tokens = [7] * body["max_tokens"]
            self.extend(_stream(key, body["prompt"], tokens))
            calls.append(body["cache_salt"])
            facts = {"launch": binding, "request_id": key, "preemptions": 0,
                     "input_tokens": len(body["prompt"]), "output_tokens": len(tokens),
                     "top_k": 0, "cached_tokens": hits if len(body["prompt"]) == 2048 else 0}
            (tmp_path / f"{key}.json").write_text(json.dumps(facts))

        def getresponse(self):
            return self

        def read(self):
            return json.dumps({"success": success})

        def close(self):
            pass

    def measure(_, send, *, prepare):
        prepare("S", ())
        assert prepare("P", tuple(range(1024)))["primed_tokens"] == 1024
        request = client.SimpleNamespace(kind="P", output_tokens=24, token_ids=range(2048))
        assert send(request, 0, lambda *_: None)["cached_tokens"] == 1024

    monkeypatch.setattr(client, "HTTPConnection", lambda *_: Connection())
    monkeypatch.setattr(client, "measure", measure)
    client.run(receipt, None, {"model": "test"})
    assert calls[:2] == ["reset", "reset"] and calls[2] == calls[3]
    hits = 2048
    (tmp_path / "request.json").write_text(json.dumps(binding))
    with monkeypatch.context() as diagnostic:
        diagnostic.setenv("INFERRSI_ATTEMPT_REQUEST", str(tmp_path / "request.json"))
        diagnostic.setenv("INFERRSI_S4_DIAGNOSTIC", "{}")
        case = next(r for r in client.matrix("mixed") if r.kind == "P")
        req = SimpleNamespace(**vars(case), media=None, token_ids=range(2048))
        diagnostic.setattr(client, "diagnostic_load", lambda prepare, send: send(req))
        with pytest.raises(ValueError, match="prefix reuse"):
            client.run(receipt, None, {"model": "test"})
    success = False
    with pytest.raises(ValueError, match="reset"):
        client.run(receipt, None, {"model": "test"})
