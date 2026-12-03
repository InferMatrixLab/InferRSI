import io
import json
from argparse import Namespace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "vllm_spec_decode"
spec = spec_from_file_location("vllm_spec_trial", EXAMPLE / "trial.py")
trial = module_from_spec(spec)
spec.loader.exec_module(trial)


def counters(accepted, proposed, steps):
    return {
        "num_accepted_draft_tokens": accepted,
        "num_draft_tokens": proposed,
        "num_spec_steps": steps,
    }


def test_weighted_acceptance():
    result = trial.summarize_acceptance([counters(7, 7, 1), counters(38, 364, 52)])
    assert result["draft_acceptance_rate"] == pytest.approx(45 / 371)
    assert result["mean_acceptance_length"] == pytest.approx(1 + 45 / 53)


def test_missing_and_zero():
    assert trial.summarize_acceptance([counters(1, 1, 1), None]) is None
    assert trial.summarize_acceptance([{"num_draft_tokens": 7}]) is None
    result = trial.summarize_acceptance([counters(0, 0, 0)])
    assert result["num_draft_tokens"] == 0
    assert result["mean_acceptance_length"] is None
    assert result["draft_acceptance_rate"] is None
    rejected = trial.summarize_acceptance([counters(0, 7, 1)])
    assert rejected["mean_acceptance_length"] == 1
    assert rejected["draft_acceptance_rate"] == 0


@pytest.mark.parametrize("short_ids", [[], [42]])
def test_two_trials_and_parity(monkeypatch, tmp_path, short_ids):
    prompts = tmp_path / "prompts.json"
    prompts.write_text('["first", "second"]')
    args = Namespace(
        prompts=prompts,
        model="target",
        model_revision="weights-A",
        tokenizer_revision="tokenizer-A",
        base_url="http://localhost/v1",
        max_tokens=3,
        concurrency=1,
    )
    calls = []
    stats = None

    long_ids = [1, 2, 3]

    def respond(request, timeout):
        body = json.loads(request.data)
        calls.append(body["prompt"])
        assert request.full_url.endswith("/v1/completions")
        assert body["temperature"] == 0 and body["return_token_ids"] and body["ignore_eos"]
        ids = short_ids if body["prompt"] == "first" else long_ids
        result = {
            "choices": [{"token_ids": ids, "finish_reason": "length"}],
            "metrics": {
                "generation_time_ms": 12 if len(ids) > 1 else None,
                "speculative_decoding": stats,
            },
        }
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(trial, "urlopen", respond)
    baseline = trial.measure(args)
    assert baseline["speculative_decoding"] is None
    stats = counters(1, 5, 2)
    mtp = trial.measure(args)
    assert calls == ["first", "first", "second"] * 2
    assert mtp["metrics"]["mean_tpot_ms"] == 6
    assert mtp["requests"][0]["tpot_ms"] is None
    assert mtp["metrics"]["tpot_valid_requests"] == 1
    assert mtp["metrics"]["measured_requests"] == 2
    assert mtp["metrics"]["output_tokens"] == len(short_ids) + 3
    assert (
        mtp["metrics"]["output_tokens_per_second"]
        == (len(short_ids) + 3) / mtp["metrics"]["elapsed_seconds"]
    )
    assert mtp["speculative_decoding"]["num_spec_steps"] == 4
    trial.check_parity(baseline, mtp)
    for field, value in (
        ("prompt_id", "different"),
        ("finish_reason", "stop"),
        ("stop_reason", 17),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(mtp["requests"][1], field, value)
            with pytest.raises(ValueError, match="request 1"):
                trial.check_parity(baseline, mtp)
    mtp["requests"][1]["token_ids"][2] = 99
    with pytest.raises(ValueError, match="request 1, token 2: expected 3, got 99"):
        trial.check_parity(baseline, mtp)
    for field in ("model_revision", "tokenizer_revision", "concurrency"):
        with monkeypatch.context() as patch:
            patch.setitem(mtp["protocol"], field, "different")
            with pytest.raises(ValueError, match="different workload"):
                trial.check_parity(baseline, mtp)
    long_ids = short_ids
    no_valid_rows = trial.measure(args)["metrics"]
    assert no_valid_rows["mean_tpot_ms"] is None
    assert no_valid_rows["tpot_valid_requests"] == 0
