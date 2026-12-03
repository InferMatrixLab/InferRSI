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
    result = trial.summarize_acceptance([counters(0, 0, 0)])
    assert result["num_draft_tokens"] == 0
    assert result["mean_acceptance_length"] is None
    assert result["draft_acceptance_rate"] is None
    assert trial.summarize_acceptance([counters(0, 7, 1)])["mean_acceptance_length"] == 1


def test_two_trials_and_parity(monkeypatch, tmp_path):
    prompts = tmp_path / "prompts.json"
    prompts.write_text('["first", "second"]')
    args = Namespace(
        prompts=prompts, model="target", base_url="http://localhost/v1", max_tokens=3, concurrency=1
    )
    calls = []
    stats = None

    def respond(request, timeout):
        body = json.loads(request.data)
        calls.append(body["prompt"])
        assert request.full_url.endswith("/v1/completions")
        assert body["temperature"] == 0 and body["return_token_ids"] and body["ignore_eos"]
        result = {
            "choices": [{"token_ids": [1, 2, 3]}],
            "metrics": {"generation_time_ms": 12, "speculative_decoding": stats},
        }
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(trial, "urlopen", respond)
    baseline = trial.measure(args)
    assert baseline["speculative_decoding"] is None
    stats = counters(1, 5, 2)
    mtp = trial.measure(args)
    assert calls == ["first", "first", "second"] * 2
    assert mtp["metrics"]["mean_tpot_ms"] == 6
    assert mtp["metrics"]["output_tokens_per_second"] > 0
    assert mtp["speculative_decoding"]["num_spec_steps"] == 4
    trial.check_parity(baseline, mtp)
    mtp["requests"][1]["token_ids"][2] = 99
    with pytest.raises(ValueError, match="request 1, token 2: expected 3, got 99"):
        trial.check_parity(baseline, mtp)
    mtp["protocol"]["concurrency"] = 2
    with pytest.raises(ValueError, match="different workload"):
        trial.check_parity(baseline, mtp)
