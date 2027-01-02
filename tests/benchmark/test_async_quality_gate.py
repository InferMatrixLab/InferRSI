import pytest

from inferrsi.benchmark.async_quality_gate import validate_async_quality_receipt


def receipt():
    digest = "a" * 64
    return {
        "status": "completed",
        "events": {"expected": 2, "completed": 2},
        "source_ranks": [0, 1],
        "artifacts": {"pcm": {"sha256": digest, "reference_sha256": digest},
                      "video": {"sha256": digest, "reference_sha256": digest}},
        "fallback": {"mode": "none", "status": "not_used", "score_eligible": True},
        "model_performance_score_eligible": True,
        "execution_acceleration_seconds": 10.0,
    }


def test_async_quality_gate_checks_completion_rank_order_and_parity():
    result = validate_async_quality_receipt(receipt(), expected_ranks=[0, 1])
    assert result["verdict"] == "PASS" and result["model_performance_score_eligible"]
    assert result["execution_acceleration_seconds"] == 10.0


def test_async_quality_gate_rejects_pcm_or_video_hash_mismatch():
    value = receipt()
    value["artifacts"]["pcm"]["reference_sha256"] = "b" * 64
    assert validate_async_quality_receipt(value)["verdict"] == "FAIL"


def test_async_quality_gate_accepts_equivalent_digest_prefixes():
    value = receipt()
    value["artifacts"]["pcm"]["sha256"] = "sha256:" + "A" * 64
    value["artifacts"]["pcm"]["reference_sha256"] = "a" * 64
    assert validate_async_quality_receipt(value)["verdict"] == "PASS"


def test_async_quality_gate_requires_safe_cold_fallback():
    value = receipt()
    value["status"] = "fallback"
    value["fallback"] = {"mode": "cold", "status": "completed", "score_eligible": False}
    result = validate_async_quality_receipt(value)
    assert result["verdict"] == "FAIL" and not result["model_performance_score_eligible"]
    value["fallback"]["score_eligible"] = True
    with pytest.raises(ValueError, match="Cold fallback"):
        validate_async_quality_receipt(value)


@pytest.mark.parametrize("mode", ["none", "hot"])
def test_async_quality_gate_failed_fallback_cannot_score(mode):
    value = receipt()
    value["fallback"] = {"mode": mode, "status": "failed", "score_eligible": True}
    result = validate_async_quality_receipt(value)
    assert result["verdict"] == "FAIL"
    assert not result["model_performance_score_eligible"]
