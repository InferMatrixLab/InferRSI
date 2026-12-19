"""Offline regression checks for the issue-scoped reviewed deployment configuration."""

import copy
import json
from decimal import Decimal
from unittest.mock import Mock

import pytest

from inferrsi.apps.integrations.anthropic import anthropic_agent as agent
from tools.skill_eval.pr import auto
from tools.skill_eval.pr import core as pr
from tools.skill_eval.pr.budget import Binding, BudgetError, Genesis, Ledger, reserve

# Freeze observation time: an expired deployment must not make CI depend on wall time.
OBSERVED = 1793184828


@pytest.fixture
def deployed():
    return auto.configuration(now=OBSERVED)


@pytest.fixture
def legacy_deployed(deployed):
    """Explicit pre-recovery six-request policy; never inferred from current config."""
    value = copy.deepcopy(deployed)
    value["provider"]["client"].update(
        kind=agent.KIND, max_requests=6, max_request_bytes=131072)
    value["provider_sha256"] = pr.fingerprint(value["provider"])
    return value


def test_deployment_identity_and_expiry_are_closed(deployed):
    assert deployed["repository_id"] == 1409534281
    assert deployed["operators"] == ["Dong1017"]
    assert deployed["label"] == "skill-eval:execute"
    expected = {"133": "be3164546eb76d073ccd3ddd29cfd18794955bd0",
                "159": "727d31e55f496c53fbf02cf4f624008487de27cb",
                "160": "1fdbd8adc35e2df7439c3cd74780f869d2d6e668"}
    assert set(deployed["anchors"]) == set(expected)
    for number, sha in expected.items():
        assert deployed["anchors"][number] == {
            "ref": f"refs/heads/skill-eval-budget/1409534281/{number}",
            "genesis_commit": sha, "checkpoint_commit": sha}
    assert deployed["schema_version"] == 2
    assert deployed["daily_budget"] == {
        "currency": "USD", "amount": "1000", "timezone": "Asia/Shanghai",
        "anchor": {
            "ref": "refs/heads/skill-eval-budget/1409534281/daily",
            "genesis_commit": "1d3df4ea3924c2b4ce92f051becf566839d66c9c",
            "checkpoint_commit": "1d3df4ea3924c2b4ce92f051becf566839d66c9c"}}
    assert deployed["expires_at"] == OBSERVED + 86400
    assert deployed["provider"]["pricing"]["expires_at"] == deployed["expires_at"]
    assert deployed["provider_sha256"] == pr.fingerprint(deployed["provider"])
    with pytest.raises(ValueError, match="expired"):
        auto.configuration(now=deployed["expires_at"])
    with pytest.raises(BudgetError, match="genesis"):
        auto.ledger_store(Mock(), deployed, 161)


def test_deployment_uses_existing_client_and_no_secret_config(deployed):
    provider = deployed["provider"]
    agent.validate_spec(provider["model"], provider["client"])
    assert provider["model"] == {"name": "claude-opus-5-5", "effort": "not_applicable"}
    assert provider["client"]["endpoint"] == agent.ENDPOINT
    assert provider["client"]["kind"] == agent.FULL_CONTEXT_KIND
    assert provider["client"]["max_requests"] == 1
    assert provider["client"]["max_output_tokens"] == 4096
    assert provider["client"]["max_request_bytes"] == 262144
    assert provider["client"]["max_read_bytes"] == 32768
    assert provider["client"]["max_tool_calls"] == 12
    assert provider["limits"] == {"token_stop_new_trials": 200000}
    assert provider["pricing"]["group"] == "default"
    assert provider["pricing"]["max_input_tokens"] == agent.MODEL_CONTEXT["claude-opus-5-5"]
    assert provider["pricing"]["rates"] == {
        "input": "8", "output": "40", "cache_read": "0.4", "cache_write": "10"}
    assert provider["pricing"]["request_fee"] == "0"
    assert "key" not in json.dumps(deployed).lower()


def test_legacy_six_request_pair_reservation_fits_audited_residuals(legacy_deployed):
    deployed = legacy_deployed
    value = pr.provider_reservation({"provider_config": deployed["provider"],
                                    "estimated_calls": 2,
                                    "comparisons": [{"plan_sha256": "a" * 64, "calls": 2}]},
                                   now=OBSERVED)
    assert value["per_request"] == "10.17"  # ceil cents of 10 + 4096 * 40 / 1M
    assert value["requests"] == 12 and value["amount"] == "122.04"
    total_remaining = 0
    for number, legacy, remaining in [(159, 680000, 199320000), (160, 63530000, 136470000)]:
        store, key = auto.ledger_store(Mock(), deployed, number)
        assert store.anchor.genesis_commit == store.anchor.checkpoint_commit
        ledger = Ledger(key, Genesis(deployed["review_evidence"], legacy))
        assert ledger.remaining == remaining
        total_remaining += remaining
        binding = Binding("a" * 64, "offline.1", int(Decimal(value["amount"]) * 1000000))
        charged = reserve(ledger, binding)
        assert charged.remaining == remaining - 122040000
        # Even a new plan cannot reset the cumulative PR allowance.
        with pytest.raises(BudgetError, match="exhausted"):
            reserve(charged, Binding("b" * 64, "offline.2", binding.worst_case))
    assert total_remaining == 335790000 < 400000000


def test_current_pair_preserves_prior_reservation_and_fits_remaining_budget(deployed):
    value = pr.provider_reservation({"provider_config": deployed["provider"],
                                    "estimated_calls": 2,
                                    "comparisons": [{"plan_sha256": "a" * 64, "calls": 2}]},
                                   now=OBSERVED)
    assert value["per_request"] == "10.17"
    assert value["requests"] == 2 and value["amount"] == "20.34"
    _, key = auto.ledger_store(Mock(), deployed, 133)
    # Keep the entire prior failed-pair reservation: no refund or reset.
    ledger = Ledger(key, Genesis(deployed["review_evidence"], 122040000))
    assert ledger.remaining == 77960000
    charged = reserve(ledger, Binding("a" * 64, "offline.recovery", 20340000))
    assert charged.remaining == 57620000
    with pytest.raises(BudgetError, match="exhausted"):
        reserve(charged, Binding("b" * 64, "offline.too-large", 77960000))


@pytest.mark.parametrize("mode", ["addition", "update"])
def test_deployment_provider_prepares_a_complete_pair_without_execution(tmp_path, deployed, mode):
    from tests.fixtures.skill_eval_pr_support import setup

    repo, mapping, identity = setup(tmp_path, mode, ids=("one",))
    plan = pr.prepare(repo, mapping, identity, tmp_path / "planned",
                      provider=deployed["provider"])
    assert plan["estimated_calls"] == 2
    assert plan["reservation"]["amount"] == "20.34"
    assert plan["reservation"]["requests"] == 2
    assert plan["limits"]["token_stop_new_trials"] == 200000
    assert plan["provider_config"] == deployed["provider"]
    assert plan["comparisons"][0]["mode"] == mode
    assert not list((tmp_path / "planned/selected/results").iterdir())
