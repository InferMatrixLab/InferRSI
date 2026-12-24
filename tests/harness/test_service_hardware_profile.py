"""Task preparation selects one deployment independently of the S4 workload."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from inferrsi.harness.evaluator._s4_matrix import matrix
from inferrsi.harness.executor.serving._plan import validate_service_settings
from inferrsi.harness.executor.serving.hardware import configure_hardware
from tests.fixtures.service_reuse import settings
from tests.harness.test_s4 import configuration

TASKS = Path(__file__).resolve().parents[2] / "src/inferrsi/benchmark/tasks"


def _task(kind="ttft"):
    return json.loads((TASKS / f"qwen4-35b-{kind}-npu/task.json").read_text())


@pytest.mark.parametrize("factory", [settings, configuration])
def test_npu_profile_is_resolved_once_before_service_launch(factory):
    task, config = _task(), factory()
    original = deepcopy(config)
    configure_hardware(config, task)
    validate_service_settings(config)
    conditions = config["conditions"]
    assert conditions["model"] == task["hardware_profiles"]["a2"]["model"]
    assert conditions["topology"] == {
        "hardware_profile": "a2", "devices": 2,
        "parallelism": {"tp": 2, "pp": 1, "dp": 1, "expert_parallel": True},
    }
    effective = conditions["effective_config"]
    assert effective["mode"] == "fixture"
    assert effective["hardware_profile"] == task["hardware_profiles"]["a2"]
    task["hardware_profiles"]["a2"]["serve_args"].clear()
    assert "--enable-expert-parallel" in effective["hardware_profile"]["serve_args"]
    assert config["sampling"] == original["sampling"]
    assert config["scenarios"] == original["scenarios"]
    assert config["commands"] == original["commands"]


def test_pd_profile_keeps_both_roles_without_scaling_the_matrix():
    task, config = _task("pd-decode"), configuration()
    with pytest.raises(ValueError, match="reserved_unverified"):
        configure_hardware(config, task, profile="a3")
    configure_hardware(config, task, profile="a3", allow_unverified_profile=True)
    validate_service_settings(config)
    topology = config["conditions"]["topology"]
    assert topology["devices"] == 4
    assert topology["prefill"]["parallelism"]["pp"] == 2
    assert topology["decode"]["parallelism"]["dp"] == 2
    assert config["sampling"]["s4"]["concurrency"] == 2
    assert len(matrix(config["sampling"]["s4"]["profile"])) == 32
    assert config["scenarios"][0]["requests"] == 32


@pytest.mark.parametrize("field,value", [
    ("devices", 8), ("parallelism", {"tp": 2, "pp": 1, "dp": True, "expert_parallel": True}),
    ("serve_args", ["--tensor-parallel-size=4", "--enable-expert-parallel"]),
    ("serve_args", ["-tp", "2"]), ("env", {"FLAG": 1}),
])
def test_inconsistent_profile_is_rejected_before_dispatch(field, value):
    task = _task()
    task["hardware_profiles"]["a2"][field] = value
    with pytest.raises(ValueError):
        configure_hardware(configuration(), task)


def test_profile_and_native_box_cannot_disagree_on_parallelism():
    config = configuration()
    configure_hardware(config, _task())
    args = {"tensor_parallel_size": 2, "enable_expert_parallel": True}
    config["box_adapter"] = {"native_serve": {"engine_args": args}}
    validate_service_settings(config)
    args["tensor_parallel_size"] = 1
    with pytest.raises(ValueError, match="Box"):
        validate_service_settings(config)
    del config["box_adapter"]
    config["conditions"]["topology"]["parallelism"]["tp"] = 1
    with pytest.raises(ValueError, match="topology"):
        validate_service_settings(config)


def test_existing_effective_config_cannot_override_the_selected_profile():
    config = configuration()
    config["conditions"]["effective_config"]["tensor_parallel_size"] = 4
    configure_hardware(config, _task())
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        validate_service_settings(config)


def test_prefill_and_decode_use_their_own_box_device_lists():
    config = configuration()
    configure_hardware(config, _task("pd-decode"))
    pd = {"prefill": {"devices": [0, 1]}, "decode": {"devices": [2, 3]}}
    config["box_adapter"] = {
        "native_serve": {"pd": pd, "engine_args": {"enable_expert_parallel": True}}
    }
    validate_service_settings(config)
    pd["decode"]["devices"].pop()
    with pytest.raises(ValueError, match="Box"):
        validate_service_settings(config)
