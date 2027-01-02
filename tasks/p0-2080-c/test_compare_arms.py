"""Small dependency-free checks for the four-arm replay."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def test_four_arm_result_has_expected_rows_and_guards() -> None:
    result = json.loads((ROOT / "four_arm_result.json").read_text())
    assert len(result["rows"]) == 7
    assert result["first_choice_changes"]["current_to_analyzer_only"] == 1
    assert result["first_choice_changes"]["current_to_knowledge_only"] == 0
    assert result["displacement_guard"]["displaced_viable_candidate"] is True
    assert result["displacement_guard"]["displaced_site"] == "guard.first"
    assert result["displacement_guard"]["retained_third_ranked_incumbent"] is True
    assert result["displacement_guard"]["retained_site"] == "guard.first"
    assert result["displacement_guard"]["baseline_top3"] == [
        "guard.third", "guard.second", "guard.first"
    ]
    assert result["displacement_guard"]["forced_top3"][0] == "guard.new"
    assert result["displacement_guard"]["protected_top3"] == result["displacement_guard"]["baseline_top3"]
    assert result["knowledge_content_ablation"]["knowledge_only_statuses"] == ["not_run"]
    assert {row["reason"] for row in result["knowledge_content_ablation"]["bindings"]} \
        == {"incomplete_record_content"}
    assert result["quality"]["known_labels"] == 0


def test_saved_result_is_json_and_declares_inconclusive_quality() -> None:
    path = ROOT / "four_arm_result.json"
    payload = json.loads(path.read_text())
    assert payload["schema"] == "inferrsi.issue2080.offline_four_arm.v1"
    assert payload["quality"]["performance_measurements"] == 0
    assert "INCONCLUSIVE" in payload["quality"]["interpretation"]


def test_replay_script_is_syntax_valid() -> None:
    ast.parse((ROOT / "compare_arms.py").read_text())
