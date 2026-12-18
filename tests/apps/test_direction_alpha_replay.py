"""Offline alpha tables use the session's own selection rules."""

import json
import math

import pytest

from tools.experiments import direction_alpha_replay as replay


def test_bonus_table_reports_the_bonus_and_the_alpha_matching_a_gain():
    rows = replay.bonus_table((0.05, 1.0), (6, 9, 20, 1), arms=3)
    # With 20 attempts all three get six pulls, and two mechanisms get a seventh.
    assert [(row["attempts"], row["pulls_per_mechanism"], row["mechanisms_with_extra_pull"])
            for row in rows] == [(6, 2, 0), (9, 3, 0), (20, 6, 2)]
    root = math.sqrt(2 * math.log(7) / 2)
    assert rows[0]["bonus"] == {"0.05": pytest.approx(0.05 * root), "1.0": pytest.approx(root)}
    # alpha_for_gain is the coefficient that makes the bonus equal to that gain.
    for text, alpha in rows[0]["alpha_for_gain"].items():
        assert alpha == pytest.approx(float(text) / root, abs=1e-6)
    assert list(rows[0]["alpha_for_gain"]) == [str(gain) for gain in replay.GAIN_SCALES]


def test_a_large_bonus_reproduces_round_robin_and_a_small_one_follows_the_reward():
    arms = replay.SCENARIOS["one-good"]
    even = replay.simulate("one-good", arms, 1000.0, attempts=8, repeats=40, seed=1)
    assert even["alpha"] == 1000.0
    assert even["departs_from_round_robin"] == 0.0 and even["score_based_decisions"] == 5
    focused = replay.simulate("one-good", arms, 0.02, attempts=8, repeats=200, seed=1)
    assert focused["departs_from_round_robin"] > 0.9 and focused["score_based_decisions"] == 5
    assert focused["best_arm_share"] > even["best_arm_share"] + 0.3
    assert focused["mean_reward"] > even["mean_reward"] + 0.1
    # Equal pulls leave the bonus equal, so round-robin keeps 3 of 8 attempts on the good arm.
    assert even["best_arm_share"] == pytest.approx(3 / 8)
    assert replay.simulate("one-good", arms, 0.02, 8, 200, 1) == focused
    # The reference is the diagnostic round-robin sequence a session report replays.
    assert replay._reference(8) == [0, 1, 2, 0, 1, 2, 0, 1]
    # Each row publishes its expected pull pattern: mean pulls per mechanism beside the
    # pulls the round-robin diagnostic spends.
    assert even["mean_pulls"] == [3, 3, 2] and even["round_robin_pulls"] == [3, 3, 2]
    assert sum(focused["mean_pulls"]) == pytest.approx(8)
    assert focused["mean_pulls"][0] > 3 and focused["mean_pulls"][2] < 3
    # Only a success earns a reward, so an inactive scenario collects nothing.
    dead = replay.simulate("all-dead", replay.SCENARIOS["all-dead"], 0.1, 6, 10, 1)
    assert dead["mean_reward"] == 0.0 and dead["best_arm_share"] is None
    assert dead["monte_carlo_se"] == 0.0
    assert dead["mean_pulls"] == [2, 2, 2] and dead["departs_from_round_robin"] == 0.0


def test_reward_share_accounts_for_first_pulls_and_the_session_reward_cap(monkeypatch):
    # Three attempts initialize all arms. The best fixed arm pays its first-pull penalty
    # once, then uses its higher success rate twice. Expectations include the cap at one.
    name = "first-pull-penalty"
    row = replay.simulate(name, replay.SCENARIOS[name], 0.05, 3, 4, 2026)
    assert row["best_arm_share"] == 0.203127

    monkeypatch.setattr(replay.random.Random, "lognormvariate", lambda *args: 1.5)
    arms = ((1, 1, 1), (1, 1, 0.5), (0, 0, 0))
    row = replay.simulate("capped", arms, 0.05, 3, 2, 2026)
    assert row["mean_reward"] == 2.0
    # Integrated capped means for medians 1 and 0.5 are 0.828341 and 0.549388.
    assert row["best_arm_share"] == 0.554413


def test_the_rule_reproduces_the_pull_patterns_published_before_the_tool(monkeypatch):
    # A reviewer and the acceptance owner each ran the section 4 rule by hand on the Issue;
    # the session rule has to give exactly their pull counts and, where given, their order.
    rows = replay.published_table()
    assert all(row["matches_published"] for row in rows)
    assert [row["pulls"] for row in rows] == [[3, 3, 2], [3, 3, 2], [4, 2, 2], [4, 2, 2], [4, 2, 2]]
    # With alpha 1 the bonus dwarfs a reward on the latency scale: the order is round-robin.
    assert rows[0]["sequence"] == rows[1]["sequence"] == replay._reference(8)
    # The comparison is exact: a published pattern the rule does not give is reported as such.
    monkeypatch.setattr(replay, "PUBLISHED", (((0.10, 0.02, 0.00), 1.0, [4, 2, 2], None),))
    assert replay.published_table()[0]["matches_published"] is False
    monkeypatch.setattr(replay, "PUBLISHED", (((0.10, 0.02, 0.00), 1.0, [3, 3, 2], (0,) * 8),))
    assert replay.published_table()[0]["matches_published"] is False


def test_cli_prints_settings_bonus_and_scenario_rows(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["direction_alpha_replay.py", "--repeats", "20",
                                     "--attempts", "6", "--alphas", "0.05", "0.5"])
    replay.main()
    report = json.loads(capsys.readouterr().out)
    assert report["settings"]["repeats"] == 20 and report["settings"]["arms"] == 3
    assert [row["attempts"] for row in report["bonus"]] == [6]
    # Six scenarios, each with the two requested coefficients, and the published patterns.
    assert len(report["rows"]) == len(replay.SCENARIOS) * 2
    assert [row["alpha"] for row in report["rows"]][:2] == [0.05, 0.5]
    assert [row["scenario"] for row in report["rows"]][:2] == ["dominant-first"] * 2
    assert all(sum(row["mean_pulls"]) == pytest.approx(6) for row in report["rows"])
    assert len(report["published"]) == len(replay.PUBLISHED) == 5
    assert all(row["matches_published"] for row in report["published"])
    for arguments in (["--alphas", "0"], ["--alphas", "1.79e308"], ["--repeats", "1"],
                      ["--attempts", "0"], ["--attempts", "2"]):
        monkeypatch.setattr("sys.argv", ["direction_alpha_replay.py", *arguments])
        with pytest.raises(SystemExit) as stopped:
            replay.main()
        assert stopped.value.code == 2
