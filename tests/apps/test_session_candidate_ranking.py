"""Freeze, deliver and resume an unregistered candidate ranking rule in each managed lane."""

import json
import sys

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.indexer import find as indexer_find
from inferrsi.harness.records.service_io import require_frozen_ranking_configuration
from inferrsi.knowledge import ranking_policy
from tests.apps import test_optimization_session as benchmark
from tests.apps import test_project_optimization as project_cli
from tests.apps.test_optimization_session import session as session  # noqa: F401
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.fixtures import service_reuse as service
from tests.fixtures.service_reuse import campaign as campaign

CANDIDATE = ranking_policy.RankingPolicy("trial-applicability-4", {"applicability": 4, "body": 0.5})


def test_frozen_configuration_validates_the_complete_versioned_vector():
    v1 = CANDIDATE.configuration()
    v2 = ranking_policy.RankingPolicy("trial", {}, version=2).configuration()
    scoped = ranking_policy.RankingPolicy("scoped", {
        "architecture_mismatch_weight": 1, "neutral_normalization_weight": 0,
    }, version=2).configuration()
    for valid in (v1, v2, scoped):
        plan = {"ranking_policy": valid}
        require_frozen_ranking_configuration(plan, plan)
    with pytest.raises(ValueError, match="differs"):
        require_frozen_ranking_configuration({"ranking_policy": v1}, {"ranking_policy": v2})
    invalid = [dict(v1, version=2), dict(v2, version=1), dict(v1, version=True)]
    for weight in (-0.1, 1.01, True, float("inf"), 10**400):
        invalid.append(dict(v2, weights=dict(v2["weights"], backend_mismatch_weight=weight)))
        invalid.append(dict(scoped, weights=dict(scoped["weights"],
                                                  neutral_normalization_weight=weight)))
    invalid.append(dict(v2, weights=dict(v2["weights"], architecture_mismatch_weight=1)))
    for policy in invalid:
        plan = {"ranking_policy": policy}
        with pytest.raises(ValueError, match="incomplete"):
            require_frozen_ranking_configuration(plan, plan)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rule(directory, document, name="candidate-rule.json"):
    path = directory / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def files(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def start_benchmark(task, root, *options):
    return main(["benchmarks", "session", "start", task.name, "--session", str(root),
                 "--rounds", "1", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
                 "--condition", "same CPU fixture", "--evaluation-args", "", *options])


@pytest.mark.parametrize("candidate", [
    CANDIDATE,
    ranking_policy.RankingPolicy("trial-v2", {"repo_mismatch_weight": 0.75}, version=2),
    ranking_policy.RankingPolicy("scoped", {
        "architecture_mismatch_weight": 1, "neutral_normalization_weight": 0,
    }, version=2),
], ids=["v1", "v2", "scoped"])
@pytest.mark.parametrize("lane", ["abba", "benchmark", "service_reuse"])
def test_candidate_rule_is_frozen_delivered_and_resumed_without_registry(
    candidate, lane, request, tmp_path, capsys, monkeypatch,
):
    options = ("--ranking-policy-file", str(write_rule(tmp_path, candidate.receipt())))
    command = ["session"]
    if lane == "abba":
        project = request.getfixturevalue("project")
        root = project[-1]
        project_cli.start(project, capsys, extra=options)
        expected = candidate.receipt()
        operation = ["session", "round", "--session", str(root), "--candidate", str(project[0]),
                     "--hypothesis", "fixed candidate"]
    elif lane == "benchmark":
        task = request.getfixturevalue("task")
        root = tmp_path / "session"
        command = ["benchmarks", "session"]
        assert start_benchmark(task, root, *options) == 0
        capsys.readouterr()
        benchmark.diagnose(root, capsys)
        expected = candidate.receipt()
        operation = [*command, "recover", "--session", str(root)]
    else:
        campaign = request.getfixturevalue("campaign")
        root = campaign["root"]
        campaign["start"] += list(options)
        service.call(campaign, "start")
        service.diagnose(campaign)
        expected = candidate.configuration()
        operation = ["session", "baseline", "--session", str(root)]
        manifest = read(root / "campaign.json")
        assert manifest["ranking_policy"] == expected
        assert manifest["ranking_policy_source"] == "configuration"
        assert "config_sha256" not in manifest["ranking_policy"]

    plan_path = root / "plan.json"
    plan = read(plan_path)
    assert plan["ranking_policy"] == expected
    assert plan["ranking_policy_source"] == "configuration"

    # Resume and delivery rebuild the rule from the plan, not from the installed registry.
    monkeypatch.setattr(ranking_policy, "MANAGED_RANKING_POLICIES", {})
    assert main(["find", "cgroupv2", "--session", str(root), "--limit", "1"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert main(found["items"][0]["read_args"]) == 0
    returned = json.loads(capsys.readouterr().out)
    assert read(root / returned["reference"]["path"])["request"]["ranking_policy"] == expected
    retained = read(root / read(root / "state.json")["contexts"][0]["path"])
    assert retained["request"]["ranking_policy"] == expected
    if lane != "service_reuse":
        assert retained["retrieval"]["selection"]["ranking_policy"] == expected
    else:
        assert "config_sha256" not in retained["request"]["ranking_policy"]
    assert main([*command, "status", "--session", str(root)]) == 0
    capsys.readouterr()

    # Delivery receipt mismatch is rejected without writing or registering a context.
    check = indexer_find.check_find_return

    def drifted_find(plan, result, **request):
        result["ranking_policy"] = {
            **result["ranking_policy"],
            "weights": {**result["ranking_policy"]["weights"], "body": 9.0},
        }
        check(plan, result, **request)

    before_find = files(root)
    with monkeypatch.context() as reader:
        reader.setattr(indexer_find, "check_find_return", drifted_find)
        with pytest.raises(SystemExit) as find_error:
            main(["find", "cgroupv2", "--session", str(root), "--limit", "1"])
    assert find_error.value.code == 2
    assert "ranking policy" in capsys.readouterr().err.lower()
    assert files(root) == before_find

    def refused_without_writes(expected_error="ranking policy"):
        before = files(root)
        with pytest.raises(SystemExit) as error:
            main(operation)
        assert error.value.code == 2
        assert expected_error in capsys.readouterr().err.lower()
        assert files(root) == before

    original_plan = plan_path.read_bytes()
    other = ranking_policy.RankingPolicy(
        candidate.policy_id, {"applicability": 5}, version=candidate.version,
    )
    tampered_plans = [
        {**plan, "ranking_policy": {**expected, "weights": other.configuration()["weights"]}},
        {**plan, "ranking_policy_source": "registry-free"},
        {k: v for k, v in plan.items() if k != "ranking_policy_source"},
    ]
    if lane != "service_reuse":
        # Ordinary mode requires config_sha256 and rejects digest tampering or stripping.
        tampered_plans.extend([
            {**plan, "ranking_policy": {**expected, "config_sha256": "0" * 64}},
            {**plan, "ranking_policy": candidate.configuration()},
        ])
    for tampered in tampered_plans:
        plan_path.write_text(json.dumps(tampered), encoding="utf-8")
        refused_without_writes()
    plan_path.write_bytes(original_plan)

    if lane == "service_reuse":
        manifest_path = root / "campaign.json"
        original_manifest = manifest_path.read_bytes()
        manifest = read(manifest_path)

        # Plan/manifest mismatch on ranking_policy or ranking_policy_source.
        for bad_manifest, snippet in (
            ({**manifest, "ranking_policy": other.configuration()}, "ranking policy"),
            ({**manifest, "ranking_policy_source": "other"}, "ranking policy"),
            ({k: v for k, v in manifest.items() if k != "ranking_policy_source"}, "ranking policy"),
            ({**manifest, "ranking_policy": candidate.receipt()}, "fingerprint"),
            ({**manifest, "digest": "0" * 64}, "fingerprint"),
        ):
            manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
            refused_without_writes(snippet)
        manifest_path.write_bytes(original_manifest)

        # Adding a digest/fingerprint key to plan.json is rejected.
        for bad_plan, snippet in (
            ({**plan, "ranking_policy": candidate.receipt()}, "ranking policy"),
            ({**plan, "fingerprint": "abc"}, "fingerprint"),
        ):
            plan_path.write_text(json.dumps(bad_plan), encoding="utf-8")
            refused_without_writes(snippet)
        plan_path.write_bytes(original_plan)

        # Adding config_sha256 to both plan and manifest is rejected by no_fingerprints.
        plan_path.write_text(
            json.dumps({**plan, "ranking_policy": candidate.receipt()}), encoding="utf-8"
        )
        manifest_path.write_text(
            json.dumps({**manifest, "ranking_policy": candidate.receipt()}), encoding="utf-8"
        )
        refused_without_writes("fingerprint")
        plan_path.write_bytes(original_plan)
        manifest_path.write_bytes(original_manifest)

        # Tampering both plan and manifest to reuse a registered id as a candidate is rejected.
        monkeypatch.undo()
        reused = ranking_policy.RankingPolicy("default", {"body": 2.0}).configuration()
        plan_path.write_text(json.dumps({**plan, "ranking_policy": reused}), encoding="utf-8")
        manifest_path.write_text(
            json.dumps({**manifest, "ranking_policy": reused}), encoding="utf-8"
        )
        refused_without_writes("ranking policy")
        plan_path.write_bytes(original_plan)
        manifest_path.write_bytes(original_manifest)

    with monkeypatch.context() as runtime:
        runtime.setattr(ranking_policy, "SUPPORTED_RANKING_VERSIONS", (expected["version"] + 1,))
        refused_without_writes()

    # Positive resume/execution on the restored untampered session with registry emptied.
    monkeypatch.setattr(ranking_policy, "MANAGED_RANKING_POLICIES", {})
    assert main(operation) == 0
    capsys.readouterr()
    assert read(plan_path)["ranking_policy"] == expected
    assert read(plan_path)["ranking_policy_source"] == "configuration"
    if lane == "service_reuse":
        from inferrsi.harness.records import service_io

        manifest_after = read(root / "campaign.json")
        assert manifest_after["ranking_policy"] == expected
        assert manifest_after["ranking_policy_source"] == "configuration"
        assert "config_sha256" not in manifest_after["ranking_policy"]
        service_io.no_fingerprints(read(plan_path))
        service_io.no_fingerprints(manifest_after)


@pytest.mark.parametrize("document, message", [
    ({**CANDIDATE.receipt(), "id": "default"}, "registered name"),
    (ranking_policy.RankingPolicy("applicability", {"body": 2}).configuration(), "registered name"),
    ({**CANDIDATE.receipt(), "scorer": "custom"}, "id, version and weights only"),
    ({**CANDIDATE.receipt(), "weights": {**CANDIDATE.configuration()["weights"], "body": -1}},
     "weight for body"),
    ({**CANDIDATE.receipt(), "weights": {**CANDIDATE.configuration()["weights"], "body": True}},
     "weight for body"),
    ({**CANDIDATE.receipt(), "weights": {**CANDIDATE.configuration()["weights"], "body": 2.0}},
     "digest does not match"),
    ({**CANDIDATE.configuration(), "version": 2}, "every weight field for version 2"),
    ({**CANDIDATE.configuration(), "version": 3}, "version 3 differs"),
    ([CANDIDATE.configuration()], "JSON object"),
])
def test_invalid_candidate_rule_is_rejected_before_any_session_write(
    task, tmp_path, capsys, document, message,
):
    root = tmp_path / "session"
    with pytest.raises(SystemExit) as error:
        start_benchmark(task, root, "--ranking-policy-file", str(write_rule(tmp_path, document)))
    assert error.value.code == 2 and message in capsys.readouterr().err
    assert not root.exists()


def test_candidate_rule_file_must_be_regular_bounded_json_and_exclusive_of_a_name(
    task, tmp_path, capsys,
):
    root = tmp_path / "session"
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not json", encoding="utf-8")
    oversized = tmp_path / "oversized.json"
    oversized.write_text('{"pad":"' + "a" * 70000 + '"}', encoding="utf-8")
    deeply_nested = tmp_path / "nested.json"
    deeply_nested.write_text("[" * 2000 + "]" * 2000, encoding="utf-8")
    cases = [
        (("--ranking-policy-file", str(malformed)), "JSON object"),
        (("--ranking-policy-file", str(deeply_nested)), "JSON object"),
        (("--ranking-policy-file", str(oversized)), "exceeds 64 KiB"),
        (("--ranking-policy-file", str(tmp_path / "missing.json")), "regular JSON file"),
        (("--ranking-policy", "applicability", "--ranking-policy-file", str(malformed)),
         "not allowed with argument"),
    ]
    if sys.platform != "win32":
        real_rule = write_rule(tmp_path, CANDIDATE.configuration(), name="real.json")
        link = tmp_path / "link.json"
        link.symlink_to(real_rule)
        cases.append((("--ranking-policy-file", str(link)), "regular JSON file"))
    for options, message in cases:
        with pytest.raises(SystemExit) as error:
            start_benchmark(task, root, *options)
        assert error.value.code == 2 and message in capsys.readouterr().err
        assert not root.exists()
