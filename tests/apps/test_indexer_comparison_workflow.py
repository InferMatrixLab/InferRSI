"""Workflow and CLI tests for CPU Indexer comparison (P1-S1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows.indexer_comparison import compare_indexer_policies
from inferrsi.knowledge.knowledge_find import installed_skill_root, load_corpus
from inferrsi.knowledge.knowledge_operations import KnowledgeReader
from inferrsi.knowledge.ranking_policy import (
    DEFAULT_RANKING_POLICY,
    MANAGED_RANKING_POLICIES,
    RankingPolicy,
    RankingSpace,
)
from inferrsi.knowledge.ranking_replay import verify_replay

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_FIXTURE = REPO_ROOT / "tests/fixtures/indexer/development.json"


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_cli_indexer_compare_runs_on_dev_fixture_and_replays_cleanly(tmp_path, capsys):
    space = RankingSpace(bounds={"applicability": (0.0, 10.0, 1.0)}, base=DEFAULT_RANKING_POLICY)
    candidate = space.apply("p1-app-6", {"applicability": 6.0})
    candidate_file = _write_json(tmp_path / "candidate.json", candidate.receipt())
    space_file = _write_json(
        tmp_path / "space.json", {**space.document(), "space_sha256": space.digest()},
    )
    output_file = tmp_path / "report.json"

    exit_code = main([
        "benchmarks",
        "indexer-compare",
        "--queries", str(DEV_FIXTURE),
        "--baseline", "default",
        "--candidate-file", str(candidate_file),
        "--space-file", str(space_file),
        "--allowed-split", "development",
        "--installed-library",
        "--output", str(output_file),
    ])
    assert exit_code == 0
    stdout_doc = json.loads(capsys.readouterr().out)
    written_doc = json.loads(output_file.read_text(encoding="utf-8"))
    assert stdout_doc == written_doc

    assert written_doc["kind"] == "indexer_comparison"
    assert written_doc["splits"] == ["development"]
    assert written_doc["conclusion"]["inference"] == "descriptive_only"
    assert written_doc["conclusion"]["scope"] == "cpu_retrieval_only"
    assert written_doc["summary"]["baseline"]["case_count"] == 8
    assert written_doc["summary"]["candidate"]["case_count"] == 8
    assert written_doc["metadata"]["candidate_policy"]["receipt"] == candidate.receipt()
    assert written_doc["metadata"]["ranking_space"]["space_sha256"] == space.digest()

    # On the frozen 8-case dev set, app-6 promotes dev02 from rank 3 to rank 1 cleanly.
    assert written_doc["conclusion"]["kind"] == "improved"
    assert written_doc["case_changes"]["improved"] == ["dev02"]
    assert written_doc["case_changes"]["regressed"] == []
    assert written_doc["delta"]["hit_at_1"] == pytest.approx(1 / 8)
    assert written_doc["delta"]["mrr_at_k"] > 0

    # Verify S4 exact replay roundtrip for dev02 directly from the saved report fields.
    dev02 = next(case for case in written_doc["cases"] if case["id"] == "dev02")
    assert dev02["baseline"]["rank_of_first_relevant"] == 3
    assert dev02["candidate"]["rank_of_first_relevant"] == 1
    assert dev02["delivery_difference"]["ranked"]["reordered"] is True

    corpus = load_corpus(installed_skill_root())
    reader = KnowledgeReader(skill_root=installed_skill_root())
    for arm in ("baseline", "candidate"):
        arm_data = dev02[arm]
        arm_binding = arm_data["replay_binding"]
        replayed = verify_replay(
            arm_binding,
            {
                "items": arm_data["ranked_items"],
                "delivered": arm_data["delivered_refs"],
                "omitted": arm_data["omitted_refs"],
            },
            corpus,
            pack=lambda hits, pol, budget, b=arm_binding: reader.pack_find_hits(
                hits, cue=b["query"], limit=b["limit"],
                context_bytes=budget, ranking_policy=pol,
            ),
        )
        assert replayed["state"] == "reproduced"
        assert replayed["mismatches"] == []
        assert replayed["replayed"]["corpus_matches"] is True
        assert replayed["replayed"]["scoring_matches"] is True


def test_context_bytes_override_changes_delivery_and_is_recorded(tmp_path):
    suite = {
        "schema_version": 1,
        "cases": [
            {
                "id": "tight-dev01",
                "split": "development",
                "relevance": "cgroupv2 cpu quota",
                "limit": 5,
                "context_bytes": 262144,
                "relevant_ids": ["inferrsi.common.skills.cgroup_resource_controls"],
                "required_resource_suffixes": ["/cgroup-resource-controls/SKILL.md"],
            },
        ],
    }
    cand = RankingPolicy("p1-same-weights", dict(DEFAULT_RANKING_POLICY.weights))
    full = compare_indexer_policies(
        query_suite=suite,
        baseline_name="default",
        candidate_policy=cand,
        installed_library=True,
    )
    tiny = compare_indexer_policies(
        query_suite=suite,
        baseline_name="default",
        candidate_policy=cand,
        context_bytes_override=1,
        installed_library=True,
    )
    stale_suffix_suite = {
        **suite,
        "cases": [{**suite["cases"][0], "required_resource_suffixes": ["/nonexistent/SKILL.md"]}],
    }
    stale = compare_indexer_policies(
        query_suite=stale_suffix_suite,
        baseline_name="default",
        candidate_policy=cand,
        installed_library=True,
    )
    assert full["summary"]["baseline"]["delivery_rate"] == 1.0
    assert full["summary"]["baseline"]["complete_delivery_rate"] == 1.0
    assert stale["summary"]["baseline"]["delivery_rate"] == 1.0
    assert stale["summary"]["baseline"]["complete_delivery_rate"] == 0.0
    assert tiny["summary"]["baseline"]["delivery_rate"] == 0.0
    assert tiny["summary"]["baseline"]["complete_delivery_rate"] == 0.0
    assert tiny["metadata"]["context_bytes_override"] == 1
    assert tiny["cases"][0]["context_bytes"] == 1


def test_cli_negative_cases_refuse_with_zero_writes(tmp_path, capsys):
    valid_suite = _write_json(
        tmp_path / "suite.json",
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "c1",
                    "split": "development",
                    "relevance": "cgroupv2 cpu quota",
                    "limit": 5,
                    "context_bytes": 32768,
                    "relevant_ids": ["inferrsi.common.skills.cgroup_resource_controls"],
                },
            ],
        },
    )
    mixed_suite = _write_json(
        tmp_path / "mixed.json",
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "c1",
                    "split": "development",
                    "relevance": "cgroupv2 cpu quota",
                    "relevant_ids": ["inferrsi.common.skills.cgroup_resource_controls"],
                },
                {
                    "id": "c2",
                    "split": "heldout",
                    "relevance": "DLRover checkpoint replica recovery",
                    "relevant_ids": ["inferrsi.common.skills.checkpoint_recovery_consistency"],
                },
            ],
        },
    )
    typo_split_suite = _write_json(
        tmp_path / "typo_split.json",
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "c1",
                    "split": "development",
                    "relevance": "cgroupv2 cpu quota",
                    "relevant_ids": ["inferrsi.common.skills.cgroup_resource_controls"],
                },
                {
                    "id": "c2",
                    "split": "Heldout",
                    "relevance": "DLRover checkpoint replica recovery",
                    "relevant_ids": ["inferrsi.common.skills.checkpoint_recovery_consistency"],
                },
            ],
        },
    )
    heldout_suite = _write_json(
        tmp_path / "heldout_synth.json",
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "h1",
                    "split": "heldout",
                    "relevance": "cgroupv2 cpu quota",
                    "relevant_ids": ["inferrsi.common.skills.cgroup_resource_controls"],
                },
            ],
        },
    )
    space = RankingSpace(bounds={"applicability": (0.0, 4.0, 1.0)}, base=DEFAULT_RANKING_POLICY)
    space_file = _write_json(tmp_path / "space.json", space.document())
    tampered_space_file = _write_json(
        tmp_path / "tampered_space.json",
        {**space.document(), "space_sha256": "0" * 64},
    )
    out_of_bounds_cand = _write_json(
        tmp_path / "oob.json",
        RankingPolicy("p1-oob", {"applicability": 6.0}).receipt(),
    )
    registered_id_cand = _write_json(
        tmp_path / "registered.json",
        RankingPolicy("default", {"applicability": 3.0}).receipt(),
    )
    valid_cand = _write_json(
        tmp_path / "valid.json",
        RankingPolicy("p1-ok", {"applicability": 3.0}).receipt(),
    )
    symlink_cand = tmp_path / "sym.json"
    symlink_cand.symlink_to(valid_cand)
    oversized_cand = tmp_path / "oversized.json"
    oversized_cand.write_text('{"pad":"' + "a" * 70000 + '"}', encoding="utf-8")
    nested_cand = tmp_path / "nested.json"
    nested_cand.write_text("[" * 2000 + "]" * 2000, encoding="utf-8")
    existing_out = tmp_path / "existing.json"
    existing_out.write_text("keep-me", encoding="utf-8")

    negative_cases = [
        (
            ["--queries", str(valid_suite), "--candidate-file", str(out_of_bounds_cand),
             "--space-file", str(space_file)],
            "must lie on",
        ),
        (
            ["--queries", str(valid_suite), "--candidate-file", str(valid_cand),
             "--space-file", str(tampered_space_file)],
            "digest mismatch",
        ),
        (
            ["--queries", str(valid_suite), "--candidate-file", str(registered_id_cand)],
            "registered policy id",
        ),
        (
            ["--queries", str(mixed_suite), "--candidate-file", str(valid_cand)],
            "Cannot mix heldout",
        ),
        (
            ["--queries", str(typo_split_suite), "--candidate-file", str(valid_cand)],
            "unsupported split",
        ),
        (
            ["--queries", str(heldout_suite), "--candidate-file", str(valid_cand),
             "--allowed-split", "development"],
            "disallowed split",
        ),
        (
            ["--queries", str(valid_suite), "--candidate-file", str(symlink_cand)],
            "regular JSON file",
        ),
        (
            ["--queries", str(valid_suite), "--candidate-file", str(oversized_cand)],
            "exceeds",
        ),
        (
            ["--queries", str(valid_suite), "--candidate-file", str(nested_cand)],
            "UTF-8 JSON object",
        ),
    ]
    for index, (extra_args, expected_error) in enumerate(negative_cases):
        target_out = tmp_path / f"never_written_{index}.json"
        with pytest.raises(SystemExit) as exc:
            main([
                "benchmarks", "indexer-compare", *extra_args,
                "--installed-library", "--output", str(target_out),
            ])
        assert exc.value.code == 2
        captured = capsys.readouterr()
        assert expected_error in captured.err
        assert not target_out.exists()

    # Existing output path is refused without overwriting its content.
    with pytest.raises(SystemExit) as exc:
        main([
            "benchmarks", "indexer-compare",
            "--queries", str(valid_suite),
            "--candidate-file", str(valid_cand),
            "--installed-library",
            "--output", str(existing_out),
        ])
    assert exc.value.code == 2
    assert "must not already exist" in capsys.readouterr().err
    assert existing_out.read_text(encoding="utf-8") == "keep-me"


def test_forbidden_delivered_13_byte_budget_classifies_case_as_regressed():
    """Delivering a forbidden hit under a tight budget classifies that case as regressed."""
    corpus_root = REPO_ROOT / "tests/fixtures/indexer/ranking-corpus"
    suite = {
        "schema_version": 1,
        "label_scope": "ranking-corpus 13-byte forbidden delivery test",
        "cases": [
            {
                "id": "tight-forb",
                "split": "development",
                "query": "qxrankprobe",
                "filters": {"kind": "case"},
                "limit": 2,
                "context_bytes": 13,
                "relevant_ids": ["case.unrelated"],
                "forbidden_ids": ["case.alternate"],
            },
        ],
    }
    cand = RankingPolicy("p1-app-3", {"applicability": 3.0})
    report = compare_indexer_policies(
        query_suite=suite,
        baseline_name="default",
        candidate_policy=cand,
        skill_root=corpus_root,
    )
    case = report["cases"][0]
    assert case["baseline"]["forbidden_hits"] == ["checkout:case.alternate"]
    assert case["candidate"]["forbidden_hits"] == ["checkout:case.alternate"]
    assert case["baseline"]["forbidden_delivered"] == []
    assert case["candidate"]["forbidden_delivered"] == ["checkout:case.alternate"]
    assert report["conclusion"]["kind"] == "regressed"
    assert report["case_changes"]["regressed"] == ["tight-forb"]
    assert report["case_changes"]["unchanged"] == []


def test_explicit_source_prefix_rejects_checkout_package_same_id_collision(tmp_path):
    """A package: label never matches a same-ID checkout: document returned by Find."""
    colliding_id = "cache_dit.common.diffusion.residual_cache_calibration"
    owner_dir = tmp_path / "owner"
    cases_dir = owner_dir / "cases"
    cases_dir.mkdir(parents=True)
    (owner_dir / "SKILL.md").write_text(
        "---\nname: owner\ndescription: test\n---\nBody\n", encoding="utf-8",
    )
    (cases_dir / "note.md").write_text("observation\n", encoding="utf-8")
    (cases_dir / "note.json").write_text(
        json.dumps({
            "id": colliding_id,
            "kind": "case",
            "state": "historical_observation",
            "content": "note.md",
            "sources": [{"type": "internal", "issue": "local", "artifact": "fixture"}],
            "applicability": [],
            "limitations": [],
            "attribution": "fixture",
        }),
        encoding="utf-8",
    )

    suite_pkg = {
        "schema_version": 1,
        "label_scope": "source collision check",
        "cases": [
            {
                "id": "src-collision",
                "split": "development",
                "query": "observation",
                "filters": {"kinds": ["case"]},
                "limit": 1,
                "context_bytes": 4096,
                "relevant_ids": [f"package:{colliding_id}"],
            },
        ],
    }
    report = compare_indexer_policies(
        query_suite=suite_pkg,
        baseline_name="default",
        candidate_name="default",
        skill_root=tmp_path,
    )
    arm = report["cases"][0]["baseline"]
    assert arm["returned_ids"] == [f"checkout:{colliding_id}"]
    assert arm["delivered_ids"] == [f"checkout:{colliding_id}"]
    assert arm["hit_at_1"] is False
    assert arm["hit_at_k"] is False
    assert arm["delivered_relevant"] is False
    assert arm["complete_delivery"] is False

    # Targeting checkout:<id> explicitly matches the delivered checkout case.
    suite_checkout = json.loads(json.dumps(suite_pkg))
    suite_checkout["cases"][0]["relevant_ids"] = [f"checkout:{colliding_id}"]
    matched = compare_indexer_policies(
        query_suite=suite_checkout,
        baseline_name="default",
        candidate_name="default",
        skill_root=tmp_path,
    )
    matched_arm = matched["cases"][0]["baseline"]
    assert matched_arm["hit_at_1"] is True
    assert matched_arm["delivered_relevant"] is True
    assert matched_arm["complete_delivery"] is True


def test_concurrent_output_writers_preserve_first_report_atomically(tmp_path):
    """Two concurrent writers targeting one new output path never clobber the first report."""
    import threading

    corpus_root = REPO_ROOT / "tests/fixtures/indexer/ranking-corpus"
    cand = RankingPolicy("p1-app-3", {"applicability": 3.0})
    target_out = tmp_path / "raced_report.json"

    suite_a = {
        "schema_version": 1,
        "label_scope": "writer-a",
        "cases": [
            {
                "id": "case-a",
                "split": "development",
                "query": "qxrankprobe",
                "filters": {"kind": "case"},
                "limit": 2,
                "context_bytes": 2048,
                "relevant_ids": ["case.alternate"],
            },
        ],
    }
    suite_b = {
        "schema_version": 1,
        "label_scope": "writer-b",
        "cases": [
            {
                "id": "case-b",
                "split": "development",
                "query": "qxrankprobe alpha",
                "filters": {"kind": "case"},
                "limit": 2,
                "context_bytes": 2048,
                "relevant_ids": ["case.qxrankprobe"],
            },
        ],
    }
    barrier = threading.Barrier(2)
    results: list[dict] = []
    errors: list[Exception] = []

    def _run_writer(suite):
        barrier.wait()
        try:
            res = compare_indexer_policies(
                query_suite=suite,
                baseline_name="default",
                candidate_policy=cand,
                skill_root=corpus_root,
                output_path=target_out,
            )
            results.append(res)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_run_writer, args=(suite_a,))
    t2 = threading.Thread(target=_run_writer, args=(suite_b,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert len(results) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert "must not already exist" in str(errors[0])
    assert json.loads(target_out.read_text(encoding="utf-8")) == results[0]


def test_registered_policy_identity_enforced_for_objects_and_files(tmp_path):
    """Registered names require matching effective configuration across objects and files."""
    corpus_root = REPO_ROOT / "tests/fixtures/indexer/ranking-corpus"
    suite = {
        "schema_version": 1,
        "label_scope": "registered policy identity check",
        "cases": [
            {
                "id": "reg-id-1",
                "split": "development",
                "query": "qxrankprobe",
                "filters": {"kind": "case"},
                "limit": 2,
                "context_bytes": 2048,
                "relevant_ids": ["case.alternate"],
            },
        ],
    }
    spoofed_default = RankingPolicy("default", {"applicability": 6.0})
    out_cand_spoof = tmp_path / "cand_spoof.json"
    with pytest.raises(ValueError, match="cannot reuse registered policy id 'default'"):
        compare_indexer_policies(
            query_suite=suite,
            baseline_name="default",
            candidate_policy=spoofed_default,
            skill_root=corpus_root,
            output_path=out_cand_spoof,
        )
    assert not out_cand_spoof.exists()

    out_base_spoof = tmp_path / "base_spoof.json"
    with pytest.raises(ValueError, match="cannot reuse registered policy id 'default'"):
        compare_indexer_policies(
            query_suite=suite,
            baseline_policy=spoofed_default,
            candidate_name="applicability",
            skill_root=corpus_root,
            output_path=out_base_spoof,
        )
    assert not out_base_spoof.exists()

    spoofed_base_file = _write_json(tmp_path / "spoofed_default.json", spoofed_default.receipt())
    out_file_spoof = tmp_path / "base_file_spoof.json"
    with pytest.raises(ValueError, match="cannot reuse registered policy id 'default'"):
        compare_indexer_policies(
            query_suite=suite,
            baseline_file=spoofed_base_file,
            candidate_name="applicability",
            skill_root=corpus_root,
            output_path=out_file_spoof,
        )
    assert not out_file_spoof.exists()

    # Genuine registered objects remain accepted and record source='registry'.
    genuine_obj = compare_indexer_policies(
        query_suite=suite,
        baseline_policy=DEFAULT_RANKING_POLICY,
        candidate_policy=MANAGED_RANKING_POLICIES["applicability"],
        skill_root=corpus_root,
    )
    assert genuine_obj["metadata"]["baseline_policy"]["source"] == "registry"
    assert genuine_obj["metadata"]["candidate_policy"]["source"] == "registry"
    assert (
        genuine_obj["metadata"]["baseline_policy"]["receipt"]
        == DEFAULT_RANKING_POLICY.receipt()
    )
    assert (
        genuine_obj["metadata"]["candidate_policy"]["receipt"]
        == MANAGED_RANKING_POLICIES["applicability"].receipt()
    )

    # Exact registered baseline file resolves as source='registry' while retaining file_sha256.
    genuine_base_file = _write_json(
        tmp_path / "genuine_default.json", DEFAULT_RANKING_POLICY.receipt(),
    )
    genuine_from_file = compare_indexer_policies(
        query_suite=suite,
        baseline_file=genuine_base_file,
        candidate_name="applicability",
        skill_root=corpus_root,
    )
    base_meta = genuine_from_file["metadata"]["baseline_policy"]
    assert base_meta["source"] == "registry"
    assert len(base_meta["file_sha256"]) == 64
    assert base_meta["receipt"] == DEFAULT_RANKING_POLICY.receipt()
