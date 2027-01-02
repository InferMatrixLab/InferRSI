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
from tests.fixtures.skill_catalog import reuse_checkout_catalog
from tests.fixtures.skill_yaml import reuse_comparison_yaml as reuse_comparison_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_FIXTURE = REPO_ROOT / "tests/fixtures/indexer/development.json"


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


@pytest.mark.usefixtures("reuse_comparison_yaml")
def test_cli_indexer_compare_runs_on_dev_fixture_and_replays_cleanly(tmp_path, capsys):
    space = RankingSpace(bounds={"applicability": (0.0, 10.0, 1.0)}, base=DEFAULT_RANKING_POLICY)
    candidate = space.apply("p1-app-6", {"applicability": 6.0})
    candidate_file = _write_json(tmp_path / "candidate.json", candidate.receipt())
    space_file = _write_json(
        tmp_path / "space.json", {**space.document(), "space_sha256": space.digest()},
    )
    output_file = tmp_path / "report.json"

    args = [
        "benchmarks",
        "indexer-compare",
        "--queries", str(DEV_FIXTURE),
        "--baseline", "default",
        "--candidate-file", str(candidate_file),
        "--space-file", str(space_file),
        "--allowed-split", "development",
        "--installed-library",
        "--output", str(output_file),
    ]
    with reuse_checkout_catalog():
        exit_code = main(args)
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


@pytest.mark.parametrize("scoped", [False, True])
def test_compare_v1_with_v2_records_exact_versions_and_replays_both(tmp_path, scoped):
    controls = {
        "architecture_mismatch_weight": 1, "neutral_normalization_weight": 0,
    } if scoped else {}
    root = REPO_ROOT / "tests/fixtures/indexer/ranking-corpus"
    space = RankingSpace(
        bounds={"scenario_mismatch_weight": (0.0, 1.0, 0.5)},
        base=RankingPolicy("v2-base", controls, version=2),
    )
    candidate = space.apply("v2-probe", {"scenario_mismatch_weight": 0.5})
    suite = {
        "schema_version": 1,
        "cases": [{
            "id": "probe", "split": "development", "query": "qxrankprobe",
            "filters": {"kind": "case"}, "limit": 2, "context_bytes": 2048,
            "relevant_ids": ["case.alternate"],
        }],
    }
    report = compare_indexer_policies(
        query_suite=suite, skill_root=root, baseline_name="default",
        candidate_file=_write_json(tmp_path / "v2.json", candidate.receipt()),
        space_file=_write_json(tmp_path / "space.json", space.document()),
    )
    assert "scoring_version" not in report["metadata"]
    versions = {"baseline": 1, "candidate": 2}
    assert report["metadata"]["scoring_versions"] == versions
    corpus = load_corpus(root, kinds=("case",))
    reader = KnowledgeReader(skill_root=root)
    for arm, version in versions.items():
        result = report["cases"][0][arm]
        binding = result["replay_binding"]
        assert binding["scoring_version"] == binding["ranking_policy"]["version"] == version
        replayed = verify_replay(
            binding,
            {
                "items": result["ranked_items"],
                "delivered": result["delivered_refs"],
                "omitted": result["omitted_refs"],
            },
            corpus,
            pack=lambda hits, pol, budget: reader.pack_find_hits(
                hits, cue="qxrankprobe", limit=2, context_bytes=budget, ranking_policy=pol,
            ),
        )
        assert replayed["state"] == "reproduced"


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


@pytest.mark.parametrize("fault_at", [1, 2], ids=["baseline", "candidate"])
@pytest.mark.parametrize(
    "stage,bad_body",
    [("preview", False), ("packing", False), ("packing", True)],
    ids=["preview", "packing", "non-utf8-body"],
)
def test_compare_rejects_unreadable_hit(tmp_path, monkeypatch, fault_at, stage, bad_body):
    # Both arms rank the forbidden hit first. Losing it can look like a gain.
    case = {
        "id": "read-failure",
        "split": "development",
        "query": "qxrankprobe",
        "filters": {"kind": "case"},
        "limit": 2,
        "context_bytes": 2048,
        "relevant_ids": ["case.alternate"],
        "forbidden_ids": ["case.qxrankprobe"],
    }
    output = tmp_path / "report.json"
    kwargs = {
        "query_suite": {"schema_version": 1, "cases": [case]},
        "baseline_name": "default",
        "candidate_name": "default",
        "skill_root": REPO_ROOT / "tests/fixtures/indexer/ranking-corpus",
        "output_path": output,
    }
    read = KnowledgeReader._read
    reads = 0

    def fail_once(reader, qualified, revision):
        nonlocal reads
        phase = "preview" if revision is None else "packing"
        if qualified == "checkout:case.qxrankprobe" and phase == stage:
            reads += 1
            if reads == fault_at:
                if bad_body:
                    # Inject after the pinned read so the packer sees an undecodable body.
                    bundle = read(reader, qualified, revision)
                    bundle.content[bundle.metadata["entrypoint"]] = b"\xff"
                    return bundle
                raise PermissionError("transient read failure")
        return read(reader, qualified, revision)

    with monkeypatch.context() as patch:
        patch.setattr(KnowledgeReader, "_read", fail_once)
        with pytest.raises(ValueError, match=f"read-failure.*{stage}"):
            compare_indexer_policies(**kwargs)
    assert reads == fault_at
    assert not output.exists()
    control = compare_indexer_policies(**kwargs)
    assert control["conclusion"]["kind"] == "no_change"
    for arm in ("baseline", "candidate"):
        assert control["cases"][0][arm]["forbidden_delivered"] == ["checkout:case.qxrankprobe"]


@pytest.mark.parametrize("version", [1, 2])
def test_cli_refuses_symlink_candidate_with_zero_writes(tmp_path, capsys, version):
    valid = _write_json(tmp_path / "valid.json", RankingPolicy("ok", version=version).receipt())
    symlink = tmp_path / "sym.json"
    try:
        symlink.symlink_to(valid)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("This Windows account cannot create symbolic links")
        raise
    target = tmp_path / "never_written.json"
    with pytest.raises(SystemExit) as exc:
        main([
            "benchmarks", "indexer-compare", "--queries", str(DEV_FIXTURE),
            "--candidate-file", str(symlink), "--installed-library", "--output", str(target),
        ])
    assert exc.value.code == 2
    assert "regular JSON file" in capsys.readouterr().err
    assert not target.exists()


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
    v2 = _write_json(tmp_path / "v2.json", RankingPolicy("p2-ok", version=2).receipt())
    incomplete = _write_json(
        tmp_path / "incomplete.json", {**DEFAULT_RANKING_POLICY.configuration(), "version": 2},
    )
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
            ["--queries", str(valid_suite), "--candidate-file", str(v2),
             "--space-file", str(space_file)],
            "version differs",
        ),
        (
            ["--queries", str(valid_suite), "--candidate-file", str(incomplete)],
            "every weight field",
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


@pytest.fixture
def atomic_comparison(tmp_path):
    """Build the same sealed generation for in-process and isolated CLI comparisons."""
    from inferrsi.knowledge.atomic_build import build_generation
    from tests.knowledge.pinned_library_fixtures import stage_v034_skill_registry
    from tests.knowledge.test_atomic_reader import allow
    from tests.knowledge.test_atomic_workflows import RELEASE, workflow_sources

    skill_names = ("cite-check-downstream-pr", "claim-contract")
    author, pinned = workflow_sources(tmp_path, skill_names)
    subset_skills = json.loads(stage_v034_skill_registry(author, pinned))["skills"]
    staged_atomic = tmp_path / "staged-atomic"
    generation = build_generation(
        author,
        staged_atomic,
        permits=allow,
        source_roots={RELEASE["source_commit"]: pinned},
    )
    return staged_atomic, generation, subset_skills


@pytest.mark.parametrize("fault_at", [1, 2], ids=["baseline", "candidate"])
def test_installed_comparison_rejects_undecodable_body(
    tmp_path, monkeypatch, atomic_comparison, fault_at,
):
    from inferrsi.apps.workflows.indexer_comparison import _InstalledGenerationReader
    from inferrsi.knowledge.atomic.library import InstalledKnowledge
    from inferrsi.knowledge.atomic_generation import InstalledGeneration

    staged, generation, _ = atomic_comparison
    installed = InstalledGeneration(staged, expected=generation)
    case = {
        "id": "atomic-read-failure",
        "split": "development",
        "query": "cite check downstream pr claim contract",
        "limit": 5,
        "context_bytes": 262144,
        "relevant_ids": ["checkout:cite-check-downstream-pr"],
        "forbidden_ids": ["checkout:claim-contract"],
    }
    output = tmp_path / "report.json"
    read = _InstalledGenerationReader.read
    reads = 0

    def corrupt_once(reader, reference, *, revision=None):
        nonlocal reads
        bundle = read(reader, reference, revision=revision)
        if reference == "checkout:claim-contract" and revision is not None:
            reads += 1
            if reads == fault_at:
                bundle.content[bundle.metadata["entrypoint"]] = b"\xff"
        return bundle

    monkeypatch.setattr(_InstalledGenerationReader, "read", corrupt_once)
    with pytest.raises(ValueError, match="atomic-read-failure.*packing"):
        compare_indexer_policies(
            query_suite={"schema_version": 1, "cases": [case]},
            baseline_name="default",
            candidate_name="default",
            sealed_source=InstalledKnowledge(installed, installed_library=True),
            output_path=output,
        )
    assert reads == fault_at
    assert not output.exists()


def test_isolated_atomic_install_compares_shared_generation_and_replays(
    tmp_path, atomic_comparison,
):
    """Formal atomic installs without skill_library compare both arms on one sealed generation."""
    import os
    import shutil
    import subprocess
    import sys

    from inferrsi.knowledge.atomic_generation import RELEASE_INTAKE_PIN
    from inferrsi.knowledge.catalog import packaged_skill_id

    staged_atomic, generation, subset_skills = atomic_comparison
    site = tmp_path / "site"
    pkg_dst = site / "inferrsi"
    src_pkg = REPO_ROOT / "src/inferrsi"

    def _ignore(directory: str, names: list[str]) -> set[str]:
        rel = Path(directory).relative_to(src_pkg).as_posix()
        ignored = {name for name in names if name == "__pycache__" or name.endswith(".pyc")}
        if rel == "knowledge":
            ignored |= {"atoms", "compositions"}
        elif rel == "knowledge/data":
            ignored.add("skill_library")
        return ignored

    shutil.copytree(src_pkg, pkg_dst, ignore=_ignore)
    shutil.copytree(staged_atomic, pkg_dst / "_atomic")
    (pkg_dst / RELEASE_INTAKE_PIN).write_bytes(f"{generation}\n".encode("ascii"))
    assert not (pkg_dst / "knowledge/data/skill_library").exists()
    assert not (pkg_dst / "knowledge/skill-registry.json").exists()

    cite_stable = packaged_skill_id(
        "cite-check-downstream-pr", subset_skills["cite-check-downstream-pr"]["backend"],
    )
    claim_stable = packaged_skill_id(
        "claim-contract", subset_skills["claim-contract"]["backend"],
    )
    queries_file = _write_json(
        tmp_path / "atomic_queries.json",
        {
            "schema_version": 1,
            "label_scope": "isolated atomic generation comparison",
            "cases": [
                {
                    "id": "atomic-unqualified-stable",
                    "split": "development",
                    "relevance": "cite check downstream pr claim contract",
                    "limit": 5,
                    "context_bytes": 262144,
                    "relevant_ids": [cite_stable],
                    "forbidden_ids": [claim_stable],
                    "required_resource_suffixes": ["/cite-check-downstream-pr/SKILL.md"],
                },
                {
                    "id": "atomic-explicit-package-strict",
                    "split": "development",
                    "relevance": "cite check downstream pr claim contract",
                    "limit": 5,
                    "context_bytes": 262144,
                    "relevant_ids": [f"package:{cite_stable}"],
                    "forbidden_ids": [f"package:{claim_stable}"],
                    "required_resource_suffixes": ["/cite-check-downstream-pr/SKILL.md"],
                },
            ],
        },
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    clean_env = {
        key: value for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "INFERRSI_KNOWLEDGE_GENERATION")
    }
    runner = (
        "import runpy, sys\n"
        "from pathlib import Path\n"
        "site = Path(sys.argv.pop(1)).resolve()\n"
        "sys.path.insert(0, str(site))\n"
        "import inferrsi\n"
        "pkg = Path(inferrsi.__file__).resolve().parent\n"
        "assert pkg.is_relative_to(site), pkg\n"
        "assert not (pkg / 'knowledge/data/skill_library').exists()\n"
        "runpy.run_module('inferrsi', run_name='__main__')\n"
    )

    def _run_isolated(cli_args: list[str], *, extra_env: dict[str, str] | None = None):
        env = {**clean_env, **(extra_env or {})}
        return subprocess.run(
            [sys.executable, "-I", "-c", runner, str(site), *cli_args],
            cwd=outside,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    base_args = [
        "benchmarks", "indexer-compare",
        "--queries", str(queries_file),
        "--baseline", "default",
        "--candidate", "applicability",
    ]
    default_run = _run_isolated(base_args)
    assert default_run.returncode == 0, default_run.stderr
    installed_run = _run_isolated([*base_args, "--installed-library"])
    assert installed_run.returncode == 0, installed_run.stderr

    default_report = json.loads(default_run.stdout)
    installed_report = json.loads(installed_run.stdout)
    assert default_report == installed_report
    assert default_report["metadata"]["knowledge_generation"] == generation
    assert default_report["metadata"]["corpora"]["default"]["knowledge_generation"] == generation
    assert default_report["metadata"]["corpora"]["default"]["sources"] == ["installed"]

    unqualified = next(
        c for c in default_report["cases"] if c["id"] == "atomic-unqualified-stable"
    )
    explicit_pkg = next(
        c for c in default_report["cases"] if c["id"] == "atomic-explicit-package-strict"
    )
    for arm in ("baseline", "candidate"):
        # Unqualified stable Skill ID resolves to the registered checkout ref for both + and -.
        assert unqualified[arm]["hit_at_1"] is True
        assert unqualified[arm]["delivered_relevant"] is True
        assert unqualified[arm]["complete_delivery"] is True
        assert unqualified[arm]["forbidden_hits"] == ["checkout:claim-contract"]
        assert unqualified[arm]["forbidden_delivered"] == ["checkout:claim-contract"]
        # Explicit package: prefix stays strict and never matches checkout: refs.
        assert explicit_pkg[arm]["hit_at_k"] is False
        assert explicit_pkg[arm]["delivered_relevant"] is False
        assert explicit_pkg[arm]["complete_delivery"] is False
        assert explicit_pkg[arm]["forbidden_hits"] == []
        assert explicit_pkg[arm]["forbidden_delivered"] == []

    # Verify both baseline and candidate replay bindings reproduce against the installed corpus.
    replay_probe = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "site = Path(sys.argv[1]).resolve()\n"
        "sys.path.insert(0, str(site))\n"
        "from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI\n"
        "from inferrsi.apps.workflows.indexer_comparison import (\n"
        "    _InstalledGenerationReader, _load_installed_corpus,\n"
        ")\n"
        "from inferrsi.knowledge.ranking_replay import corpus_digest, verify_replay\n"
        "report = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))\n"
        "atomic = AtomicKnowledgeCLI.installed(release_default=True)\n"
        "assert atomic is not None and atomic.generation == sys.argv[3]\n"
        "raw_digest = corpus_digest(atomic.corpus(('case', 'skill', 'record')))\n"
        "corpus = _load_installed_corpus(atomic, {})\n"
        "assert corpus_digest(corpus) == raw_digest\n"
        "assert report['metadata']['corpora']['default']['corpus_sha256'] == raw_digest\n"
        "reader = _InstalledGenerationReader(atomic)\n"
        "for case in report['cases']:\n"
        "    for arm in ('baseline', 'candidate'):\n"
        "        arm_data = case[arm]\n"
        "        binding = arm_data['replay_binding']\n"
        "        assert binding['corpus_sha256'] == raw_digest\n"
        "        replayed = verify_replay(\n"
        "            binding,\n"
        "            {\n"
        "                'items': arm_data['ranked_items'],\n"
        "                'delivered': arm_data['delivered_refs'],\n"
        "                'omitted': arm_data['omitted_refs'],\n"
        "            },\n"
        "            corpus,\n"
        "            pack=lambda hits, pol, budget, b=binding: reader.pack_find_hits(\n"
        "                hits, cue=b['query'], limit=b['limit'],\n"
        "                context_bytes=budget, ranking_policy=pol,\n"
        "            ),\n"
        "        )\n"
        "        assert replayed['state'] == 'reproduced', (case['id'], arm, replayed)\n"
        "        assert replayed['mismatches'] == []\n"
        "        assert replayed['replayed']['corpus_matches'] is True\n"
        "        assert replayed['replayed']['scoring_matches'] is True\n"
    )
    saved_report = _write_json(tmp_path / "saved_atomic_report.json", default_report)
    replayed = subprocess.run(
        [sys.executable, "-I", "-c", replay_probe, str(site), str(saved_report), generation],
        cwd=outside,
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert replayed.returncode == 0, replayed.stderr

    # Overlap between an unqualified stable Skill ID and its registered checkout ref is refused.
    overlap_queries = _write_json(
        tmp_path / "overlap_queries.json",
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "alias-overlap",
                    "split": "development",
                    "relevance": "cite check downstream pr",
                    "relevant_ids": [cite_stable],
                    "forbidden_ids": ["checkout:cite-check-downstream-pr"],
                },
            ],
        },
    )
    overlap_out = tmp_path / "overlap_never_written.json"
    refused_overlap = _run_isolated([
        "benchmarks", "indexer-compare",
        "--queries", str(overlap_queries),
        "--candidate", "default",
        "--output", str(overlap_out),
    ])
    assert refused_overlap.returncode == 2
    assert "overlap" in refused_overlap.stderr
    assert not overlap_out.exists()

    # Unknown/typo backend is refused identically in both legacy and atomic installs.
    bad_backend_queries = _write_json(
        tmp_path / "bad_backend_queries.json",
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "typo-backend",
                    "split": "development",
                    "relevance": "cite check downstream pr",
                    "filters": {"backend": "cdua", "kinds": ["skill"]},
                    "relevant_ids": [cite_stable],
                },
            ],
        },
    )
    bad_backend_out = tmp_path / "bad_backend_never_written.json"
    refused_atomic_backend = _run_isolated([
        "benchmarks", "indexer-compare",
        "--queries", str(bad_backend_queries),
        "--candidate", "default",
        "--output", str(bad_backend_out),
    ])
    assert refused_atomic_backend.returncode == 2
    assert "Unknown knowledge backend" in refused_atomic_backend.stderr
    assert not bad_backend_out.exists()

    with pytest.raises(ValueError, match="Unknown knowledge backend"):
        compare_indexer_policies(
            queries_path=bad_backend_queries,
            baseline_name="default",
            candidate_name="default",
            installed_library=True,
            output_path=bad_backend_out,
        )
    assert not bad_backend_out.exists()

    # Explicit --skill-root still works inside an atomic install without legacy skill_library.
    custom_corpus = REPO_ROOT / "tests/fixtures/indexer/ranking-corpus"
    custom_queries = _write_json(
        tmp_path / "custom_queries.json",
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "custom-1",
                    "split": "development",
                    "query": "qxrankprobe",
                    "filters": {"kind": "case"},
                    "limit": 2,
                    "context_bytes": 2048,
                    "relevant_ids": ["case.alternate"],
                },
            ],
        },
    )
    custom_run = _run_isolated([
        "benchmarks", "indexer-compare",
        "--queries", str(custom_queries),
        "--baseline", "default",
        "--candidate", "applicability",
        "--skill-root", str(custom_corpus),
    ])
    assert custom_run.returncode == 0, custom_run.stderr
    custom_report = json.loads(custom_run.stdout)
    assert "knowledge_generation" not in custom_report["metadata"]
    assert custom_report["metadata"]["corpora"]["kinds=case"]["sources"] == ["checkout"]

    # Combining --installed-library with --store refuses cleanly in atomic release mode.
    refused_store = _run_isolated([
        *base_args, "--installed-library", "--store", str(tmp_path / "empty-store"),
    ])
    assert refused_store.returncode == 2
    assert "cannot be combined with --store" in refused_store.stderr

    # Explicit INFERRSI_KNOWLEDGE_GENERATION refuses --skill-root cleanly.
    refused_env = _run_isolated(
        [
            "benchmarks", "indexer-compare",
            "--queries", str(custom_queries),
            "--baseline", "default",
            "--candidate", "applicability",
            "--skill-root", str(custom_corpus),
        ],
        extra_env={"INFERRSI_KNOWLEDGE_GENERATION": generation},
    )
    assert refused_env.returncode == 2
    assert "cannot be combined with --skill-root or --store" in refused_env.stderr
