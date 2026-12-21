import json
import re
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from inferrsi.apps.cli import main
from inferrsi.knowledge.catalog import authored_records, knowledge_records, search_knowledge
from inferrsi.knowledge.skill_catalog import skill_registrations
from tests.fixtures.skill_yaml import _record_worker_peak
from tests.knowledge.skill_inventory import skill_owners

PACKAGE = Path(__file__).resolve().parents[2] / "src/inferrsi"
LIBRARY = PACKAGE / "knowledge/data/skill_library"
REPOSITORIES = ("strata", "vllm", "sglang", "sglang_omni", "vllm_omni")


@pytest.mark.parametrize("repo", REPOSITORIES)
def test_imported_repository_cli_and_scope_boundaries(
    repo, capsys, tmp_path, legacy_records, request,
):
    records = search_knowledge(repo=repo, backend="cpu", limit=100)
    imported = [record for record in records if "skill_documents" in record]
    assert len(imported) == 3
    assert all(record["repo"] == repo and record["backend"] == "common" for record in records)
    assert main(["knowledge", "list", "--repo-type", repo, "--backend", "cpu", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == records

    # Cross-repository negatives need the entire inventory, including the other owners.
    _record_worker_peak(request, "before", "repository_scope")
    inventory = knowledge_records()

    def scenario_records(**filters):
        return search_knowledge(records=deepcopy(inventory), limit=100, **filters)

    for record in imported:
        assert main(["knowledge", "show", record["id"]]) == 0
        assert json.loads(capsys.readouterr().out) == record
        scenario = record["scenario"].replace("*", "integration_probe")
        scoped = scenario_records(repo=repo, backend="rocm", scenario=scenario)
        assert record in scoped
        assert all(item["repo"] == repo and item["backend"] == "common" for item in scoped)
        for other in set(REPOSITORIES) - {repo}:
            assert record not in scenario_records(repo=other, scenario=scenario)
        assert record not in scenario_records(repo=repo, scenario="unrelated.integration_probe")

        destination = tmp_path / f"{record['id']}.md"
        assert (
            main(
                [
                    "context",
                    "--id",
                    record["id"],
                    "--output",
                    str(destination),
                ]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["records"] == 1
        context = destination.read_text(encoding="utf-8")
        assert f"ID: `{record['id']}`" in context
        boundaries = json.loads(re.search(r"```json\n(.*?)\n```", context, re.DOTALL)[1])
        for field in ("applicability", "verification", "claims", "skill_documents"):
            assert boundaries[field] == record.get(field)
    _record_worker_peak(request, "after", "repository_scope")


def test_previous_twelve_records_keep_their_ids_and_scopes():
    authored = {record["id"]: record for record in authored_records(LIBRARY)}
    original = {
        "ascend": (
            "minimax_h3_reference_kv_reuse",
            "minimax_h3_sp_head_buckets",
            "qwen_image_21_eager_t2i",
        ),
        "common": (
            "measurement_and_profiling",
            "production_integration_gates",
            "upstream_review_gates",
        ),
        "cuda": (
            "minimax_h3_adaln_schedule_cache",
            "minimax_h3_cuda_mxfp8",
            "minimax_h3_fp32_modulation",
            "minimax_h3_qk_norm_rope",
            "minimax_h3_ref2va_teacache",
            "minimax_h3_vae_stacked_tiling",
        ),
    }
    for backend, names in original.items():
        for name in names:
            record = authored[f"vllm_omni.{backend}.diffusion.{name}"]
            assert (record["repo"], record["backend"], record["component"]) == (
                "vllm_omni",
                backend,
                "diffusion",
            )
            scenario = "diffusion.video_generation"
            if backend == "common":
                scenario = "diffusion.*"
            elif name == "qwen_image_21_eager_t2i":
                scenario = "diffusion.image_generation"
            assert record["scenario"] == scenario
            assert record["verification"]["locally_verified"] is False


def test_english_documents_are_packaged_local_and_repository_owned():
    records = [
        record for record in authored_records(LIBRARY)
        if "en" in record.get("skill_documents", {})
    ]
    assert {record["repo"] for record in records} == set(REPOSITORIES)
    for record in records:
        assert set(record["skill_documents"]) == {"en"}
        expected = LIBRARY / "systems/engines" / record["repo"].replace("_", "-")
        # skill_documents holds the logical "data/..." key; K02 moved the physical
        # corpus under the Knowledge module without changing that spelling.
        document = (PACKAGE / "knowledge" / record["skill_documents"]["en"]).resolve()
        assert document.is_relative_to(expected.resolve())
        assert "translations" not in document.relative_to(expected.resolve()).parts
        assert document.name == "SKILL.md" and document.is_file()


def test_portable_library_retains_english_resources_licenses_and_resolving_local_links():
    engine_nodes = 0
    for repo in REPOSITORIES:
        owner = LIBRARY / "systems/engines" / repo.replace("_", "-")
        assert (owner / "SKILL.md").is_file()
        license_text = (owner / "LICENSE").read_text(encoding="utf-8")
        assert ("MIT License" if repo == "strata" else "Apache License") in license_text
        assert (owner / "references/repo-routing-metadata.json").is_file()
        assert list((owner / "references").glob("repo-provenance.*"))
        subskills = list((owner / "sub-skills").glob("*/SKILL.md"))
        assert len(subskills) == 3
        engine_nodes += 1 + len(subskills)
    assert engine_nodes == 20
    router = LIBRARY / "workflows/research/inference-engine-research"
    assert (router / "SKILL.md").is_file()
    documents = list(LIBRARY.rglob("*.md"))
    for document in documents:
        for target in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
            link = urlsplit(target)
            if link.scheme or link.netloc or not link.path:
                continue
            destination = (document.parent / unquote(link.path)).resolve()
            assert destination.is_relative_to(PACKAGE.resolve()), (document, target)
            assert destination.exists(), (document, target)
    assert (LIBRARY / "systems/engines/strata/scripts/summarize_trials.py").is_file()


def test_task_router_cards_are_readable_and_point_to_registered_skills():
    from inferrsi.knowledge.skill_catalog import skill_resource

    registry = json.loads((LIBRARY / "skill-index.json").read_text(encoding="utf-8"))["skills"]
    router = "inference-task-router"
    root = LIBRARY / registry[router]["path"]
    instructions = (root / "SKILL.md").read_text(encoding="utf-8")
    tasks = {"day0-model", "performance", "debug", "accuracy", "version-align",
             "derived-engine", "independent-engine"}
    for task in tasks:
        path = f"references/routes/{task}.json"
        assert f"]({path})" in instructions
        card = json.loads(skill_resource(LIBRARY, router, path).read_text(encoding="utf-8"))
        assert card["task"] == task and card["required_inputs"] and card["acceptance_evidence"]
        assert card["candidate_skill_ids"] and set(card["candidate_skill_ids"]) <= set(registry)


def test_library_root_exposes_task_routing_and_supporting_categories():
    assert {path.name for path in LIBRARY.iterdir() if path.is_file()} == {
        "README.md", "skill-index.json",
    }
    assert {path.name for path in LIBRARY.iterdir() if path.is_dir()} == {
        "tasks", "systems", "playbooks", "workflows", "casebooks", "records", "config", "_compiled",
    }
    assert not any(path.name == "zh-CN" for path in LIBRARY.rglob("*") if path.is_dir())
    references = LIBRARY / "workflows/research/inference-engine-research/references"
    assert (references / "import.md").is_file()
    manifest = json.loads((references / "source-manifest.json").read_text(encoding="utf-8"))
    assert {row["skill"] for row in manifest["sources"]} == {
        repo.replace("_", "-") for repo in REPOSITORIES
    }
    assert {
        name: directory.relative_to(LIBRARY).as_posix()
        for name, (directory, _) in skill_registrations(LIBRARY).items()
    } == skill_owners(LIBRARY)
    entries = set(LIBRARY.rglob("SKILL.md"))
    nested = {p for p in entries if "sub-skills" in p.relative_to(LIBRARY).parts}
    assert nested == {
        owner.parent / link for owner in entries - nested
        for link in re.findall(r"sub-skills/[^/\s]+/SKILL\.md", owner.read_text(encoding="utf-8"))
    }
    router = LIBRARY / "workflows/research/inference-engine-research"
    strata = LIBRARY / "systems/engines/strata"
    assert (router / "references/overview.md").is_file()
    assert (strata / "references/design-space-analysis.md").is_file()


def test_bundled_trial_helper_excludes_failed_configs_and_rejects_mixed_context(tmp_path):
    csv = tmp_path / "trials.csv"
    header = (
        "trial_id,config_id,experiment_id,hardware_id,workload_id,baseline_id,"
        "ttft_ms,decode_tps,peak_vram_mib,peak_ram_mib,quality_ok,valid\n"
    )
    rows = (
        "a1,flaky,exp,gpu,work,base,1,1000,10,10,true,true\n"
        "a2,flaky,exp,gpu,work,base,1,1000,10,10,false,true\n"
        "b1,stable,exp,gpu,work,base,100,10,400,900,true,true\n"
    )
    csv.write_text(header + rows, encoding="utf-8")
    command = [
        sys.executable,
        str(LIBRARY / "systems/engines/strata/scripts/summarize_trials.py"),
        str(csv),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    summary = json.loads(result.stdout)
    assert summary["accepted_trials"] == 2
    assert summary["pareto_config_ids"] == ["stable"]
    assert summary["configs"][0]["eligible_for_pareto"] is False
    csv.write_text(header + rows.replace("a2,flaky,exp,gpu,", "a2,flaky,exp,other-gpu,"))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert "Mixed or missing context" in json.loads(result.stdout)["error"]
