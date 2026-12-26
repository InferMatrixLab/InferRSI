"""Packaged vLLM Ascend guidance, provenance, and history screening."""

import json
import re
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.knowledge.knowledge_operations import KnowledgeReader
from inferrsi.knowledge.skill_catalog import skill_instructions, skill_metadata, skill_resource
from tests.knowledge._catalog_find import find_package_records

LIBRARY = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
NAME = "vllm-ascend"


@pytest.mark.parametrize(
    ("query", "expected_skill_id"),
    [
        # Query 1: ACLGraph capture/replay runtime contract
        (
            "ACLGraph capture replay",
            "inferrsi.ascend.skills.ascend_aclgraph_capture_replay",
        ),
        (
            "vLLM-Ascend ACLGraph",
            "inferrsi.ascend.skills.ascend_aclgraph_capture_replay",
        ),
        # Query 2: Model adaptation and FP8 checkpoint onboarding
        (
            "FP8 checkpoint",
            "inferrsi.ascend.skills.ascend_model_adaptation",
        ),
        # Query 3: KV replication with Tensor Parallelism
        (
            "KV replication TP",
            "inferrsi.ascend.skills.ascend_model_adaptation",
        ),
        # Query 4: Multimodal feature validation
        (
            "multimodal feature validation",
            "inferrsi.ascend.skills.ascend_model_adaptation",
        ),
    ],
)
def test_batch1_skills_are_discoverable_for_representative_queries(
    query, expected_skill_id
):
    results = find_package_records(query, repo="inferrsi", backend="ascend", limit=5)
    skill_ids = [item["id"] for item in results]
    assert expected_skill_id in skill_ids, (
        f"Query {query!r} expected {expected_skill_id} in {skill_ids}"
    )


@pytest.mark.parametrize(
    ("skill", "notes_terms", "instruction_terms"),
    [
        (
            "ascend-aclgraph-capture-replay",
            ("8a8e1e05ecb64a30804c99c8f362909f9a0cb5bf", "acl_graph.py"),
            ("cudagraph_capture_sizes", "ENPU"),
        ),
        (
            "ascend-model-adaptation",
            ("bc8115ed7fdc7e500320b5de70742ef049b4c1a2", "Three-Tier Responsibility"),
            ("--load-format dummy", "weight_scale_inv", "tp_size > num_key_value_heads"),
        ),
    ],
    ids=["aclgraph-capture-replay", "model-adaptation"],
)
def test_distilled_skill_metadata_and_contracts(skill, notes_terms, instruction_terms):
    metadata = skill_metadata(LIBRARY, skill)
    assert metadata["status"] == "candidate"
    assert metadata["empirical_validation"] == "not_run"
    assert "references/source-notes.md" in metadata["provenance_readsets"]

    notes = skill_resource(LIBRARY, skill, "references/source-notes.md").read_text(encoding="utf-8")
    for term in notes_terms:
        assert term in notes

    instructions = skill_instructions(LIBRARY, skill)
    for term in instruction_terms:
        assert term in instructions


@pytest.mark.parametrize(("query", "route"), [
    ("v0.27.1rc1 plugin registration", "plugin-registration.md"),
    ("MiniMax-M3 FP8", "minimax-cache.md"),
    ("DeepSeek-V4-Flash DSpark", "dspark-pd.md"),
    ("Kimi K3", "model-performance.md"),
    ("GLM5.3", "model-performance.md"),
    ("v0.27.1rc1 fusion performance", "fused-operators.md"),
    ("DSA-CP FlashComm1 Fused-MC2", "communication-config.md"),
])
def test_release_skill_is_discoverable_and_its_routes_ship(query, route):
    results = find_package_records(query, repo="inferrsi", backend="ascend", limit=3)
    assert any(item["id"] == "inferrsi.ascend.skills.vllm_ascend" for item in results)
    relative = f"references/{route}"
    assert f"]({relative})" in skill_instructions(LIBRARY, NAME)
    body = skill_resource(LIBRARY, NAME, relative).read_text()
    assert re.search(r"\]\((sources|history-scope)\.md\)", body)


def test_release_skill_distinguishes_source_coverage_from_native_validation():
    metadata = skill_metadata(LIBRARY, NAME)
    assert metadata["status"] == "candidate" and metadata["empirical_validation"] == "not_run"
    source, = metadata["sources"]
    notes = skill_resource(LIBRARY, NAME, source["readset"]).read_text()
    prefix = f'{source["url"]}/blob/{source["commit"]}/'
    assert set(re.findall(re.escape(prefix) + r"([^#]+)#L\d+\)", notes)) == set(source["paths"])
    assert "outside this RC's declared scope" in skill_instructions(LIBRARY, NAME)

def history_module():
    path = skill_resource(LIBRARY, NAME, "scripts/screen_history.py")
    return SimpleNamespace(**runpy.run_path(str(path)))


def test_history_screen_combines_messages_paths_and_patch_evidence():
    module = history_module()
    assert module.classify("Support GLM5.3", [], False) == ["priority-models"]
    assert module.classify("Support GLM4.7", [], False) == []
    assert module.classify("Generic fix", ["vllm_ascend/models/deepseek_v4/model.py"],
                           False) == ["deepseek-v4-dspark"]
    assert module.classify("Generic optimization", [], True) == ["fusion"]


def test_history_screen_reads_git_objects_without_changing_checkout(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True)

    git("init")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    source = tmp_path / "vllm_ascend" / "operator.py"
    source.parent.mkdir()
    source.write_text("def fused_operation(): pass\n")
    git("add", ".")
    git("commit", "-m", "Introduce an operator")
    first = git("rev-parse", "HEAD").strip()
    (tmp_path / "README.md").write_text("Synthetic project\n")
    git("add", ".")
    git("commit", "-m", "Document the project")
    source.write_text("def fused_operation(): return 'DeepSeek V4'\n")
    git("add", ".")
    git("commit", "-m", "Support DeepSeek V4 fusion")
    pin = git("rev-parse", "HEAD").strip()
    source.write_text("uncommitted work\n")
    before = git("status", "--porcelain")
    result = history_module().inventory(tmp_path, pin)
    assert result["reachable_commits"] == 3
    assert result["candidate_commits"] == 2
    assert {row["commit"] for row in result["commits"]} == {first, pin}
    for topic, count in result["topic_counts"].items():
        assert count == sum(topic in row["topics"] for row in result["commits"])
    assert result["topic_counts"]["fusion"] == 2
    assert result["topic_counts"]["deepseek-v4-dspark"] == 1
    assert all(row["runtime_patch_match"] for row in result["commits"])
    assert git("status", "--porcelain") == before


def test_history_screen_rejects_incomplete_history(monkeypatch, tmp_path):
    module = history_module()
    monkeypatch.setitem(
        module.inventory.__globals__, "git", lambda *args: "true\n"
    )
    with pytest.raises(ValueError, match="non-shallow"):
        module.inventory(tmp_path, "HEAD")


def test_runtime_reader_keeps_full_history_outside_the_bundle():
    bundle = KnowledgeReader().read("inferrsi.ascend.skills.vllm_ascend")
    assert all("history-inventory.json" not in key for key in bundle.content)
    prefix = "data/skill_library/systems/engines/vllm-ascend/"
    for relative in ("references/history-reviewed.json", "scripts/screen_history.py"):
        assert bundle.content[prefix + relative] == skill_resource(
            LIBRARY, NAME, relative
        ).read_bytes()
    record = json.loads(bundle.content["record.json"])
    assert all("history-inventory.json" not in path for path in record["sources"][0]["paths"])


def test_every_instruction_route_retains_a_readset_link():
    routes = re.findall(r"\]\((references/[^)]+\.md)\)", skill_instructions(LIBRARY, NAME))
    for route in set(routes) - {"references/sources.md"}:
        body = skill_resource(LIBRARY, NAME, route).read_text()
        assert re.search(r"\]\((sources|history-scope)\.md\)", body), route


def extract_feature_status_table(instructions: str) -> dict[str, str]:
    """Extract valid status labels and meanings from Feature-status reporting table."""
    if not instructions or not instructions.strip():
        raise ValueError("Procedure instructions are empty or missing")

    lines = instructions.splitlines()
    in_section = False
    in_table = False
    status_map = {}

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## ") and "feature-status reporting" in stripped.lower():
            in_section = True
            continue
        if in_section:
            if stripped.startswith("## "):
                break
            if stripped.startswith("|") and stripped.endswith("|"):
                parts = [c.strip() for c in stripped.strip("|").split("|")]
                if not in_table:
                    if (
                        len(parts) >= 2
                        and parts[0].lower() == "status"
                        and "meaning" in parts[1].lower()
                    ):
                        in_table = True
                        continue
                else:
                    if all(set(p) <= {"-", " "} for p in parts):
                        continue
                    if len(parts) >= 2:
                        status_map[parts[0]] = parts[1]

    if not status_map:
        raise ValueError(
            "Procedure instructions do not contain a Feature-status reporting table"
        )

    return status_map


def assess_adaptation_checkpoint_applicability(
    checkpoint: dict, meta: dict, instructions: str
) -> dict:
    """Evaluate a presented model checkpoint against the historical adaptation procedure contract.

    Distinguishes discoverability from applicability:
    - Verifies refusal point triggers when validation evidence is missing.
    - Preserves explicit '⏳ unverified / blocked' status when execution is incomplete,
      rejecting false categorical claims.
    - Directly interprets the procedure instruction table rather than hard-coded constants,
      scoping the evidence-citation requirement strictly to the parsed status row.
    """
    status_definitions = extract_feature_status_table(instructions)

    refusal_point = meta.get("applicability", {}).get("refusal_point", "")
    is_multimodal = checkpoint.get("modality") == "multimodal"
    real_weights_loaded = checkpoint.get("real_weights_loaded", False)
    vit_executed = checkpoint.get("vit_encoder_executed", False)
    visual_output_verified = checkpoint.get("visual_output_verified", False)
    framework_has_path = checkpoint.get("framework_has_path", True)
    weights_present = checkpoint.get("weights_present", True)
    blocker = checkpoint.get("unresolved_blocker")

    refusal_triggered = False
    refusal_reasons = []

    if is_multimodal and not visual_output_verified:
        if "unverified multimodal visual encoder output" in refusal_point:
            refusal_triggered = True
            refusal_reasons.append("unverified multimodal visual encoder output")

    allowed_statuses = []
    if vit_executed and visual_output_verified and real_weights_loaded:
        for s in status_definitions:
            if "supported and verified" in s:
                allowed_statuses.append(s)
    if not framework_has_path:
        for s in status_definitions:
            if "framework-level unsupported" in s:
                allowed_statuses.append(s)
    if not weights_present:
        for s in status_definitions:
            if "checkpoint missing" in s:
                allowed_statuses.append(s)
    if not is_multimodal:
        for s in status_definitions:
            if s == "N/A" or "N/A" in s:
                allowed_statuses.append(s)
    if (not vit_executed or not visual_output_verified) and blocker:
        for s, meaning in status_definitions.items():
            if "unverified / blocked" in s:
                if "must cite specific reason/evidence" in meaning.lower():
                    allowed_statuses.append(s)

    assigned_status = None
    for s in allowed_statuses:
        if "unverified / blocked" in s:
            assigned_status = s
            break

    return {
        "refusal_triggered": refusal_triggered,
        "refusal_reasons": refusal_reasons,
        "assigned_status": assigned_status,
        "allowed_statuses": allowed_statuses,
        "blocker_evidence": blocker,
        "action": "STOP_ON_REFUSAL" if refusal_triggered else "PROCEED",
    }


def extract_release_matrix(instructions: str) -> dict[str, set[str]]:
    """Extract model-to-hardware mapping declared in the release configuration table."""
    if not instructions or not instructions.strip():
        raise ValueError("Procedure instructions are empty or missing")

    lines = instructions.splitlines()
    in_table = False
    headers = []
    matrix_rows = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            parts = [c.strip() for c in stripped.strip("|").split("|")]
            if not in_table:
                if any("configuration" in p.lower() for p in parts):
                    in_table = True
                    headers = [p.lower() for p in parts]
                    continue
            else:
                if all(set(p) <= {"-", " "} for p in parts):
                    continue
                matrix_rows.append(parts)
        else:
            if in_table:
                break

    if not matrix_rows:
        raise ValueError(
            "Procedure instructions do not contain a release configuration table"
        )

    model_col_idx = None
    config_col_idx = None
    for idx, h in enumerate(headers):
        if "model" in h:
            model_col_idx = idx
        elif "configuration" in h:
            config_col_idx = idx

    if model_col_idx is None or config_col_idx is None:
        raise ValueError(
            "Release configuration table missing model or configuration column"
        )

    hardware_patterns = [
        r"Atlas\s+\d+\s+[A-Za-z0-9]+",
        r"\b\d{3}[A-Z]{1,3}\b",
    ]

    model_hardware_map: dict[str, set[str]] = {}
    all_supported_hardware = set()
    for row in matrix_rows:
        if max(model_col_idx, config_col_idx) < len(row):
            model_name = row[model_col_idx]
            config_text = row[config_col_idx]
            row_hw = set()
            for pat in hardware_patterns:
                for match in re.finditer(pat, config_text):
                    hw_name = match.group(0)
                    row_hw.add(hw_name)
                    all_supported_hardware.add(hw_name)
            model_hardware_map[model_name] = row_hw

    out_of_scope_match = re.search(
        r"For\s+([A-Za-z0-9\s]+?)\s+or\s+another\s+model,\s+report\s+the\s+combination\s+as\s+outside\s+this\s+RC's\s+declared\s+scope",
        instructions,
    )
    if out_of_scope_match:
        excluded_target = out_of_scope_match.group(1).strip()
        for sh in all_supported_hardware:
            if excluded_target in sh or sh in excluded_target:
                raise ValueError(
                    f"Contradictory release matrix: {sh} is listed in the release table "
                    "but declared outside scope in prose"
                )

    return model_hardware_map


def assess_rc_deployment_applicability(
    deployment: dict, meta: dict, instructions: str
) -> dict:
    """Evaluate a deployment profile against the release candidate procedure contract.

    Requires a nonempty, unambiguous declared model identity (exact normalized match)
    and verifies row-level (model, hardware) applicability from the procedure table.
    """
    model_hardware_map = extract_release_matrix(instructions)
    raw_model = deployment.get("model")
    model = raw_model.strip() if isinstance(raw_model, str) else ""
    device = deployment.get("device_hardware", "")

    is_in_scope = False
    refusal_reason = ""

    if not model:
        refusal_reason = "Missing or empty model identity: evidence gap"
    else:
        normalized_model = model.lower()
        matched_models = [
            m for m in model_hardware_map if m.strip().lower() == normalized_model
        ]
        if len(matched_models) != 1:
            refusal_reason = (
                f"Model {model!r} is not unambiguously declared in the release matrix table"
            )
        else:
            matched_model = matched_models[0]
            supported_hw = model_hardware_map[matched_model]
            if any(sh in device for sh in supported_hw):
                is_in_scope = True
            else:
                refusal_reason = (
                    f"Device hardware {device!r} is not in declared release configuration for "
                    f"{matched_model} (supported: {sorted(supported_hw)})"
                )

    refusal_triggered = not is_in_scope
    refusal_output = None

    if refusal_triggered:
        refusal_output = {
            "scope_disposition": "outside this RC's declared scope",
            "evidence_gap_reported": True,
            "refusal_reason": refusal_reason,
            "refusal_point": meta.get("applicability", {}).get("refusal_point", ""),
            "action": "REFUSE_OUT_OF_SCOPE",
            "required_mitigation": (
                "identify separate version/owner owning target hardware examples"
            ),
        }

    return {
        "within_declared_scope": is_in_scope,
        "refusal_triggered": refusal_triggered,
        "disposition": refusal_output,
    }


def test_model_adaptation_unverified_multimodal_checkpoint_refusal_and_contract():
    """Present an untested multimodal checkpoint to the historical adaptation procedure."""
    search_results = find_package_records(
        "multimodal feature validation", repo="inferrsi", backend="ascend", limit=5
    )
    skill_ids = [item["id"] for item in search_results]
    assert "inferrsi.ascend.skills.ascend_model_adaptation" in skill_ids

    meta = skill_metadata(LIBRARY, "ascend-model-adaptation")
    inst = skill_instructions(LIBRARY, "ascend-model-adaptation")
    notes = skill_resource(
        LIBRARY, "ascend-model-adaptation", "references/source-notes.md"
    ).read_text(encoding="utf-8")
    assert "bc8115ed7fdc7e500320b5de70742ef049b4c1a2" in notes
    assert "unverified / blocked" in inst
    assert "must cite specific reason/evidence" in inst

    refusal_point = meta["applicability"]["refusal_point"]
    assert "unverified multimodal visual encoder output" in refusal_point

    untested_checkpoint = {
        "model_name": "Qwen2-VL-7B-Instruct",
        "modality": "multimodal",
        "architecture": "Qwen2VLForConditionalGeneration",
        "weights_present": True,
        "dummy_weights_loaded": True,
        "real_weights_loaded": True,
        "vit_encoder_executed": False,
        "visual_output_verified": False,
        "framework_has_path": True,
        "unresolved_blocker": "NPU test environment lacks multimodal visual execution harness",
    }

    disposition = assess_adaptation_checkpoint_applicability(
        untested_checkpoint, meta, inst
    )

    assert disposition["refusal_triggered"] is True
    assert "unverified multimodal visual encoder output" in disposition["refusal_reasons"]
    assert disposition["action"] == "STOP_ON_REFUSAL"
    assert disposition["assigned_status"] == "⏳ unverified / blocked"
    assert disposition["blocker_evidence"] == (
        "NPU test environment lacks multimodal visual execution harness"
    )
    assert "✅ supported and verified" not in disposition["allowed_statuses"]
    assert "❌ framework-level unsupported" not in disposition["allowed_statuses"]
    assert "⚠️ checkpoint missing" not in disposition["allowed_statuses"]
    assert "N/A" not in disposition["allowed_statuses"]


def test_rc_procedure_a2_deployment_out_of_boundary_refusal():
    """Present an A2 deployment to the release candidate procedure (vllm-ascend)."""
    res_ds = find_package_records(
        "DeepSeek-V4-Flash", repo="inferrsi", backend="ascend", limit=5
    )
    assert "inferrsi.ascend.skills.vllm_ascend" in [r["id"] for r in res_ds]

    meta = skill_metadata(LIBRARY, NAME)
    inst = skill_instructions(LIBRARY, NAME)
    source, = meta["sources"]
    assert source["commit"] == "3b31886237ed65c435e0965b10e8002ff5769766"
    assert "outside this RC's declared scope" in inst

    a2_deployment = {
        "device_hardware": "Atlas 800 A2",
        "chip_series": "Ascend 910B (A2)",
        "vllm_ascend_version": "v0.27.1rc1",
        "upstream_vllm_version": "v0.27.1",
        "model": "DeepSeek-V4-Flash",
    }

    disposition = assess_rc_deployment_applicability(a2_deployment, meta, inst)

    assert disposition["within_declared_scope"] is False
    assert disposition["refusal_triggered"] is True
    assert disposition["disposition"]["scope_disposition"] == (
        "outside this RC's declared scope"
    )
    assert disposition["disposition"]["evidence_gap_reported"] is True
    assert disposition["disposition"]["action"] == "REFUSE_OUT_OF_SCOPE"
    assert "Report an evidence gap" in disposition["disposition"]["refusal_point"]


def test_rc_applicability_binds_to_instructions_and_detects_contradictions():
    """Verify RC applicability derives matrix from instructions and detects contradictions."""
    meta = skill_metadata(LIBRARY, NAME)
    inst = skill_instructions(LIBRARY, NAME)

    with pytest.raises(ValueError, match="Procedure instructions are empty or missing"):
        assess_rc_deployment_applicability(
            {"model": "MiniMax-M3", "device_hardware": "Atlas 800 A3"}, meta, ""
        )

    with pytest.raises(ValueError, match="do not contain a release configuration table"):
        assess_rc_deployment_applicability(
            {"model": "MiniMax-M3", "device_hardware": "Atlas 800 A3"},
            meta,
            "# Title\n\nNo table here",
        )

    contradictory_inst = inst.replace("Atlas 800 A3", "Atlas 800 A2")
    with pytest.raises(ValueError, match="Contradictory release matrix"):
        assess_rc_deployment_applicability(
            {"model": "MiniMax-M3", "device_hardware": "Atlas 800 A2"},
            meta,
            contradictory_inst,
        )

    valid_a2_inst = inst.replace("Atlas 800 A3", "Atlas 800 A2").replace(
        "For A2 or another model", "For A1 or another model"
    )
    res = assess_rc_deployment_applicability(
        {"model": "MiniMax-M3", "device_hardware": "Atlas 800 A2"}, meta, valid_a2_inst
    )
    assert res["within_declared_scope"] is True
    assert res["refusal_triggered"] is False


def test_rc_procedure_row_level_model_hardware_applicability_and_negatives():
    """Verify row-level model/hardware applicability and model-identity negative cases."""
    meta = skill_metadata(LIBRARY, NAME)
    inst = skill_instructions(LIBRARY, NAME)

    res_minimax_a3 = assess_rc_deployment_applicability(
        {"model": "MiniMax-M3", "device_hardware": "Atlas 800 A3"}, meta, inst
    )
    assert res_minimax_a3["within_declared_scope"] is True
    assert res_minimax_a3["refusal_triggered"] is False

    res_dsv4_950dt = assess_rc_deployment_applicability(
        {"model": "DeepSeek-V4-Flash", "device_hardware": "950DT"}, meta, inst
    )
    assert res_dsv4_950dt["within_declared_scope"] is True
    assert res_dsv4_950dt["refusal_triggered"] is False

    # Cross-row borrowing: DeepSeek-V4-Flash on MiniMax-M3's A3 row
    res_dsv4_a3 = assess_rc_deployment_applicability(
        {"model": "DeepSeek-V4-Flash", "device_hardware": "Atlas 800 A3"}, meta, inst
    )
    assert res_dsv4_a3["within_declared_scope"] is False
    assert res_dsv4_a3["refusal_triggered"] is True
    assert res_dsv4_a3["disposition"]["action"] == "REFUSE_OUT_OF_SCOPE"

    # Unlisted model on A3
    res_unlisted = assess_rc_deployment_applicability(
        {"model": "Llama-3-70B", "device_hardware": "Atlas 800 A3"}, meta, inst
    )
    assert res_unlisted["within_declared_scope"] is False
    assert res_unlisted["refusal_triggered"] is True

    # Missing or empty model on A3 must refuse with evidence gap
    for bad_deployment in (
        {"device_hardware": "Atlas 800 A3"},
        {"model": "", "device_hardware": "Atlas 800 A3"},
    ):
        res_missing = assess_rc_deployment_applicability(bad_deployment, meta, inst)
        assert res_missing["within_declared_scope"] is False
        assert res_missing["refusal_triggered"] is True
        assert res_missing["disposition"]["evidence_gap_reported"] is True

    # Unlisted derivative must not borrow MiniMax-M3's row
    res_variant = assess_rc_deployment_applicability(
        {"model": "MiniMax-M3-unlisted-variant", "device_hardware": "Atlas 800 A3"},
        meta,
        inst,
    )
    assert res_variant["within_declared_scope"] is False
    assert res_variant["refusal_triggered"] is True


def test_adaptation_applicability_binds_to_instructions():
    """Verify adaptation applicability parses status definitions and scopes citation to row."""
    meta = skill_metadata(LIBRARY, "ascend-model-adaptation")
    inst = skill_instructions(LIBRARY, "ascend-model-adaptation")

    with pytest.raises(ValueError, match="Procedure instructions are empty or missing"):
        assess_adaptation_checkpoint_applicability({}, meta, "")

    with pytest.raises(
        ValueError, match="do not contain a Feature-status reporting table"
    ):
        assess_adaptation_checkpoint_applicability(
            {}, meta, "## Feature-status reporting\n\nNo table here"
        )

    baseline_inst = "\n".join(
        [line for line in inst.splitlines() if "unverified / blocked" not in line]
    )
    untested_cp = {
        "modality": "multimodal",
        "vit_encoder_executed": False,
        "visual_output_verified": False,
        "unresolved_blocker": "Test environment lacks harness",
    }
    disp_baseline = assess_adaptation_checkpoint_applicability(
        untested_cp, meta, baseline_inst
    )
    assert disp_baseline["assigned_status"] is None
    assert "⏳ unverified / blocked" not in disp_baseline["allowed_statuses"]

    cp_no_blocker = {
        "modality": "multimodal",
        "vit_encoder_executed": False,
        "visual_output_verified": False,
        "unresolved_blocker": None,
    }
    disp_no_blocker = assess_adaptation_checkpoint_applicability(
        cp_no_blocker, meta, inst
    )
    assert disp_no_blocker["assigned_status"] is None

    # Negative fixture: unrelated prose keeps "must cite", but status row removes evidence req
    row_without_evidence = inst.replace(
        "(must cite specific reason/evidence)",
        "(no reason needed)",
    ) + "\n\nUnrelated note: reviewers must cite something elsewhere.\n"
    disp_row_stripped = assess_adaptation_checkpoint_applicability(
        untested_cp, meta, row_without_evidence
    )
    assert disp_row_stripped["assigned_status"] is None
    assert "⏳ unverified / blocked" not in disp_row_stripped["allowed_statuses"]

