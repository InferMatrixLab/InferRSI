import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib import import_module
from importlib.metadata import requires
from importlib.resources import as_file, files
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import inferrsi
import inferrsi.harness
from inferrsi.apps.api import CandidateProvider, EvaluationPort, EvidenceCapture
from inferrsi.apps.cli import main
from inferrsi.benchmark.registry import builtin_tasks, describe_task, task_resources
from inferrsi.benchmark.skill_eval_engineering import REQUEST
from inferrsi.contracts import RunSpec, claim, evidence, json_v1
from inferrsi.knowledge._source_snapshot import BUNDLE_LIBRARY, LIBRARY
from inferrsi.knowledge.atomic_generation import RELEASE_INTAKE_PIN
from inferrsi.knowledge.catalog import (
    _split_skill_metadata,
    authored_records,
    get_knowledge,
    knowledge_records,
    search_knowledge,
)
from inferrsi.knowledge.knowledge_find import find, load_corpus
from inferrsi.knowledge.knowledge_operations import IdentityError, KnowledgeReader
from inferrsi.resources import repository_packs
from inferrsi.resources.repository_packs import REPO_TYPES, repository_pack

assert callable(EvidenceCapture)

# Public digest and error imports must work without loading storage or targets.
subprocess.run([sys.executable, "-I", "-B", "-c", """
import hashlib
import sys
from importlib.util import find_spec
from pathlib import Path
from inferrsi.harness import records
from inferrsi.harness.api import PUBLIC_ERROR_CODES, PartialExecutionFacts, PublicError
from inferrsi.harness.executor import request_digest

assert request_digest({}) == "sha256:" + hashlib.sha256(b"{}").hexdigest()
assert "InvalidRequest" in PUBLIC_ERROR_CODES
for name in (
    "sqlite3", "inferrsi.harness.records._run_store", "inferrsi.harness.executor._execution",
):
    assert name not in sys.modules, name
for old in (
    "run_store", "execution_spec", "errors", "atomic_json", "artifact_primitives",
    "service_observations", "usage", "generation", "prepared_binding",
    "generation_feedback", "generation_lineage", "execution_service", "entry_code",
    "evidence_capture", "input_binding", "artifact_sandbox", "candidates", "confinement",
    "skill_evaluation",
):
    assert find_spec("inferrsi.harness." + old) is None, old
from inferrsi.harness import api
from inferrsi.harness.executor import LocalCpuTarget, execute_attempt
from inferrsi.harness.records import RunStore, RunStoreReader, allocate_attempt

assert not hasattr(api, "LocalCpuTarget")
assert not hasattr(api, "Harness")
assert find_spec("inferrsi.harness.api._harness") is None
assert callable(execute_attempt)
assert callable(allocate_attempt)
try:
    LocalCpuTarget("cpu", "1", Path("relative"))
except PublicError as error:
    assert type(error) is PublicError and error.code == "InvalidRequest"
else:
    raise AssertionError("LocalCpuTarget accepted a relative root")
assert issubclass(RunStore, RunStoreReader)
try:
    RunStore(Path("relative"), "p5")
except PublicError as error:
    assert type(error) is PublicError and error.code == "InvalidRequest"
else:
    raise AssertionError("RunStore accepted a relative root")
"""], check=True)

# The new Harness binding port ships independently of Apps and Benchmark.
subprocess.run([
    sys.executable, "-I", "-B", "-c",
    "import sys; from importlib.util import find_spec; "
    "from inferrsi.harness import executor; "
    "from inferrsi.harness.executor import entry_code, evidence_capture; "
    "assert callable(entry_code.capture_module); "
    "assert callable(evidence_capture.observe); "
    "assert set(executor.__all__).isdisjoint(('entry_code', 'evidence_capture')); "
    "assert find_spec('inferrsi.harness.executor._entry_code') is None; "
    "assert find_spec('inferrsi.harness.executor._evidence_capture') is None; "
    "assert all(callable(getattr(executor, n)) for n in ('prepare_generation', "
    "'read_prepared_binding', 'project_prepared_binding', 'verify_prepared_binding')); "
    "assert not any(n == root or n.startswith(root + '.') for n in sys.modules "
    "for root in ('inferrsi.apps', 'inferrsi.benchmark', 'inferrsi.knowledge'))",
], check=True, capture_output=True, text=True)

package_root = Path(inferrsi.__file__).resolve().parent.parent
assert package_root.name != "src", "This check requires an installed package"

# Legacy Knowledge imports resolve to the same shipped modules in either import order.
knowledge_import_probe = """
import sys
from importlib import import_module
from pathlib import Path

path, prefix, old, new, symbol = sys.argv[1:]
sys.path.insert(0, path)
assert Path(import_module("inferrsi").__file__).parent.parent == Path(path)
import_module(prefix)
first = f"{prefix}.{old}"
second = f"{prefix}.{new}"
assert first not in sys.modules and second not in sys.modules
first_module = import_module(first)
second_module = import_module(second)
assert first_module is second_module, (first, second)
assert getattr(first_module, symbol) is getattr(second_module, symbol)
"""
install_paths = [str(package_root)]
if os.name == "nt" and not install_paths[0].startswith("\\\\?\\"):
    normal = install_paths[0]
    extended = "\\\\?\\UNC\\" + normal[2:] if normal.startswith("\\\\") else "\\\\?\\" + normal
    install_paths.append(extended)

for prefix, old, new, symbol in (
    ("inferrsi.knowledge.atomic", "request", "read_contract", "PinnedRead"),
    ("inferrsi.knowledge.atomic", "package_bindings", "package_projection", "PackageOriginal"),
    ("inferrsi.knowledge", "_knowledge_errors", "atomic.read_contract", "MissingSkillsExtra"),
):
    for install_path in install_paths:
        for first, second in ((old, new), (new, old)):
            subprocess.run([
                sys.executable, "-I", "-S", "-B", "-c", knowledge_import_probe,
                install_path, prefix, first, second, symbol,
            ], check=True)


def find_records(query, *, limit=10, **scope):
    hits = find(query, load_corpus(kinds=("skill", "record"), **scope),
                limit=limit, pin_material=True)
    return [get_knowledge(hit["material_ref"].removeprefix("package:"))
            for hit in hits["items"] if hit.get("material_ref", "").startswith("package:")]


def bundle_key(logical):
    """Return the package-relative bundle key for a bundle or pinned-record key.

    Bundle keys are "data/...". Pinned record paths name the corpus at the
    recorded source revision (LIBRARY); this is the inverse of source_entry().
    """
    if logical.startswith(LIBRARY + "/"):
        return BUNDLE_LIBRARY + logical[len(LIBRARY):]
    return logical


def skill_sections(raw):
    # A description can contain "---" in the middle of a line.
    _, header, body = re.split(r"^---[ \t]*(?=\r?$)", raw, maxsplit=2, flags=re.MULTILINE)
    return header, body


def owner_fields(skill_bytes):
    _, fields = _split_skill_metadata(skill_sections(skill_bytes.decode("utf-8"))[0])
    assert isinstance(fields, dict)
    return fields


def resource(logical):
    """Resolve a logical knowledge key to its installed physical location."""
    relative = bundle_key(logical)
    assert relative.startswith("data/"), logical
    return files("inferrsi").joinpath("knowledge", *relative.split("/"))

assert builtin_tasks(), "Task registry is missing from the installation"
assert "torch" not in sys.modules and "torch_npu" not in sys.modules
for benchmark_name in builtin_tasks():
    assert isinstance(describe_task(benchmark_name)["manifest"], dict)
    root = task_resources(benchmark_name)
    for resource_name in ("task.json", "TASK.md", "benchmark.py", "LICENSE"):
        assert root.joinpath(resource_name).is_file(), (benchmark_name, resource_name)

veriserve = import_module("inferrsi.benchmark.validators.veriserve")
identity = veriserve.observer_identity()
assert set(identity["files"]) == set(veriserve.OBSERVER_FILES)
assert set(identity["adapter_files"]) == set(veriserve.ADAPTER_FILES)
observer_resources = files("inferrsi.benchmark.validators.veriserve_observer")
assert "MIT License" in observer_resources.joinpath("LICENSE").read_text(encoding="utf-8")
assert veriserve.SOURCE["revision"] in observer_resources.joinpath(
    "upstream-NOTICE"
).read_text(encoding="utf-8")


def _inventory(root, prefix):
    found = {}
    pending = [(root, prefix)]
    while pending:
        node, name = pending.pop()
        for child in node.iterdir():
            path = f"{name}/{child.name}"
            if child.is_dir():
                # An installer byte-compiles packaged scripts; caches are not resources.
                if child.name != "__pycache__":
                    pending.append((child, path))
            else:
                found[path] = hashlib.sha256(child.read_bytes()).hexdigest()
    return found


def local_skill_paths(source):
    """Fallback for manual checks without a frozen checkout."""
    expected = {}
    for entry in source.rglob("SKILL.md"):
        relative = entry.parent.relative_to(source)
        if "sub-skills" in relative.parts:
            continue
        header, _ = skill_sections(entry.read_text(encoding="utf-8"))
        if _split_skill_metadata(header)[1] is None:  # imported research routers
            continue
        assert entry.parent.name not in expected, relative
        expected[entry.parent.name] = relative.as_posix()
    return expected


def catalog_hash(data):
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    return hashlib.sha256(raw).hexdigest()


def check_skill_membership(library, checkout):
    source = Path(checkout) / "knowledge/data/skill_library" if checkout else library
    inventory = os.environ.get("INFERRSI_SKILL_INVENTORY")
    if inventory:
        frozen = json.loads(Path(inventory).read_bytes())
        expected = {name: row["registration"]["path"] for name, row in frozen.items()}
    else:
        expected = local_skill_paths(source)
    registry = json.loads(library.joinpath("skill-index.json").read_bytes())["skills"]
    compiled = json.loads(library.joinpath("_compiled", "inputs.json").read_bytes())
    for kind, actual in (("registry", registry), ("compiled inputs", compiled)):
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        assert expected and not (missing or extra), f"{kind}: {missing=} {extra=}"
    for name, relative in expected.items():
        assert registry[name]["path"] == relative, name
        directory = library.joinpath(*relative.split("/"))
        assert directory.joinpath("SKILL.md").is_file(), name
        if inventory:
            row = frozen[name]
            assert registry[name] == row["registration"], name
            assert compiled[name] == row["inputs"], name
            for path, digest in row["inputs"]["files"].items():
                resource = directory.joinpath(*path.split("/"))
                assert resource.is_file(), (name, path)
                assert hashlib.sha256(resource.read_bytes()).hexdigest() == digest, (name, path)
    generated = {}
    if checkout:
        revision = subprocess.check_output(
            ["git", "-C", str(Path(checkout).parents[1]), "rev-parse", "HEAD"], text=True,
        ).strip()
        reviewed = json.loads((source / "skill-index.json").read_bytes())["skills"]
        for name, row in reviewed.items():
            assert registry.get(name) == row, name
        expected_registry, inputs = registry, compiled
        if inventory:
            expected_registry = {name: row["registration"] for name, row in frozen.items()}
            inputs = {name: row["inputs"] for name, row in frozen.items()}
            for item in inputs.values():
                item["files"] = dict(sorted(item["files"].items()))
        digest = catalog_hash({"schema_version": 1, "skills": expected_registry})
        manifest = {
            "schema_version": 2,
            "repository": "https://github.com/InferMatrixLab/InferRSI",
            "source_revision": revision,
            "registry": {
                "path": f"{LIBRARY}/skill-index.json",
                "sha256": hashlib.sha256((source / "skill-index.json").read_bytes()).hexdigest(),
            },
            "derived_registry_sha256": digest,
        }
        generated = {
            "skill-index.json": digest,
            "_compiled/inputs.json": catalog_hash(inputs),
            "_compiled/_provenance.json": catalog_hash(manifest),
        }
        for path, fingerprint in generated.items():
            raw = library.joinpath(*path.split("/")).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == fingerprint, path
    records = search_knowledge(repo="inferrsi", limit=len(expected) + 1)
    assert sorted((r["title"], r["backend"]) for r in records) == sorted(
        (name, row["backend"]) for name, row in registry.items()
    ), "Installed skill abstracts differ from the registry"
    if inventory:
        for record in records:
            name = record["title"]
            assert record["skill_metadata"]["status"] == frozen[name]["status"], name
    return registry, records, generated


def check_legacy_knowledge(checkout):
    library = resource("data/skill_library")
    registry, skill_index, generated = check_skill_membership(library, checkout)
    # A development wheel carries the author files. It has no release grant
    # that would allow whole-Record reads or unscoped recommendations.
    records = authored_records(library)
    assert len(records) == 47 and all(row["schema_version"] == 2 for row in records)
    assert not knowledge_records(include_skill_views=False)
    reader = KnowledgeReader()
    for row in records:
        try:
            reader.read("package:" + row["id"])
        except IdentityError as error:
            assert error.code == "unknown_identity"
        else:
            raise AssertionError(f"Unscoped Record read succeeded for {row['id']}")
    assert resource("data/skill_library/records/README.md").is_file()
    assert repository_pack("vllm_rlt")["id"] == "vllm_rlt"
    assert not search_knowledge(repo="vllm_omni", backend="ascend")
    assert all(not item["verification"]["locally_verified"] for item in records)
    mlx_ids = {
        "mlx.mlx.execution.evaluation_completion",
        "mlx.mlx.execution.cross_stream_dependency",
        "mlx.mlx.execution.post_detachment_buffer_lifetime",
    }
    mlx_records = [r for r in records if r["repo"] == "mlx" and r.get("tier") == "dependency"]
    assert {record["id"] for record in mlx_records} == mlx_ids
    assert all(record["backend"] == "mlx" for record in mlx_records)
    mlx_document = (
        "data/skill_library/systems/frameworks/mlx/lazy-evaluation-stream-lifetimes/SKILL.md"
    )
    mlx_ref = "package:inferrsi.common.skills.lazy_evaluation_stream_lifetimes"
    bundle = reader.read(mlx_ref)
    assert reader.read(mlx_ref, revision=bundle.revision).metadata["backend"] == "mlx"
    assert reader.resource(
        mlx_ref, mlx_document, revision=bundle.revision,
    ) == resource(mlx_document).read_bytes()
    assert all(not item["verification"]["locally_verified"] for item in skill_index)
    assert all(record["index_type"] == "packaged-skill" for record in skill_index)
    ascend_rc = KnowledgeReader().read("inferrsi.ascend.skills.vllm_ascend")
    for note in ("plugin-registration", "minimax-cache", "dspark-pd", "sources",
                 "deepseek-v4-evolution", "communication-config", "model-performance",
                 "fused-operators", "history-scope"):
        key = f"data/skill_library/systems/engines/vllm-ascend/references/{note}.md"
        assert ascend_rc.content[key] == resource(key).read_bytes()
    for relative in ("references/history-reviewed.json", "scripts/screen_history.py"):
        key = f"data/skill_library/systems/engines/vllm-ascend/{relative}"
        assert ascend_rc.content[key] == resource(key).read_bytes()
    assert all("history-inventory.json" not in key for key in ascend_rc.content)
    assert not resource(
        "data/skill_library/systems/engines/vllm-ascend/references/history-inventory.json"
    ).is_file()
    video_diffusion = KnowledgeReader().read(
        "inferrsi.ascend.skills.ascend_video_diffusion_optimization"
    )
    assert (
        "data/skill_library/systems/platforms/ascend/ascend-video-diffusion-optimization/SKILL.md"
        in video_diffusion.content
    )
    case_path = (
        "data/skill_library/casebooks/inference/inference-optimization-casebook/"
        "cases/admission-drain-occupancy.md"
    )
    assert case_path in video_diffusion.content
    assert video_diffusion.dependencies
    assert (
        json.loads(video_diffusion.content["record.json"])["skill_metadata"]["name"]
        == "ascend-video-diffusion-optimization"
    )
    h3_identity = "inferrsi.common.skills.audit_h3_runtime_residency"
    h3_bundle = KnowledgeReader().read(h3_identity)
    h3_prefix = "data/skill_library/systems/engines/h3-c/audit-h3-runtime-residency/"
    h3_inventory = json.loads(h3_bundle.content[
        h3_prefix + "references/minimax-h3-weight-inventory.json"
    ])
    assert h3_inventory["selections"][0]["totals"]["logical_tensor_elements"] == 69_235_580_593
    h3_metadata = owner_fields(h3_bundle.content[h3_prefix + "SKILL.md"])
    assert h3_metadata["status"] == "candidate"
    assert h3_metadata["empirical_validation"] == "not_run"
    assert h3_metadata["sources"][0]["commit"] == "8974cc055ea9c02fcd14cc27dfda3e1027c05153"
    for relative in (
        "SKILL.md", "LICENSE", "references/source-identity.json", "references/source-notes.md",
        "references/phase-residency.md", "references/precision-and-streaming.md",
        "references/validation.md", "references/THIRD_PARTY_NOTICES.md",
        "references/minimax-h3-apple.md",
    ):
        assert h3_prefix + relative in h3_bundle.content
    h3_metal_identity = "inferrsi.common.skills.audit_h3_metal_fasth3_semantics"
    h3_metal_bundle = KnowledgeReader().read(h3_metal_identity)
    h3_metal_prefix = (
        "data/skill_library/systems/engines/h3-metal/audit-h3-metal-fasth3-semantics/"
    )
    h3_metal_metadata = owner_fields(h3_metal_bundle.content[h3_metal_prefix + "SKILL.md"])
    assert h3_metal_metadata["status"] == "candidate"
    assert h3_metal_metadata["empirical_validation"] == "not_run"
    assert h3_metal_metadata["sources"][0]["commit"] == "4ba47a3eabdbebf801ac6664b31f8ec168bc57a8"
    for relative in (
        "SKILL.md", "LICENSE", "references/source-identity.json",
        "references/source-notes.md", "references/semantic-contracts.md", "references/preflight.md",
        "references/troubleshooting.md", "references/repo-provenance.md",
        "references/THIRD_PARTY_NOTICES.md", "scripts/audit_fasth3.py",
    ):
        assert h3_metal_prefix + relative in h3_metal_bundle.content
    h3_metal_namespace = {"__name__": "installed_h3_metal_audit"}
    exec(compile(h3_metal_bundle.content[h3_metal_prefix + "scripts/audit_fasth3.py"],
                 "audit_fasth3.py", "exec"), h3_metal_namespace)
    h3_metal_audit = h3_metal_namespace["audit"](h3_metal_namespace["example"]())
    assert h3_metal_audit["layout"]["topk_double"] == 12
    assert h3_metal_audit["native_execution"] == "not_run"
    afd_identity = "inferrsi.cuda.skills.audit_afd_p2p_exchanges"
    afd_bundle = KnowledgeReader().read(afd_identity)
    afd_prefix = "data/skill_library/systems/engines/afd-plugin/audit-afd-p2p-exchanges/"
    for relative in ("SKILL.md", "references/source-notes.md",
                     "references/afd-plugin-LICENSE.md"):
        assert afd_prefix + relative in afd_bundle.content
    hopper_identity = "inferrsi.cuda.skills.reason_hopper_kernels"
    hopper_bundle = KnowledgeReader().read(hopper_identity)
    hopper_prefix = "data/skill_library/systems/platforms/cuda/reason-hopper-kernels/"
    hopper_metadata = owner_fields(hopper_bundle.content[hopper_prefix + "SKILL.md"])
    assert hopper_metadata["status"] == "candidate"
    assert hopper_metadata["empirical_validation"] == "not_run"
    hopper_inventory = json.loads(hopper_bundle.content[
        hopper_prefix + "references/source-inventory.json"
    ])
    assert hopper_inventory["coverage"]["synthesis_pages"] == 48
    assert hopper_inventory["coverage"]["sm90_source_headers"] == 171
    assert hopper_inventory["repositories"][0]["kernelwiki_gitlink"]["commit"] == (
        hopper_inventory["repositories"][1]["commit"]
    )
    for relative in (
        "SKILL.md", "references/sources.md", "references/synchronization.md",
        "references/resources-and-scheduling.md", "references/fp8.md", "references/notices.md",
        "references/licenses/kernelwiki-kda-mit.md", "references/licenses/deepgemm-mit.md",
        "references/licenses/cutlass-bsd.md",
    ):
        assert hopper_prefix + relative in hopper_bundle.content
    blackwell_identity = "inferrsi.cuda.skills.reason_blackwell_kernels"
    blackwell_bundle = KnowledgeReader().read(blackwell_identity)
    blackwell_prefix = "data/skill_library/systems/platforms/cuda/reason-blackwell-kernels/"
    blackwell_metadata = owner_fields(blackwell_bundle.content[blackwell_prefix + "SKILL.md"])
    assert blackwell_metadata["status"] == "candidate"
    assert blackwell_metadata["empirical_validation"] == "not_run"
    blackwell_refs = (
        "references/tcgen05-and-tmem.md",
        "references/clc-and-scheduling.md",
        "references/block-scaled-fp4-fp8.md",
    )
    for relative in ("SKILL.md", *blackwell_refs):
        assert blackwell_prefix + relative in blackwell_bundle.content
    moe_identity = "inferrsi.cuda.skills.reason_moe_kernels"
    moe_bundle = KnowledgeReader().read(moe_identity)
    moe_prefix = "data/skill_library/systems/platforms/cuda/reason-moe-kernels/"
    moe_metadata = owner_fields(moe_bundle.content[moe_prefix + "SKILL.md"])
    assert moe_metadata["status"] == "candidate"
    assert moe_metadata["empirical_validation"] == "not_run"
    moe_refs = (
        "references/grouped-gemm-layouts-and-scaling.md",
        "references/moe-dispatch-and-ep-overlap.md",
        "references/sources.md",
        "references/source-inventory.json",
    )
    for relative in ("SKILL.md", *moe_refs):
        assert moe_prefix + relative in moe_bundle.content
    mla_identity = "inferrsi.cuda.skills.reason_mla_kernels"
    mla_bundle = KnowledgeReader().read(mla_identity)
    mla_prefix = "data/skill_library/systems/platforms/cuda/reason-mla-kernels/"
    mla_metadata = owner_fields(mla_bundle.content[mla_prefix + "SKILL.md"])
    assert mla_metadata["status"] == "candidate"
    assert mla_metadata["empirical_validation"] == "not_run"
    mla_refs = (
        "references/mla-kv-formats-and-dsa-contracts.md",
        "references/split-kv-scheduling-and-dispatch.md",
        "references/sources.md",
        "references/source-inventory.json",
    )
    for relative in ("SKILL.md", *mla_refs):
        assert mla_prefix + relative in mla_bundle.content
    # Check installed RLT resources without importing the upstream backend.
    rlt_identity = "inferrsi.common.skills.audit_recurrent_kv_finalization"
    rlt_bundle = KnowledgeReader().read(rlt_identity)
    rlt_prefix = "data/skill_library/systems/engines/vllm-rlt/audit-recurrent-kv-finalization/"
    for relative in (
        "SKILL.md", "LICENSE", "references/NOTICE.md",
        "references/source-notes.md", "references/source-identity.json",
    ):
        assert rlt_prefix + relative in rlt_bundle.content
    rlt_metadata = owner_fields(rlt_bundle.content[rlt_prefix + "SKILL.md"])
    assert rlt_metadata["status"] == "candidate"
    assert rlt_metadata["empirical_validation"] == "not_run"
    assert rlt_metadata["sources"][0]["commit"] == "4a350344027960a48384626aa646f1765fda6d4f"
    rlt_sources = json.loads(rlt_bundle.content[rlt_prefix + "references/source-identity.json"])
    rlt_source_hashes = {item["path"]: item["content_sha256"] for item in rlt_sources["files"]}
    for upstream, relative in (("LICENSE", "LICENSE"), ("NOTICE", "references/NOTICE.md")):
        actual = hashlib.sha256(rlt_bundle.content[rlt_prefix + relative]).hexdigest()
        assert actual == rlt_source_hashes[upstream]

    assert "yaml" not in sys.modules, "Installed metadata reads must not require the skills extra"
    lithos = KnowledgeReader().read("inferrsi.common.skills.lithos_metal")
    lithos_owner = "data/skill_library/systems/engines/lithos-metal/"
    for relative in (
        "LICENSE", "references/upstream-notice.md", "references/mlx-license.md",
        "references/source-notes.md", "scripts/inspect_contract.py",
        "sub-skills/compile-fusion/SKILL.md", "sub-skills/generation-state/SKILL.md",
        "sub-skills/serving-cache/SKILL.md",
    ):
        assert lithos_owner + relative in lithos.content, relative
    assert json.loads(lithos.content["record.json"])["skill_metadata"]["status"] == "candidate"
    assert "monolith" not in sys.modules, "Skill reads must not import the source engine"

    # Text ranking uses Find's frontmatter reader when the optional parser is installed.
    for query, identity, backend in (
        ("MiniMax-H3", h3_identity, None), ("AFD", afd_identity, "cuda"),
        ("WGMMA", hopper_identity, "cuda"), ("tcgen05", blackwell_identity, "cuda"),
        ("MGroupedMasked", moe_identity, "cuda"),
        ("FlashMLA", mla_identity, "cuda"),
    ):
        assert any(item["id"] == identity for item in find_records(
            query, repo="inferrsi", backend=backend, limit=len(skill_index) + 1,
        ))
    selection_reader = KnowledgeReader()
    found = find("cgroupv2 cpu.stat.local", load_corpus(repo="inferrsi"), limit=1,
                 pin_material=True)
    pin, = found["items"]
    selection = selection_reader.collect(ids=[pin["material_ref"]],
                                         revisions={pin["material_ref"]: pin["revision"]},
                                         context_bytes=65536, limit=1)
    assert selection["items"][0]["id"] == "inferrsi.common.skills.cgroup_resource_controls"
    assert not selection["context_omissions"]
    selection_context = selection["contexts"][0]
    selection_core = selection_context["resources"][0]
    assert selection_core["path"].endswith("/cgroup-resource-controls/SKILL.md")
    selection_source = selection_reader.resource(
        selection_context["ref"], selection_core["path"], revision=selection_context["revision"],
    )
    assert selection_source == resource(selection_core["path"]).read_bytes()
    assert selection_core["locator"] == "skill-procedure"
    assert selection_core["source_sha256"] == hashlib.sha256(selection_source).hexdigest()
    delivered = b"".join(
        selection_source[start:end] for start, end in selection_core["source_byte_ranges"]
    )
    assert delivered == selection_core["content"].encode()
    assert selection_core["sha256"] == hashlib.sha256(delivered).hexdigest()
    assert selection["context_bytes"] <= 65536
    assert resource("data/skill_library/_compiled/inputs.json").is_file()
    for tier, count in (("dependency", 6), ("peer", 5)):
        imported = [r for r in records if r.get("tier") == tier]
        assert len(imported) >= count, f"Missing installed {tier} records"
        assert not search_knowledge(tier=tier, limit=100)
    qwen_tts = [r for r in records if r["repo"] == "qwen3_tts_engine"
                and r.get("tier") == "peer" and r["backend"] == "ascend"
                and r["scenario"] == "audio.tts"]
    assert len(qwen_tts) == 3, "Missing installed Qwen3-TTS peer techniques"
    assert all(not record["verification"]["locally_verified"] for record in qwen_tts)
    for record in skill_index:
        for relative, expected_hash in record["source_files"].items():
            if relative == f"{LIBRARY}/skill-index.json":
                if checkout:
                    pinned = Path(checkout) / "knowledge/data/skill_library/skill-index.json"
                else:
                    raw = library.joinpath("_compiled", "_provenance.json").read_bytes()
                    assert expected_hash == json.loads(raw)["registry"]["sha256"]
                    continue
            else:
                pinned = resource(relative)
            assert pinned.is_file(), relative
            data = pinned.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            # Preserve exact upstream notice bytes before allowing the existing
            # platform-text newline equivalence for ordinary package resources.
            if digest != expected_hash:
                digest = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
            assert digest == expected_hash, relative
    # The default wheel opens every primary procedure before an agent searches for evidence.
    for task in ("day-0", "performance", "debug", "accuracy", "version-alignment",
                 "derived-engine", "independent-engine"):
        name = f"task-{task}"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            assert main(["read", "--task", name]) == 0
        entered = json.loads(stdout.getvalue())
        assert entered["name"] == name
        owner = library.joinpath(*registry[name]["path"].split("/"), "SKILL.md")
        header, body = skill_sections(owner.read_text(encoding="utf-8"))
        native, fields = _split_skill_metadata(header)
        assert fields["discovery_role"] == "task-entry"
        assert entered["instructions"] == "---" + native + "---" + body

    for framework, backend in (("pytorch", "common"), ("torch-npu", "ascend")):
        identity = f"inferrsi.{backend}.skills.{framework.replace('-', '_')}"
        framework_reader = KnowledgeReader()
        graph = framework_reader.read(identity)
        prefix = f"data/skill_library/systems/frameworks/{framework}/{framework}/"
        documents = [key for key in graph.content
                     if key.startswith(prefix) and key.endswith("/SKILL.md")]
        assert len(documents) == 9, f"Missing installed {framework} graph documents"
        for document in documents:
            metadata = owner_fields(graph.content[document])
            assert metadata["profile"] == "local-skill-v1"
            assert metadata["status"] == "candidate"
            assert metadata["disable-model-invocation"] is True
            assert metadata["metadata"]["disco-role"] == "operating"
        child_document = next(key for key in documents if "/sub-skills/" in key)
        assert framework_reader.resource(
            identity, child_document, revision=graph.revision,
        ) == graph.content[child_document]
        assert any(key.startswith(prefix + "scripts/") and key.endswith(".py")
                   for key in graph.content), f"Missing installed {framework} helpers"
    router = library.joinpath("workflows", "research", "inference-engine-research")
    manifest = json.loads(
        router.joinpath("references", "source-manifest.json").read_text(encoding="utf-8")
    )
    assert {entry.name for entry in library.iterdir() if entry.is_file()} == {
        "README.md", "skill-index.json",
    }
    assert not library.joinpath("en").is_dir() and not library.joinpath("zh-CN").is_dir()
    assert len(manifest["sources"]) == 5
    for source in manifest["sources"]:
        slug = source["skill"]
        repo = slug.replace("-", "_")
        assert repository_pack(repo)["id"] == repo
        imported = [
            item for item in records
            if item["repo"] == repo and item["backend"] == "common" and "skill_documents" in item
        ]
        assert len(imported) == 3, f"Missing authored knowledge for {repo}"
        assert not search_knowledge(repo=repo, backend="cpu", limit=100)
        owner = library.joinpath("systems", "engines", slug)
        assert owner.joinpath("SKILL.md").is_file()
        assert owner.joinpath("LICENSE").is_file()
        assert not owner.joinpath("translations", "zh-CN").is_dir()
        for record in imported:
            assert set(record["skill_documents"]) == {"en"}
            for reference in record["skill_documents"].values():
                assert resource(reference).is_file(), reference
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            try:
                main(["knowledge", "read", imported[0]["id"], "--format", "markdown"])
            except SystemExit as error:
                assert error.code == 2
            else:
                raise AssertionError("Legacy context exported a raw Record")
        assert not output.getvalue() and "Unknown knowledge ID" in errors.getvalue()
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert main(["knowledge", "read", "inferrsi.common.skills.performance_ceiling_analysis",
                     "--format", "markdown"]) == 0
    assert '"skill_documents"' in output.getvalue()
    assert '"locally_verified": false' in output.getvalue()
    assert router.joinpath("SKILL.md").is_file()
    assert router.joinpath("references", "overview.md").is_file()
    assert not router.joinpath("translations", "zh-CN").is_dir()
    strata = library.joinpath("systems", "engines", "strata")
    assert strata.joinpath("references", "design-space-analysis.md").is_file()
    helper = strata.joinpath("scripts", "summarize_trials.py")
    assert helper.is_file()
    with as_file(helper) as path:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    ceiling = library.joinpath("playbooks", "measurement", "performance-ceiling-analysis")
    ceiling_namespace = {}
    exec(compile(ceiling.joinpath("scripts", "roofline.py").read_text(encoding="utf-8"),
                 "roofline.py", "exec"), ceiling_namespace)
    ceiling_example = json.loads(
        ceiling.joinpath("references", "roofline-example.json").read_text(encoding="utf-8")
    )
    assert ceiling_namespace["analyze"](**ceiling_example)["conditional_roof_flop_per_s"] == 60
    assert ceiling.joinpath("references", "roofline-contract.md").is_file()
    ceiling_sol_cases = json.loads(
        ceiling.joinpath("references", "sm90-sm100-operator-sol.json").read_text(encoding="utf-8")
    )["cases"]
    sm90_case = ceiling_sol_cases["sm90_h200_fp8_gemm_prefill"]
    sm100_case = ceiling_sol_cases["sm100_b200_nvfp4_decode_gemv"]
    assert ceiling_namespace["operator_sol_gap"](
        sm90_case["workload"], sm90_case["hardware"], sm90_case["observation"]
    )["analysis_status"] == "COMPUTED"
    assert ceiling_namespace["operator_sol_gap"](
        sm100_case["workload"], sm100_case["hardware"], sm100_case["observation"]
    )["analysis_status"] == "COMPUTED"
    mismatch_sol = ceiling_namespace["operator_sol_gap"](
        sm90_case["workload"], sm90_case["hardware"], sm100_case["observation"]
    )
    assert mismatch_sol["analysis_status"] == "INSUFFICIENT_EVIDENCE"
    assert mismatch_sol["sol_utilization_ratio"] is None
    model_sol = library.joinpath("playbooks", "measurement", "model-sol-analysis")
    model_sol_namespace = {}
    exec(compile(model_sol.joinpath("scripts", "model_sol.py").read_text(encoding="utf-8"),
                 "model_sol.py", "exec"), model_sol_namespace)
    model_sol_example = json.loads(
        model_sol.joinpath("references", "model-sol-example.json").read_text(encoding="utf-8")
    )
    model_sol_decode = model_sol_namespace["phase_floors"](
        model_sol_example["decode"], model_sol_example["hardware"]
    )
    assert (model_sol_decode["conditional_bound_s"], model_sol_decode["serial_estimate_s"]) == (
        6, 8,
    )
    assert model_sol_namespace["join_checkpoint"](
        model_sol_example["header"], model_sol_example["inventory"]
    )["join_clean"]
    with as_file(model_sol.joinpath("scripts", "qwen38_h200_tp4.py")) as case_driver:
        case = json.loads(subprocess.check_output([sys.executable, str(case_driver)]))
        assert case["text_tensor_count"] == 1294 and case["decode_steps"] == 255
    for name in ("model-sol-contract.md", "huggingarch-model-sol.md",
                 "huggingarch-source-identity.json"):
        assert model_sol.joinpath("references", name).is_file()
    inference_modules = {
        "torch", "vllm", "sglang", "sglang_omni", "vllm_omni", "transformers", "mlx",
    }
    assert not inference_modules & sys.modules.keys()
    ascend_image = find_records(
        "Qwen-Image-2.1", repo="vllm_omni", backend="ascend", scenario="diffusion.image_generation"
    )
    assert not ascend_image
    assert any(r["id"] == "vllm_omni.ascend.diffusion.qwen_image_21_eager_t2i"
               and r["scenario"] == "diffusion.image_generation" for r in records)
    assert resource(
        "data/skill_library/records/vllm_omni.ascend.diffusion.qwen_image_21_eager_t2i.json"
    ).is_file()
    # MUSA knowledge ships in the packaged legacy library, not in a sealed atomic
    # generation, so these assertions are the release claim: a default install with
    # no checkout resolves the records and the procedure through the public surface.
    musa = find_records("MUSA", repo="vllm_musa", limit=100)
    assert {row["id"] for row in musa} == {
        "vllm_musa.musa.diffusion.omni_image_porting",
        "vllm_musa.musa.llm.physical_device_identity",
        "vllm_musa.musa.llm.torchada_dispatch_boundary",
    }, sorted(row["id"] for row in musa)
    musa_skill = [
        row for row in search_knowledge(repo="inferrsi", backend="musa", limit=100)
        if row["id"] == "inferrsi.musa.skills.vllm_musa"
    ]
    assert len(musa_skill) == 1, [row["id"] for row in search_knowledge(
        repo="inferrsi", backend="musa", limit=100)]
    # Exercise the operations the docs name, not just the lookup helpers: collect
    # packs the records from the installed library, skills show prints the skill,
    # and read returns the body of one of the three record ids.
    collected = io.StringIO()
    with contextlib.redirect_stdout(collected):
        assert main([
            "collect", "--repo-type", "vllm_musa", "--backend", "musa",
            "--limit", "3", "--json",
        ]) == 0
    musa_collected = json.loads(collected.getvalue())
    assert {item["id"] for item in musa_collected["items"]} == {
        "vllm_musa.musa.diffusion.omni_image_porting",
        "vllm_musa.musa.llm.physical_device_identity",
        "vllm_musa.musa.llm.torchada_dispatch_boundary",
    }, [item["id"] for item in musa_collected["items"]]
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        assert main(["skills", "show", "vllm-musa"]) == 0
    assert json.loads(shown.getvalue())["name"] == "vllm-musa"
    record_bundle = KnowledgeReader().read(
        "package:vllm_musa.musa.llm.physical_device_identity"
    )
    assert b"physical" in record_bundle.content["record.json"].lower()
    musa_bundle = KnowledgeReader().read("package:inferrsi.musa.skills.vllm_musa")
    assert musa_bundle.metadata["skill_documents"] == {
        "original": "data/skill_library/systems/engines/vllm-musa/SKILL.md"
    }, musa_bundle.metadata.get("skill_documents")
    assert resource(
        "data/skill_library/systems/engines/vllm-musa/SKILL.md"
    ).is_file()
    # The boundary is explicit, and it is about data rather than code: the atomic
    # *implementation* ships in every wheel at knowledge/atomic, while a sealed
    # *generation* lives at _atomic and exists only in an atomic release. A legacy
    # wheel therefore proves both halves -- the reader that could load a sealed
    # generation is present, and no such generation is there for it to load, so the
    # records above can only have come from the legacy tree.
    package_root = files("inferrsi")
    assert package_root.joinpath("knowledge/atomic").is_dir()
    sealed_generation = package_root.joinpath("_atomic")
    assert not sealed_generation.exists(), (
        "a legacy wheel must not carry a sealed generation; "
        f"found {sealed_generation}"
    )
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert main(["skills", "show", "ascend-performance-analysis"]) == 0
    assert json.loads(output.getvalue())["name"] == "ascend-performance-analysis"
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert main(["skills", "resource", "audit-h3-runtime-residency",
                     "references/phase-residency.md"]) == 0
    assert Path(json.loads(output.getvalue())["path"]).is_file()


    def cli_json(*words):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            assert main(list(words)) == 0
        return json.loads(output.getvalue())


    h3_hit, = cli_json("find", "MiniMax-H3 component inventory on Apple Silicon",
                       "--repo-type", "inferrsi", "--limit", "1", "--json")["items"]
    profile_key = "references/minimax-h3-profile.json"
    h3_read = cli_json(*h3_hit["read_args"])
    h3_body = [h3_read["content"]]
    page = h3_read
    while continuation := page.get("next_read_args"):
        page = cli_json(*continuation)
        assert page["revision"] == h3_read["revision"]
        assert page["content_resource"] == h3_read["content_resource"]
        h3_body.append(page["content"])
    assert profile_key in "".join(h3_body)
    h3_args = h3_hit["read_args"][:]
    if "--resource" in h3_args:
        at = h3_args.index("--resource")
        del h3_args[at:at + 2]
    h3_profile_read = cli_json(*h3_args, "--resource", profile_key)
    assert h3_profile_read["revision"] == h3_read["revision"]
    assert h3_read["revision"] == h3_args[h3_args.index("--revision") + 1]
    profile = json.loads(h3_profile_read["content"])
    assert profile["model"] == "MiniMax-H3" and h3_hit["id"] in profile["knowledge_ids"]
    for key in ("skill_resource", "inventory_resource", "worked_example_resource"):
        assert resource(profile[key]).read_text(encoding="utf-8")
    mlx_hit, = cli_json(
        "find", "MLX lazy evaluation and buffer lifetime", "--repo-type", "inferrsi",
        "--limit", "1", "--json",
    )["items"]
    assert mlx_hit["id"] == "inferrsi.common.skills.lazy_evaluation_stream_lifetimes"
    mlx_read = cli_json(*mlx_hit["read_args"])
    assert mlx_read["content_resource"] == mlx_document and mlx_read["content"]
    blackwell_hit, = cli_json(
        "find", "Blackwell tcgen05 TMEM block-scaled NVFP4", "--repo-type", "inferrsi",
        "--backend", "cuda", "--limit", "1", "--json",
    )["items"]
    assert blackwell_hit["id"] == blackwell_identity
    blackwell_read = cli_json(*blackwell_hit["read_args"])
    assert blackwell_read["content_resource"] == blackwell_prefix + "SKILL.md"
    assert blackwell_read["content"]
    blackwell_args = blackwell_hit["read_args"][:]
    if "--resource" in blackwell_args:
        at = blackwell_args.index("--resource")
        del blackwell_args[at:at + 2]
    for relative in blackwell_refs:
        ref_read = cli_json(*blackwell_args, "--resource", relative)
        assert ref_read["revision"] == blackwell_read["revision"]
        assert ref_read["content_resource"] == blackwell_prefix + relative
        assert ref_read["content"] == resource(blackwell_prefix + relative).read_text(
            encoding="utf-8"
        )
    moe_hit, = cli_json(
        "find", "MoE grouped GEMM MGroupedMasked DeepEP", "--repo-type", "inferrsi",
        "--backend", "cuda", "--limit", "1", "--json",
    )["items"]
    assert moe_hit["id"] == moe_identity
    moe_read = cli_json(*moe_hit["read_args"])
    assert moe_read["content_resource"] == moe_prefix + "SKILL.md"
    assert moe_read["content"]
    moe_args = moe_hit["read_args"][:]
    if "--resource" in moe_args:
        at = moe_args.index("--resource")
        del moe_args[at:at + 2]
    for relative in moe_refs:
        ref_read = cli_json(*moe_args, "--resource", relative)
        assert ref_read["revision"] == moe_read["revision"]
        assert ref_read["content_resource"] == moe_prefix + relative
        ref_chunks = [ref_read["content"]]
        page = ref_read
        while continuation := page.get("next_read_args"):
            page = cli_json(*continuation)
            assert page["revision"] == moe_read["revision"]
            assert page["content_resource"] == moe_prefix + relative
            ref_chunks.append(page["content"])
        assert "".join(ref_chunks) == resource(moe_prefix + relative).read_text(
            encoding="utf-8"
        )
    mla_hit, = cli_json(
        "find", "FlashMLA sparse MLA DSA Batch-MLA skip_softmax LSE",
        "--repo-type", "inferrsi", "--backend", "cuda", "--limit", "1", "--json",
    )["items"]
    assert mla_hit["id"] == mla_identity
    mla_read = cli_json(*mla_hit["read_args"])
    assert mla_read["content_resource"] == mla_prefix + "SKILL.md"
    assert mla_read["content"]
    mla_args = mla_hit["read_args"][:]
    if "--resource" in mla_args:
        at = mla_args.index("--resource")
        del mla_args[at:at + 2]
    for relative in mla_refs:
        ref_read = cli_json(*mla_args, "--resource", relative)
        assert ref_read["revision"] == mla_read["revision"]
        assert ref_read["content_resource"] == mla_prefix + relative
        ref_chunks = [ref_read["content"]]
        page = ref_read
        while continuation := page.get("next_read_args"):
            page = cli_json(*continuation)
            assert page["revision"] == mla_read["revision"]
            assert page["content_resource"] == mla_prefix + relative
            ref_chunks.append(page["content"])
        assert "".join(ref_chunks) == resource(mla_prefix + relative).read_text(
            encoding="utf-8"
        )
    assert not inference_modules & sys.modules.keys()
    print(
        f"Installed package: {inferrsi.__file__}; "
        f"{len(records)} authored Records checked, {len(skill_index)} Skills available."
    )

    # K02 acceptance: the installed resource roots are enumerated completely, not
    # sampled. Every file under the Knowledge corpus and the Harness repository pack
    # descriptions is hashed, and the printed digest is the list a checkout-side run
    # compares against.
    inventory = {
        **_inventory(files("inferrsi").joinpath("knowledge", "data"), "knowledge/data"),
        **_inventory(files("inferrsi").joinpath("resources", "repo_packs"), "resources/repo_packs"),
    }
    assert (
        "knowledge/data/skill_library/playbooks/measurement/performance-ceiling-analysis/"
        "references/sm90-sm100-operator-sol.json"
    ) in inventory
    for relative in ("SKILL.md", *blackwell_refs):
        assert f"knowledge/{blackwell_prefix}{relative}" in inventory
    for relative in ("SKILL.md", *moe_refs):
        assert f"knowledge/{moe_prefix}{relative}" in inventory
    for relative in ("SKILL.md", *mla_refs):
        assert f"knowledge/{mla_prefix}{relative}" in inventory
    assert (
        "knowledge/data/skill_library/playbooks/measurement/diagnose-inference-bottleneck/"
        "references/trace-evidence.md"
    ) in inventory
    assert "knowledge/data/ranking/query_aliases.json" in inventory
    for task in ("task-day-0", "task-performance"):
        assert f"knowledge/data/skill_library/tasks/{task}/intake.json" in inventory
    for name in inventory:
        if "/skill_library/" in name and name.endswith("/SKILL.md"):
            assert name.removesuffix("SKILL.md") + "metadata.json" not in inventory, name
    assert sum(name.startswith("resources/repo_packs/") for name in inventory) == len(REPO_TYPES)
    # Every pinned record path and every registered skill body resolves inside that
    # same enumeration, so the inventory and the records describe one resource set.
    for record in skill_index:
        for relative in record["source_files"]:
            key = "knowledge/" + bundle_key(relative)
            assert key in inventory, relative
    for entry in registry.values():
        assert f"knowledge/data/skill_library/{entry['path']}/SKILL.md" in inventory, entry["path"]
    for repo_name in REPO_TYPES:
        assert f"resources/repo_packs/{repo_name}.json" in inventory, repo_name
    inventory_digest = hashlib.sha256(
        "\n".join(f"{name}\0{digest}" for name, digest in sorted(inventory.items())).encode("utf-8")
    ).hexdigest()
    print(f"Installed resource inventory: {len(inventory)} files, sha256 {inventory_digest}")
    if checkout:
        # Same K02-3 contract as the opt-in fresh-venv test: every packaged resource
        # in this isolated install matches the checkout byte-for-byte.
        expected = _inventory(Path(checkout) / "knowledge" / "data", "knowledge/data")
        expected.update(
            _inventory(Path(checkout) / "resources" / "repo_packs", "resources/repo_packs")
        )
        for path, digest in generated.items():
            expected[f"knowledge/data/skill_library/{path}"] = digest
        only_installed = sorted(set(inventory) - set(expected))[:8]
        only_checkout = sorted(set(expected) - set(inventory))[:8]
        changed = sorted(
            name for name in set(inventory) & set(expected)
            if inventory[name] != expected[name]
        )[:8]
        assert inventory == expected, (
            "installed resources differ from the checkout at "
            f"{checkout}: only-installed={only_installed!r} "
            f"only-checkout={only_checkout!r} changed={changed!r}"
        )
    return inventory


_HISTORICAL_LIBRARY_PREFIX = (
    "e2f3be102c66c358803ed2186ed67bf627ebcbdf/"
    "src/inferrsi/knowledge/data/skill_library/"
)
_RETIRED_DEV_SKILLS = (
    ("dcp-async-save-performance", "systems/frameworks/pytorch/dcp-async-save-performance"),
    ("checkpoint-recovery-consistency", "playbooks/planning/checkpoint-recovery-consistency"),
    ("choose-parallel-training-plan", "playbooks/planning/choose-parallel-training-plan"),
)


def _reconstruct_historical_skill_library(
    checkout_resources: str | None, target: Path,
) -> Path | None:
    """Rebuild the pre-Phase-C 96-skill corpus from current sources + pinned files.

    Owner-approved criterion (issue #1519 comment 8087450411): the frozen development
    suite labels stay unchanged; current-corpus checks are eligibility/smoke, and the
    original eight-case scores replay against this reconstructed historical corpus.
    """
    if not checkout_resources:
        return None
    resources = Path(checkout_resources).resolve()
    library = resources / "knowledge" / "data" / "skill_library"
    archive_path = (
        resources.parents[1]
        / "tests"
        / "fixtures"
        / "atomic-reader"
        / "pinned-library-test-sources.zip"
    )
    if not library.is_dir() or not archive_path.is_file():
        return None
    shutil.copytree(library, target)
    with ZipFile(archive_path) as archive:
        for _name, relative_dir in _RETIRED_DEV_SKILLS:
            relative = f"{relative_dir}/SKILL.md"
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(_HISTORICAL_LIBRARY_PREFIX + relative))
    index_path = target / "skill-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for name, relative_dir in _RETIRED_DEV_SKILLS:
        index["skills"][name] = {"path": relative_dir, "backend": "common"}
    index_path.write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return target


def _historical_development_queries(source: Path, library: Path, target: Path) -> Path:
    from inferrsi.knowledge.atomic.source_catalog import packaged_skill_id

    index = json.loads((library / "skill-index.json").read_text(encoding="utf-8"))
    mapping = {}
    for name, entry in index["skills"].items():
        packaged = packaged_skill_id(name, entry["backend"])
        mapping[packaged] = "checkout:" + name
        mapping["package:" + packaged] = "checkout:" + name
        mapping[name] = "checkout:" + name
    document = json.loads(source.read_text(encoding="utf-8"))
    for case in document["cases"]:
        mapped = []
        for label in case["relevant_ids"]:
            if label not in mapping:
                raise AssertionError(f"Unmapped frozen development label: {label}")
            mapped.append(mapping[label])
        case["relevant_ids"] = mapped
    target.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return target


def check_installed_indexer_compare(
    checkout_resources: str | None, expected_generation: str | None = None,
) -> None:
    """Verify ``benchmarks indexer-compare`` works from an isolated wheel install."""
    from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI
    from inferrsi.apps.workflows.indexer_comparison import (
        _InstalledGenerationReader,
        _load_installed_corpus,
    )
    from inferrsi.knowledge.knowledge_find import installed_skill_root
    from inferrsi.knowledge.ranking_policy import DEFAULT_RANKING_POLICY, RankingPolicy
    from inferrsi.knowledge.ranking_replay import corpus_digest, verify_replay

    dev_fixture_env = os.environ.get("INFERRSI_INDEXER_DEV_QUERIES")
    dev_fixture = Path(dev_fixture_env) if dev_fixture_env else None
    if dev_fixture is None and checkout_resources:
        candidate_fixture = (
            Path(checkout_resources).resolve().parents[1]
            / "tests" / "fixtures" / "indexer" / "development.json"
        )
        if candidate_fixture.is_file():
            dev_fixture = candidate_fixture

    with tempfile.TemporaryDirectory(prefix="inferrsi-indexer-compare-") as compare_dir:
        compare_root = Path(compare_dir)
        queries_file = compare_root / "dev.json"
        using_frozen_dev = dev_fixture is not None and dev_fixture.is_file()
        if using_frozen_dev:
            shutil.copyfile(dev_fixture, queries_file)
        else:
            # Even without checkout fixtures, keep the unqualified stable Skill ID unchanged.
            queries_file.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "label_scope": "isolated wheel indexer-compare smoke",
                        "cases": [
                            {
                                "id": "installed-dev01",
                                "split": "development",
                                "relevance": "cgroupv2 cpu quota",
                                "limit": 5,
                                "context_bytes": 262144,
                                "relevant_ids": [
                                    "inferrsi.common.skills.cgroup_resource_controls",
                                ],
                                "required_resource_suffixes": [
                                    "/cgroup-resource-controls/SKILL.md",
                                ],
                            },
                        ],
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
        candidate_policy = RankingPolicy(
            "p1-app-6", {**DEFAULT_RANKING_POLICY.weights, "applicability": 6.0},
        )
        candidate_file = compare_root / "candidate.json"
        candidate_file.write_text(
            json.dumps(candidate_policy.receipt(), indent=2) + "\n", encoding="utf-8",
        )
        historical_root = None
        historical_queries = None
        if using_frozen_dev and expected_generation is None:
            historical_root = _reconstruct_historical_skill_library(
                checkout_resources, compare_root / "historical-library",
            )
            assert historical_root is not None, (
                "historical indexer replay requires the checkout skill library and "
                "pinned historical fixture archive"
            )
            historical_queries = _historical_development_queries(
                dev_fixture, historical_root, compare_root / "historical-dev.json",
            )
        # Do not rely on INFERRSI_KNOWLEDGE_GENERATION: the formal wheel must resolve
        # its packaged release default automatically for both default and --installed-library.
        clean_env = {
            key: value for key, value in os.environ.items()
            if key != "INFERRSI_KNOWLEDGE_GENERATION"
        }
        base_cmd = [
            sys.executable, "-I", "-m", "inferrsi", "benchmarks", "indexer-compare",
            "--queries", str(queries_file),
            "--baseline", "default",
            "--candidate-file", str(candidate_file),
        ]
        reports = []
        for extra in ([], ["--installed-library"]):
            run = subprocess.run(
                [*base_cmd, *extra],
                cwd=compare_root, env=clean_env, capture_output=True, text=True,
                encoding="utf-8", check=False,
            )
            assert run.returncode == 0, (extra, run.returncode, run.stderr)
            reports.append(json.loads(run.stdout))
        default_report, installed_report = reports
        assert default_report == installed_report
        historical_report = None
        if historical_root is not None:
            historical_run = subprocess.run(
                [
                    sys.executable, "-I", "-m", "inferrsi", "benchmarks", "indexer-compare",
                    "--queries", str(historical_queries),
                    "--baseline", "default",
                    "--candidate-file", str(candidate_file),
                    "--skill-root", str(historical_root),
                ],
                cwd=compare_root, env=clean_env, capture_output=True, text=True,
                encoding="utf-8", check=False,
            )
            assert historical_run.returncode == 0, (
                historical_run.returncode, historical_run.stderr,
            )
            historical_report = json.loads(historical_run.stdout)
        if expected_generation is not None:
            atomic_cli = AtomicKnowledgeCLI.installed(release_default=True)
            assert atomic_cli is not None and atomic_cli.generation == expected_generation
            assert default_report["metadata"]["knowledge_generation"] == expected_generation
            assert default_report["metadata"]["corpora"]["default"]["knowledge_generation"] == (
                expected_generation
            )
            assert default_report["metadata"]["corpora"]["default"]["sources"] == ["installed"]
            corpus = _load_installed_corpus(atomic_cli, {})
            expected_digest = corpus_digest(atomic_cli.corpus(("case", "skill", "record")))
            reader = _InstalledGenerationReader(atomic_cli)
        else:
            corpus = load_corpus(installed_skill_root())
            expected_digest = corpus_digest(corpus)
            reader = KnowledgeReader(skill_root=installed_skill_root())
        assert expected_digest == corpus_digest(corpus)
        assert default_report["metadata"]["corpora"]["default"]["corpus_sha256"] == expected_digest

        if using_frozen_dev:
            assert default_report["summary"]["baseline"]["case_count"] == 8
            current_cases = {case["id"]: case for case in default_report["cases"]}
            assert set(current_cases) == {f"dev0{n}" for n in range(1, 9)}
            # Current installed corpus: dev03 labels the retired checkpoint skill.
            assert current_cases["dev03"]["baseline"]["hit_at_k"] is False
            assert current_cases["dev03"]["candidate"]["hit_at_k"] is False
            for case_id in ("dev01", "dev04", "dev05", "dev06", "dev07", "dev08"):
                assert current_cases[case_id]["baseline"]["hit_at_1"] is True
                assert current_cases[case_id]["candidate"]["hit_at_1"] is True
            assert current_cases["dev02"]["baseline"]["hit_at_1"] is False
            assert current_cases["dev02"]["candidate"]["hit_at_1"] is True
            assert current_cases["dev02"]["baseline"]["rank_of_first_relevant"] == 3
            assert current_cases["dev02"]["candidate"]["rank_of_first_relevant"] == 1
            assert default_report["conclusion"]["kind"] == "improved"
            assert default_report["case_changes"]["improved"] == ["dev02"]
            assert default_report["case_changes"]["regressed"] == []
        else:
            case0 = default_report["cases"][0]
            assert case0["baseline"]["hit_at_1"] is True
            assert case0["baseline"]["delivered_relevant"] is True
            assert case0["candidate"]["hit_at_1"] is True
            assert case0["candidate"]["delivered_relevant"] is True
        if historical_report is not None:
            assert historical_report["summary"]["baseline"]["hit_at_1"] == 7 / 8
            assert historical_report["summary"]["baseline"]["hit_at_k"] == 1.0
            assert historical_report["summary"]["baseline"]["delivery_rate"] == 1.0
            assert historical_report["summary"]["candidate"]["hit_at_1"] == 1.0
            assert historical_report["summary"]["candidate"]["hit_at_k"] == 1.0
            assert historical_report["summary"]["candidate"]["delivery_rate"] == 1.0
            assert historical_report["conclusion"]["kind"] == "improved"
            assert historical_report["case_changes"]["improved"] == ["dev02"]
            assert historical_report["case_changes"]["regressed"] == []
            historical_dev02 = next(
                item for item in historical_report["cases"] if item["id"] == "dev02"
            )
            assert historical_dev02["baseline"]["rank_of_first_relevant"] == 3
            assert historical_dev02["candidate"]["rank_of_first_relevant"] == 1
            assert historical_dev02["delivery_difference"]["ranked"]["reordered"] is True

        for case in default_report["cases"]:
            for arm in ("baseline", "candidate"):
                arm_data = case[arm]
                arm_binding = arm_data["replay_binding"]
                assert arm_binding["corpus_sha256"] == expected_digest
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
                assert replayed["state"] == "reproduced", (case["id"], arm, replayed)
                assert replayed["mismatches"] == [], (case["id"], arm, replayed)
                assert replayed["replayed"]["corpus_matches"] is True
                assert replayed["replayed"]["scoring_matches"] is True

        # Reject typo/unknown backend filters identically in both ordinary and atomic wheels.
        bad_backend_file = compare_root / "bad_backend.json"
        bad_backend_file.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "cases": [
                        {
                            "id": "bad-backend",
                            "split": "development",
                            "relevance": "cgroupv2 cpu quota",
                            "filters": {"backend": "cdua", "kinds": ["skill"]},
                            "relevant_ids": [
                                "inferrsi.common.skills.cgroup_resource_controls",
                            ],
                        },
                    ],
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        bad_run = subprocess.run(
            [
                sys.executable, "-I", "-m", "inferrsi", "benchmarks", "indexer-compare",
                "--queries", str(bad_backend_file), "--candidate", "default",
            ],
            cwd=compare_root, env=clean_env, capture_output=True, text=True,
            encoding="utf-8", check=False,
        )
        assert bad_run.returncode == 2, (bad_run.returncode, bad_run.stdout, bad_run.stderr)
        assert "Unknown knowledge backend" in bad_run.stderr

        # Exercise benchmarks indexer-evolve on the same unmodified frozen queries & wheel.
        from inferrsi.knowledge.ranking_policy import RankingSpace

        evo_space = RankingSpace(
            bounds={"applicability": (2.0, 6.0, 4.0)}, base=DEFAULT_RANKING_POLICY,
        )
        evo_space_file = compare_root / "evo_space.json"
        evo_space_file.write_text(
            json.dumps(
                {**evo_space.document(), "space_sha256": evo_space.digest()}, indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        for label, extra in (("default", []), ("installed", ["--installed-library"])):
            evo_out = compare_root / f"evo-{label}"
            evo_run = subprocess.run(
                [
                    sys.executable, "-I", "-m", "inferrsi", "benchmarks", "indexer-evolve",
                    "--dev-queries", str(queries_file),
                    "--space-file", str(evo_space_file),
                    "--output", str(evo_out),
                    "--max-rounds", "1",
                    "--budget-units", "3.0",
                    "--call-reservation-units", "1.0",
                    "--evolver-context-bytes", "65536",
                    *extra,
                ],
                cwd=compare_root, env=clean_env, capture_output=True, text=True,
                encoding="utf-8", check=False,
            )
            assert evo_run.returncode == 0, (label, evo_run.returncode, evo_run.stderr)
            evo_report = json.loads(evo_run.stdout)
            assert evo_report["dev_corpora_sha256"] == {"default": expected_digest}
            if expected_generation is not None:
                assert evo_report["knowledge_generation"] == expected_generation
            if using_frozen_dev:
                assert evo_report["status"] == "ready_for_holdout"
                frozen_receipt = evo_report["frozen_candidate"]["candidate_receipt"]
                assert frozen_receipt["weights"]["applicability"] == 6.0
                cand_file = evo_out / "candidate_policy.json"
                assert cand_file.is_file()
                assert json.loads(cand_file.read_text(encoding="utf-8")) == frozen_receipt
        bad_evo_out = compare_root / "evo-bad-backend"
        bad_evo = subprocess.run(
            [
                sys.executable, "-I", "-m", "inferrsi", "benchmarks", "indexer-evolve",
                "--dev-queries", str(bad_backend_file),
                "--space-file", str(evo_space_file),
                "--output", str(bad_evo_out),
                "--max-rounds", "1",
            ],
            cwd=compare_root, env=clean_env, capture_output=True, text=True,
            encoding="utf-8", check=False,
        )
        assert bad_evo.returncode == 2, (bad_evo.returncode, bad_evo.stdout, bad_evo.stderr)
        assert "Unknown knowledge backend" in bad_evo.stderr
        assert not bad_evo_out.exists()

        # Copied dev case renamed as held-out (both empty filters and explicit default kinds)
        # must be rejected before creating output.
        dev_doc = json.loads(queries_file.read_text(encoding="utf-8"))
        for variant, extra_filters in (
            ("empty-filters", {}),
            ("explicit-default-kinds", {"kinds": ["case", "skill", "record"]}),
        ):
            copied_case = dict(dev_doc["cases"][0])
            copied_case["id"] = f"copied_dev_as_heldout_{variant}"
            copied_case["split"] = "heldout"
            copied_case["filters"] = {**(copied_case.get("filters") or {}), **extra_filters}
            copied_holdout_file = compare_root / f"copied_holdout_{variant}.json"
            copied_holdout_file.write_text(
                json.dumps({"schema_version": 1, "cases": [copied_case]}, indent=2) + "\n",
                encoding="utf-8",
            )
            overlap_out = compare_root / f"evo-overlap-{variant}"
            overlap_evo = subprocess.run(
                [
                    sys.executable, "-I", "-m", "inferrsi", "benchmarks", "indexer-evolve",
                    "--dev-queries", str(queries_file),
                    "--heldout-queries", str(copied_holdout_file),
                    "--space-file", str(evo_space_file),
                    "--output", str(overlap_out),
                    "--max-rounds", "1",
                ],
                cwd=compare_root, env=clean_env, capture_output=True, text=True,
                encoding="utf-8", check=False,
            )
            assert overlap_evo.returncode == 2, (
                variant, overlap_evo.returncode, overlap_evo.stdout, overlap_evo.stderr,
            )
            assert "duplicates development case" in overlap_evo.stderr
            assert not overlap_out.exists()

        # Missing provider API key env var must fail preflight before creating output.
        missing_key_env = dict(clean_env)
        missing_key_env.pop("INFERRSI_CHECK_INSTALLED_MISSING_KEY", None)
        missing_key_out = compare_root / "evo-missing-key"
        missing_key_evo = subprocess.run(
            [
                sys.executable, "-I", "-m", "inferrsi", "benchmarks", "indexer-evolve",
                "--dev-queries", str(queries_file),
                "--space-file", str(evo_space_file),
                "--output", str(missing_key_out),
                "--mode", "provider",
                "--provider-base-url", "https://127.0.0.1:9/v1",
                "--model", "dummy-model",
                "--api-key-env", "INFERRSI_CHECK_INSTALLED_MISSING_KEY",
                "--max-rounds", "1",
            ],
            cwd=compare_root, env=missing_key_env, capture_output=True, text=True,
            encoding="utf-8", check=False,
        )
        assert missing_key_evo.returncode == 2, (
            missing_key_evo.returncode, missing_key_evo.stdout, missing_key_evo.stderr,
        )
        assert "INFERRSI_CHECK_INSTALLED_MISSING_KEY" in missing_key_evo.stderr
        assert not missing_key_out.exists()

        # Remote plaintext http:// provider endpoint must be refused before creating output.
        plain_remote_out = compare_root / "evo-plain-remote"
        plain_remote_evo = subprocess.run(
            [
                sys.executable, "-I", "-m", "inferrsi", "benchmarks", "indexer-evolve",
                "--dev-queries", str(queries_file),
                "--space-file", str(evo_space_file),
                "--output", str(plain_remote_out),
                "--mode", "provider",
                "--provider-base-url", "http://example.invalid/v1",
                "--model", "dummy-model",
                "--max-rounds", "1",
            ],
            cwd=compare_root, env=missing_key_env, capture_output=True, text=True,
            encoding="utf-8", check=False,
        )
        assert plain_remote_evo.returncode == 2, (
            plain_remote_evo.returncode, plain_remote_evo.stdout, plain_remote_evo.stderr,
        )
        assert "must use https://" in plain_remote_evo.stderr
        assert not plain_remote_out.exists()


def check_installed_comparison(expected):
    """The default task must prepare using the installed seal, without running a trial."""
    from inferrsi.apps.workflows.benchmark_compare import _io_path

    env = os.environ.copy()
    for name in ("INFERRSI_KNOWLEDGE_GENERATION", "PYTHONPATH"):
        env.pop(name, None)
    python = [sys.executable, "-I", "-B"]
    with tempfile.TemporaryDirectory(dir=_io_path(tempfile.gettempdir())) as directory:
        root = Path(directory) / "plan"
        subprocess.run(
            [*python, "-m", "inferrsi", "benchmarks", "compare", "--environment-id",
             "software-control", "--output", str(root)],
            cwd=directory, env=env, check=True, stdout=subprocess.DEVNULL, timeout=300,
        )
        plan = json.loads((root / "experiment.json").read_bytes())
        task = "qwen21-denoise-npu"
        requirement = plan["task_settings"][task]["knowledge_delivery"]
        receipt = requirement["decision_receipt"]
        binding = receipt["binding"]
        assert binding["generation"] == expected and binding["purpose"] == "mechanism"
        assert binding["ref"] == requirement["ref"] and not receipt["omitted"]
        assert [row["id"] for row in receipt["delivered"]] == ["pairing"]
        arms = {t["condition"]: t for t in plan["trials"] if t["task"] == task}
        target = root / arms["on"]["workspace"] / arms["on"]["knowledge_conditions_file"]
        assert json.loads(target.read_bytes()) == requirement["decision"]["target"]
        assert "knowledge_conditions_file" not in arms["off"]

        # Dispatch only constructs a local handoff. Do not launch an agent or a trial.
        def prompt(arm):
            result = subprocess.run(
                [*python, "-m", "inferrsi", "benchmarks", "compare", "--output", str(root),
                 "--action", "dispatch", "--trial", arms[arm]["id"], "--parallel"],
                cwd=directory, env=env, capture_output=True, timeout=180,
            )
            assert result.returncode == 0, result.stderr[-500:]
            return json.loads(result.stdout)["handoff"]["prompt"]

        assert "Knowledge argv" not in prompt("off")
        on = prompt("on")
        line, = (line for line in on.splitlines() if "Knowledge argv" in line)
        argv = json.loads(line.split(": ", 1)[1])
        assert argv[1:4] == ["-B", "-m", "inferrsi"]
        assert argv[4:7] == ["find", requirement["query"], "--session"]
        assert Path(argv[7]).parent.samefile(target.parent)
        assert argv[8:13] == ["--scenario", requirement["scenario"], "--purpose",
                             "mechanism", "--conditions"]
        assert Path(argv[13]).samefile(target)
        assert argv[14:] == ["--kinds", "record", "--no-external"]

        def invoke(arm, *args):
            home = root / arms[arm]["workspace"]
            # Import the frozen copy, even though a fully populated wheel is installed.
            code = ("import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); "
                    "runpy.run_module('inferrsi', run_name='__main__')")
            return subprocess.run(
                [*python, "-c", code, str(home / "runtime"), *args],
                cwd=home, env=env, capture_output=True, timeout=180,
            )

        # Replay the handoff query without the as-yet unstarted optimization session.
        query = [*argv[4:6], *argv[8:], "--json"]
        found = invoke("on", *query)
        assert found.returncode == 0, found.stderr[-500:]
        hit, = (row for row in json.loads(found.stdout)["items"]
                if row["decision_receipt"]["binding"]["ref"] == binding["ref"])
        read = invoke("on", *hit["read_args"])
        assert read.returncode == 0, read.stderr[-500:]

        def check_decision(row):
            actual = row["decision_receipt"]
            assert actual["binding"] == binding and actual["delivered"] == receipt["delivered"]
            data = json.dumps(row["decision_view"], ensure_ascii=False, sort_keys=True,
                              separators=(",", ":")).encode()
            assert actual["bytes"] == len(data)
            assert actual["sha256"] == hashlib.sha256(data).hexdigest()
            return data

        check_decision(hit)
        check_decision(json.loads(read.stdout))
        for request in (query, hit["read_args"]):
            denied = invoke("off", *request)
            assert denied.returncode == 2 and not denied.stdout

        # Use a separate manual capture to exercise session routing on a real wheel.
        # Leave both trial workspaces without an optimization session.
        from inferrsi.harness.records import knowledge_capture

        manual = Path(directory) / "manual"
        manual.mkdir()
        (manual / "campaign.json").write_bytes(b'{"campaign_id":"manual"}')
        search = invoke("on", *argv[4:7], str(manual), *argv[8:])
        assert search.returncode == 0, search.stderr[-500:]
        registered = json.loads(search.stdout)
        assert registered["knowledge_generation"] == expected
        scoped, = (row for row in registered["items"] if row["ref"] == binding["ref"])
        assert scoped["decision_receipt"]["binding"] == binding
        assert not knowledge_capture.read_retained(manual, registered["reference"])["contexts"]
        opened = invoke("on", *scoped["read_args"])
        assert opened.returncode == 0, opened.stderr[-500:]
        body = json.loads(opened.stdout)
        saved = knowledge_capture.read_retained(manual, body["reference"])
        assert saved["contexts"][0]["decision_receipt"] == body["decision_receipt"]
        assert saved["assembled_text"].encode() == check_decision(body)


def check_installed_record(package, expected):
    """Exercise a real sealed Record using only the wheel, including its default pin."""
    name = "vllm_omni.ascend.diffusion.minimax_h3_reference_kv_reuse"
    ref = "package:" + name
    root = package / "_atomic" / "knowledge"
    original = (root / "atoms" / f"{name}.original" / "record.json").read_bytes()
    seal = json.loads((root / "generation.json").read_bytes())
    schema = json.loads(original)["schema_version"]
    if schema == 1:
        assert seal["format"] == 2
        return  # The previous grant predates scoped Records.
    assert schema == 2 and seal["format"] == 3
    check_installed_comparison(expected)
    revision = seal["entries"][ref]["revision"]
    digest = hashlib.sha256(original).hexdigest()
    env = os.environ.copy()
    env.pop("INFERRSI_KNOWLEDGE_GENERATION", None)

    def cli(*args, allow_number=False, denial=None):
        result = subprocess.run(
            [sys.executable, "-I", "-m", "inferrsi", *args],
            cwd=workspace, env=env, capture_output=True, timeout=180,
        )
        if denial:
            assert result.returncode == 2 and not result.stdout and denial in result.stderr
            return
        assert result.returncode == 0, result.stderr[-500:]
        assert allow_number or b"15.80%" not in result.stdout
        value = json.loads(result.stdout)
        assert value["knowledge_generation"] == expected
        return value

    def verify(row, purpose, required):
        receipt = row["decision_receipt"]
        if "content" in row:
            data = row["content"].encode()
            assert row["content_bytes"] == len(data)
            view = json.loads(data)
        else:
            view = row["decision_view"]
            data = json.dumps(
                view, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            ).encode()
        assert receipt["bytes"] == len(data)
        assert receipt["sha256"] == hashlib.sha256(data).hexdigest()
        binding = receipt["binding"]
        assert binding == view["binding"] and binding["purpose"] == purpose
        assert binding["ref"] == ref and binding["revision"] == revision
        assert binding["generation"] == expected and binding["sha256"] == digest
        assert receipt["as_of"] == view["as_of"]
        ids = [item["id"] for item in view["items"]]
        assert required in ids and [item["id"] for item in receipt["delivered"]] == ids
        return {k: v for k, v in view.items() if k != "as_of"}

    with tempfile.TemporaryDirectory() as workspace:
        collect = ("knowledge", "read", "--id", ref, "--limit", "1", "--json")
        find_args = ("find", "MiniMax-H3 reference KV Ulysses", "--limit", "1",
                     "--no-external", "--json")
        inventory, = cli(*collect)["items"]
        assert inventory["requires_decision"] and inventory["revision"] == revision
        assert "read_args" not in inventory
        assert all(ref not in h.get("read_args", []) for h in cli(*find_args)["items"])
        read = ("read", ref, "--revision", revision, "--layer", "L3")
        cli(*read, denial=b"decision query")
        target = Path(workspace) / "target.json"
        facts = dict(model="MiniMax-H3", engine_version="0.30.0", hardware="910B3",
                     dtype="BF16", backend="ascend", workload="4-images")
        target.write_text(json.dumps(facts), encoding="utf-8")
        action = ("--purpose", "action", "--conditions", str(target))
        hit, = cli(*find_args, *action)["items"]
        method = verify(hit, "action", "audit-shards")
        context, = cli(*collect, *action)["contexts"]
        assert verify(context, "action", "audit-shards") == method
        for purpose in ("effect", "quality"):
            denied = cli(*collect, "--purpose", purpose, "--conditions", str(target))
            assert not denied["items"] and not denied["contexts"]

        # Changing the facts file after Find must not retarget its pinned Read.
        facts["engine_version"] = "0.28.0"
        target.write_text(json.dumps(facts), encoding="utf-8")
        assert verify(cli(*hit["read_args"]), "action", "audit-shards") == method
        observed, = cli(*collect, "--purpose", "observation", "--conditions", str(target),
                        allow_number=True)["contexts"]
        verify(observed, "observation", "kv-028-4img")
        assert "15.80%" in observed["content"] and "One request" in observed["content"]
        history = cli(*read, "--history", allow_number=True)
        assert history["status"] == "delivered" and history["revision"] == revision
        assert history["bodies"][0]["text"].encode() == original
        assert history["receipt"]["body_bytes"] == len(original)
        assert history["receipt"]["delivered"][0]["sha256"] == digest


class InstalledDirectorySkill:
    """Bind Collect and each L3 Read to the release-pinned installation."""

    def __init__(self, atomic, ref, collect):
        assert atomic.release_pinned
        self.atomic = atomic
        self.ref = ref
        self.revision = atomic.compositions[ref]["revision"]
        assert collect["knowledge_generation"] == atomic.generation
        (item,) = collect["items"]
        selection = item["receipt"]["selection"]
        assert item["knowledge_generation"] == atomic.generation
        assert item["ref"] == selection["ref"] == ref
        assert item["revision"] == selection["revision"] == self.revision
        assert item["read_args"] == ["read", ref, "--revision", self.revision, "--layer", "L0"]
        owner, self.skill = atomic.read_resolved(ref, revision=self.revision)
        assert owner == ref and self.skill.revision == self.revision
        self.composition = self.skill.metadata["composition"]
        self.check_permissions(self.composition)

    @staticmethod
    def check_permissions(declaration):
        from inferrsi.knowledge.atomic.composition import applies
        from inferrsi.knowledge.atomic.reader import permits_operations

        assert permits_operations(declaration, {"read", "retain", "redistribute"})
        assert applies(declaration["when"], {})

    def check_resource(self, path, payload):
        from inferrsi.knowledge.atomic.atom_parts import atom_source_span
        from inferrsi.knowledge.atomic.composition import select_routes

        # A valid pin elsewhere in the same generation is insufficient.
        label = self.composition["resource_aliases"][path]
        plan = select_routes(
            self.composition, layer="L3", context={}, case=None, finding=None, resource=path,
        )
        (use,) = plan.for_resource(label).required
        pin = use.pin
        assert self.atomic.source_range_verified(pin)
        owner, bundle = self.atomic.read_resolved(pin.ref, revision=pin.revision)
        assert owner == pin.ref and bundle.revision == pin.revision
        view = bundle.view()
        atom = view["atom"]
        self.check_permissions(atom)
        resource = atom.get("resource", view["entrypoint"])
        body = bundle.content[resource]
        assert body == self.skill.content[path]
        source, origin, start, end = atom_source_span(view)
        assert source["repo"] == "https://github.com/InferMatrixLab/InferRSI"
        assert re.fullmatch(r"[0-9a-f]{40}", source["commit"])
        assert source["path"] == origin == "src/inferrsi/knowledge/data/skill_library/" + path
        assert (start, end) == (0, len(body))
        digest = hashlib.sha256(body).hexdigest()
        assert digest == view["resources"][resource] == atom["source_span"]["sha256"]
        assert source["sha256"] == digest

        assert payload["knowledge_generation"] == self.atomic.generation
        assert payload["ref"] == self.ref and payload["revision"] == self.revision
        assert payload["content_resource"] == path and payload["content"].encode("utf-8") == body
        receipt = payload["receipt"]
        assert payload["status"] == receipt["status"] == "delivered"
        (row,) = receipt["delivered"]
        assert row["ref"] == pin.ref and row["revision"] == pin.revision
        assert row["resource"] == resource and row["paths"] == [list(use.path)]
        assert row["layer"] == atom["layer"] == receipt["selection"]["layer"] == "L3"
        assert row["source_range_verification"] == "verified_at_build"
        assert row["source"] == source and row["source_byte_range"] == [start, end]
        assert all(type(offset) is int for offset in row["source_byte_range"])
        # The CLI elides these duplicates only when they agree with the source.
        assert row.get("source_path", origin) == origin
        assert row.get("source_sha256", digest) == digest
        assert row["sha256"] == digest and row["bytes"] == receipt["body_bytes"] == len(body)


def check_installed_mlx_skill_scope(atomic):
    from inferrsi.knowledge.atomic.library import InstalledKnowledge

    apple = {
        "audit-h3-metal-fasth3-semantics", "audit-h3-runtime-residency",
        "generation-cache-lifecycle", "lazy-evaluation-stream-lifetimes", "lithos-metal",
    }
    knowledge = InstalledKnowledge(atomic)
    for backend in ("cuda", "ascend", "mlx", None):
        corpus = knowledge.corpus(("skill",), backend=backend)
        names = {doc.identity for doc in corpus.documents}
        assert names & apple == (apple if backend in ("mlx", None) else set()), backend
        assert {"kernel-writing-guide", "model-sol-analysis"} <= names, backend


checkout = os.environ.get("INFERRSI_CHECKOUT_RESOURCES")
atomic_release = len(sys.argv) == 3 and sys.argv[1] == "--atomic-generation"
if atomic_release:
    from inferrsi.knowledge.atomic_generation import InstalledGeneration

    package = Path(inferrsi.__file__).parent
    expected = sys.argv[2]
    atomic = InstalledGeneration(package / "_atomic", expected=expected)
    assert atomic.catalog and atomic.release_pinned
    check_installed_mlx_skill_scope(atomic)
    assert (package / RELEASE_INTAKE_PIN).read_bytes() == f"{expected}\n".encode("ascii")
    check_installed_record(package, expected)
    for legacy in ("knowledge/data/skill_library", "data/skill_library"):
        assert not (package / legacy).exists(), legacy
    env = dict(os.environ, INFERRSI_KNOWLEDGE_GENERATION=expected)
    argv = [sys.executable, "-I", "-m", "inferrsi"]
    collected = subprocess.check_output(
        [*argv, "knowledge", "read", "--limit", "1", "--json"],
        env=env, text=True, encoding="utf-8",
    )
    result = json.loads(collected)
    assert result["knowledge_generation"] == expected
    item = result["items"][0]
    read_args = ["read", item["ref"], "--revision", item["revision"], "--layer", "L0"]
    assert item["read_args"] == read_args
    read = subprocess.check_output([*argv, *read_args], env=env, text=True, encoding="utf-8")
    material = json.loads(read)
    assert material["status"] == "delivered" and material["revision"] == item["revision"]
    assert material["knowledge_generation"] == expected and material["receipt"] == item["receipt"]
    ceiling_ref = "checkout:performance-ceiling-analysis"
    ceiling_collect = json.loads(subprocess.check_output(
        [*argv, "knowledge", "read", "--id", ceiling_ref, "--limit", "1", "--json"],
        env=env, text=True, encoding="utf-8",
    ))
    assert ceiling_collect["knowledge_generation"] == expected
    (ceiling_item,) = ceiling_collect["items"]
    assert ceiling_item["ref"] == ceiling_ref
    ceiling_rev = ceiling_item["revision"]
    ceiling_prefix = "playbooks/measurement/performance-ceiling-analysis/"
    ceiling_materials = {}
    for rel in (
        "scripts/roofline.py",
        "references/roofline-contract.md",
        "references/sm90-sm100-operator-sol.json",
    ):
        resource_path = ceiling_prefix + rel
        res_payload = json.loads(subprocess.check_output(
            [*argv, "read", ceiling_ref, "--revision", ceiling_rev,
             "--layer", "L3", "--resource", resource_path],
            env=env, text=True, encoding="utf-8",
        ))
        assert res_payload["status"] == "delivered"
        assert res_payload["revision"] == ceiling_rev
        assert res_payload["knowledge_generation"] == expected
        assert res_payload["content_resource"] == resource_path
        (delivered_row,) = res_payload["receipt"]["delivered"]
        assert delivered_row["source_range_verification"] == "verified_at_build"
        assert delivered_row["source"]["sha256"] == hashlib.sha256(
            res_payload["content"].encode("utf-8")
        ).hexdigest()
        ceiling_materials[rel] = res_payload["content"]
    assert "operator_sol_gap" in ceiling_materials["references/roofline-contract.md"]
    atomic_roofline_ns = {}
    exec(compile(ceiling_materials["scripts/roofline.py"], "roofline.py", "exec"),
         atomic_roofline_ns)
    atomic_sol_cases = json.loads(
        ceiling_materials["references/sm90-sm100-operator-sol.json"]
    )["cases"]
    sm90_atomic = atomic_sol_cases["sm90_h200_fp8_gemm_prefill"]
    sm100_atomic = atomic_sol_cases["sm100_b200_nvfp4_decode_gemv"]
    assert atomic_roofline_ns["operator_sol_gap"](
        sm90_atomic["workload"], sm90_atomic["hardware"], sm90_atomic["observation"]
    )["analysis_status"] == "COMPUTED"
    assert atomic_roofline_ns["operator_sol_gap"](
        sm100_atomic["workload"], sm100_atomic["hardware"], sm100_atomic["observation"]
    )["analysis_status"] == "COMPUTED"
    atomic_mismatch = atomic_roofline_ns["operator_sol_gap"](
        sm90_atomic["workload"], sm90_atomic["hardware"], sm100_atomic["observation"]
    )
    assert atomic_mismatch["analysis_status"] == "INSUFFICIENT_EVIDENCE"
    assert atomic_mismatch["sol_utilization_ratio"] is None
    stale_ceiling = json.loads(subprocess.check_output(
        [*argv, "read", ceiling_ref, "--revision", "sha256:" + "0" * 64,
         "--layer", "L3", "--resource", ceiling_prefix + "scripts/roofline.py"],
        env=env, text=True, encoding="utf-8",
    ))
    assert stale_ceiling["status"] == "unavailable_revision"
    assert "content" not in stale_ceiling
    bw_ref = "checkout:reason-blackwell-kernels"
    assert atomic.catalog[bw_ref]["skill_registration"] == {
        "name": "reason-blackwell-kernels",
        "path": "systems/platforms/cuda/reason-blackwell-kernels",
        "backend": "cuda",
    }
    bw_collect = json.loads(subprocess.check_output(
        [*argv, "knowledge", "read", "--id", bw_ref, "--limit", "1", "--json"],
        env=env, text=True, encoding="utf-8",
    ))
    bw_skill = InstalledDirectorySkill(atomic, bw_ref, bw_collect)
    bw_prefix = "systems/platforms/cuda/reason-blackwell-kernels/"
    bw_find_cuda = json.loads(subprocess.check_output(
        [*argv, "find", "Blackwell tcgen05 TMEM block-scaled NVFP4",
         "--kinds", "skill", "--backend", "cuda", "--limit", "10", "--json"],
        env=env, text=True, encoding="utf-8",
    ))
    assert any(
        hit.get("ref") == bw_ref or hit.get("id") == "reason-blackwell-kernels"
        for hit in bw_find_cuda["items"]
    ), bw_find_cuda["items"]
    for non_cuda in ("ascend", "cpu"):
        bw_find_other = json.loads(subprocess.check_output(
            [*argv, "find", "Blackwell tcgen05 TMEM",
             "--kinds", "skill", "--backend", non_cuda, "--limit", "50", "--json"],
            env=env, text=True, encoding="utf-8",
        ))
        assert all(
            hit.get("ref") != bw_ref and hit.get("id") != "reason-blackwell-kernels"
            for hit in bw_find_other["items"]
        )
    for rel in (
        "SKILL.md",
        "references/tcgen05-and-tmem.md",
        "references/clc-and-scheduling.md",
        "references/block-scaled-fp4-fp8.md",
    ):
        bw_path = bw_prefix + rel
        bw_payload = json.loads(subprocess.check_output(
            [*argv, "read", bw_ref, "--revision", bw_skill.revision,
             "--layer", "L3", "--resource", bw_path],
            env=env, text=True, encoding="utf-8",
        ))
        bw_skill.check_resource(bw_path, bw_payload)
        if rel == "SKILL.md":
            bw_meta = owner_fields(bw_payload["content"].encode("utf-8"))
            assert bw_meta["status"] == "candidate"
            assert bw_meta["empirical_validation"] == "not_run"
    stale_bw = json.loads(subprocess.check_output(
        [*argv, "read", bw_ref, "--revision", "sha256:" + "0" * 64,
         "--layer", "L3", "--resource", bw_prefix + "SKILL.md"],
        env=env, text=True, encoding="utf-8",
    ))
    assert stale_bw["status"] == "unavailable_revision"
    assert "content" not in stale_bw
    moe_ref = "checkout:reason-moe-kernels"
    assert atomic.catalog[moe_ref]["skill_registration"] == {
        "name": "reason-moe-kernels",
        "path": "systems/platforms/cuda/reason-moe-kernels",
        "backend": "cuda",
    }
    moe_collect = json.loads(subprocess.check_output(
        [*argv, "knowledge", "read", "--id", moe_ref, "--limit", "1", "--json"],
        env=env, text=True, encoding="utf-8",
    ))
    moe_skill = InstalledDirectorySkill(atomic, moe_ref, moe_collect)
    moe_prefix = "systems/platforms/cuda/reason-moe-kernels/"
    moe_find_cuda = json.loads(subprocess.check_output(
        [*argv, "find", "MoE grouped GEMM MGroupedMasked DeepEP",
         "--kinds", "skill", "--backend", "cuda", "--limit", "10", "--json"],
        env=env, text=True, encoding="utf-8",
    ))
    assert any(
        hit.get("ref") == moe_ref or hit.get("id") == "reason-moe-kernels"
        for hit in moe_find_cuda["items"]
    ), moe_find_cuda["items"]
    for non_cuda in ("ascend", "cpu"):
        moe_find_other = json.loads(subprocess.check_output(
            [*argv, "find", "MoE grouped GEMM MGroupedMasked",
             "--kinds", "skill", "--backend", non_cuda, "--limit", "50", "--json"],
            env=env, text=True, encoding="utf-8",
        ))
        assert all(
            hit.get("ref") != moe_ref and hit.get("id") != "reason-moe-kernels"
            for hit in moe_find_other["items"]
        )
    for rel in (
        "SKILL.md",
        "references/grouped-gemm-layouts-and-scaling.md",
        "references/moe-dispatch-and-ep-overlap.md",
        "references/sources.md",
        "references/source-inventory.json",
    ):
        moe_path = moe_prefix + rel
        moe_payload = json.loads(subprocess.check_output(
            [*argv, "read", moe_ref, "--revision", moe_skill.revision,
             "--layer", "L3", "--resource", moe_path],
            env=env, text=True, encoding="utf-8",
        ))
        moe_skill.check_resource(moe_path, moe_payload)
        if rel == "SKILL.md":
            moe_meta = owner_fields(moe_payload["content"].encode("utf-8"))
            assert moe_meta["status"] == "candidate"
            assert moe_meta["empirical_validation"] == "not_run"
        if rel == "references/source-inventory.json":
            moe_inv = json.loads(moe_payload["content"])
            assert moe_inv["zero_network_coverage_credit"] is True
            assert sum(len(r["files"]) for r in moe_inv["repositories"]) == 23
    stale_moe = json.loads(subprocess.check_output(
        [*argv, "read", moe_ref, "--revision", "sha256:" + "0" * 64,
         "--layer", "L3", "--resource", moe_prefix + "SKILL.md"],
        env=env, text=True, encoding="utf-8",
    ))
    assert stale_moe["status"] == "unavailable_revision"
    assert "content" not in stale_moe
    check_installed_indexer_compare(checkout, expected_generation=expected)
    inventory = {
        **_inventory(package / "knowledge/data", "knowledge/data"),
        **_inventory(package / "resources/repo_packs", "resources/repo_packs"),
    }
    if checkout:
        expected_inventory = {
            **_inventory(Path(checkout) / "knowledge/data", "knowledge/data"),
            **_inventory(Path(checkout) / "resources/repo_packs", "resources/repo_packs"),
        }
        assert inventory == expected_inventory
    print(f"Installed atomic Knowledge release matches {expected}")
else:
    from inferrsi.apps.cli.native_operator import _library_guide
    from inferrsi.knowledge.atomic.knowledge_find import installed_skill_root

    inventory = check_legacy_knowledge(checkout)
    guide = _library_guide(
        installed_skill_root(), "kernel-writing-guide cann",
        "playbooks/optimization/kernel-writing-guide/references/cann-custom-operator-development.md",
    )
    assert guide["knowledge_source"] == "packaged_data"
    assert guide["status"] == "source_guide_ready"
    assert "knowledge_generation" not in guide
    check_installed_indexer_compare(checkout)

# #451 C1: the shared data/byte contracts ship as one package. The four retired root
# modules are not in the wheel and have no alias.
assert RunSpec.__module__ == "inferrsi.contracts.runspec"
assert claim.parse_verdict("PASS") is claim.Verdict.PASS
assert not hasattr(inferrsi.harness, "Verdict")
assert not hasattr(inferrsi.harness, "parse_verdict")
assert json_v1.decode(json_v1.encode({"b": [1, None], "a": "x"})) == {"a": "x", "b": [1, None]}
for retired in ("_json_v1", "runspec", "claim"):
    assert find_spec(f"inferrsi.{retired}") is None, retired
installed_root = {child.name for child in files("inferrsi").iterdir() if child.is_file()}
assert not installed_root & {"_json_v1.py", "runspec.py", "claim.py", "contracts.py"}
if checkout:
    # The wheel root holds the checkout's root files; the only file that may differ is
    # the build-generated version metadata.
    checkout_root = {child.name for child in Path(checkout).iterdir() if child.is_file()}
    assert installed_root - {"_version.py"} == checkout_root - {"_version.py"}, (
        sorted(installed_root ^ checkout_root)
    )

# #451 C2: the neutral repository-pack facade and the evidence path rules ship at their
# canonical paths. The two retired root modules are not in the wheel and have no alias.
assert repository_packs.REPO_TYPES is REPO_TYPES and len(REPO_TYPES) == 9
assert "vllm_gr" in REPO_TYPES and "vllm_musa" in REPO_TYPES
for consumer in ("inferrsi.knowledge.catalog", "inferrsi.apps.cli.arguments"):
    assert import_module(consumer).REPO_TYPES is REPO_TYPES, consumer
for repo_name in REPO_TYPES:
    packed = files("inferrsi").joinpath("resources", "repo_packs", f"{repo_name}.json")
    data = packed.read_bytes()
    # The inventory digest above is the one compared with the checkout byte for byte.
    assert inventory[f"resources/repo_packs/{repo_name}.json"] == (
        hashlib.sha256(data).hexdigest()
    ), repo_name
    assert repository_packs.repository_pack(repo_name) == json.loads(data.decode("utf-8"))
    assert repository_pack(repo_name)["id"] == repo_name
try:
    repository_packs.repository_pack("not-a-repository")
except ValueError as error:
    assert str(error) == "Unknown repository type: not-a-repository"
else:
    raise AssertionError("an unknown repository type must be refused")
assert evidence.EVIDENCE_SEGMENTS == ("plan", "results", "patch", "validator")
# The installed package contains only its public Python entry and owned subpackages.
installed_apps = files("inferrsi.apps")
assert {item.name for item in installed_apps.iterdir() if item.name != "__pycache__"} == {
    "__init__.py", "api.py", "cli", "delivery", "handoff", "host", "integrations",
    "legacy", "storage", "views", "workflows",
}
assert CandidateProvider is (
    import_module("inferrsi.apps.handoff.candidate_provider").CandidateProvider
)
assert EvaluationPort.__module__ == "inferrsi.apps.api"
# The engineering verifier supports both installed module and file execution.
with tempfile.TemporaryDirectory() as script_directory:
    script_root = Path(script_directory)
    script_task, script_output, script_result = (
        script_root / name for name in ("task.json", "output.json", "result.json")
    )
    script_task.write_text(json.dumps({
        "id": "synthetic-parser", "split": "development", "request": REQUEST,
        "provenance": "Synthetic installed-entry control",
    }), encoding="utf-8")
    script_output.write_text("{}", encoding="utf-8")
    script_module = "inferrsi.apps.workflows.skill_eval_engineering"
    for script_entry in (["-I", "-m", script_module],
                         ["-I", import_module(script_module).__file__]):
        script_result.unlink(missing_ok=True)
        script_run = subprocess.run(
            [sys.executable, *script_entry, str(script_task), str(script_output)],
            env={**os.environ, "INFERRSI_RESULT_PATH": str(script_result)},
            cwd=script_root, capture_output=True, text=True, timeout=30,
        )
        assert script_run.returncode == 1, script_run.stderr
        assert script_run.stdout == script_run.stderr == ""
        assert script_result.read_bytes() == (
            b'{"passed": false, "assertions": {"artifact_schema": false}}'
        )
for retired in ("_repo_pack_data", "evidence_paths"):
    assert find_spec(f"inferrsi.{retired}") is None, retired
assert not installed_root & {"_repo_pack_data.py", "evidence_paths.py"}

# #412 R1: the seven root Knowledge shells, the three old-run forwarders and the root
# inspection binding are not in the wheel and have no alias. Their implementations ship
# at the canonical Knowledge and Apps paths. The root also carries the generated
# version metadata and, in atomic release mode, the packaged Intake generation pin.
r1_retired = {
    "_skill_selection": "inferrsi.knowledge._skill_selection",
    "_source_snapshot": "inferrsi.knowledge._source_snapshot",
    "catalog": "inferrsi.knowledge.catalog",
    "knowledge_operations": "inferrsi.knowledge.knowledge_operations",
    "knowledge_store": "inferrsi.knowledge.knowledge_store",
    "research": "inferrsi.knowledge.research",
    "skill_catalog": "inferrsi.knowledge.skill_catalog",
    "evaluation": "inferrsi.apps.legacy.evaluation",
    "execution": "inferrsi.apps.legacy.run",
    "reporting": "inferrsi.apps.legacy.reporting",
    "inspection": "inferrsi.apps.host.prepared_environment",
}
assert len(r1_retired) == 11
for retired, canonical in r1_retired.items():
    assert find_spec(f"inferrsi.{retired}") is None, retired
    assert f"inferrsi.{retired}" not in sys.modules, retired
    assert not hasattr(inferrsi, retired), retired
    assert find_spec(canonical) is not None, canonical
    try:
        import_module(f"inferrsi.{retired}")
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError(f"retired module inferrsi.{retired} must not import")
assert not installed_root & {f"{name}.py" for name in r1_retired}
expected_root = {"__init__.py", "__main__.py"}
if atomic_release:
    expected_root.add(RELEASE_INTAKE_PIN)
assert installed_root - {"_version.py"} == expected_root, sorted(installed_root)
# #408 A1: the CLI and its parser ship only as inferrsi.apps.cli; neither root name imports.
# #408 A2: the chart renderer and the task launcher ship only under inferrsi.apps.
# #452 M1: the MindIE adapter ships only as inferrsi.apps.integrations.mindie.
for a1_retired in ("cli", "arguments", "summary_chart", "benchmark_operations",
                   "mindie_project", "mindie_context", "mindie_mcp", "_mindie_read_worker"):
    assert find_spec(f"inferrsi.{a1_retired}") is None, a1_retired
    assert f"inferrsi.{a1_retired}" not in sys.modules, a1_retired
    try:
        import_module(f"inferrsi.{a1_retired}")
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError(f"retired module inferrsi.{a1_retired} must not import")
assert main.__module__ == "inferrsi.apps.cli"
for evaluate_action in ("prepare", "execute", "assess"):
    help_result = subprocess.run(
        [sys.executable, "-I", "-m", "inferrsi", "evaluate", evaluate_action, "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--request" in help_result.stdout and "--output-id" in help_result.stdout
    assert ("--capture-evidence" in help_result.stdout) == (evaluate_action == "execute")
for canonical in ("inferrsi.apps.views.summary_chart",
                  "inferrsi.apps.workflows.benchmark_operations",
                  "inferrsi.apps.integrations.mindie.project",
                  "inferrsi.apps.integrations.mindie.context",
                  "inferrsi.apps.integrations.mindie.mcp",
                  "inferrsi.apps.integrations.mindie.read_worker"):
    assert find_spec(canonical) is not None, canonical
assert import_module("inferrsi.apps.views.summary_chart").main.__module__ == (
    "inferrsi.apps.views.summary_chart"
)
host_inspection = import_module("inferrsi.apps.host.prepared_environment")
assert host_inspection._command is import_module("inferrsi.apps.host.commands").probe_command
assert host_inspection.repository_identity is (
    import_module("inferrsi.apps.host.targets").repository_identity
)
assert import_module("inferrsi.apps.cli.arguments").REPO_TYPES is REPO_TYPES
# A fresh isolated interpreter reads every pack with only the facade and its
# import-free parent loaded: no Harness, Knowledge, Infra or Apps module.
facade_probe = (
    "import sys\n"
    "from inferrsi.resources import repository_packs as packs\n"
    "assert [packs.repository_pack(n)['id'] for n in packs.REPO_TYPES] == list(packs.REPO_TYPES)\n"
    "loaded = {name for name in sys.modules if name.split('.')[0] == 'inferrsi'}\n"
    "allowed = {'inferrsi', 'inferrsi._version', 'inferrsi.resources',\n"
    "           'inferrsi.resources.repository_packs'}\n"
    "assert loaded <= allowed, sorted(loaded - allowed)\n"
)
facade = subprocess.run(
    [sys.executable, "-I", "-c", facade_probe], capture_output=True, text=True, check=False,
)
assert facade.returncode == 0, facade.stderr
# The offline Benchmark port must ship in the wheel and remain independently importable.
assessment_probe = (
    "import hashlib, sys\n"
    "from inferrsi.benchmark.cpu_smoke import default_request, prepare_service, worker_source\n"
    "source = worker_source()\n"
    "configured = prepare_service(control_domain='fixture-domain')\n"
    "p, data, resources = configured.prepare(default_request())\n"
    "assert p['task'] == {'name': 'p1-cpu-smoke', 'revision': '1'}\n"
    "assert p['recipe']['code_sha256'] == hashlib.sha256(source).hexdigest()\n"
    "with resources('baseline-code') as stream:\n"
    "    assert stream.read() == source\n"
    "from inferrsi.benchmark.assessment import (\n"
    "    AssessmentService, assess, decode, encode, validate_assessment,\n"
    ")\n"
    "from inferrsi.benchmark.proofs import (\n"
    "    ProofProjector, decode_report, encode_report, project, validate_report,\n"
    ")\n"
    "assert all(callable(port) for port in\n"
    "           (AssessmentService, assess, decode, encode, validate_assessment,\n"
    "            ProofProjector, decode_report, encode_report, project, validate_report))\n"
    "for prefix in ('inferrsi.apps', 'inferrsi.harness', 'inferrsi.knowledge'):\n"
    "    assert not [name for name in sys.modules if name == prefix\n"
    "                or name.startswith(prefix + '.')], prefix\n"
)
assessment_port = subprocess.run(
    [sys.executable, "-I", "-B", "-c", assessment_probe],
    capture_output=True, text=True, check=False,
)
assert assessment_port.returncode == 0, assessment_port.stderr
# #452 M1: the MindIE adapter ships in the wheel. A fresh isolated interpreter imports the
# package initializer with no core loaded and without a re-exported version, then imports
# the stdio MCP module through its absolute package path.
mindie_probe = (
    "import sys\n"
    "import inferrsi.apps.integrations.mindie as adapter\n"
    "loaded = {name for name in sys.modules if name.split('.')[0] == 'inferrsi'}\n"
    "allowed = {'inferrsi', 'inferrsi._version', 'inferrsi.apps', 'inferrsi.apps.integrations',\n"
    "           'inferrsi.apps.integrations.mindie'}\n"
    "assert loaded <= allowed, sorted(loaded - allowed)\n"
    "assert not hasattr(adapter, '__version__')\n"
    "from inferrsi.apps.integrations.mindie import mcp\n"
    "import inferrsi\n"
    "reply = mcp._reply('initialize', {'protocolVersion': '2025-11-25'})\n"
    "assert reply['serverInfo']['version'] == inferrsi.__version__, reply\n"
    "assert mcp.__file__.startswith(adapter.__path__[0]), mcp.__file__\n"
)
mindie = subprocess.run(
    [sys.executable, "-I", "-B", "-c", mindie_probe], capture_output=True, text=True, check=False,
)
assert mindie.returncode == 0, mindie.stderr
# The worker ships as a plain file beside the adapter. It is started by file path under
# ``-I -B`` with no package context, so it must load without a package-relative import.
for worker_system in ("cannbot", "mindie"):
    worker_file = files("inferrsi").joinpath(
        "apps", "integrations", worker_system, "read_worker.py")
    assert worker_file.is_file()
    with as_file(worker_file) as worker_path:
        worker_probe = (
            "import ast, runpy, sys\n"
            f"path = {str(worker_path)!r}\n"
            "tree = ast.parse(open(path, encoding='utf-8').read())\n"
            "top = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]\n"
            "assert all(not (isinstance(node, ast.ImportFrom) and node.level) for node in top)\n"
            "assert all((node.module if isinstance(node, ast.ImportFrom) else node.names[0].name)\n"
            "           .split('.')[0] in sys.stdlib_module_names for node in top)\n"
            "namespace = runpy.run_path(path, run_name='not_main')\n"
            "assert callable(namespace['read'])\n"
            "assert not [name for name in sys.modules if name.split('.')[0] in\n"
            "            ('inferrsi', 'mindie_knowledge')]\n"
        )
        worker = subprocess.run(
            [sys.executable, "-I", "-B", "-c", worker_probe], capture_output=True, text=True,
            check=False,
        )
    assert worker.returncode == 0, worker.stderr
# The installed adapter launches that worker through its own ``_WORKER`` lookup and the
# real ``python -I -B <worker>`` entry. From a temporary cwd, with a synthetic grant whose
# engine file does not exist and no MindIE library, the read must end in the worker's
# fixed structured rejection, not a missing-file or non-JSON failure.
launch_probe = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "import inferrsi.apps.integrations.mindie as adapter\n"
    "from inferrsi.apps.integrations.mindie import project\n"
    "assert project._WORKER == Path(adapter.__path__[0]) / 'read_worker.py', project._WORKER\n"
    "assert project._WORKER.is_file()\n"
    "grant = {'python': sys.executable, 'engine': str(Path.cwd() / 'missing-engine.json'),\n"
    "         'domain': 'probe'}\n"
    "try:\n"
    "    project._worker(grant, 'describe', b'{}')\n"
    "except project.ReadFailure as exc:\n"
    "    failure = exc\n"
    "else:\n"
    "    raise AssertionError('the synthetic read must be rejected')\n"
    "expected = 'The local MindIE catalog is unavailable'\n"
    "assert str(failure) == expected, str(failure)\n"
    "assert failure.exit_code == 1, failure.exit_code\n"
    "assert json.loads(failure.response) == {'isError': True, 'error': expected}\n"
)
with tempfile.TemporaryDirectory(prefix="inferrsi-mindie-launch-") as launch_cwd:
    launch = subprocess.run(
        [sys.executable, "-I", "-B", "-c", launch_probe], capture_output=True, text=True,
        check=False, cwd=launch_cwd,
    )
assert launch.returncode == 0, launch.stderr
def assert_not_importable(name):
    """A retired module has no spec and does not import.

    ``find_spec`` on a submodule of a missing package raises ``ModuleNotFoundError`` about the
    parent instead of returning ``None``. Both outcomes mean the module is absent, and the
    raised error must name the missing top part of the path, never some other module.
    """
    try:
        spec = find_spec(name)
    except ModuleNotFoundError as error:
        assert error.name is not None and name.startswith(error.name), (name, error)
    else:
        assert spec is None, name
    try:
        import_module(name)
    except ModuleNotFoundError as error:
        assert error.name is not None and name.startswith(error.name), (name, error)
    else:
        raise AssertionError(f"retired module {name} must not import")


def check_installed_abba_runner():
    from inferrsi.apps.legacy.run import execute_trial
    from inferrsi.harness.manager import run_experiment

    command = (
        sys.executable, "-c",
        "import sys; from pathlib import Path; Path(sys.argv[1]).write_text(sys.argv[2])",
        "{result}", '{"metrics":{"latency_ms":1}}',
    )
    reported = []

    def assess(baseline, candidate, validation, integrity, error):
        assert [trial["metric"] for trial in baseline] == [1]
        assert [trial["metric"] for trial in candidate] == [1]
        assert validation is None and integrity["verified"] and error is None
        return {"verdict": "INCONCLUSIVE"}

    with tempfile.TemporaryDirectory(prefix="inferrsi-installed-abba-") as cwd:
        spec = RunSpec(repo=cwd, baseline_command=command, candidate_command=command,
                       repetitions=1, output_dir=str(Path(cwd) / "runs"), max_minutes=1)
        run_dir = run_experiment(
            spec, {}, execute=execute_trial,
            snapshot=lambda *_: {"available": True, "snapshot_hash": "fixed"},
            assess=assess, report=reported.append,
        )
        assert reported == [run_dir]
        assert json.loads((run_dir / "evaluation.json").read_bytes()) == {"verdict": "INCONCLUSIVE"}


for retired_name in (
    "runner", "agent_sessions", "attempt_recovery", "optimization", "optimization_session",
    "parallel_round", "service_backfill", "session_runtime",
):
    assert_not_importable(f"inferrsi.harness.{retired_name}")
check_installed_abba_runner()

# #498 slice 1: the metric contract and the quality validators ship only under
# inferrsi.benchmark. The old inferrsi.model paths are not in the wheel and have no alias.
# Slice 2 removed the emptied inferrsi.model.protocols package, so it stands for
# inferrsi.model.protocols.metrics here.
for retired in ("inferrsi.model.protocols", "inferrsi.model.validators"):
    assert_not_importable(retired)
for canonical in ("inferrsi.benchmark.metrics", "inferrsi.benchmark.artifacts",
                  "inferrsi.benchmark.validators.flare", "inferrsi.benchmark.validators.image",
                  "inferrsi.benchmark.validators.video"):
    assert find_spec(canonical) is not None, canonical
# The flare CLI runs from the installed wheel only under its new path.
with tempfile.TemporaryDirectory(prefix="inferrsi-flare-cli-") as cli_cwd:
    for module, code in (("inferrsi.benchmark.validators.flare", 0),
                         ("inferrsi.model.validators.flare", 1)):
        flare_cli = subprocess.run(
            [sys.executable, "-I", "-B", "-m", module, "--help"], capture_output=True,
            text=True, check=False, cwd=cli_cwd,
        )
        assert flare_cli.returncode == code, (module, flare_cli.returncode, flare_cli.stderr)
    # Since #498 the whole inferrsi.model package is gone, so Python stops at its parent.
    assert "No module named 'inferrsi.model'" in flare_cli.stderr, flare_cli.stderr
# #702 exposes the four serving helpers from Executor. The former Infra, Model and
# Harness serving packages are retired.
for retired in ("inferrsi.infra", "inferrsi.infra.artifacts", "inferrsi.infra.processes",
                "inferrsi.infra.http", "inferrsi.infra.campaign", "inferrsi.infra.commands",
                "inferrsi.infra.inspection", "inferrsi.infra.environment",
                "inferrsi.infra.platforms", "inferrsi.infra.targets", "inferrsi.model",
                "inferrsi.model.anthropic_agent", "inferrsi.model.anthropic_edit_agent",
                "inferrsi.model.request_guard", "inferrsi.harness.scenarios",
                "inferrsi.harness.scenarios.external", "inferrsi.harness.trials",
                "inferrsi.harness.trials.external", "inferrsi.harness.local_process",
                "inferrsi.harness.launch_records", "inferrsi.harness.device_lease",
                "inferrsi.harness.serving", "inferrsi.harness.serving.server",
                "inferrsi.harness.serving.http", "inferrsi.harness.serving.image",
                "inferrsi.harness.project_service", "inferrsi.harness.service_evidence"):
    assert_not_importable(retired)
assert not {child.name for child in files("inferrsi").iterdir()} & {"infra", "model"}
for canonical in ("inferrsi.harness.executor.local_process",
                  "inferrsi.harness.executor.launch_records",
                  "inferrsi.harness.executor.device_lease",
                  "inferrsi.harness.executor.trials", "inferrsi.harness.executor.trials.external",
                  "inferrsi.apps.host.commands", "inferrsi.apps.host.inspection",
                  "inferrsi.apps.host.environment", "inferrsi.apps.host.platforms",
                  "inferrsi.apps.host.targets", "inferrsi.apps.storage.artifacts",
                  "inferrsi.apps.integrations.anthropic.anthropic_agent",
                  "inferrsi.apps.integrations.anthropic.anthropic_edit_agent",
                  "inferrsi.apps.integrations.anthropic.request_guard"):
    assert find_spec(canonical) is not None, canonical
# #498 slice 3b: a Harness process holds a real session's lock while the Apps export of that
# session runs from the installed wheel. The export must be refused, and the same export must
# publish after the holder releases. The probe source is the one the test suite runs against
# the checkout (tests/harness/session_lock_probe.py); the wheel check receives it through the
# environment so this file still copies on its own.
# #498: every caller passes the checkout probe, so a missing variable fails here.
lock_probe = os.environ["INFERRSI_SESSION_LOCK_PROBE"]
with tempfile.TemporaryDirectory(prefix="inferrsi-session-lock-") as lock_cwd:
    script = Path(lock_cwd) / "session_lock_probe.py"
    script.write_text(Path(lock_probe).read_text(encoding="utf-8"), encoding="utf-8")
    work = Path(lock_cwd) / "work"
    work.mkdir()
    locked = subprocess.run(
        [sys.executable, "-I", "-B", str(script), str(work)], capture_output=True,
        text=True, check=False, cwd=lock_cwd,
    )
assert locked.returncode == 0, locked.stderr
observed = json.loads(locked.stdout.strip().splitlines()[-1])
assert observed["busy_status"] != "published" and observed["busy_published"] is False, observed
assert observed["released_status"] == "published", observed
assert observed["released_kind"] == "progress", observed
# Real sessions that main planned before a change to the runtime identity, each with
# an identity file that has since moved. Validate each historical CLI path and its records.
PRE_CHANGE_SESSIONS = {
    "pre-infra-removal-session": "infra/artifacts.py",
    "pre-trials-rename-session": "harness/scenarios/external.py",
    "pre-recovery-closure-session": "harness/serving/server.py",
    "pre-target-review-session": "harness/optimization_session.py",
}
sessions_root = Path(os.environ["INFERRSI_PRE_CHANGE_SESSIONS"])
assert sorted(path.name for path in sessions_root.iterdir() if path.name.endswith("-session")) == (
    sorted(PRE_CHANGE_SESSIONS))
for fixture, removed_file in PRE_CHANGE_SESSIONS.items():
    with tempfile.TemporaryDirectory(prefix="inferrsi-pre-change-") as pre_work:
        pre_session = Path(pre_work) / "session"
        shutil.copytree(sessions_root / fixture, pre_session)

        def session_bytes():
            return {path.relative_to(pre_session).as_posix(): path.read_bytes()
                    for path in sorted(pre_session.rglob("*")) if path.is_file()}

        project = fixture == "pre-target-review-session"
        command = ["session"] if project else ["benchmarks", "session"]
        if project:
            # The frozen directory identity includes mode bits that Git does not preserve.
            (pre_session / "frozen/baseline/model.py").chmod(0o444)
        pre_before = session_bytes()
        assert removed_file in json.loads(pre_before["plan.json"])["runtime_identity"], fixture
        for action in ("status", "recover"):
            observed = subprocess.run(
                [sys.executable, "-I", "-m", "inferrsi", *command, action,
                 "--session", str(pre_session)],
                capture_output=True, text=True, check=False, cwd=pre_work,
            )
            if project and action == "status":
                assert observed.returncode == 0, observed.stderr
                status = json.loads(observed.stdout)
                assert status["read_only"] and status["next_action"] == "restore_frozen_runtime"
            else:
                assert observed.returncode == 2, (fixture, action, observed.stderr)
                assert "Optimization runtime changed" in observed.stderr, (fixture, action)
        assert session_bytes() == pre_before, fixture
# The Messages worker runs under ``python -I`` and loads its adjacent trusted guard by file
# location, not through the package, so the guard must ship next to the agent. This offline
# probe loads the agent from the wheel the way the worker does, with no provider call.
guard_probe = (
    "import sys\n"
    "from pathlib import Path\n"
    "import inferrsi.apps.integrations.anthropic.anthropic_agent as agent\n"
    "guard = Path(agent.__file__).with_name('request_guard.py')\n"
    "assert guard.is_file(), guard\n"
    "assert agent._guard['authorize_request'] and agent._guard['gate_environment']\n"
    "assert agent.SOURCE.endswith('apps/integrations/anthropic/anthropic_agent.py'), agent.SOURCE\n"
    "assert not [n for n in sys.modules if n.startswith(('inferrsi.infra', 'inferrsi.model'))]\n"
)
with tempfile.TemporaryDirectory(prefix="inferrsi-provider-") as provider_cwd:
    provider = subprocess.run(
        [sys.executable, "-I", "-B", "-c", guard_probe], capture_output=True, text=True,
        check=False, cwd=provider_cwd,
    )
assert provider.returncode == 0, provider.stderr
# A fresh isolated interpreter imports the image client without loading the server
# process helpers or the record store. Check the other public helpers afterwards.
serving_probe = (
    "import sys\n"
    "from inferrsi.harness.executor import ImageProtocol\n"
    "loaded = {name for name in sys.modules if name.startswith('inferrsi.')}\n"
    "prefix = 'inferrsi.harness.executor.serving'\n"
    "serving = {name for name in loaded if name.startswith(prefix)}\n"
    "assert serving == {prefix, prefix + '._image', prefix + '._http'}, sorted(serving)\n"
    "assert 'sqlite3' not in sys.modules and 'inferrsi.harness.records._run_store' not in loaded\n"
    "from inferrsi.harness.executor import launch_server, post_json, stop_server\n"
    "helpers = (ImageProtocol, launch_server, post_json, stop_server)\n"
    "assert all(callable(helper) for helper in helpers)\n"
    "from inferrsi.harness.executor import execute_service_attempt, prepare_service\n"
    "from inferrsi.harness.evaluator import service_assessment, service_settlement_reason\n"
    "assert all(map(callable, (execute_service_attempt, prepare_service)))\n"
    "assert all(map(callable, (service_assessment, service_settlement_reason)))\n"
    "assert not any(n.startswith(('inferrsi.infra', 'inferrsi.model')) for n in sys.modules)\n"
)
with tempfile.TemporaryDirectory(prefix="inferrsi-serving-") as serving_cwd:
    serving = subprocess.run(
        [sys.executable, "-I", "-B", "-c", serving_probe], capture_output=True, text=True,
        check=False, cwd=serving_cwd,
    )
assert serving.returncode == 0, serving.stderr

launch_probe = (
    "import sys\n"
    "from pathlib import Path\n"
    "import inferrsi.apps.integrations.cannbot as adapter\n"
    "from inferrsi.apps.integrations.cannbot import project\n"
    "assert project._WORKER == Path(adapter.__path__[0]) / 'read_worker.py'\n"
    "assert project._WORKER.is_file()\n"
    "grant = {'python': sys.executable, 'upstream': str(Path.cwd() / 'missing-cannbot')}\n"
    "try:\n"
    "    project._run(grant, 'discover', {}, timeout=5)\n"
    "except project.ChannelFailure as exc:\n"
    "    failure = exc\n"
    "else:\n"
    "    raise AssertionError('the synthetic read must be rejected')\n"
    "assert str(failure) == 'The local cannbot checkout is unavailable', str(failure)\n"
    "assert failure.state == 'unreachable' and failure.exit_code == 1\n"
)
with tempfile.TemporaryDirectory(prefix="inferrsi-cannbot-launch-") as launch_cwd:
    launch = subprocess.run(
        [sys.executable, "-I", "-B", "-c", launch_probe], capture_output=True, text=True,
        check=False, cwd=launch_cwd,
    )
assert launch.returncode == 0, launch.stderr

# The shared YAML task contract v1 ships in the ordinary wheel: PyYAML is a core
# dependency, the schema and template are package data, and ``task validate|preview``
# reads a task file outside the checkout without writing anything. The complete
# fixture comes from INFERRSI_TASK_FIXTURES or the checkout next to the resources.
assert any(
    requirement.replace(" ", "").lower().startswith("pyyaml>=")
    for requirement in requires("inferrsi") or ()
    if "extra ==" not in requirement
), requires("inferrsi")
task_resources_root = files("inferrsi.apps.cli").joinpath("task-input", "v1")
for name in ("schema.json", "template.yaml"):
    assert task_resources_root.joinpath(name).is_file(), name
task_schema = json.loads(task_resources_root.joinpath("schema.json").read_text(encoding="utf-8"))
assert task_schema["properties"]["schema_version"]["const"] == 1
task_fixtures = os.environ.get("INFERRSI_TASK_FIXTURES")
if not task_fixtures and checkout:
    task_fixtures = str(Path(checkout).resolve().parents[1] / "tests" / "fixtures" / "task-input")
complete_fixture = Path(task_fixtures) / "complete.yaml" if task_fixtures else None
if complete_fixture is None or not complete_fixture.is_file():
    print("Task fixtures unavailable: checked the packaged template only")
    complete_fixture = None


def task_cli(cwd, *arguments):
    return subprocess.run(
        [sys.executable, "-I", "-m", "inferrsi", "task", *arguments],
        capture_output=True, text=True, encoding="utf-8", check=False, cwd=cwd,
    )


with tempfile.TemporaryDirectory(prefix="inferrsi-task-cwd-") as task_cwd, \
        tempfile.TemporaryDirectory(prefix="inferrsi-task-files-") as task_files:
    template_file = Path(task_files) / "template.yaml"
    template_file.write_text(
        task_resources_root.joinpath("template.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    printed = task_cli(task_cwd, "template")
    assert printed.returncode == 0, printed.stderr
    assert printed.stdout == template_file.read_text(encoding="utf-8")
    checked = task_cli(task_cwd, "validate", str(template_file), "--json")
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)["valid"] is True
    previewed = task_cli(task_cwd, "preview", str(template_file), "--json")
    assert previewed.returncode == 0, previewed.stderr
    template_preview = json.loads(previewed.stdout)
    assert template_preview["valid"] and not template_preview["complete"]
    assert template_preview["blockers"] and template_preview["execution"] == "not started"
    inline = subprocess.run(
        [sys.executable, "-I", "-m", "inferrsi", "task", "preview", "--stdin",
         "--base-dir", task_files, "--json"],
        input=template_file.read_bytes(), capture_output=True, check=False, cwd=task_cwd,
    )
    assert inline.returncode == 0, inline.stderr
    assert json.loads(inline.stdout) == dict(template_preview, task_file=None)
    discovered = subprocess.run(
        [sys.executable, "-I", "-m", "inferrsi", "plugin", "capabilities", "--json"],
        capture_output=True, check=False, cwd=task_cwd,
    )
    assert discovered.returncode == 0, discovered.stderr
    capabilities = json.loads(discovered.stdout)
    assert capabilities["protocol_major"] == 1 and capabilities["content_sha256"] is None
    preview_operation, = capabilities["operations"]
    assert preview_operation["id"] == "task.preview" and preview_operation["available"]
    if complete_fixture is not None:
        task_file = Path(task_files) / "complete.yaml"
        shutil.copyfile(complete_fixture, task_file)
        checked = task_cli(task_cwd, "validate", str(task_file), "--json")
        assert checked.returncode == 0, checked.stderr
        previewed = task_cli(task_cwd, "preview", str(task_file), "--json",
                             "--repetitions", "7")
        assert previewed.returncode == 0, previewed.stderr
        complete_preview = json.loads(previewed.stdout)
        assert complete_preview["valid"] and complete_preview["complete"], complete_preview
        effective = complete_preview["task"]
        assert effective["environment"]["backend"] == "cuda"
        assert effective["environment"]["repetitions"] == 7
        assert complete_preview["sources"]["environment.repetitions"] == "cli"
        assert effective["acceptance"]["min_improvement_pct"] == 2.5
        assert effective["optimization"]["repository"] == os.path.join(
            os.path.abspath(task_files), "repo")
        conflict = task_cli(task_cwd, "preview", str(task_file), "--json",
                            "--min-improvement-pct", "5")
        assert conflict.returncode == 1, conflict.stderr
        assert [error["field"] for error in json.loads(conflict.stdout)["errors"]] == [
            "acceptance.min_improvement_pct"
        ]
        assert sorted(path.name for path in Path(task_files).iterdir()) == [
            "complete.yaml", "template.yaml",
        ]
    assert list(Path(task_cwd).iterdir()) == []
