"""CPU exercises of the registered iHC calibration and qualification entry points."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from types import SimpleNamespace

import pytest
import run_ascend_triton as runner
from test_ascend_triton import CANDIDATE, PARENT, FakeTriton, _profile

from inferrsi.box.protocol import BoxError, Identity, source_hash
from inferrsi.box.repos.vllm_ascend import triton_profile
from inferrsi.box.repos.vllm_ascend.aclgraph_hot_qualification import MISSING_RANK
from inferrsi.box.repos.vllm_ascend.group_profile import DISTRIBUTIONS, GroupProfile
from inferrsi.box.repos.vllm_ascend.triton_profile import IHC_IMAGE, IHC_PROMPT, TritonReference


@pytest.mark.parametrize(
    "label,allowed",
    [("Ascend950DT", True), ("Ascend950DT_9574", True), ("Ascend950DT_9581", False)],
)
def test_calibration_checks_the_selected_npus_enrolled_label(label, allowed):
    calls = []
    torch = SimpleNamespace(
        device=str,
        empty=lambda count, *, device: calls.append(("allocate", device, count)),
        npu=SimpleNamespace(
            set_device=lambda device: calls.append(("select", device)),
            get_device_name=lambda device: label if device == "npu:1" else None,
        ),
    )
    if allowed:
        assert runner.calibration_device(torch, 1) == ("npu:1", label)
    else:
        with pytest.raises(ValueError, match="enrolled Ascend950DT"):
            runner.calibration_device(torch, 1)
    assert calls == [("select", "npu:1"), ("allocate", "npu:1", 1)]


def test_preflight_uses_registered_ast_and_distinct_native_cache_receipts(tmp_path):
    assert runner.marker_candidate(PARENT, 17) == CANDIDATE
    runtime = FakeTriton()
    _, parent = runtime.clone(tmp_path / "parent.py", PARENT, "parent")
    _, candidate = runtime.clone(tmp_path / "candidate.py", CANDIDATE, "candidate")
    for jit, name, marked in ((parent, "parent", False), (candidate, "candidate", True)):
        assert runner.measured_binaries(
            runtime, jit, (1, 12), tmp_path / name, candidate=marked
        ) == [asdict(runtime.expected(marked))]
    assert runtime.compiles == 2 and runtime.released == []


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    profile = _profile(FakeTriton())
    source = runner.parent_path(tmp_path)
    source.parent.mkdir(parents=True)
    source.write_bytes(PARENT.encode())
    monkeypatch.setattr(triton_profile, "IHC_SOURCE", source_hash(PARENT))
    monkeypatch.setattr(GroupProfile, "expected_sources", lambda self: {"mode": self.triton.mode})
    triton = asdict(profile)
    del triton["references"], triton["mode"]
    triton["token_counts"] = [1, 12]
    versions = dict.fromkeys(DISTRIBUTIONS, "fixed")
    versions["torch-npu"] = profile.runtime.torch_npu
    plan = {
        "schema_version": 1,
        "lease_id": "lease",
        "attestation_sha256": "0" * 64,
        "versions": versions,
        "engine_options": {"max_num_batched_tokens": 128},
        "sources": {mode: {"mode": mode} for mode in runner.MODES},
        "triton": triton,
        "cycles": 2,
        "prompt": IHC_PROMPT,
    }
    inputs = {
        "image_id": "sha256:" + "2" * 64,
        "oci_manifest": ["example.org/attested@sha256:" + IHC_IMAGE],
        "model_revision": "sha256:" + profile.model_sha256,
    }
    args = SimpleNamespace(
        model=tmp_path, vllm_root=tmp_path, ascend_root=tmp_path, timeout=5, output=tmp_path
    )
    path = tmp_path / "plan.json"
    raw = json.dumps(plan).encode()
    path.write_bytes(raw)
    return args, runner.load_plan(path, sha256(raw).hexdigest()), inputs


@pytest.mark.parametrize("failure", [None, "image", "model", "source", "candidate"])
def test_plan_binds_native_artifacts_and_each_mode_to_owned_inputs(frozen, failure):
    args, plan, inputs = frozen
    candidate = CANDIDATE
    if failure == "image":
        inputs["oci_manifest"] = []
    elif failure == "model":
        inputs["model_revision"] = "sha256:" + "1" * 64
    elif failure == "source":
        plan["sources"]["aclgraph"] = {}
    elif failure == "candidate":
        candidate = CANDIDATE.replace("marker, 17", "marker, 18")
    if failure:
        with pytest.raises(
            BoxError if failure == "candidate" else ValueError,
            match={
                "image": "attested image and model",
                "model": "attested image and model",
                "source": "source pins differ",
                "candidate": "no registered artifact",
            }[failure],
        ):
            runner.group_profiles(args, plan, inputs, candidate)
    else:
        profiles = runner.group_profiles(args, plan, inputs, candidate)
        assert tuple(profiles) == runner.MODES
        assert all(
            profile.tensor_parallel_size == 8
            and profile.expert_parallel
            and not profile.triton.references
            for profile in profiles.values()
        )


def test_ihc_opt_in_enrolls_aclgraph_resource_sampling_only(frozen):
    args, plan, inputs = frozen
    profiles = runner.group_profiles(args, plan, inputs, CANDIDATE)
    graph = Identity("owned", "lease", "ascend-hy4-ihc-aclgraph", 0, "initial")
    sampling = runner.HotQualification(runner.RESOURCES, "lease", "0" * 64)
    sampling.validate(profiles["aclgraph"], graph)
    with pytest.raises(BoxError, match="unregistered"):
        sampling.validate(profiles["eager"], replace(graph, participant="ascend-hy4-ihc-eager"))
    fault = replace(sampling, arm=MISSING_RANK)
    with pytest.raises(BoxError, match="unregistered"):
        fault.validate(profiles["aclgraph"], graph)


class Lab:
    """Fake the process owner while exercising the runner's serial contract."""

    def __init__(self, profile, arm, source, serial, failure):
        self.profile, self.arm, self.serial = profile, arm, serial
        self.failure = failure
        self.identity = Identity(
            f"{serial:032x}", "lease", f"ascend-hy4-ihc-{profile.triton.mode}", 0, f"{serial:032x}"
        )
        self.owner = serial + 10
        self.startup = {"process_group_id": self.owner}
        self.cleanup_proof = None
        self.active = profile.triton.cold_artifact(source)
        self.parent_id = f"{serial + 10:032x}"
        self.active_id = self.parent_id
        self.last = None

    def box(self, *, timeout):
        return self

    def cleanup(self, deadline):
        empty = self.failure != "cleanup"
        self.cleanup_proof = {"process_group_id": self.owner, "domain_empty": empty}
        return empty

    def close(self):
        return self.cleanup(None)

    def source(self, target):
        return {"code": "ok", "details": {"source_hash": self.active.source_sha256}}

    def check(self, workload, request):
        assert workload == "generate" and request == {"prompt": IHC_PROMPT}
        graph = self.profile.aclgraph
        participants = {"core": {}}
        for rank, key in enumerate(runner.RANKS):
            row = {
                "triton": {
                    "generation_id": self.active_id,
                    "source_sha256": self.active.source_sha256,
                    "marker": self.active.marker,
                }
            }
            if graph:
                epoch = self.identity.generation + 1
                pool = [rank, 1 if self.failure == "pool" else epoch]
                row.update(
                    graph={
                        "bucket": [1, 1],
                        "mode": "FULL",
                        "pool": pool,
                        "graph_id": f"{epoch:032x}",
                        "generation": epoch,
                        "capture_visits": 1,
                        "capture_candidate_launches": 0,
                        "candidate": None,
                    },
                    resources={"device_index": rank},
                )
            participants[key] = row
        if self.failure == "rank" and self.arm == "candidate":
            del participants["worker-7"]
        changed = self.failure == "output" and self.arm == "candidate"
        self.last = {
            "code": "ok",
            "identity": asdict(self.identity),
            "details": {
                "participants": participants,
                "output": {
                    "text": "changed" if changed else "same",
                    "token_ids": [1, 2] if graph else [1, 2, 3, 4],
                },
            },
        }
        return self.last

    def accept_evidence(self, receipt):
        return receipt["identity"] == asdict(self.identity)

    def cold_reference(self, *, timeout):
        result = self.check("generate", {"prompt": IHC_PROMPT})
        assert self.close() or self.failure == "cleanup"
        return TritonReference(
            self.identity.instance_id,
            self.profile.triton.reference_key(self.active),
            runner.output_hash(result["details"]["output"]),
        ), result

    def install(self, patch):
        part = patch.parts[0]
        assert part.role == "worker" and part.patch.source == CANDIDATE
        self.active = self.profile.triton.artifact_for(part.patch)
        self.active_id = f"{self.serial + 100 + self.identity.generation:032x}"
        return self.transition()

    def uninstall(self, patch_id):
        self.active = self.profile.triton.parent
        self.active_id = self.parent_id
        return self.transition()

    def transition(self):
        before = self.last["details"]["participants"]
        epoch = self.identity.generation + 1
        self.identity = replace(
            self.identity, generation=epoch, activation_id=f"{self.serial + 32 + epoch:032x}"
        )
        current = self.check("generate", {"prompt": IHC_PROMPT})
        name = "aclgraph_probe" if self.profile.aclgraph else "triton_probe"
        applied = {}
        for key, probe in runner.receipt_rows(current).items():
            if self.profile.aclgraph:
                probe = {
                    **probe,
                    "release": {
                        "retired_graph": before[key]["graph"],
                        "remaining_graphs": 0,
                        "reserved_pool": probe["graph"]["pool"],
                        "resources": probe["resources"],
                    },
                }
            applied[key] = {"details": {name: probe}}
        return {"code": "ok", "identity": asdict(self.identity), "details": {"apply": applied}}


@pytest.mark.parametrize("failure", [None, "rank", "cleanup", "output", "pool"])
def test_runner_owns_cold_references_and_repeated_hot_restoration(frozen, monkeypatch, failure):
    args, plan, inputs = frozen
    profiles = runner.group_profiles(args, plan, inputs, CANDIDATE)
    launches = []

    def owned(_args, _plan, profile, arm, *, cold=False, source=None):
        assert all(lab.cleanup_proof["domain_empty"] for lab in launches)
        assert cold == (arm != "hot")
        if cold:
            assert profile.triton.references == ()
        else:
            assert len(profile.triton.references) == 2
        lab = Lab(profile, arm, source, len(launches) + 1, failure)
        launches.append(lab)
        return lab

    monkeypatch.setattr(runner, "owned_lab", owned)
    evidence = {"modes": {}}
    if failure:
        with pytest.raises(
            ValueError,
            match={
                "rank": "all eight ranks",
                "cleanup": "cleanup",
                "output": "changed the fixed",
                "pool": "fresh graph replay",
            }[failure],
        ):
            runner.run_qualification(args, plan, profiles, CANDIDATE, evidence)
        checked_mode = "aclgraph" if failure == "pool" else "eager"
        assert evidence["modes"][checked_mode]["status"] == "failed"
    else:
        runner.run_qualification(args, plan, profiles, CANDIDATE, evidence)
        assert [lab.arm for lab in launches] == ["parent", "candidate", "hot"] * 2
        for mode_record in evidence["modes"].values():
            assert mode_record["status"] == "completed"
            assert len(mode_record["hot"]["mutations"]) == 4
            assert all(
                row["cleanup"]["domain_empty"]
                for key, row in mode_record.items()
                if key != "status"
            )
