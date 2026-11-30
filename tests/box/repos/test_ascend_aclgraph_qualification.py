"""Qualification startup, paired outputs and eager routing at controlled native boundaries."""

import asyncio
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import pytest
import run_ascend_aclgraph as runner
from ascend_eager_attestation import (
    load_inputs,
    model_content_identity,
    owner_proof,
    verify_model,
    verify_mounted_inputs,
)
from run_ascend_aclgraph import _compare, group_profile, manifest
from test_ascend_aclgraph import Collector, SimulatedNPU, Worker, files, graph_api

from inferrsi.box.group_protocol import GroupCommand
from inferrsi.box.protocol import BoxError, Identity, encode, source_hash
from inferrsi.box.repos.vllm_ascend import aclgraph_hot_qualification as hot_qualification
from inferrsi.box.repos.vllm_ascend import aclgraph_qualification as qualification
from inferrsi.box.repos.vllm_ascend.aclgraph import _install_startup_capture
from inferrsi.box.repos.vllm_ascend.aclgraph_profile import (
    CANDIDATES,
    MOE_MODULE,
    MOE_WITNESS,
    candidate_source,
)
from inferrsi.box.repos.vllm_ascend.aclgraph_qualification import (
    ABI,
    PROMPT,
    ColdGraph,
    ColdGraphOwner,
    check_cold,
)
from inferrsi.box.repos.vllm_ascend.group_witness import external_id


class Engine:
    def __init__(self, owners, workers, identity):
        self.owners, self.workers, self.identity = owners, workers, identity
        self.duplicate = False
        self.forged_pid = False
        self.generated = False

    async def collective_rpc(self, method, timeout, args):
        assert timeout > 0
        if method.endswith("_inventory"):
            rows = [
                {
                    **owner.inventory(),
                    "rank": rank,
                    "device": f"npu:{rank}",
                    "process": 500 if self.forged_pid else 501 + rank,
                    "identity": asdict(self.identity),
                }
                for rank, owner in enumerate(self.owners)
            ]
            return [rows[0], *rows[:-1]] if self.duplicate else rows
        command = GroupCommand.parse(args[0])
        if method.endswith("_arm"):
            return [{"rank": rank, **owner.arm(command)} for rank, owner in enumerate(self.owners)]
        assert method.endswith("_finish")
        return [
            {"rank": rank, **owner.finish(command, args[1])}
            for rank, owner in enumerate(self.owners)
        ]

    async def add_request(self, issued, prompt, _params):
        assert prompt == PROMPT
        assert not self.generated
        self.generated = True
        request_id = issued + "-a0b1c2d3"
        for worker in self.workers:
            for prefill in (True, False):
                step = SimpleNamespace(
                    num_scheduled_tokens={request_id: 2 if prefill else 1},
                    prefill=prefill,
                )
                worker.model_runner.execute_model(step)
        return Collector(issued, request_id, [8, 9])


def setup_cold(tmp_path, variant, *, eager=False, bad_digest=False, rank_count=8):
    layer, module = files(tmp_path)
    npu = SimulatedNPU()
    identity = Identity(uuid4().hex, "lease", ABI, 0, uuid4().hex)
    root = str(tmp_path)
    profile = SimpleNamespace(ascend_root=root, vllm_root=root)
    parent = Path(module.__file__).read_text(encoding="utf-8")
    source = parent if variant == "parent" else candidate_source(parent, variant)
    selection = ColdGraph(
        variant,
        {MOE_MODULE: source_hash(parent)},
        "0" * 64 if bad_digest else source_hash(source),
        eager,
    )
    selected, workers, trace = [], [], []
    for rank in range(rank_count):
        worker = Worker(npu, layer(), rank, trace)
        owner = ColdGraphOwner(identity, profile, selection, module)
        _install_startup_capture(worker, graph_api(worker, npu, layer), select=owner.select)
        selected.append(owner)
        workers.append(worker)
    return identity, selection, selected, workers, trace


@pytest.mark.parametrize("variant", ["parent", "clone", "contiguous_clone"])
def test_candidate_is_bound_before_native_startup_and_replays_on_all_ranks(
    tmp_path, monkeypatch, variant
):
    identity, selection, owners, workers, trace = setup_cold(tmp_path, variant)
    for worker in workers:
        worker.model_runner.capture_model()
    names = [name for event, _, name in trace if event == "capture"]
    assert len(names) == len(workers) == 8
    assert all(("<locals>.forward" in name) is (variant != "parent") for name in names)
    monkeypatch.setattr(
        qualification,
        "os",
        SimpleNamespace(getpid=lambda: 500, getpgrp=lambda: 500, getpgid=lambda pid: 500),
    )
    result = asyncio.run(
        check_cold(Engine(owners, workers, identity), None, identity, selection, monotonic() + 5)
    )
    assert result["output"]["token_ids"] == [8, 9]
    assert len({item["process"] for item in result["startup"]}) == 8
    assert all(row["graph"]["generation"] == 1 for row in result["startup"])
    assert all(
        row["graph"]["candidate_marker"] == CANDIDATES.get(variant, 0) for row in result["ranks"]
    )
    assert all(row["graph"]["native_replays"] == 1 for row in result["ranks"])
    assert not any(event == "release" for event, _, _ in trace)


def test_wrong_registration_hash_fails_without_a_capture(tmp_path):
    _, _, owners, workers, trace = setup_cold(tmp_path, "clone", bad_digest=True, rank_count=1)
    with pytest.raises(BoxError, match="candidate differs from the source pin"):
        workers[0].model_runner.capture_model()
    assert owners[0].bound is None and trace == []


@pytest.mark.parametrize("failure", ["duplicate", "forged_pid"])
def test_incomplete_or_foreign_startup_never_issues_request(tmp_path, monkeypatch, failure):
    identity, selection, owners, workers, _ = setup_cold(tmp_path, "parent")
    for worker in workers:
        worker.model_runner.capture_model()
    monkeypatch.setattr(
        qualification,
        "os",
        SimpleNamespace(getpid=lambda: 500, getpgrp=lambda: 500, getpgid=lambda pid: 500),
    )
    engine = Engine(owners, workers, identity)
    setattr(engine, failure, True)
    with pytest.raises(BoxError, match="duplicate|owned rank"):
        asyncio.run(check_cold(engine, None, identity, selection, monotonic() + 5))
    assert engine.generated is False


def test_eager_control_reaches_real_dispatch_and_unchanged_rejector(tmp_path, monkeypatch):
    identity, selection, owners, workers, _ = setup_cold(tmp_path, "clone", eager=True)
    for worker in workers:
        worker.model_runner.capture_model()
    monkeypatch.setattr(
        qualification,
        "os",
        SimpleNamespace(getpid=lambda: 500, getpgrp=lambda: 500, getpgid=lambda pid: 500),
    )
    reply = asyncio.run(
        check_cold(Engine(owners, workers, identity), None, identity, selection, monotonic() + 5)
    )
    assert reply["output"]["token_ids"] == [8, 9]
    assert all(
        row["rejected"] == "in_doubt"
        and row["graph"]
        == {
            "forced": True,
            "decode_steps": 1,
            "eager_decode_forwards": 1,
            "native_replays": 0,
            "device_marker": 0,
            "candidate_marker": 0,
            "candidate_python_launches": 1,
        }
        for row in reply["ranks"]
    )
    assert all(owner.finished for owner in owners)


def test_read_only_owner_rejects_wrong_artifact_or_request(tmp_path):
    identity, _, owners, workers, _ = setup_cold(tmp_path, "clone", rank_count=1)
    worker, owner = workers[0], owners[0]
    worker.model_runner.capture_model()
    arm = GroupCommand(
        "check",
        "request",
        "transaction",
        monotonic() + 5,
        identity,
        identity.activation_id,
        "arm",
        {"workload": "generate", "input": {"prompt": PROMPT}},
    )
    with pytest.raises(BoxError, match="read-only"):
        owner.arm(replace(arm, operation="install"))
    assert owner.arm(arm)["external_id"] == external_id(arm)
    with pytest.raises(BoxError, match="single request"):
        owner.arm(arm)


def test_comparison_rejects_equal_output_from_a_different_binding():
    output = {"token_ids": [1, 2], "text": "result"}
    ranks = [
        {
            "rank": rank,
            "graph": {"candidate": "clone"},
            "binding": {"code_hash": "reference"},
            "source_hash": "selection",
        }
        for rank in range(8)
    ]
    control = {"output": output, "startup": ranks}
    plan = {"candidate_sha256": {"clone": "selection"}}
    observed = {
        "output": output,
        "participants": {
            f"worker-{rank}": {
                "graph": {"candidate": "clone"},
                "witnesses": {MOE_WITNESS: {"code_hash": "reference"}},
            }
            for rank in range(8)
        },
    }
    _compare(observed, control, plan, "clone")
    ranks[0]["binding"]["code_hash"] = "different"
    with pytest.raises(RuntimeError, match="binding differs"):
        _compare(observed, control, plan, "clone")


def test_plan_requires_frozen_workload_and_pinned_registrations(tmp_path, monkeypatch):
    layer, module = files(tmp_path)
    del layer
    path = tmp_path / "plan.json"
    parent = Path(module.__file__).read_text(encoding="utf-8")
    plan = {
        "schema_version": 1,
        "attestation_sha256": "a" * 64,
        "prompt": PROMPT,
        "lease_id": "lease",
        "versions": {name: "fixed" for name in ("vllm", "vllm-ascend", "torch", "torch-npu")},
        "engine_options": {},
        "sources": {MOE_MODULE: source_hash(parent)},
        "candidate_sha256": {
            variant: source_hash(
                parent if variant == "parent" else candidate_source(parent, variant)
            )
            for variant in ("parent", *CANDIDATES)
        },
    }
    raw = json.dumps(plan).encode()
    path.write_bytes(raw)
    with pytest.raises(RuntimeError, match="manifest does not match"):
        manifest(path, "0" * 64)
    verified = manifest(path, sha256(raw).hexdigest())
    args = SimpleNamespace(model=tmp_path, vllm_root=tmp_path, ascend_root=tmp_path)
    monkeypatch.setattr(
        qualification.GroupProfile, "expected_sources", lambda self: plan["sources"]
    )
    assert group_profile(verified, args).tensor_parallel_size == 8
    verified["candidate_sha256"]["clone"] = "0" * 64
    with pytest.raises(RuntimeError, match="registration pins differ"):
        group_profile(verified, args)

    plan["resources"] = {
        "cycles": 3,
        "max_restored_growth_bytes": dict.fromkeys(runner.MEMORY_GROWTH, 1024),
    }
    raw = json.dumps(plan).encode()
    path.write_bytes(raw)
    assert manifest(path, sha256(raw).hexdigest())["resources"] == plan["resources"]
    plan["resources"]["cycles"] = True
    raw = json.dumps(plan).encode()
    path.write_bytes(raw)
    with pytest.raises(RuntimeError, match="two complete cycles"):
        manifest(path, sha256(raw).hexdigest())


def test_sharded_bytes_and_model_index_are_both_attested(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    named_shard = "model-00001-of-00001.safetensors"
    items = {
        "config.json": b"config",
        "tokenizer.json": b"tokenizer",
        "tokenizer_config.json": b"tokenizer-config",
        "model.safetensors.index.json": json.dumps(
            {"weight_map": {"weight": named_shard}}
        ).encode(),
        named_shard: b"shard",
    }
    for key, value in items.items():
        (model / key).write_bytes(value)
    file_map = {
        key: {"size": len(value), "sha256": sha256(value).hexdigest()}
        for key, value in items.items()
    }
    content_id = model_content_identity(file_map)
    canonical = json.dumps(file_map, sort_keys=True, separators=(",", ":")).encode("ascii")
    assert content_id == "sha256:" + sha256(canonical).hexdigest()
    assert model_content_identity(dict(reversed(list(file_map.items())))) == content_id
    attestation = {
        "image_id": "sha256:" + "a" * 64,
        "oci_manifest": ["registry.example.com/image@sha256:" + "b" * 64],
        "model_revision": content_id,
        "files": file_map,
    }
    path = tmp_path / "input.json"

    def save_revision(revision):
        raw = json.dumps({**attestation, "model_revision": revision}).encode()
        path.write_bytes(raw)
        return sha256(raw).hexdigest()

    with pytest.raises(ValueError, match="content identity differs"):
        load_inputs(path, save_revision("sha256:" + "0" * 64), sharded=True)
    with pytest.raises(ValueError, match="immutable image ID"):
        load_inputs(path, save_revision("a" * 40), sharded=True)
    pin = save_revision(content_id)
    result = load_inputs(path, pin, sharded=True)
    assert result["model_revision"] == content_id
    verify_model(model, result["files"], sharded=True)
    with pytest.raises(ValueError, match="immutable image ID"):
        load_inputs(path, pin)

    container = {
        "Id": "c" * 64,
        "Image": attestation["image_id"],
        "Config": {"Hostname": "c" * 12},
        "State": {"Status": "created"},
        "Mounts": [{"Destination": str(model), "Source": str(model), "Type": "bind", "RW": False}],
    }
    image = {"Id": attestation["image_id"], "RepoDigests": attestation["oci_manifest"]}
    proof = owner_proof(result, container, image, str(model), sharded=True)
    proof_path = tmp_path / "owner.json"
    proof_path.write_text(json.dumps(proof))
    monkeypatch.setattr("socket.gethostname", lambda: "c" * 12)
    assert (
        verify_mounted_inputs(result, proof_path, model, sharded=True)["container_id"] == "c" * 64
    )

    index = "model.safetensors.index.json"
    changed = json.dumps({"weight_map": {"weight": "unlisted.safetensors"}}).encode()
    (model / index).write_bytes(changed)
    result["files"][index] = {"size": len(changed), "sha256": sha256(changed).hexdigest()}
    verify_model(model, result["files"])
    with pytest.raises(ValueError, match="unpinned shard"):
        owner_proof(result, container, image, str(model), sharded=True)
    with pytest.raises(ValueError, match="unpinned shard"):
        verify_mounted_inputs(result, proof_path, model, sharded=True)


def test_qualification_boot_is_owned_and_leaves_group_plugin_disabled(tmp_path, monkeypatch):
    identity, selection, _, _, _ = setup_cold(tmp_path, "clone", rank_count=1)
    profile = qualification.GroupProfile(
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
        {name: "fixed" for name in ("vllm", "vllm-ascend", "torch", "torch-npu")},
        "Ascend950DT",
        8,
        True,
        {},
        aclgraph=True,
    )
    environment = {
        qualification.OPT_IN: identity.instance_id,
        qualification.GRAPH_OPT_IN: identity.instance_id,
    }
    process = SimpleNamespace(
        environ=environment,
        getpid=lambda: 123,
        getpgrp=lambda: 123,
    )
    monkeypatch.setattr(qualification, "os", process)
    monkeypatch.setattr(
        qualification.GroupProfile, "expected_sources", lambda self: selection.sources
    )
    monkeypatch.setattr(qualification.GroupProfile, "check_imports", lambda self: None)

    extension = qualification.configure_launch(profile, identity, selection)
    assert extension.endswith(".QualificationWorker")
    assert qualification.OPT_IN not in environment and qualification.GRAPH_OPT_IN not in environment
    with pytest.raises(BoxError, match="outside its owned launch"):
        qualification._boot()
    process.getpid = lambda: 124
    assert qualification._boot() == (identity, profile, selection)
    process.getpgrp = lambda: 999
    with pytest.raises(BoxError, match="outside its owned launch"):
        qualification._boot()


def test_hot_qualification_opt_in_requires_its_process_owner_and_bound_model(tmp_path, monkeypatch):
    trace = tmp_path / "fault"
    trace.mkdir(mode=0o700)
    identity = Identity("owned", "lease", "ascend-hy4-aclgraph", 0, "activated")
    selection = hot_qualification.HotQualification(
        hot_qualification.MISSING_RANK, "lease", "a" * 64, "operation", str(trace)
    )
    environment = {}
    process = SimpleNamespace(
        environ=environment,
        getppid=lambda: 100,
        getpid=lambda: 123,
        getpgrp=lambda: 123,
        getuid=lambda: trace.stat().st_uid,
    )
    monkeypatch.setattr(hot_qualification, "os", process)
    profile = SimpleNamespace(
        aclgraph=True,
        triton=None,
        tensor_parallel_size=8,
        expert_parallel=True,
        engine_options={},
        model="/model",
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="/model",
            tokenizer="/model",
            hf_config_path=None,
            trust_remote_code=False,
        )
    )
    assert hot_qualification.read_hot_qualification(profile, identity, config) is None
    data = {"schema_version": 1, "parent": 101, "selection": asdict(selection)}
    environment[hot_qualification.HOT_LAUNCH] = encode(data).decode("ascii")
    with pytest.raises(BoxError, match="its own process domain"):
        hot_qualification.configure_hot_qualification(profile, identity, independent=False)
    data["parent"] = 100
    environment[hot_qualification.HOT_LAUNCH] = encode(data).decode("ascii")
    hot_qualification.configure_hot_qualification(profile, identity, independent=False)
    assert hot_qualification.HOT_LAUNCH not in environment
    with pytest.raises(BoxError, match="outside its owned process"):
        hot_qualification.read_hot_qualification(profile, identity, config)
    process.getpid = lambda: 124
    assert hot_qualification.read_hot_qualification(profile, identity, config) == selection
    with pytest.raises(BoxError, match="outside its owned process"):
        hot_qualification.read_hot_qualification(
            profile, replace(identity, instance_id="foreign"), config
        )
    config.model_config.tokenizer = "/other/tokenizer"
    with pytest.raises(BoxError, match="attested mount"):
        hot_qualification.read_hot_qualification(profile, identity, config)


@pytest.mark.parametrize("domain_empty", [True, False])
def test_cold_arm_requires_executor_cleanup(tmp_path, monkeypatch, domain_empty):
    args = SimpleNamespace(
        output=tmp_path,
        plan=tmp_path / "plan.json",
        plan_sha256="a" * 64,
        model=tmp_path / "model",
        vllm_root=tmp_path / "vllm",
        ascend_root=tmp_path / "ascend",
        timeout=5,
    )
    plan = {"lease_id": "fixed-lease"}
    evidence = {"arms": {}, "cleanup": {}}
    events = []

    @contextmanager
    def supervise(argv, cwd, environment, directory, owner):
        assert cwd == tmp_path and directory == tmp_path / "owner-clone"
        assert owner["arm"] == "clone"
        assert json.loads(environment[runner._CHILD])[1:] == [args.plan_sha256, "clone"]
        receipt = {"pid": 999, "process_group_id": 999, "returncode": 0, "domain_empty": None}

        def wait(timeout):
            events.append("wait")
            assert timeout == 5
            Path(argv[argv.index("--output") + 1]).write_text(
                json.dumps(
                    {
                        "pid": 999,
                        "arm": "clone",
                        "plan_sha256": args.plan_sha256,
                        "result": {"identity": {"lease_id": "fixed-lease"}},
                    }
                )
            )
            return 0

        try:
            yield SimpleNamespace(pid=999, wait=wait), receipt
        finally:
            events.append("cleanup")
            receipt["domain_empty"] = domain_empty

    monkeypatch.setattr(runner, "supervised_service", supervise)
    if domain_empty:
        runner.run_cold(plan, args, "clone", evidence)
    else:
        with pytest.raises(RuntimeError, match="process cleanup is unproven"):
            runner.run_cold(plan, args, "clone", evidence)
    assert events == ["wait", "cleanup"]
    assert evidence["cleanup"]["clone"]["domain_empty"] is domain_empty


@pytest.mark.parametrize(
    "key,value",
    [
        ("tokenizer", "/other/tokenizer"),
        ("hf_config_path", "/other/config.json"),
        ("revision", "elsewhere"),
        ("tokenizer_revision", "elsewhere"),
        ("code_revision", "elsewhere"),
        ("trust_remote_code", True),
        ("model_weights", "/other/weights"),
        ("hf_overrides", {"auto_map": {"AutoConfig": "other.Config"}}),
        ("load_format", "custom"),
        ("engram_config", {"weights": "/other/weights"}),
    ],
)
def test_qualification_refuses_unattested_input_overrides(key, value):
    with pytest.raises(BoxError, match="unsupported.*overrides"):
        qualification.validate_qualification_options({key: value})


def test_qualification_retains_native_local_resolution(monkeypatch):
    monkeypatch.delenv("VLLM_MODEL_REDIRECT_PATH", raising=False)
    qualification.validate_qualification_options(
        {
            "max_model_len": 2048,
            "max_num_batched_tokens": 512,
            "kv_cache_dtype": "fp8",
            "kv_cache_memory_bytes": 2 * 1024**3,
            "async_scheduling": True,
            "engram_config": {"cpu_offload": True, "dp_shared_memory": False},
        }
    )
    config = SimpleNamespace(
        model="/model",
        tokenizer="/model",
        hf_config_path=None,
        trust_remote_code=False,
    )
    qualification._verify_model_inputs("/model", config)
    config.tokenizer = "/other/tokenizer"
    with pytest.raises(BoxError, match="attested mount"):
        qualification._verify_model_inputs("/model", config)
    monkeypatch.setenv("VLLM_MODEL_REDIRECT_PATH", "/other/redirect")
    with pytest.raises(BoxError, match="unsupported local model overrides"):
        qualification.validate_qualification_options({})


def test_runner_records_only_named_coverage(tmp_path, monkeypatch):
    args = SimpleNamespace(
        output=tmp_path / "output",
        model=tmp_path,
        plan_sha256="a" * 64,
        input_attestation=tmp_path,
        owner_proof=tmp_path,
    )
    plan = {"attestation_sha256": "b" * 64, "lease_id": "fixed-lease"}
    monkeypatch.setattr(runner, "load_inputs", lambda *_, **kw: {"sharded": kw["sharded"]})
    monkeypatch.setattr(
        runner, "verify_mounted_inputs", lambda *_, **kw: {"sharded": kw["sharded"]}
    )

    def run_cold(_plan, _args, arm, evidence):
        evidence["arms"][arm] = {
            "identity": {"instance_id": arm},
            "output": {"token_ids": [1, 2], "text": "same"},
        }

    monkeypatch.setattr(runner, "run_cold", run_cold)
    monkeypatch.setattr(runner, "run_hot", lambda *_: None)
    runner.run(args, plan, object())
    result = json.loads((args.output / "evidence.json").read_bytes())
    assert "completed" not in result
    assert result["coverage"] == {
        runner.SLICE: "completed",
        "missing_rank_fault": "pending",
        "candidate_create_fault": "pending",
        "undo_create_fault": "pending",
        "repeated_memory_pool_bucket_sampling": "pending",
    }

    args.output = tmp_path / "full"
    plan["resources"] = {"cycles": 2}
    visits = []
    monkeypatch.setattr(runner, "run_fault", lambda *parts: visits.append(parts[-1]))

    def run_resources(*_):
        visits.append(runner.RESOURCES)
        raise RuntimeError("resource evidence rejected")

    monkeypatch.setattr(runner, "run_resources", run_resources)
    with pytest.raises(RuntimeError, match="resource evidence rejected"):
        runner.run(args, plan, object())
    result = json.loads((args.output / "evidence.json").read_bytes())
    assert visits == [*runner.FAULTS, runner.RESOURCES]
    assert result["coverage"] == {
        runner.SLICE: "completed",
        **dict.fromkeys(runner.FAULTS, "completed"),
        runner.RESOURCES: "failed",
    }
