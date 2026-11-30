"""CPU proof tests for the pinned image request, forwards, and reset isolation."""

import asyncio
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from functools import wraps
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from ascend_config_cpu import CpuConfigLab
from run_ascend_encoder_qualification import qualify, read_plan, withhold_rank_apply
from test_ascend_config import Scheduler, reset_core, reset_executor, reset_worker

from inferrsi.box.group_protocol import GROUP_SCHEMA_VERSION, GroupCommand
from inferrsi.box.kernel.swap import ManagedModule
from inferrsi.box.protocol import BoxError, Identity, decode, source_hash
from inferrsi.box.repos.vllm_ascend import ConfigProfile, group_runtime
from inferrsi.box.repos.vllm_ascend.config_group import ConfigEndpoint
from inferrsi.box.repos.vllm_ascend.config_state import NativeMethods
from inferrsi.box.repos.vllm_ascend.encoder_qualification import (
    OUTPUT_TOKENS,
    WORKLOAD,
    EncoderQualification,
    EncoderWitness,
    encoder_request,
)
from inferrsi.box.repos.vllm_ascend.group_profile import DISTRIBUTIONS, GroupProfile
from inferrsi.box.repos.vllm_ascend.group_runtime import Frontend

PROFILE = ConfigProfile(8, 3, 16)
FEATURE = SimpleNamespace(modality="image", identifier="request-image-feature")
SOURCE = Path(__file__).resolve()


class ImageScheduler(Scheduler):
    def schedule(self, inputs):
        for request_id in inputs:
            cache = self.encoder_cache_manager
            cache.cached[FEATURE.identifier] = set()
            cache.freeable[FEATURE.identifier] = 4
            cache.num_free_slots -= 4
            self.requests[request_id] = SimpleNamespace(mm_features=[FEATURE])
        return SimpleNamespace(scheduled_encoder_inputs=inputs)


class Tensor:
    shape = (4, 32)

    def __init__(self, device):
        self.device = device

    def numel(self):
        return self.shape[0] * self.shape[1]


def decorated(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        return function(*args, **kwargs)

    return wrapper


class EncoderRunner:
    cudagraph_manager = None
    inputs_embeds = object()

    def __init__(self, cache, device):
        self.encoder_cache = cache
        self.device = device

    def prepare_mm_inputs(self, scheduled_encoder_inputs):
        if scheduled_encoder_inputs:
            return [FEATURE.identifier], [("image", object())]
        return [], []

    @decorated
    def execute_mm_encoder(self, mm_kwargs):
        return [Tensor(self.device)]


class Sampler:
    def sample(self, internal_id):
        return internal_id


class ImagePixels:
    def copy(self):
        return ImagePixels()

    def tobytes(self):
        return b"fixed synthetic pixels"


class ImageEngine:
    def __init__(self, lab):
        self.lab = lab
        self.engine_core = SimpleNamespace(call_utility_async=self.utility)

    async def utility(self, method, frame):
        request = decode(frame, schema_version=GROUP_SCHEMA_VERSION)
        assert request["action"] == "exchange"
        return (
            self.lab.threads["core"]
            .submit(self.lab.service.exchange, request["data"].encode("ascii"), request["output"])
            .result()
        )

    async def add_request(self, external_id, prompt, params):
        assert prompt["prompt"] == self.lab.profile.qualify_encoder.prompt
        image = prompt["multi_modal_data"]["image"]
        assert image is not self.lab.image and image.tobytes() == self.lab.image.tobytes()
        return Collector(self.lab, external_id)


class Collector:
    def __init__(self, lab, external_id):
        self.external_id = external_id
        self.request_id = external_id + "-01234567"
        self.lab = lab

    async def get(self):
        self.lab.run(self.request_id)
        return SimpleNamespace(
            request_id=self.external_id,
            finished=True,
            outputs=[
                SimpleNamespace(
                    token_ids=[self.lab.tokens] * OUTPUT_TOKENS, text="image", weight_versions=None
                )
            ],
        )

    def close(self):
        self.lab.collector_closes += 1


class ImageLab(CpuConfigLab):
    def __init__(self, qualification, fault_evidence=None):
        super().__init__(
            PROFILE,
            ImageScheduler,
            lambda: SimpleNamespace(encoder_outputs={}, mm_features={}),
            None,
            reset_core,
            reset_executor,
            reset_worker,
            lambda _: True,
        )
        self.profile.qualify_encoder = qualification
        self.image = ImagePixels()
        self.fault_evidence = fault_evidence
        self.collector_closes = 0
        self.tokens = 42
        self.threads = {}
        self.encoders = {}
        self.samplers = {}
        self.startup = self.cleanup_proof = None

    def _endpoint(self, identity, key, rank, state, control):
        original = super()._endpoint(identity, key, rank, state, control)
        self.threads[key] = ThreadPoolExecutor(1)
        self.samplers[key] = sampler = Sampler()
        module = sys.modules[__name__]
        pins = {__name__: source_hash(SOURCE.read_text(encoding="utf-8"))}
        device = None
        if key == "core":
            owner, target = self.core.scheduler, "ImageScheduler.schedule"
        else:
            runner = control.worker.model_runner
            device = f"npu:{rank}"
            self.encoders[key] = owner = EncoderRunner(runner.encoder_cache, device)
            runner.model_state.encoder_runner = owner
            control.owners = control._owners()
            target = "EncoderRunner.prepare_mm_inputs"
        methods = NativeMethods(owner, module, (target,), SOURCE.parent, pins)
        witness = EncoderWitness(
            sampler,
            lambda frame: [frame.f_locals["internal_id"]],
            control,
            self.profile.qualify_encoder,
            methods,
            device=device,
        )
        binding = ManagedModule(SOURCE.parent, module, {"Sampler.sample": ()})
        return ConfigEndpoint(
            identity,
            original._enrollment,
            {__name__: binding},
            state,
            state.snapshot,
            witness.finish,
            witness.arm,
            control=control,
        )

    def start(self, deadline):
        identity, members = super().start(deadline)
        self.startup = {"identity": asdict(identity), "members": [asdict(slot) for slot in members]}
        return identity, members

    def box(self, timeout=None):
        return super().box()

    def cleanup(self, deadline):
        for thread in self.threads.values():
            thread.shutdown()
        clean = super().cleanup(deadline)
        self.cleanup_proof = {"domain_empty": clean}
        return clean

    def exchange(self, data, deadline, cancellation):
        command = GroupCommand.parse(data)
        if encoder_request(command):
            members = [self.service.endpoint.member, *self.service.workers.values()]
            frontend = Frontend(
                ImageEngine(self),
                object(),
                self.service.endpoint.identity,
                members,
                image_request={"prompt": self.profile.qualify_encoder.prompt, "image": self.image},
            )
            return asyncio.run(frontend.exchange(command))
        rows = super().exchange(data, deadline, cancellation)
        if self.fault_evidence is not None:
            return withhold_rank_apply(command, self.startup["members"], rows, self.fault_evidence)
        return rows

    def worker_rpc(self, method, timeout, args):
        if method == "inferrsi_box_group_exchange" and encoder_request(GroupCommand.parse(args[0])):
            return [
                self.threads[key].submit(endpoint.handle, *args).result()
                for key, endpoint in self.endpoints.items()
            ]
        return super().worker_rpc(method, timeout, args)

    def resume(self, command, cancellation):
        if self.fault_evidence is not None:
            self.fault_evidence["resume_attempted"] = True
        return super().resume(command, cancellation)

    def run(self, request_id):
        def schedule():
            scheduler = self.core.scheduler
            scheduler.schedule({request_id: [0]} if self.fault != "not-scheduled" else {})
            scheduler.requests.clear()
            self.samplers["core"].sample(request_id)

        def forward(key):
            encoder = self.encoders[key]
            cache = encoder.encoder_cache
            cache.mm_features[request_id] = [FEATURE]
            keys, kwargs = encoder.prepare_mm_inputs({request_id: [0]})
            if self.fault == "no-forward" and key == "worker-1":
                outputs = [Tensor(encoder.device)]
            else:
                outputs = encoder.execute_mm_encoder(kwargs)
            if self.fault == "replaced-tensor" and key == "worker-1":
                outputs = [Tensor(encoder.device)]
            cache.encoder_outputs.update(zip(keys, outputs, strict=True))
            cache.mm_features.clear()
            encoder.prepare_mm_inputs({})
            self.samplers[key].sample(request_id)

        self.threads["core"].submit(schedule).result()
        for key in self.endpoints:
            self.threads[key].submit(forward, key).result()


@pytest.fixture
def image_input(tmp_path):
    return EncoderQualification(str(tmp_path / "fixture.png"), "a" * 64, "Describe <image>")


def run_fixture(monkeypatch, image_input, *, bad_cold=False, bad_cleanup=False):
    labs = []

    def make_lab(args, profile, plan, arm, record):
        assert not labs or labs[-1].closed
        fault = None
        if arm == "missing_rank":
            record["fault_injection"] = fault = {"resume_attempted": False}
        lab = ImageLab(image_input, fault)
        labs.append(lab)
        if bad_cold and arm == "cold":
            lab.tokens = 123
        if bad_cleanup and arm == "hot":
            lab.fault = "unverified-cleanup"
        return lab

    monkeypatch.setattr("run_ascend_encoder_qualification.make_lab", make_lab)
    return labs, lambda evidence: qualify(None, None, {"timeout": 5, "active_cap": 3}, evidence)


def test_runner_rebuilds_and_compares_then_isolates_missing_native_apply_proof(
    monkeypatch, image_input
):
    labs, run = run_fixture(monkeypatch, image_input)
    evidence = {}
    run(evidence)
    assert [lab.native_resets for lab in labs] == [1, 0, 1]
    assert [lab.rank_resets for lab in labs] == [[1, 1], [0, 0], [1, 1]]
    assert [lab.resume_count for lab in labs] == [1, 0, 0]
    assert [lab.collector_closes for lab in labs] == [2, 1, 1]
    assert all(lab.closed for lab in labs)
    assert evidence["comparison"]["exact_token_ids"]
    for receipt in (evidence["hot"]["rebuilt"], evidence["cold"]["reference"]):
        owners = receipt["details"]["participants"]
        assert owners["core"]["encoder_qualification"]["scheduled_image_inputs"] == 1
        for key in ("worker-0", "worker-1"):
            assert owners[key]["encoder_qualification"]["image_forwards"] == 1
    failure = evidence["missing_rank"]
    assert failure["fault_injection"]["withheld"]["member"]["participant"] == "worker-1"
    assert failure["diagnostics"] == (
        {
            "reason": "missing_phase_receipts",
            "operation_id": failure["reset"]["operation_id"],
            "transaction_id": failure["reset"]["transaction_id"],
            "phase": "apply",
            "missing": ("worker-1",),
        },
    )
    assert failure["blocked_check"]["details"]["reason"] == "group admission is closed"
    assert failure["cleanup"]["domain_empty"]


@pytest.mark.parametrize(
    ("interruption", "reason"),
    [
        ("expiry", "group phase deadline expired"),
        ("transport", "group control transport failed"),
    ],
)
def test_negative_requires_controller_to_observe_missing_apply_receipt(
    monkeypatch, image_input, interruption, reason
):
    labs, run = run_fixture(monkeypatch, image_input)
    exchange = ImageLab.exchange

    def interrupt_apply(self, data, deadline, cancellation):
        rows = exchange(self, data, deadline, cancellation)
        command = GroupCommand.parse(data)
        if self.fault_evidence and command.phase == "apply":
            if interruption == "transport":
                raise ConnectionError
            monkeypatch.setattr("inferrsi.box.group_control.monotonic", lambda: deadline)
            monkeypatch.setattr("inferrsi.box.group_protocol.monotonic", lambda: deadline)
        return rows

    monkeypatch.setattr(ImageLab, "exchange", interrupt_apply)
    evidence = {}
    with pytest.raises(ValueError, match="did not prove isolation from worker-1"):
        run(evidence)
    negative = evidence["missing_rank"]
    assert negative["fault_injection"]["withheld"]["phase"] == "apply"
    assert negative["reset"]["details"]["reason"] == reason
    assert negative["blocked_check"]["code"] == "in_doubt"
    assert negative["cleanup"]["domain_empty"]
    assert len(labs) == 3 and all(lab.closed for lab in labs)
    assert all(row["reason"] != "missing_phase_receipts" for row in negative["diagnostics"])


@pytest.mark.parametrize("fault", ["not-scheduled", "no-forward", "replaced-tensor"])
def test_equal_tokens_and_populated_cache_cannot_substitute_for_forward(image_input, fault):
    lab = ImageLab(image_input)
    box = lab.box()
    try:
        lab.fault = fault
        assert box.check(WORKLOAD)["code"] == "in_doubt"
        assert box.isolated and lab.collector_closes == 1
    finally:
        assert box.close()


@pytest.mark.parametrize(
    ("scenario", "reason", "launches"),
    [
        ("bad_cold", "independent cold tokens", 2),
        ("bad_cleanup", "domain was not proven empty", 1),
    ],
)
def test_cold_comparison_and_cleanup_failures_are_retained(
    monkeypatch, image_input, scenario, reason, launches
):
    labs, run = run_fixture(monkeypatch, image_input, **{scenario: True})
    evidence = {}
    with pytest.raises(ValueError, match=reason):
        run(evidence)
    assert len(labs) == launches
    assert "comparison" not in evidence


def test_image_bytes_request_and_dense_tp2_are_frozen(image_input, tmp_path):
    lab = ImageLab(image_input)
    box = lab.box()
    try:
        assert box.check(WORKLOAD, {"prompt": "replacement"})["code"] == "invalid_request"
        assert box.install({"tensor_parallel_size": 8})["code"] == "invalid_request"
        assert not box.isolated and not lab.collector_closes
    finally:
        assert box.close()

    plan = {
        "device_name": "Test Ascend",
        "versions": dict.fromkeys(DISTRIBUTIONS, "fixture"),
        "runner_slots": 8,
        "active_cap": 3,
        "encoder_capacity": 16,
        "lease_id": "test-lease",
        "attestation_sha256": "0" * 64,
        "sharded_model": True,
        "prompt": image_input.prompt,
        "image_sha256": image_input.image_sha256,
        "timeout": 5,
        "sources": {},
        "engine_options": {
            "max_model_len": 128,
            "max_num_batched_tokens": 256,
            "limit_mm_per_prompt": {"image": 1, "video": 0},
        },
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    assert read_plan(path, hashlib.sha256(path.read_bytes()).hexdigest()) == plan
    with pytest.raises(ValueError, match="SHA-256 differs"):
        read_plan(path, "0" * 64)
    with pytest.raises(BoxError, match="requires enrolled dense TP2"):
        GroupProfile(
            "model",
            "engine",
            "plugin",
            plan["versions"],
            plan["device_name"],
            4,
            False,
            plan["engine_options"],
            controlled_config=PROFILE,
            qualify_encoder=image_input,
        ).validate()


@pytest.fixture
def image_profile(image_input):
    return GroupProfile(
        "/attested/model",
        "/attested/engine",
        "/attested/plugin",
        dict.fromkeys(DISTRIBUTIONS, "fixture"),
        "Test Ascend",
        2,
        False,
        {"limit_mm_per_prompt": {"image": 1}},
        controlled_config=PROFILE,
        qualify_encoder=image_input,
    )


def test_encoder_profile_requires_attested_local_model_options(monkeypatch, image_profile):
    monkeypatch.setenv("VLLM_MODEL_REDIRECT_PATH", "/unattested/redirect")
    with pytest.raises(BoxError, match="unsupported local model overrides"):
        image_profile.validate()
    replace(image_profile, qualify_encoder=None).validate()
    monkeypatch.delenv("VLLM_MODEL_REDIRECT_PATH")
    image_profile.validate()
    for key in ("model_weights", "tokenizer", "hf_config_path", "hf_overrides"):
        with pytest.raises(BoxError, match="unsupported engine input overrides"):
            replace(image_profile, engine_options={key: "/unattested/model"}).validate()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "/unattested/weights"),
        ("tokenizer", "/unattested/tokenizer"),
        ("hf_config_path", "/unattested/config"),
        ("trust_remote_code", True),
        (None, None),
    ],
)
def test_encoder_startup_and_participants_bind_effective_model_inputs(
    monkeypatch, image_profile, field, value
):
    config = SimpleNamespace(
        model=image_profile.model,
        tokenizer=image_profile.model,
        hf_config_path=None,
        trust_remote_code=False,
        is_moe=False,
        supports_multimodal_inputs=True,
    )
    started = []

    def engine_args(**options):
        assert options["model"] == options["tokenizer"] == image_profile.model
        assert options["model_weights"] == ""
        assert options["hf_config_path"] is None
        assert options["trust_remote_code"] is False
        return SimpleNamespace(create_model_config=lambda: config)

    def start(args):
        started.append(args)
        return "engine"

    vllm = ModuleType("vllm")
    vllm.AsyncEngineArgs = engine_args
    vllm.SamplingParams = SimpleNamespace
    sampling = ModuleType("vllm.sampling_params")
    sampling.RequestOutputKind = SimpleNamespace(FINAL_ONLY="final")
    async_llm = ModuleType("vllm.v1.engine.async_llm")
    async_llm.AsyncLLM = SimpleNamespace(from_engine_args=start)
    for module in (vllm, sampling, async_llm):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(GroupProfile, "check_imports", GroupProfile.validate)
    monkeypatch.setattr(group_runtime, "os", SimpleNamespace(environ={}))
    monkeypatch.delenv("VLLM_MODEL_REDIRECT_PATH", raising=False)
    identity = Identity("instance", "lease", "profile", 0, "activation")
    if field is None:
        engine, _ = group_runtime.start_engine(image_profile, identity)
        assert engine == "engine" and len(started) == 1
    else:
        setattr(config, field, value)
        with pytest.raises(BoxError, match="input differs from the attested mount"):
            group_runtime.start_engine(image_profile, identity)
        assert not started
        with pytest.raises(BoxError, match="input differs from the attested mount"):
            image_profile.validate_config(SimpleNamespace(model_config=config))


def test_frozen_rgb_png_is_decoded_and_rechecked(tmp_path, monkeypatch):
    image = pytest.importorskip("PIL.Image")
    native = ModuleType("vllm.multimodal.image")
    native.open_image = image.open
    monkeypatch.setitem(sys.modules, native.__name__, native)
    path = tmp_path / "fixture.png"
    original = image.new("RGB", (16, 16), color="blue")
    original.save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = EncoderQualification(str(path), digest, "Describe <image>")
    assert spec.load_image().tobytes() == original.tobytes()
    path.write_bytes(b"changed")
    with pytest.raises(BoxError, match="image SHA-256 differs"):
        spec.load_image()
