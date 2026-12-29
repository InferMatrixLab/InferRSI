"""CPU contract tests covering all 10 categories for the unified vLLM-Ascend eager adapter."""

from __future__ import annotations

import asyncio
import dis
import importlib.util
import os
import socket
import sys
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import ModuleType
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from inferrsi.box.control import Box
from inferrsi.box.kernel.swap import (
    ManagedModule,
    _code,
    _code_hash,
    _compile,
    _node,
    _parse,
    discover_targets,
)
from inferrsi.box.kernel.witness import HIT_HOOK
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, Command, Identity, decode, encode, source_hash
from inferrsi.box.repos.vllm_ascend import (
    AscendWorkerExtension,
    VllmAscendConfig,
    VllmAscendFrontend,
    VllmAscendLab,
    detect_graph_mode,
    validate_eager_worker,
)
from inferrsi.box.repos.vllm_ascend.backend import AscendDeviceBackend
from inferrsi.box.repos.vllm_ascend.worker import _WorkerService
from inferrsi.harness.executor.local_process import supervised_service

RUNNER_SOURCE = '''\
class FakeNPUModelRunner:
    """Fake runner supporting multi-token generation without input_batch coupling."""

    execute_model_state = None
    is_pooling_model = False

    def __init__(self, layer):
        self.layer = layer

    def step_tokens(self, prompt_len, max_tokens):
        """Generate deterministic token IDs."""
        base = self.layer.project(prompt_len)
        return [base + i for i in range(max_tokens)]

    def pool(self):
        return 0
'''

LAYER_SOURCE = '''\
def bias(value):
    return value + 10


class LinearLayer:
    def project(self, value):
        return bias(value) * 2

    def unused_aux(self, value):
        return value - 1
'''

EXTRA_SOURCE = """\
def helper(value):
    return value + 100
"""


class FakeNPU:
    def __init__(self) -> None:
        self.index = None

    @contextmanager
    def device(self, device):
        assert self.index is None
        self.index = device.index
        try:
            yield
        finally:
            self.index = None

    def current_device(self):
        return self.index


class FakeEngine:
    """In-process AsyncLLM stand-in exercising real VllmAscendFrontend & _WorkerService logic."""

    def __init__(self, service: _WorkerService):
        self.service = service
        self.calls: list[str] = []
        self.paused = False
        self.cache: dict[str, str] = {"warm-prefix": "live-blocks"}
        self.reset_prefix_cache_calls = 0
        self.reset_prefix_cache_return = True
        self.raise_on_generate: Exception | None = None
        self.rpc_override = None
        self.prepare_gate: asyncio.Event | None = None
        self.prepare_entered: asyncio.Event | None = None
        self.last_sampling_params = None

    async def collective_rpc(self, method: str, args=(), timeout=None):
        self.calls.append(method)
        if self.rpc_override is not None:
            overridden = await self.rpc_override(method, args, timeout)
            if overridden is not None:
                return overridden
        if method == "box_prepare" and self.prepare_gate is not None:
            if self.prepare_entered is not None:
                self.prepare_entered.set()
            await self.prepare_gate.wait()
        mapping = {
            "box_prepare": self.service.prepare,
            "box_cancel_prepare": self.service.cancel_prepare,
            "box_exchange": self.service.exchange,
            "box_arm": self.service.arm,
            "box_abort_arm": self.service.abort_arm,
            "box_finish": self.service.finish,
        }
        return [mapping[method](*args)]

    async def add_request(self, external_id: str, prompt: str, params):
        assert not self.paused
        self.calls.append("generate")
        self.last_sampling_params = params
        if self.raise_on_generate is not None:
            exc, self.raise_on_generate = self.raise_on_generate, None
            raise exc
        max_tokens = params["max_tokens"] if isinstance(params, dict) else params.max_tokens
        tokens = self.service.runner.step_tokens(len(prompt), max_tokens)
        internal_id = f"{external_id}-abcd1234"

        async def get():
            await asyncio.sleep(0)
            return NS(
                request_id=external_id,
                finished=True,
                outputs=[NS(token_ids=tokens, text=" ".join(str(t) for t in tokens))],
            )

        return NS(
            request_id=internal_id,
            get=get,
            close=lambda: self.calls.append("collector_close"),
        )

    async def abort(self, request_id: str, *, internal: bool = False):
        self.calls.append(f"abort:{request_id}:{internal}")

    def get_tokenizer(self):
        self.calls.append("tokenize")
        return NS(encode=lambda prompt: [ord(ch) for ch in prompt])

    async def pause_generation(self, *, mode: str, clear_cache: bool):
        assert mode == "wait" and clear_cache is False
        self.calls.append("pause")
        self.paused = True

    async def resume_generation(self):
        self.calls.append("resume")
        self.paused = False

    async def reset_prefix_cache(self):
        self.calls.append("reset_prefix_cache")
        self.reset_prefix_cache_calls += 1
        if self.reset_prefix_cache_return is True:
            self.cache.clear()
        return self.reset_prefix_cache_return


class FrontendLab:
    """In-process Box Lab driving VllmAscendFrontend directly for fast deterministic CPU tests."""

    def __init__(self, factory):
        self.factory = factory
        self.launches = 0
        self.cleanup_calls = 0
        self.delay_reply = False
        self.fail_cleanup = False
        self.frontend: VllmAscendFrontend | None = None
        self.engine: FakeEngine | None = None
        self.service: _WorkerService | None = None
        self.config, self._identity = self._prepare_defaults()
        self.reset_items = self.config.reset_items

    def _prepare_defaults(self):
        config = self.factory(dry_run=True)
        return config, None

    def start(self, deadline: float) -> Identity:
        self.launches += 1
        identity = Identity(uuid4().hex, "lease-cpu", "npu-0", 0, uuid4().hex)
        self.frontend, self.engine, self.service = self.factory(identity=identity)
        self.reset_items = self.frontend.reset_items
        return identity

    def cleanup(self, deadline: float) -> bool:
        self.cleanup_calls += 1
        return not self.fail_cleanup

    def exchange(self, data: bytes, deadline: float, cancellation: Event | None) -> bytes:
        assert self.frontend is not None
        reply = asyncio.run(self.frontend.handle(data))
        if self.delay_reply:
            self.delay_reply = False
            sleep(max(0.0, deadline - monotonic()) + 0.03)
        return reply


def _make_package(tmp_path: Path, pkg_name: str, files: dict[str, str], monkeypatch):
    pkg_dir = tmp_path / pkg_name
    pkg_dir.mkdir(parents=True, exist_ok=True)
    init_path = pkg_dir / "__init__.py"
    init_path.write_text("", encoding="utf-8")

    def load_mod(full_name: str, file_path: Path) -> ModuleType:
        spec = importlib.util.spec_from_file_location(full_name, file_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, full_name, mod)
        spec.loader.exec_module(mod)
        return mod

    pkg_mod = load_mod(pkg_name, init_path)
    pkg_mod.__path__ = [str(pkg_dir)]
    loaded: dict[str, ModuleType] = {pkg_name: pkg_mod}
    for stem, content in files.items():
        path = pkg_dir / f"{stem}.py"
        path.write_text(content, encoding="utf-8")
        full = f"{pkg_name}.{stem}"
        loaded[full] = load_mod(full, path)
    return pkg_dir, loaded


def _make_worker(runner, *, enable_prefix_caching: bool = True, enforce_eager: bool = True):
    vllm_config = NS(
        model_config=NS(enforce_eager=enforce_eager),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        compilation_config=NS(mode=0, cudagraph_mode="NONE"),
        additional_config={},
        cache_config=NS(enable_prefix_caching=enable_prefix_caching),
        speculative_config=None,
        kv_transfer_config=None,
    )
    return NS(
        rank=0,
        device=NS(type="npu", index=0, __str__=lambda self: "npu:0"),
        model_runner=runner,
        vllm_config=vllm_config,
        synchronize_device=lambda: None,
    )


def _ok(receipt: dict, expected_code: str = "ok") -> dict:
    assert receipt["code"] == expected_code, receipt
    return receipt["details"]


def _build_stack(tmp_path: Path, monkeypatch, *, pkg: str | None = None, **config_overrides):
    pkg = pkg or f"fake_ascend_{uuid4().hex[:8]}"
    pkg_dir, mods = _make_package(
        tmp_path,
        pkg,
        {"runner": RUNNER_SOURCE, "layers": LAYER_SOURCE, "extra": EXTRA_SOURCE},
        monkeypatch,
    )
    runner_mod_name = f"{pkg}.runner"
    layers_mod_name = f"{pkg}.layers"
    extra_mod_name = f"{pkg}.extra"

    config_kwargs = {
        "model": "fake-model",
        "module_prefixes": (f"{pkg}.",),
        "default_sampling_params": {"temperature": 0.0, "max_tokens": 3},
        **config_overrides,
    }
    config = VllmAscendConfig(**config_kwargs)

    def factory(*, dry_run: bool = False, identity: Identity | None = None):
        if dry_run:
            return config
        assert identity is not None
        # Reload fresh module copies on respawn so base source is restored cleanly.
        _, fresh = _make_package(
            tmp_path,
            pkg,
            {"runner": RUNNER_SOURCE, "layers": LAYER_SOURCE, "extra": EXTRA_SOURCE},
            monkeypatch,
        )
        layer = fresh[layers_mod_name].LinearLayer()
        runner = fresh[runner_mod_name].FakeNPUModelRunner(layer)
        worker = _make_worker(
            runner,
            enable_prefix_caching=config.prefix_caching_enabled,
            enforce_eager=bool(config.effective_engine_args().get("enforce_eager", True)),
        )
        npu = FakeNPU()
        ascend_cfg = NS(
            xlite_graph_config=NS(enabled=False),
            ascend_compilation_config=NS(enable_npugraph_ex=False),
        )

        def verify_profile():
            validate_eager_worker(worker, ascend_config=ascend_cfg, visible_device_count=1)

        worker.vllm_config.speculative_config = config.effective_engine_args().get(
            "speculative_config"
        )
        service = _WorkerService(
            worker,
            npu,
            config,
            identity,
            verify_profile,
            prefix_cache_enabled=config.prefix_caching_enabled,
        )
        engine = FakeEngine(service)
        frontend = VllmAscendFrontend(engine, config)
        return frontend, engine, service

    lab = FrontendLab(factory)
    return lab, pkg_dir, runner_mod_name, layers_mod_name, extra_mod_name


def _patch_for(box: Box, module: str, patch_id: str, old: str, new: str, targets: tuple[str, ...]):
    info = _ok(box.source(module))
    assert old in info["source"]
    updated = info["source"].replace(old, new, 1)
    return PatchSpec(
        patch_id,
        module,
        box.identity.instance_id,
        box.identity.generation,
        info["source_hash"],
        targets,
        updated,
    )


def _hit_hook_count(code) -> int:
    return sum(
        1
        for instr in dis.get_instructions(code)
        if instr.opname in {"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"}
        and instr.argval == HIT_HOOK
    )


# ---------------------------------------------------------------------------
# 1. Generality & open configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("drift", [False, True])
def test_delta_check_verifies_newly_registered_source(tmp_path, monkeypatch, drift):
    lab, _, _, layers, _ = _build_stack(tmp_path, monkeypatch, allow_source_deltas=True)
    sealed = LAYER_SOURCE + ("# other version\n" if drift else "")
    box = Box(lab, source_bases={layers: sealed})
    try:
        assert layers not in lab.service.endpoint.log.modules
        result = box.check("generate", {"prompt": "hello", "observe_targets": [f"{layers}:bias"]})
        assert result["code"] == ("in_doubt" if drift else "ok")
        assert box.accept_evidence(result) is not drift
    finally:
        box.close()


def test_dynamic_module_registration_and_arbitrary_target(tmp_path, monkeypatch):
    lab, _, runner_mod, layers_mod, extra_mod = _build_stack(tmp_path, monkeypatch)
    box = Box(lab)
    try:
        # First source() on an unregistered module is read-only: no registration, no __code__ edit.
        orig_bias_code = sys.modules[layers_mod].bias.__code__
        orig_project_code = sys.modules[layers_mod].LinearLayer.project.__code__
        assert layers_mod not in lab.service.endpoint.log.modules

        layers_info = _ok(box.source(layers_mod))
        assert layers_info["registered"] is False
        assert {"bias", "LinearLayer.project", "LinearLayer.unused_aux"} <= set(
            layers_info["bindings"]
        )
        assert layers_mod not in lab.service.endpoint.log.modules
        assert sys.modules[layers_mod].bias.__code__ is orig_bias_code
        assert sys.modules[layers_mod].LinearLayer.project.__code__ is orig_project_code

        # Observing targets during an accepted check formally registers and witnesses them.
        base = _ok(
            box.check(
                "generate",
                {
                    "prompt": "hello",
                    "observe_targets": [
                        f"{layers_mod}:bias",
                        f"{layers_mod}:LinearLayer.project",
                    ],
                },
            )
        )
        assert base["output"]["token_ids"] == [30, 31, 32]
        assert layers_mod in lab.service.endpoint.log.modules
        assert base["witnesses"][f"{layers_mod}:bias"]["hit"] is True
        assert base["witnesses"][f"{layers_mod}:bias"]["calls"] == 1
        assert base["witnesses"][f"{layers_mod}:LinearLayer.project"]["calls"] == 1
        assert base["witnesses"][f"{runner_mod}:FakeNPUModelRunner.step_tokens"]["calls"] == 1

        patch_layers = _patch_for(
            box, layers_mod, "bias-plus-100", "return value + 10", "return value + 100", ("bias",)
        )
        _ok(box.install(patch_layers))
        after = _ok(box.check("generate", {"prompt": "hello"}))
        assert after["output"]["token_ids"] == [210, 211, 212]
        assert after["witnesses"][f"{layers_mod}:bias"]["calls"] == 1

        # Uninstall restores exact base output.
        _ok(box.uninstall())
        restored = _ok(box.check("generate", {"prompt": "hello"}))
        assert restored["output"]["token_ids"] == [30, 31, 32]
    finally:
        box.close()

    # Verify opt-in allowed_modules and allowed_targets policies:
    # allowed_targets only permits layers:bias (NOT runner_mod), so boot must NOT fail,
    # restricted functions must never enter bindings or have __code__ mutated, and allowed
    # targets still support source / install / check / uninstall.
    strict_pkg = f"fake_ascend_strict_{uuid4().hex[:8]}"
    strict_lab, _, s_runner, s_layers, s_extra = _build_stack(
        tmp_path,
        monkeypatch,
        pkg=strict_pkg,
        allowed_modules=(f"{strict_pkg}.runner", f"{strict_pkg}.layers"),
        allowed_targets=(f"{strict_pkg}.layers:bias",),
        create_module_prefixes=(strict_pkg,),
    )
    strict_box = Box(strict_lab)
    try:
        runner_cls = sys.modules[s_runner].FakeNPUModelRunner
        layers_module = sys.modules[s_layers]
        # Runner module had 0 allowed targets -> never registered or instrumented.
        assert s_runner not in strict_lab.service.endpoint.log.modules
        assert _hit_hook_count(runner_cls.step_tokens.__code__) == 0
        assert _hit_hook_count(runner_cls.pool.__code__) == 0
        assert _ok(strict_box.source(s_runner), "restart_required")
        assert _ok(strict_box.source(s_extra), "binding_mismatch")
        outsider = PatchSpec(
            "outside", s_extra, strict_box.identity.instance_id, strict_box.identity.generation,
            source_hash(EXTRA_SOURCE), ("helper",), EXTRA_SOURCE.replace("100", "200"),
        )
        assert _ok(strict_box.install(outsider), "restart_required")
        assert sys.modules[s_extra].helper(1) == 101

        # Layers module registered ONLY bias; non-target functions stay out of bindings/__code__.
        assert set(strict_lab.service.endpoint.log.modules[s_layers].bindings) == {"bias"}
        assert _hit_hook_count(layers_module.LinearLayer.project.__code__) == 0
        assert _hit_hook_count(layers_module.LinearLayer.unused_aux.__code__) == 0
        layers_src = _ok(strict_box.source(s_layers))
        assert list(layers_src["bindings"]) == ["bias"]

        # Target inside allowed module but outside allowed_targets is rejected cleanly.
        orig_project_code = layers_module.LinearLayer.project.__code__
        denied_target = _patch_for(
            strict_box,
            s_layers,
            "denied-project",
            "return bias(value) * 2",
            "return bias(value) * 3",
            ("LinearLayer.project",),
        )
        assert _ok(strict_box.install(denied_target), "restart_required")
        assert not strict_lab.frontend.isolated
        assert layers_module.LinearLayer.project.__code__ is orig_project_code

        # Target inside allowed_targets succeeds through full install -> check -> uninstall.
        allowed_patch = _patch_for(
            strict_box,
            s_layers,
            "ok-bias",
            "return value + 10",
            "return value + 20",
            ("bias",),
        )
        _ok(strict_box.install(allowed_patch))
        checked = _ok(strict_box.check("generate", {"prompt": "hello"}))
        assert checked["output"]["token_ids"] == [50, 51, 52]
        assert checked["witnesses"][f"{s_layers}:bias"]["calls"] == 1
        _ok(strict_box.uninstall())
        assert _ok(strict_box.check("generate", {"prompt": "hello"}))["output"]["token_ids"] == [
            30,
            31,
            32,
        ]
        assert layers_module.LinearLayer.project.__code__ is orig_project_code
    finally:
        strict_box.close()

    # Bare allowed_targets (without module prefix) and runner-subset allowlist:
    # 1) runner-subset allowlist only instruments allowed runner target; pool stays untouched.
    runner_subset_pkg = f"fake_ascend_rsub_{uuid4().hex[:8]}"
    rsub_lab, _, rsub_runner, _, _ = _build_stack(
        tmp_path,
        monkeypatch,
        pkg=runner_subset_pkg,
        allowed_targets=(f"{runner_subset_pkg}.runner:FakeNPUModelRunner.step_tokens",),
    )
    rsub_box = Box(rsub_lab)
    try:
        rsub_cls = sys.modules[rsub_runner].FakeNPUModelRunner
        assert set(rsub_lab.service.endpoint.log.modules[rsub_runner].bindings) == {
            "FakeNPUModelRunner.step_tokens"
        }
        assert _hit_hook_count(rsub_cls.step_tokens.__code__) == 1
        assert _hit_hook_count(rsub_cls.pool.__code__) == 0
        # Observing disallowed pool target fails cleanly without instrumenting pool.
        orig_pool = rsub_cls.pool.__code__
        assert _ok(
            rsub_box.check(
                "generate",
                {"prompt": "hello", "observe_targets": [f"{rsub_runner}:FakeNPUModelRunner.pool"]},
            ),
            "invalid_request",
        )
        assert rsub_cls.pool.__code__ is orig_pool
    finally:
        rsub_box.close()

    # 2) bare target name belonging only to another module: boot succeeds with empty initial
    # modules, runner untouched, and on-demand operations discover only that target.
    bare_pkg = f"fake_ascend_bare_{uuid4().hex[:8]}"
    bare_lab, _, bare_runner, bare_layers, _ = _build_stack(
        tmp_path,
        monkeypatch,
        pkg=bare_pkg,
        allowed_targets=("bias",),
    )
    bare_box = Box(bare_lab)
    try:
        assert bare_lab.service.endpoint.log.modules == {}
        bare_runner_cls = sys.modules[bare_runner].FakeNPUModelRunner
        assert _hit_hook_count(bare_runner_cls.step_tokens.__code__) == 0
        orig_bare_bias = sys.modules[bare_layers].bias.__code__
        orig_bare_project = sys.modules[bare_layers].LinearLayer.project.__code__

        src_bare = _ok(bare_box.source(bare_layers))
        assert src_bare["registered"] is False
        assert list(src_bare["bindings"]) == ["bias"]
        assert bare_layers not in bare_lab.service.endpoint.log.modules
        assert sys.modules[bare_layers].bias.__code__ is orig_bare_bias
        assert sys.modules[bare_layers].LinearLayer.project.__code__ is orig_bare_project

        bare_patch = _patch_for(
            bare_box, bare_layers, "bare-bias", "return value + 10", "return value + 30", ("bias",)
        )
        _ok(bare_box.install(bare_patch))
        assert set(bare_lab.service.endpoint.log.modules) == {bare_layers}
        assert set(bare_lab.service.endpoint.log.modules[bare_layers].bindings) == {"bias"}
        assert sys.modules[bare_layers].LinearLayer.project.__code__ is orig_bare_project
        assert _ok(bare_box.check("generate", {"prompt": "hello"}))["output"]["token_ids"] == [
            70,
            71,
            72,
        ]
        _ok(bare_box.uninstall())
        assert _ok(bare_box.check("generate", {"prompt": "hello"}))["output"]["token_ids"] == [
            30,
            31,
            32,
        ]
    finally:
        bare_box.close()

    # 3) Fully-qualified allowed_targets + source_roots scoped ONLY to that other module:
    # boot skips unselected runner BEFORE source-root resolution (no spurious binding_mismatch),
    # whereas explicit preload_modules on runner still enforces source_roots strictly.
    scoped_pkg = f"strict_other_module_{uuid4().hex[:8]}"
    scoped_root = str(tmp_path / scoped_pkg)
    scoped_lab, _, sc_runner, sc_layers, _ = _build_stack(
        tmp_path,
        monkeypatch,
        pkg=scoped_pkg,
        allowed_targets=(f"{scoped_pkg}.layers:bias",),
        source_roots={f"{scoped_pkg}.layers": scoped_root},
    )
    scoped_box = Box(scoped_lab)
    try:
        assert set(scoped_lab.service.endpoint.log.modules) == {sc_layers}
        assert set(scoped_lab.service.endpoint.log.modules[sc_layers].bindings) == {"bias"}
        assert _hit_hook_count(sys.modules[sc_runner].FakeNPUModelRunner.step_tokens.__code__) == 0
        assert _hit_hook_count(sys.modules[sc_layers].LinearLayer.project.__code__) == 0
        sc_patch = _patch_for(
            scoped_box,
            sc_layers,
            "scoped-bias",
            "return value + 10",
            "return value + 40",
            ("bias",),
        )
        _ok(scoped_box.install(sc_patch))
        assert _ok(scoped_box.check("generate", {"prompt": "hello"}))["output"]["token_ids"] == [
            90,
            91,
            92,
        ]
        _ok(scoped_box.uninstall())
        assert _ok(scoped_box.check("generate", {"prompt": "hello"}))["output"]["token_ids"] == [
            30,
            31,
            32,
        ]
    finally:
        scoped_box.close()

    preload_lab, _, _, _, _ = _build_stack(
        tmp_path,
        monkeypatch,
        pkg=f"strict_preload_{uuid4().hex[:8]}",
        preload_modules=(f"{scoped_pkg}.runner",),
        allowed_modules=(f"{scoped_pkg}.runner", f"{scoped_pkg}.layers"),
        allowed_targets=(f"{scoped_pkg}.layers:bias",),
        source_roots={f"{scoped_pkg}.layers": scoped_root},
    )
    with pytest.raises(BoxError) as exc_info:
        Box(preload_lab)
    assert exc_info.value.code == "binding_mismatch"


def test_readonly_source_cancelled_prepare_and_rejected_preflight_have_no_side_effects(
    tmp_path, monkeypatch
):
    """Verify source, cancelled prepare, and rejected preflights have zero side effects."""
    lab, _, runner_mod, layers_mod, extra_mod = _build_stack(tmp_path, monkeypatch)
    box = Box(lab)
    try:
        endpoint = lab.service.endpoint
        layers_module = sys.modules[layers_mod]
        extra_module = sys.modules[extra_mod]
        runner_cls = sys.modules[runner_mod].FakeNPUModelRunner

        orig_bias_code = layers_module.bias.__code__
        orig_project_code = layers_module.LinearLayer.project.__code__
        orig_extra_code = extra_module.helper.__code__
        live_runner_code = runner_cls.step_tokens.__code__
        initial_registered = set(endpoint.log.modules)
        assert initial_registered == {runner_mod}

        # 1. First and repeated source() on unregistered module: strictly read-only.
        src_1 = _ok(box.source(layers_mod))
        src_2 = _ok(box.source(layers_mod))
        assert src_1["registered"] is False and src_2["registered"] is False
        assert src_1["bindings"] == src_2["bindings"]
        assert set(endpoint.log.modules) == initial_registered
        assert layers_module.bias.__code__ is orig_bias_code
        assert layers_module.LinearLayer.project.__code__ is orig_project_code

        # 2. Unknown / disallowed module source & install leave cache and live code untouched.
        assert _ok(box.source("unloaded.unknown_mod"), "restart_required")
        bad_unknown_patch = PatchSpec(
            "unknown-mod",
            "unloaded.unknown_mod",
            box.identity.instance_id,
            box.identity.generation,
            "0" * 64,
            ("fn",),
            "def fn():\n    return 1\n",
        )
        assert _ok(box.install(bad_unknown_patch), "restart_required")
        assert set(endpoint.log.modules) == initial_registered

        # 3. Rejected preflights on unregistered module (stale base_hash, stale generation,
        #    syntax error, forbidden AST, invalid target) leave module unregistered & untouched.
        valid_layers_patch = _patch_for(
            box, layers_mod, "valid-layers", "return value + 10", "return value + 22", ("bias",)
        )
        assert _ok(box.install(replace(valid_layers_patch, base_hash="0" * 64)), "base_mismatch")
        assert _ok(
            box.install(replace(valid_layers_patch, generation=box.identity.generation + 5)),
            "base_mismatch",
        )
        assert _ok(
            box.install(replace(valid_layers_patch, source="def bias(value):\n    return (\n")),
            "restart_required",
        )
        assert _ok(
            box.install(
                replace(
                    valid_layers_patch,
                    source=src_1["source"].replace(
                        "return value + 10", "import os\n    return value + 10"
                    ),
                )
            ),
            "restart_required",
        )
        assert set(endpoint.log.modules) == initial_registered
        assert layers_module.bias.__code__ is orig_bias_code
        assert layers_module.LinearLayer.project.__code__ is orig_project_code

        # 4. Cancelled prepare on unregistered module: authorized then cancelled before commit.
        cancel_cmd = Command(
            "install",
            uuid4().hex,
            uuid4().hex,
            monotonic() + 5.0,
            box.identity,
            valid_layers_patch.payload(),
        )
        prepared = lab.service.prepare(cancel_cmd.wire())
        assert prepared == {"authorized": cancel_cmd.transaction_id}
        assert layers_mod not in endpoint.log.modules
        assert layers_module.bias.__code__ is orig_bias_code
        assert lab.service.cancel_prepare(cancel_cmd.wire()) is True
        assert layers_mod not in endpoint.log.modules
        assert layers_module.bias.__code__ is orig_bias_code

        # 5. Rejected arm with mixed valid + invalid observe_targets must not register either.
        assert _ok(
            box.check(
                "generate",
                {
                    "prompt": "hello",
                    "observe_targets": [f"{layers_mod}:bias", f"{extra_mod}:does_not_exist"],
                },
            ),
            "invalid_request",
        )
        assert set(endpoint.log.modules) == initial_registered
        assert layers_module.bias.__code__ is orig_bias_code
        assert extra_module.helper.__code__ is orig_extra_code

        # 6. Known (already registered) module: source, rejected preflight, and cancelled prepare
        #    all keep exact live __code__ object and registration cache.
        runner_src = _ok(box.source(runner_mod))
        assert runner_src["registered"] is True
        assert runner_cls.step_tokens.__code__ is live_runner_code
        bad_runner = _patch_for(
            box,
            runner_mod,
            "bad-runner",
            "return [base + i for i in range(max_tokens)]",
            "import os\n        return [base + i for i in range(max_tokens)]",
            ("FakeNPUModelRunner.step_tokens",),
        )
        assert _ok(box.install(bad_runner), "restart_required")
        assert runner_cls.step_tokens.__code__ is live_runner_code
        valid_runner = _patch_for(
            box,
            runner_mod,
            "cancel-runner",
            "return [base + i for i in range(max_tokens)]",
            "return [base + i + 1 for i in range(max_tokens)]",
            ("FakeNPUModelRunner.step_tokens",),
        )
        cancel_runner_cmd = Command(
            "install",
            uuid4().hex,
            uuid4().hex,
            monotonic() + 5.0,
            box.identity,
            valid_runner.payload(),
        )
        assert lab.service.prepare(cancel_runner_cmd.wire()) == {
            "authorized": cancel_runner_cmd.transaction_id
        }
        assert lab.service.cancel_prepare(cancel_runner_cmd.wire()) is True
        assert runner_cls.step_tokens.__code__ is live_runner_code
        assert set(endpoint.log.modules) == initial_registered

        # 7. Accepted install on unregistered layers_mod now formally registers & instruments it,
        #    preserving exact binding_id reported by earlier read-only source().
        installed = _ok(
            box.install(replace(valid_layers_patch, generation=box.identity.generation))
        )
        assert layers_mod in endpoint.log.modules
        assert layers_module.bias.__code__ is not orig_bias_code
        assert installed["bindings"][layers_mod]["bias"]["binding_id"] == (
            src_1["bindings"]["bias"]["binding_id"]
        )
        checked = _ok(box.check("generate", {"prompt": "hello"}))
        assert checked["output"]["token_ids"] == [54, 55, 56]
        assert checked["witnesses"][f"{layers_mod}:bias"]["calls"] == 1
        _ok(box.uninstall())
        assert _ok(box.source(layers_mod))["registered"] is True
        assert _ok(box.check("generate", {"prompt": "hello"}))["output"]["token_ids"] == [
            30,
            31,
            32,
        ]
    finally:
        box.close()


def test_engine_args_passthrough_and_optional_prefix_cache(tmp_path, monkeypatch):
    # Verify engine_args passthrough for V1/V2 runner, custom dtype/limits, and prefix cache off.
    v1_cfg = VllmAscendConfig(
        model="custom/model",
        engine_args={
            "dtype": "float16",
            "max_model_len": 2048,
            "max_num_seqs": 8,
            "gpu_memory_utilization": 0.6,
            "enable_prefix_caching": False,
        },
        use_v2_model_runner=False,
    )
    eff_v1 = v1_cfg.effective_engine_args()
    assert eff_v1["dtype"] == "float16"
    assert eff_v1["max_model_len"] == 2048
    assert eff_v1["max_num_seqs"] == 8
    assert eff_v1["gpu_memory_utilization"] == 0.6
    assert eff_v1["enable_prefix_caching"] is False
    assert v1_cfg.effective_env()["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    assert v1_cfg.reset_items == ("requests",)

    v2_cfg = VllmAscendConfig(model="custom/model", use_v2_model_runner=True)
    assert v2_cfg.effective_env()["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    assert v2_cfg.reset_items == ("requests", "prefix_cache")

    # Verify NPUWorker subclass + V1 runner passes validate_eager_worker.
    class BaseNPUWorker:
        pass

    class CustomNPUWorker(BaseNPUWorker, AscendWorkerExtension):
        pass

    sub_worker = CustomNPUWorker()
    sub_worker.rank = 0
    sub_worker.device = NS(type="npu", index=0)
    sub_worker.model_runner = NS(is_pooling_model=False)
    sub_worker.vllm_config = _make_worker(
        sub_worker.model_runner, enable_prefix_caching=False
    ).vllm_config
    assert isinstance(sub_worker, BaseNPUWorker)
    validate_eager_worker(sub_worker, visible_device_count=1)

    # Run full Box flow with enable_prefix_caching=False, multi-prompt, and max_tokens > 1.
    lab, _, runner_mod, layers_mod, _ = _build_stack(
        tmp_path,
        monkeypatch,
        engine_args={"enable_prefix_caching": False, "max_num_seqs": 4, "dtype": "float16"},
    )
    box = Box(lab)
    try:
        assert lab.reset_items == ("requests",)
        multi = _ok(
            box.check(
                "generate",
                {
                    "prompts": ["hi", "hello"],
                    "sampling_params": {"temperature": 0.0, "max_tokens": 5},
                },
            )
        )
        outputs = multi["output"]["outputs"]
        assert len(outputs) == 2
        assert len(outputs[0]["token_ids"]) == 5
        assert len(outputs[1]["token_ids"]) == 5
        assert multi["witnesses"][f"{runner_mod}:FakeNPUModelRunner.step_tokens"]["calls"] == 2

        patch = _patch_for(
            box,
            layers_mod,
            "no-cache-patch",
            "return value + 10",
            "return value + 15",
            ("bias",),
        )
        installed = _ok(box.install(patch))
        assert installed["reset_items"] == ["requests"]
        assert installed["prefix_cache_enabled"] is False
        assert installed["prefix_cache_reset"] is False
        assert lab.engine.reset_prefix_cache_calls == 0
        assert lab.engine.cache == {"warm-prefix": "live-blocks"}
    finally:
        box.close()

    # Contrast with enable_prefix_caching=True: reset_prefix_cache() IS invoked and recorded.
    cached_lab, _, _, cached_layers, _ = _build_stack(
        tmp_path, monkeypatch, engine_args={"enable_prefix_caching": True}
    )
    cached_box = Box(cached_lab)
    try:
        patch = _patch_for(
            cached_box,
            cached_layers,
            "with-cache-patch",
            "return value + 10",
            "return value + 15",
            ("bias",),
        )
        installed = _ok(cached_box.install(patch))
        assert installed["reset_items"] == ["requests", "prefix_cache"]
        assert installed["prefix_cache_enabled"] is True
        assert installed["prefix_cache_reset"] is True
        assert cached_lab.engine.reset_prefix_cache_calls == 1
        assert cached_lab.engine.cache == {}
    finally:
        cached_box.close()


def test_observed_env_vs_opt_in_strict_checks(tmp_path, monkeypatch):
    pkg_dir, mods = _make_package(
        tmp_path, f"env_pkg_{uuid4().hex[:8]}", {"m": "x = 1\n"}, monkeypatch
    )
    pkg_name = next(name for name in mods if "." not in name)

    fake_versions = {"vllm": "0.10.0", "vllm-ascend": "0.10.0", "torch": "2.6.0"}

    def version_reader(name: str) -> str:
        if name not in fake_versions:
            raise PackageNotFoundError(name)
        return fake_versions[name]

    # Default config: records observed values without blocking even if torch-npu is missing.
    default_cfg = VllmAscendConfig(model="demo")
    observed_versions = default_cfg.check_versions(version_reader=version_reader)
    assert observed_versions["vllm"] == "0.10.0"
    assert observed_versions["torch-npu"] is None
    observed_paths = default_cfg.check_source_roots({pkg_name: mods[pkg_name]})
    assert "vllm" in observed_paths and "vllm_ascend" in observed_paths

    # Opt-in strict expected_versions: matching passes, mismatched fails with restart_required.
    strict_ok = VllmAscendConfig(
        model="demo",
        expected_versions={"vllm": "0.10.0", "torch": "2.6.0"},
        source_roots={pkg_name: str(pkg_dir)},
    )
    assert strict_ok.check_versions(version_reader=version_reader)["vllm"] == "0.10.0"
    assert strict_ok.check_source_roots({pkg_name: mods[pkg_name]})[pkg_name] == str(
        pkg_dir.resolve()
    )

    strict_bad_ver = VllmAscendConfig(
        model="demo",
        expected_versions={"vllm": "9.9.9"},
    )
    with pytest.raises(BoxError) as exc_info:
        strict_bad_ver.check_versions(version_reader=version_reader)
    assert exc_info.value.code == "restart_required"

    other_dir = tmp_path / "other_root"
    other_dir.mkdir()
    strict_bad_root = VllmAscendConfig(
        model="demo",
        source_roots={pkg_name: str(other_dir)},
    )
    with pytest.raises(BoxError) as exc_info:
        strict_bad_root.check_source_roots({pkg_name: mods[pkg_name]})
    assert exc_info.value.code == "binding_mismatch"


# ---------------------------------------------------------------------------
# 2. Five operations & patch stack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "engine_args",
    [{}, {"speculative_config": {"method": "mtp", "num_speculative_tokens": 1}}],
    ids=["standard", "speculative"],
)
def test_five_operations_repeatable_and_multi_token_witness(tmp_path, monkeypatch, engine_args):
    lab, _, runner_mod, _, _ = _build_stack(tmp_path, monkeypatch, engine_args=engine_args)
    box = Box(lab)
    try:
        base_src = _ok(box.source(runner_mod))
        tree = _parse(base_src["source"], "runner.py")
        canonical_base = _code_hash(
            _code(_compile(tree, "runner.py"), _node(tree, "FakeNPUModelRunner.step_tokens"))
        )
        assert base_src["source_hash"] == source_hash(base_src["source"])
        assert base_src["bindings"]["FakeNPUModelRunner.step_tokens"]["code_hash"] == canonical_base

        # Base repeatable multi-token A/A check.
        check_1 = box.check("generate", {"prompt": "abcde", "sampling_params": {"max_tokens": 4}})
        check_2 = box.check("generate", {"prompt": "abcde", "sampling_params": {"max_tokens": 4}})
        assert box.accept_evidence(check_1) and box.accept_evidence(check_2)
        d1, d2 = _ok(check_1), _ok(check_2)
        assert d1["output"]["token_ids"] == d2["output"]["token_ids"] == [30, 31, 32, 33]
        assert d1["witnesses"][f"{runner_mod}:FakeNPUModelRunner.step_tokens"]["calls"] == 1
        base_binding_hash = d1["witnesses"][f"{runner_mod}:FakeNPUModelRunner.step_tokens"][
            "code_hash"
        ]

        # Equivalent rewrite: output identical, code_hash changes, calls > 0.
        equiv = _patch_for(
            box,
            runner_mod,
            "equiv",
            "return [base + i for i in range(max_tokens)]",
            "out = [base + i for i in range(max_tokens)]\n        return out",
            ("FakeNPUModelRunner.step_tokens",),
        )
        _ok(box.install(equiv))
        d_equiv = _ok(
            box.check("generate", {"prompt": "abcde", "sampling_params": {"max_tokens": 4}})
        )
        assert d_equiv["output"]["token_ids"] == [30, 31, 32, 33]
        assert d_equiv["witnesses"][f"{runner_mod}:FakeNPUModelRunner.step_tokens"]["calls"] == 1
        assert (
            d_equiv["witnesses"][f"{runner_mod}:FakeNPUModelRunner.step_tokens"]["code_hash"]
            != base_binding_hash
        )

        # Visible rewrite: multi-token output changes and calls > 0.
        visible = _patch_for(
            box,
            runner_mod,
            "visible",
            "out = [base + i for i in range(max_tokens)]\n        return out",
            "out = [base + i + 100 for i in range(max_tokens)]\n        return out",
            ("FakeNPUModelRunner.step_tokens",),
        )
        _ok(box.install(visible))
        d_vis = _ok(
            box.check("generate", {"prompt": "abcde", "sampling_params": {"max_tokens": 4}})
        )
        assert d_vis["output"]["token_ids"] == [130, 131, 132, 133]
        assert d_vis["witnesses"][f"{runner_mod}:FakeNPUModelRunner.step_tokens"]["calls"] == 1

        # Uninstall all back to base: canonical code_hash matches original base exactly.
        _ok(box.uninstall("equiv"))
        restored_src = _ok(box.source(runner_mod))
        assert restored_src["source_hash"] == base_src["source_hash"]
        assert restored_src["bindings"]["FakeNPUModelRunner.step_tokens"]["code_hash"] == (
            base_binding_hash
        )
        assert _ok(
            box.check("generate", {"prompt": "abcde", "sampling_params": {"max_tokens": 4}})
        )["output"]["token_ids"] == [30, 31, 32, 33]

        # reset("state") keeps active code intact and bumps generation.
        gen_before = box.identity.generation
        reset_details = _ok(box.reset("state"))
        assert reset_details["patch_stack"] == []
        assert box.identity.generation == gen_before + 1
        assert _ok(
            box.check("generate", {"prompt": "abcde", "sampling_params": {"max_tokens": 4}})
        )["output"]["token_ids"] == [30, 31, 32, 33]
    finally:
        box.close()


def test_chained_patches_and_selective_uninstall(tmp_path, monkeypatch):
    lab, _, runner_mod, layers_mod, _ = _build_stack(tmp_path, monkeypatch)
    box = Box(lab)
    try:
        base_runner = _ok(box.source(runner_mod))
        base_layers = _ok(box.source(layers_mod))
        base_tokens = _ok(box.check("generate", {"prompt": "abc"}))["output"]["token_ids"]
        assert base_tokens == [26, 27, 28]

        p1 = _patch_for(
            box, layers_mod, "p1", "return value + 10", "return value + 20", ("bias",)
        )
        _ok(box.install(p1))
        after_p1_layers = _ok(box.source(layers_mod))
        tokens_p1 = _ok(box.check("generate", {"prompt": "abc"}))["output"]["token_ids"]
        assert tokens_p1 == [46, 47, 48]

        p2 = _patch_for(
            box,
            runner_mod,
            "p2",
            "return [base + i for i in range(max_tokens)]",
            "return [base + i + 1000 for i in range(max_tokens)]",
            ("FakeNPUModelRunner.step_tokens",),
        )
        _ok(box.install(p2))
        after_p2_runner = _ok(box.source(runner_mod))
        tokens_p2 = _ok(box.check("generate", {"prompt": "abc"}))["output"]["token_ids"]
        assert tokens_p2 == [1046, 1047, 1048]

        p3 = _patch_for(
            box, layers_mod, "p3", "return value + 20", "return value + 30", ("bias",)
        )
        _ok(box.install(p3))
        tokens_p3 = _ok(box.check("generate", {"prompt": "abc"}))["output"]["token_ids"]
        assert tokens_p3 == [1066, 1067, 1068]

        # LIFO top uninstall removes p3 only.
        assert _ok(box.uninstall())["removed_patch_ids"] == ["p3"]
        assert _ok(box.source(layers_mod))["bindings"] == after_p1_layers["bindings"]
        assert _ok(box.source(runner_mod))["bindings"] == after_p2_runner["bindings"]
        assert _ok(box.check("generate", {"prompt": "abc"}))["output"]["token_ids"] == tokens_p2

        # Re-install p3 then selectively uninstall p2 (unwinds p3 and p2, preserving p1).
        p3_again = replace(p3, generation=box.identity.generation)
        _ok(box.install(p3_again))
        assert _ok(box.uninstall("p2"))["removed_patch_ids"] == ["p3", "p2"]
        assert _ok(box.source(runner_mod))["bindings"] == base_runner["bindings"]
        assert _ok(box.source(layers_mod))["bindings"] == after_p1_layers["bindings"]
        assert _ok(box.check("generate", {"prompt": "abc"}))["output"]["token_ids"] == tokens_p1

        # Final uninstall restores both modules to exact initial base.
        assert _ok(box.uninstall("p1"))["removed_patch_ids"] == ["p1"]
        assert _ok(box.source(layers_mod))["bindings"] == base_layers["bindings"]
        assert _ok(box.source(runner_mod))["bindings"] == base_runner["bindings"]
        assert _ok(box.check("generate", {"prompt": "abc"}))["output"]["token_ids"] == base_tokens
    finally:
        box.close()


def test_repeated_install_uninstall_cycles(tmp_path, monkeypatch):
    lab, _, _, layers_mod, _ = _build_stack(tmp_path, monkeypatch)
    box = Box(lab)
    try:
        base_src = _ok(box.source(layers_mod))
        base_tokens = _ok(box.check("generate", {"prompt": "abcd"}))["output"]["token_ids"]
        assert base_tokens == [28, 29, 30]

        for cycle in range(1, 13):
            patch = _patch_for(
                box,
                layers_mod,
                f"cycle-{cycle}",
                "return value + 10",
                f"return value + {10 + cycle}",
                ("bias",),
            )
            _ok(box.install(patch))
            binding = lab.service.endpoint.log.modules[layers_mod].bindings["bias"]
            assert _hit_hook_count(binding.live_code) == 1
            assert _hit_hook_count(binding.canonical_code) == 0

            checked = _ok(box.check("generate", {"prompt": "abcd"}))
            expected_first = (4 + 10 + cycle) * 2
            assert checked["output"]["token_ids"] == [
                expected_first,
                expected_first + 1,
                expected_first + 2,
            ]
            assert checked["witnesses"][f"{layers_mod}:bias"]["calls"] == 1

            _ok(box.uninstall())
            assert _hit_hook_count(binding.live_code) == 1
            after = _ok(box.source(layers_mod))
            assert after["source_hash"] == base_src["source_hash"]
            assert after["bindings"] == base_src["bindings"]
            assert _ok(box.check("generate", {"prompt": "abcd"}))["output"]["token_ids"] == (
                base_tokens
            )
    finally:
        box.close()


# ---------------------------------------------------------------------------
# 3. Anti silent no-op
# ---------------------------------------------------------------------------


def test_unentered_target_reports_zero_witness(tmp_path, monkeypatch):
    lab, _, runner_mod, layers_mod, extra_mod = _build_stack(tmp_path, monkeypatch)
    box = Box(lab)
    try:
        gen = _ok(
            box.check(
                "generate",
                {
                    "prompt": "hello",
                    "observe_targets": [
                        f"{runner_mod}:FakeNPUModelRunner.pool",
                        f"{layers_mod}:LinearLayer.unused_aux",
                        f"{extra_mod}:helper",
                    ],
                },
            )
        )
        witnesses = gen["witnesses"]
        assert witnesses[f"{runner_mod}:FakeNPUModelRunner.step_tokens"]["hit"] is True
        assert witnesses[f"{runner_mod}:FakeNPUModelRunner.step_tokens"]["calls"] == 1
        for unentered in (
            f"{runner_mod}:FakeNPUModelRunner.pool",
            f"{layers_mod}:LinearLayer.unused_aux",
            f"{extra_mod}:helper",
        ):
            assert witnesses[unentered]["hit"] is False
            assert witnesses[unentered]["calls"] == 0

        # Tokenize control group must execute zero model/runner targets.
        tok = _ok(
            box.check(
                "tokenize",
                {
                    "prompt": "hello",
                    "observe_targets": [f"{runner_mod}:FakeNPUModelRunner.step_tokens"],
                },
            )
        )
        assert tok["output"]["internal_id"] is None
        assert tok["output"]["token_ids"] == [ord(c) for c in "hello"]
        assert tok["witnesses"][f"{runner_mod}:FakeNPUModelRunner.step_tokens"]["hit"] is False
        assert tok["witnesses"][f"{runner_mod}:FakeNPUModelRunner.step_tokens"]["calls"] == 0
    finally:
        box.close()


# ---------------------------------------------------------------------------
# 4. Eager boundary detection
# ---------------------------------------------------------------------------


def _eager_worker_stub():
    runner = NS(is_pooling_model=False, cudagraph_manager=NS(cudagraph_mode="NONE", graphs={}))
    worker = _make_worker(runner, enforce_eager=True)
    ascend = NS(
        xlite_graph_config=NS(enabled=False),
        ascend_compilation_config=NS(enable_npugraph_ex=False),
    )
    return worker, ascend


def test_graph_and_unsupported_topology_refused():
    # Pure eager with enforce_eager=True is admitted.
    worker, ascend = _eager_worker_stub()
    assert detect_graph_mode(worker, ascend_config=ascend) is None
    validate_eager_worker(worker, ascend_config=ascend, visible_device_count=1)

    # Pure eager with enforce_eager=False + explicit NONE compilation & cudagraph modes is admitted.
    worker_explicit, ascend_explicit = _eager_worker_stub()
    worker_explicit.vllm_config.model_config.enforce_eager = False
    worker_explicit.vllm_config.compilation_config = NS(mode="NONE", cudagraph_mode="NONE")
    assert detect_graph_mode(worker_explicit, ascend_config=ascend_explicit) is None
    validate_eager_worker(worker_explicit, ascend_config=ascend_explicit, visible_device_count=1)

    # Pre-populated empty key buckets (e.g. {PIECEWISE: set(), FULL: set()})
    # must NOT trigger false graph refusal in eager mode.
    worker_empty_keys, ascend_empty_keys = _eager_worker_stub()
    worker_empty_keys.model_runner.cudagraph_dispatcher = NS(
        cudagraph_keys={"PIECEWISE": set(), "FULL": set()},
        graphs={"PIECEWISE": {}, "FULL": {}},
    )
    worker_empty_keys.model_runner.aclgraph_dispatcher = NS(
        cudagraph_keys={"PIECEWISE": set(), "FULL": set()},
    )
    worker_empty_keys.model_runner.graph_runners = {"PIECEWISE": {}, "FULL": {}}
    assert detect_graph_mode(worker_empty_keys, ascend_config=ascend_empty_keys) is None
    validate_eager_worker(
        worker_empty_keys, ascend_config=ascend_empty_keys, visible_device_count=1
    )

    worker_npugraph, ascend_npugraph = _eager_worker_stub()
    ascend_npugraph.ascend_compilation_config.enable_npugraph_ex = True
    worker_npugraph.vllm_config.additional_config = {
        "ascend_compilation_config": {"enable_npugraph_ex": True}
    }
    assert detect_graph_mode(worker_npugraph, ascend_config=ascend_npugraph) is None
    validate_eager_worker(worker_npugraph, ascend_config=ascend_npugraph, visible_device_count=1)

    # Every graph/compilation/topology violation must fail closed with restart_required.
    mutations = [
        lambda w, a: setattr(w.vllm_config, "compilation_config", None)
        or setattr(w.vllm_config.model_config, "enforce_eager", False),
        lambda w, a: setattr(w.vllm_config.compilation_config, "mode", 3),
        lambda w, a: setattr(
            w.vllm_config.compilation_config, "cudagraph_mode", "FULL_DECODE_ONLY"
        ),
        lambda w, a: setattr(a.xlite_graph_config, "enabled", True),
        lambda w, a: setattr(
            w.vllm_config, "additional_config", {"xlite_graph_config": {"enabled": True}}
        ),
        lambda w, a: setattr(w.model_runner.cudagraph_manager, "cudagraph_mode", "PIECEWISE"),
        lambda w, a: setattr(w.model_runner.cudagraph_manager, "graphs", {1: object()}),
        lambda w, a: setattr(w.model_runner, "graph_runners", {1: object()}),
        lambda w, a: setattr(
            w.model_runner,
            "cudagraph_dispatcher",
            NS(cudagraph_keys={"PIECEWISE": {1}, "FULL": set()}),
        ),
        lambda w, a: setattr(
            w.model_runner,
            "cudagraph_dispatcher",
            NS(cudagraph_keys={"PIECEWISE": set(), "FULL": {0}}),
        ),
        lambda w, a: setattr(
            w.model_runner,
            "aclgraph_dispatcher",
            NS(cudagraph_keys={"PIECEWISE": set(), "FULL": {(1, 0)}}),
        ),
        lambda w, a: setattr(w, "rank", 1),
        lambda w, a: setattr(w, "device", NS(type="cuda", index=0)),
        lambda w, a: setattr(w.vllm_config.parallel_config, "tensor_parallel_size", 2),
        lambda w, a: setattr(w.vllm_config.parallel_config, "pipeline_parallel_size", 2),
        lambda w, a: setattr(w.vllm_config.parallel_config, "data_parallel_size", 2),
        lambda w, a: setattr(w.vllm_config.parallel_config, "prefill_context_parallel_size", 2),
        lambda w, a: setattr(w.vllm_config.parallel_config, "decode_context_parallel_size", 2),
        lambda w, a: setattr(w.vllm_config.parallel_config, "enable_expert_parallel", True),
        lambda w, a: setattr(w.vllm_config, "kv_transfer_config", NS()),
        lambda w, a: setattr(w.model_runner, "is_pooling_model", True),
    ]
    for mutate in mutations:
        w, a = _eager_worker_stub()
        mutate(w, a)
        with pytest.raises(BoxError) as exc_info:
            validate_eager_worker(w, ascend_config=a, visible_device_count=1)
        assert exc_info.value.code == "restart_required"

    # Multi-NPU visible count must also be rejected.
    w, a = _eager_worker_stub()
    with pytest.raises(BoxError) as exc_info:
        validate_eager_worker(w, ascend_config=a, visible_device_count=2)
    assert exc_info.value.code == "restart_required"


@pytest.mark.parametrize("source", ["additional_config", "ascend_config"])
def test_aclgraph_npugraph_ex_admission(monkeypatch, source):
    class NPUWorker(NS):
        pass

    class ModelCudaGraphManager(NS):
        pass

    class ModelState:
        pass

    modes = NS(NONE="NONE", FULL_DECODE_ONLY="FULL_DECODE_ONLY", FULL="FULL")

    class Descriptor:
        cg_mode = modes.FULL
        num_tokens = 1

    graph = ModelCudaGraphManager(
        graphs={Descriptor(): object()},
        _graphs_captured=True,
        pool=object(),
        run_fullgraph=lambda desc: None,
        dispatch=lambda num_reqs, num_tokens: None,
    )
    runner = NS(cudagraph_manager=graph, model_state=ModelState(), attn_groups=())
    worker = NPUWorker(**vars(_make_worker(runner, enforce_eager=False)))
    worker.vllm_config.compilation_config.cudagraph_mode = modes.FULL_DECODE_ONLY
    ascend = NS(ascend_compilation_config=NS())

    for name, fields in {
        "vllm.config": dict(CUDAGraphMode=modes, set_current_vllm_config=nullcontext),
        "vllm.v1.worker.gpu.cudagraph_utils": dict(ModelCudaGraphManager=ModelCudaGraphManager),
        "vllm.v1.worker.gpu.model_states.interface": dict(ModelState=ModelState),
        "vllm_ascend.ascend_config": dict(get_ascend_config=lambda: ascend),
        "vllm_ascend.worker.worker": dict(NPUWorker=NPUWorker),
        "vllm_ascend.compilation.acl_graph": dict(get_graph_params=object),
        "vllm_ascend.utils": dict(use_updatable_graph=lambda backend: True),
        "vllm_ascend.worker.v2.aclgraph_utils": dict(_get_graph_update_backend=lambda groups: None),
    }.items():
        module = ModuleType(name)
        vars(module).update(fields)
        monkeypatch.setitem(sys.modules, name, module)

    backend = AscendDeviceBackend(npu=NS(device_count=lambda: 1))
    config = VllmAscendConfig(model="fake-model", engine_args={"enforce_eager": False})

    def set_compilation_flags(**flags):
        if source == "additional_config":
            worker.vllm_config.additional_config["ascend_compilation_config"] = flags
        else:
            ascend.ascend_compilation_config = NS(**flags)

    set_compilation_flags(enable_npugraph_ex=True)
    assert backend.graph_recapture(worker, config) is not None

    worker.vllm_config.compilation_config.mode = 3
    with pytest.raises(BoxError, match="requires plain V2 FULL_DECODE_ONLY") as exc_info:
        backend.graph_recapture(worker, config)
    assert exc_info.value.code == "restart_required"
    worker.vllm_config.compilation_config.mode = 0

    static_flags = {"enable_static_kernel": True}
    if source == "ascend_config":
        static_flags["enable_npugraph_ex"] = True
    set_compilation_flags(**static_flags)
    with pytest.raises(BoxError, match="enable_static_kernel is enabled") as exc_info:
        backend.graph_recapture(worker, config)
    assert exc_info.value.code == "restart_required"

    set_compilation_flags(enable_npugraph_ex=True)
    ascend.xlite_graph_config = NS(enabled=True)
    with pytest.raises(BoxError, match="xlite_graph_config is enabled") as exc_info:
        backend.graph_recapture(worker, config)
    assert exc_info.value.code == "restart_required"


# ---------------------------------------------------------------------------
# 5. Two-tier error classification & isolation
# ---------------------------------------------------------------------------


def test_recoverable_errors_do_not_isolate_frontend(tmp_path, monkeypatch):
    lab, _, runner_mod, layers_mod, _ = _build_stack(tmp_path, monkeypatch)
    box = Box(lab)
    try:
        # 1. Invalid workload payload -> invalid_request, no isolation, cache untouched.
        assert _ok(box.check("generate", {"bad_key": 1}), "invalid_request")
        assert _ok(box.check("generate", {"prompt": ""}), "invalid_request")
        assert _ok(box.check("unknown_wl", {"prompt": "hi"}), "invalid_request")
        assert not lab.frontend.isolated and lab.engine.reset_prefix_cache_calls == 0

        # 2. Syntax error & forbidden AST change -> restart_required, no isolation.
        layers_info = _ok(box.source(layers_mod))
        bad_syntax = PatchSpec(
            "bad-syntax",
            layers_mod,
            box.identity.instance_id,
            box.identity.generation,
            layers_info["source_hash"],
            ("bias",),
            "def bias(value):\n    return (\n",
        )
        assert _ok(box.install(bad_syntax), "restart_required")

        forbidden_ast = _patch_for(
            box,
            layers_mod,
            "forbidden-import",
            "return value + 10",
            "import os\n    return value + 10",
            ("bias",),
        )
        assert _ok(box.install(forbidden_ast), "restart_required")
        assert not lab.frontend.isolated
        assert lab.engine.reset_prefix_cache_calls == 0
        assert lab.engine.cache == {"warm-prefix": "live-blocks"}

        # 3. Stale base_hash and stale generation -> base_mismatch, no isolation.
        stale_hash = replace(
            _patch_for(
                box, layers_mod, "stale-h", "return value + 10", "return value + 11", ("bias",)
            ),
            base_hash="0" * 64,
        )
        assert _ok(box.install(stale_hash), "base_mismatch")
        stale_gen = replace(
            _patch_for(
                box, layers_mod, "stale-g", "return value + 10", "return value + 11", ("bias",)
            ),
            generation=box.identity.generation + 99,
        )
        assert _ok(box.install(stale_gen), "base_mismatch")
        assert not lab.frontend.isolated and lab.engine.reset_prefix_cache_calls == 0

        # 4. Single inference exception -> workload_error, disarmed, no isolation.
        lab.engine.raise_on_generate = RuntimeError("single request failure")
        failed_check = box.check("generate", {"prompt": "hello"})
        assert failed_check["code"] == "workload_error"
        assert failed_check["phase"] == "rejected"
        assert not lab.frontend.isolated
        assert lab.service.observation is None
        assert lab.engine.cache == {"warm-prefix": "live-blocks"}

        # 5. Pre-commit client disconnect and malformed frames over a real Unix socket.
        disconnect_patch = _patch_for(
            box,
            layers_mod,
            "disconnect-preflight",
            "return value + 10",
            "return value + 12",
            ("bias",),
        )

        async def exercise_socket_recoverable():
            with TemporaryDirectory(prefix="bx-") as sock_dir:
                sock_path = Path(sock_dir) / "recoverable.sock"
                server = await asyncio.start_unix_server(lab.frontend.connection, path=sock_path)
                async with server:
                    # Malformed JSON frame
                    r, w = await asyncio.open_unix_connection(str(sock_path))
                    w.write(b'{"schema_version":1,"broken\n')
                    await w.drain()
                    reply = decode((await r.readline())[:-1])
                    assert reply["code"] == "malformed"
                    w.close()
                    await w.wait_closed()

                    # Client disconnects before sending a newline / complete frame
                    r, w = await asyncio.open_unix_connection(str(sock_path))
                    w.write(b'{"partial":')
                    await w.drain()
                    w.close()
                    await w.wait_closed()
                    await asyncio.sleep(0.02)
                    assert not lab.frontend.isolated

                    # Client disconnects during preflight BEFORE commit enters
                    lab.engine.prepare_gate = asyncio.Event()
                    lab.engine.prepare_entered = asyncio.Event()
                    cmd = Command(
                        "install",
                        uuid4().hex,
                        uuid4().hex,
                        monotonic() + 5.0,
                        box.identity,
                        disconnect_patch.payload(),
                    )
                    r, w = await asyncio.open_unix_connection(str(sock_path))
                    w.write(cmd.wire() + b"\n")
                    await w.drain()
                    await asyncio.wait_for(lab.engine.prepare_entered.wait(), timeout=2.0)
                    w.close()
                    await w.wait_closed()
                    await asyncio.sleep(0.05)
                    lab.engine.prepare_gate.set()
                    await asyncio.sleep(0.02)
                    lab.engine.prepare_gate = None
                    lab.engine.prepare_entered = None
                    assert not lab.frontend.isolated
                    assert not lab.engine.paused
                    assert lab.engine.reset_prefix_cache_calls == 0

        asyncio.run(exercise_socket_recoverable())

        # 6. After all recoverable errors, valid install + check still succeeds cleanly!
        valid = _patch_for(
            box,
            layers_mod,
            "after-recoverable",
            "return value + 10",
            "return value + 25",
            ("bias",),
        )
        _ok(box.install(valid))
        ok_check = box.check("generate", {"prompt": "hello"})
        assert box.accept_evidence(ok_check)
        assert _ok(ok_check)["output"]["token_ids"] == [60, 61, 62]
    finally:
        box.close()


def test_post_cache_clear_failure_and_timeout_isolate_until_respawn(tmp_path, monkeypatch):
    # A. Failure after reset_prefix_cache() isolates until respawn even after bytecode rollback.
    lab, _, runner_mod, layers_mod, _ = _build_stack(tmp_path, monkeypatch)
    box = Box(lab)
    try:
        old_id = box.identity
        old_check = box.check("generate", {"prompt": "hello"})
        assert box.accept_evidence(old_check)

        async def fail_commit(method, args, timeout):
            if method == "box_exchange" and args[1] is True:
                # Simulate worker returning rolled_back after prefix cache was already cleared.
                cmd = Command.parse(args[0])
                from inferrsi.box.protocol import receipt

                return [
                    encode(
                        receipt(
                            cmd,
                            replace(
                                old_id,
                                generation=old_id.generation + 1,
                                activation_id=uuid4().hex,
                            ),
                            "rolled_back",
                            phase="rolled_back",
                            details={
                                "reason": "injected post-cache failure",
                                "restored_request_state": True,
                            },
                        )
                    )
                ]
            return None

        lab.engine.rpc_override = fail_commit
        patch = _patch_for(
            box, layers_mod, "post-cache-fail", "return value + 10", "return value + 40", ("bias",)
        )
        failed = box.install(patch)
        assert failed["code"] == "in_doubt"
        assert box.isolated and lab.frontend.isolated
        assert lab.engine.reset_prefix_cache_calls == 1
        assert box.source(layers_mod)["code"] == "in_doubt"
        assert not box.accept_evidence(old_check)

        # Respawn refuses if old domain cleanup is not verified.
        lab.fail_cleanup = True
        assert box.reset("respawn")["code"] == "in_doubt"
        assert box.isolated
        lab.fail_cleanup = False
        assert _ok(box.reset("respawn"))["old_domain_empty"] is True
        assert not box.isolated
        assert box.identity.instance_id != old_id.instance_id
        assert not box.accept_evidence(old_check)
        restored = _ok(box.check("generate", {"prompt": "hello"}))
        assert restored["output"]["token_ids"] == [30, 31, 32]
    finally:
        box.close()

    # B. RPC response count mismatch and timeout isolate frontend.
    for fault_kind in ("rpc_mismatch", "rpc_timeout", "worker_crash"):
        fault_lab, _, _, fault_layers, _ = _build_stack(tmp_path, monkeypatch)
        fault_box = Box(fault_lab)
        try:
            async def inject_fault(method, args, timeout):
                if method == "box_prepare":
                    if fault_kind == "rpc_mismatch":
                        return []
                    if fault_kind == "rpc_timeout":
                        raise TimeoutError("RPC timed out")
                    raise OSError("worker process exited")
                return None

            fault_lab.engine.rpc_override = inject_fault
            patch = _patch_for(
                fault_box,
                fault_layers,
                f"fault-{fault_kind}",
                "return value + 10",
                "return value + 50",
                ("bias",),
            )
            assert fault_box.install(patch)["code"] == "in_doubt"
            assert fault_box.isolated and fault_lab.frontend.isolated
            assert fault_box.source(fault_layers)["code"] == "in_doubt"
            assert _ok(fault_box.reset("respawn"))["old_domain_empty"] is True
            assert not fault_box.isolated
        finally:
            fault_box.close()

    # C. Late delivery triggers in_doubt isolation and retains diagnostic until respawn.
    late_lab, _, _, late_layers, _ = _build_stack(tmp_path, monkeypatch)
    late_box = Box(late_lab, timeout=0.3)
    try:
        before_check = late_box.check("generate", {"prompt": "hello"})
        assert late_box.accept_evidence(before_check)
        patch = _patch_for(
            late_box, late_layers, "late", "return value + 10", "return value + 60", ("bias",)
        )
        late_lab.delay_reply = True
        late_res = late_box.install(patch)
        assert late_res["code"] == "in_doubt" and late_box.isolated
        assert any(d["reason"] == "late_receipt" for d in late_box.diagnostics)
        assert not late_box.accept_evidence(before_check)
        assert _ok(late_box.reset("respawn"))["old_domain_empty"] is True
        assert _ok(late_box.check("generate", {"prompt": "hello"}))["output"]["token_ids"] == [
            30,
            31,
            32,
        ]
    finally:
        late_box.close()


def test_first_time_activation_failure_with_prefix_cache_disabled_isolates_worker_and_frontend(
    tmp_path, monkeypatch
):
    """When prefix caching is off, failed first-time activation must isolate worker & frontend."""
    lab, _, runner_mod, layers_mod, _ = _build_stack(
        tmp_path,
        monkeypatch,
        engine_args={"enable_prefix_caching": False},
    )
    box = Box(lab)
    try:
        layers_module = sys.modules[layers_mod]
        orig_bias_code = layers_module.bias.__code__
        orig_project_code = layers_module.LinearLayer.project.__code__
        created: list[ManagedModule] = []

        class _FailOncePartialActivateModule(ManagedModule):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.activate_calls = 0

            def activate(self) -> None:
                self.activate_calls += 1
                if self.activate_calls == 1:
                    # Write one function's live code before raising mid-activation.
                    binding = self.bindings["bias"]
                    binding.function.__code__ = binding.live_code
                    raise RuntimeError("injected partial activation failure")
                super().activate()

        orig_resolve = lab.service._resolve_module

        def faulty_resolve(module_name: str, *, instrument: bool = False) -> ManagedModule:
            if module_name == layers_mod and not instrument:
                mod = sys.modules[module_name]
                root = lab.service._source_root_for(module_name, mod, record_observed=False)
                targets = discover_targets(
                    root,
                    mod,
                    allow_target=lambda t: lab.service.config.is_target_allowed(module_name, t),
                )
                managed = _FailOncePartialActivateModule(root, mod, targets, instrument=False)
                created.append(managed)
                return managed
            return orig_resolve(module_name, instrument=instrument)

        monkeypatch.setattr(lab.service, "_resolve_module", faulty_resolve)
        lab.service.endpoint.log.module_resolver = faulty_resolve

        # Read-only source works and does not trigger activation.
        src_info = _ok(box.source(layers_mod))
        assert layers_mod not in lab.service.endpoint.log.modules
        assert layers_module.bias.__code__ is orig_bias_code

        # Spy on raw worker reply returned by box_exchange.
        raw_worker_replies: list[dict] = []

        async def spy_exchange(method, args, timeout):
            if method == "box_exchange":
                raw = lab.service.exchange(*args)
                raw_worker_replies.append(decode(raw))
                return [raw]
            return None

        lab.engine.rpc_override = spy_exchange
        lab.engine.calls.clear()

        patch = PatchSpec(
            "fail-first-activate",
            layers_mod,
            box.identity.instance_id,
            box.identity.generation,
            src_info["source_hash"],
            ("bias",),
            src_info["source"].replace("return value + 10", "return value + 77", 1),
        )
        install_cmd = Command(
            "install",
            uuid4().hex,
            uuid4().hex,
            monotonic() + 5.0,
            box.identity,
            patch.payload(),
        )
        frontend_reply = decode(asyncio.run(lab.frontend.handle(install_cmd.wire())))

        # 1. Worker/Endpoint receipt itself must be in_doubt (never rolled_back).
        assert len(raw_worker_replies) == 1
        assert raw_worker_replies[0]["code"] == "in_doubt"
        assert raw_worker_replies[0]["phase"] == "in_doubt"
        assert lab.service.endpoint._isolated is True
        assert layers_mod not in lab.service.endpoint.log.modules
        # The failing instance was created on commit (after preflight); activate ran once only.
        commit_managed = created[-1]
        assert commit_managed.activate_calls == 1
        assert commit_managed.instrumented is False
        assert layers_module.bias.__code__ is orig_bias_code
        assert layers_module.LinearLayer.project.__code__ is orig_project_code

        # 2. Frontend (with prefix caching disabled) must isolate and NOT resume generation.
        assert frontend_reply["code"] == "in_doubt"
        assert frontend_reply["phase"] == "in_doubt"
        assert lab.frontend.isolated is True
        assert lab.engine.paused is True
        assert "resume" not in lab.engine.calls
        assert lab.engine.reset_prefix_cache_calls == 0

        # 3. Frontend refuses subsequent requests without invoking generation.
        next_check_cmd = Command(
            "check",
            uuid4().hex,
            uuid4().hex,
            monotonic() + 5.0,
            box.identity,
            {"workload": "generate", "input": {"prompt": "hello"}},
        )
        refused = decode(asyncio.run(lab.frontend.handle(next_check_cmd.wire())))
        assert refused["code"] == "in_doubt"
        assert refused["phase"] == "in_doubt"
        assert "generate" not in lab.engine.calls
    finally:
        box.close()

    # Contrast: verified rollback on an already-registered module with prefix cache disabled
    # still resumes generation cleanly and keeps endpoint/frontend unisolated.
    rb_lab, _, rb_runner, _, _ = _build_stack(
        tmp_path,
        monkeypatch,
        engine_args={"enable_prefix_caching": False},
    )
    rb_box = Box(rb_lab)
    try:
        orig_reset = rb_lab.service.state.reset
        fail_once = {"armed": True}

        def fail_once_reset():
            if fail_once["armed"]:
                fail_once["armed"] = False
                raise RuntimeError("injected worker reset failure")
            return orig_reset()

        monkeypatch.setattr(rb_lab.service.state, "reset", fail_once_reset)
        rb_patch = _patch_for(
            rb_box,
            rb_runner,
            "rb-runner",
            "return [base + i for i in range(max_tokens)]",
            "return [base + i + 5 for i in range(max_tokens)]",
            ("FakeNPUModelRunner.step_tokens",),
        )
        rb_reply = rb_box.install(rb_patch)
        assert rb_reply["code"] == "rolled_back"
        assert rb_reply["phase"] == "rolled_back"
        assert rb_lab.service.endpoint._isolated is False
        assert rb_lab.frontend.isolated is False
        assert rb_lab.engine.paused is False
        assert _ok(rb_box.check("generate", {"prompt": "hello"}))["output"]["token_ids"] == [
            30,
            31,
            32,
        ]
    finally:
        rb_box.close()


def test_vllm_ascend_lab_subprocess_supervision_and_cleanup(tmp_path):
    """Verify VllmAscendLab process-domain startup, control socket, and domain_empty cleanup."""
    if os.name == "nt" or not hasattr(socket, "AF_UNIX"):
        pytest.skip("Unix domain sockets required")

    helper_pkg = tmp_path / "fake_runtime_pkg"
    helper_pkg.mkdir()
    (helper_pkg / "__init__.py").write_text("", encoding="utf-8")
    (helper_pkg / "target_mod.py").write_text(
        "def compute(x):\n    return x + 1\n", encoding="utf-8"
    )
    (helper_pkg / "stub_runtime.py").write_text(
        '''\
import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

from inferrsi.box.protocol import MAX_MESSAGE_BYTES, Identity
from inferrsi.box.repos.vllm_ascend.config import VllmAscendConfig
from inferrsi.box.repos.vllm_ascend.runtime import VllmAscendFrontend
from inferrsi.box.repos.vllm_ascend.worker import _WorkerService
import fake_runtime_pkg.target_mod as target_mod


class FakeNPU:
    index = None
    def device(self, d):
        from contextlib import contextmanager
        @contextmanager
        def ctx():
            self.index = d.index
            try:
                yield
            finally:
                self.index = None
        return ctx()
    def current_device(self):
        return self.index


class MiniEngine:
    def __init__(self, service):
        self.service = service
    async def collective_rpc(self, method, args=(), timeout=None):
        mapping = {
            "box_prepare": self.service.prepare,
            "box_cancel_prepare": self.service.cancel_prepare,
            "box_exchange": self.service.exchange,
            "box_arm": self.service.arm,
            "box_abort_arm": self.service.abort_arm,
            "box_finish": self.service.finish,
        }
        return [mapping[method](*args)]
    async def add_request(self, external_id, prompt, params):
        val = target_mod.compute(len(prompt))
        async def get():
            out = NS(token_ids=[val], text=str(val))
            return NS(request_id=external_id, finished=True, outputs=[out])
        return NS(request_id=external_id + "-12345678", get=get, close=lambda: None)
    def get_tokenizer(self):
        return NS(encode=lambda p: [len(p)])
    async def pause_generation(self, **kwargs):
        pass
    async def resume_generation(self):
        pass
    async def reset_prefix_cache(self):
        return True


async def main(config_path: Path):
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = VllmAscendConfig.from_dict(raw["config"])
    ident = Identity.parse(raw["identity"])
    runner = NS(execute_model_state=None, is_pooling_model=False)
    worker = NS(
        rank=0,
        device=NS(type="npu", index=0, __str__=lambda s: "npu:0"),
        model_runner=runner,
        synchronize_device=lambda: None,
    )
    service = _WorkerService(
        worker,
        FakeNPU(),
        cfg,
        ident,
        lambda: None,
        prefix_cache_enabled=cfg.prefix_caching_enabled,
        observed_versions={"vllm": "0.10.0"},
        observed_paths={"fake_runtime_pkg": str(Path(__file__).resolve().parent)},
    )
    service.synchronize()
    frontend = VllmAscendFrontend(MiniEngine(service), cfg)
    sock = config_path.parent / "control.sock"
    server = await asyncio.start_unix_server(
        frontend.connection, path=sock, limit=MAX_MESSAGE_BYTES + 1
    )
    async with server:
        ready = {
            "pid": os.getpid(),
            "worker": {
                "identity": raw["identity"],
                "pid": os.getpid(),
                "rank": 0,
                "device": "npu:0",
                "device_sync_sequence": service.sync_sequence,
                "prefix_cache_enabled": cfg.prefix_caching_enabled,
                "observed_versions": service.observed_versions,
                "observed_paths": service.observed_paths,
            },
        }
        tmp = config_path.parent / "ready.tmp"
        tmp.write_text(json.dumps(ready), encoding="utf-8")
        tmp.replace(config_path.parent / "ready.json")
        await server.serve_forever()


asyncio.run(main(Path(sys.argv[1])))
''',
        encoding="utf-8",
    )

    cfg = VllmAscendConfig(
        model="fake-subproc",
        module_prefixes=("fake_runtime_pkg.",),
        preload_modules=("fake_runtime_pkg.target_mod",),
    )
    src_root = str(Path(__file__).resolve().parents[3] / "src")

    def launch(argv, attempt):
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{src_root}{os.pathsep}{tmp_path}"
        return supervised_service(
            argv,
            tmp_path,
            env,
            tmp_path / f"owner-{attempt}",
            {"kind": "box_vllm_ascend_cpu_test"},
        )

    lab = VllmAscendLab(
        cfg,
        "lease-subproc",
        launch,
        runtime_module="fake_runtime_pkg.stub_runtime",
        require_distinct_worker_pid=False,
    )
    box = Box(lab, timeout=10.0)
    try:
        assert lab.observed_versions == {"vllm": "0.10.0"}
        assert "fake_runtime_pkg" in lab.observed_paths
        res = _ok(box.check("generate", {"prompt": "abc"}))
        assert res["output"]["token_ids"] == [4]
        assert res["witnesses"]["fake_runtime_pkg.target_mod:compute"]["calls"] == 1
        assert _ok(box.reset("respawn"))["old_domain_empty"] is True
        assert lab.launches == 2
        assert lab.cleanup_proof is not None and lab.cleanup_proof["domain_empty"] is True
    finally:
        assert box.close() is True
        assert lab.cleanup_proof is not None and lab.cleanup_proof["domain_empty"] is True
        assert asdict(box.identity)["lease_id"] == "lease-subproc"


def test_cascade_removes_jit_added_then_edited_by_later_patch(tmp_path, monkeypatch):
    from tests.box.vllm_common.fake_jit import FakeJit

    triton = ModuleType("triton")
    triton.jit = FakeJit
    monkeypatch.setitem(sys.modules, "triton", triton)
    lab, _, runner, _, _ = _build_stack(
        tmp_path,
        monkeypatch,
        engine_args={"enable_prefix_caching": False},
    )
    with closing(Box(lab)) as box:
        source = _ok(box.source(runner))
        candidate = (
            "from triton import jit\n\n"
            + source["source"]
            + ("\n\n@jit\ndef kernel(value):\n    return value + 3\n")
        )
        first = PatchSpec(
            "add",
            runner,
            box.identity.instance_id,
            box.identity.generation,
            source["source_hash"],
            (),
            candidate,
        )
        _ok(box.install(first))
        kernel = sys.modules[runner].kernel
        changed = _patch_for(
            box,
            runner,
            "edit",
            "return value + 3",
            "return value * 5",
            ("kernel",),
        )
        _ok(box.install(changed))
        assert kernel.run(2) == 10
        removed = _ok(box.uninstall("add"))
        assert removed["removed_patch_ids"] == ["edit", "add"]
        proof = removed["triton"][f"{runner}:kernel"]
        assert proof["removed"] and proof["compiled_cache_entries"] == 0
        assert "kernel" not in _ok(box.source(runner))["bindings"]
        assert not hasattr(sys.modules[runner], "kernel")
        assert not kernel.pre_run_hooks and not kernel.device_caches
        assert not box.isolated


def test_eager_worker_creates_only_an_enrolled_module(tmp_path, monkeypatch):
    from inferrsi.box.patch import CompoundPatchSpec

    lab, _, runner, _, _ = _build_stack(
        tmp_path, monkeypatch, engine_args={"enable_prefix_caching": False},
    )
    with closing(Box(lab)) as box:
        package = runner.rpartition(".")[0]
        leaf = package + ".staged"
        blocked = PatchSpec(
            "blocked", "outside.package", box.identity.instance_id, box.identity.generation,
            None, (), "VALUE = 2\n", action="create",
        )
        assert box.install(blocked)["code"] == "restart_required"
        source = _ok(box.source(runner))
        create = PatchSpec(
            "new", leaf, box.identity.instance_id, box.identity.generation, None, (),
            "def offset(value):\n    return value + 3\n", action="create",
        )
        edit = PatchSpec(
            "local", runner, box.identity.instance_id, box.identity.generation,
            source["source_hash"], (), "from .staged import offset\n" + source["source"].replace(
                "return [base + i", "return [offset(base) + i",
            ),
        )
        details = _ok(box.install(CompoundPatchSpec("compound", (edit, create))))
        assert leaf in details["structure_hashes"]
        result = _ok(box.check("generate", {"prompt": "abc"}))
        assert result["output"]["token_ids"] == [29, 30, 31]
        _ok(box.uninstall())
        assert leaf not in sys.modules and "staged" not in vars(sys.modules[package])


def test_create_root_preserves_existing_module_target_allowlist(tmp_path, monkeypatch):
    pkg = f"fake_ascend_{uuid4().hex[:8]}"
    lab, _, _, layers, _ = _build_stack(
        tmp_path, monkeypatch, pkg=pkg,
        allowed_targets=(f"{pkg}.layers:bias",), create_module_prefixes=(pkg,),
    )
    with closing(Box(lab)) as box:
        assert set(_ok(box.source(layers))["bindings"]) == {"bias"}
        denied = _patch_for(box, layers, "denied", "* 2", "* 3", ("LinearLayer.project",))
        _ok(box.install(denied), "restart_required")

        helper = f"{pkg}.staged"
        create = PatchSpec(
            "create", helper, box.identity.instance_id, box.identity.generation, None, (),
            "def offset(value):\n    return value + 1\n", action="create",
        )
        _ok(box.install(create))
        _ok(box.install(_patch_for(box, helper, "edit", "+ 1", "+ 2", ("offset",))))
        assert sys.modules[helper].offset(1) == 3
        _ok(box.uninstall("create"))


def test_ascend_worker_allows_external_runtime_imports_and_blocks_disallowed_edits(
    tmp_path, monkeypatch
):
    pkg = f"fake_ascend_{uuid4().hex[:8]}"
    ext_pkg = f"fake_cann_ops_{uuid4().hex[:8]}"
    ext_dir = tmp_path / ext_pkg / "ops" / "attention"
    ext_dir.mkdir(parents=True)
    for rel in (tmp_path / ext_pkg, tmp_path / ext_pkg / "ops", ext_dir):
        (rel / "__init__.py").write_text("", encoding="utf-8")
    (ext_dir / "lightning_indexer_v2.py").write_text(
        "def lightning_indexer(x):\n    return x + 100\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    lab, _, runner, _, _ = _build_stack(tmp_path, monkeypatch, pkg=pkg)
    try:
        with closing(Box(lab)) as box:
            assert lab.service.endpoint.log.allowed_import is None

            # Editing an external package outside module_prefixes is still rejected.
            source = _ok(box.source(runner))
            denied_edit = PatchSpec(
                "deny-ext-edit",
                f"{ext_pkg}.ops.attention.lightning_indexer_v2",
                box.identity.instance_id,
                box.identity.generation,
                source["source_hash"],
                (),
                "def lightning_indexer(x):\n    return x\n",
            )
            _ok(box.install(denied_edit), "restart_required")

            # Importing the external operator package inside an enrolled Ascend module succeeds.
            local_source = source["source"].replace(
                "return [base + i",
                f"from {ext_pkg}.ops.attention.lightning_indexer_v2 import lightning_indexer\n"
                "        return [lightning_indexer(base) + i",
            )
            _ok(
                box.install(
                    PatchSpec(
                        "ext-local-import",
                        runner,
                        box.identity.instance_id,
                        box.identity.generation,
                        source["source_hash"],
                        (),
                        local_source,
                    )
                )
            )
            result = _ok(box.check("generate", {"prompt": "abc"}))
            assert result["output"]["token_ids"] == [126, 127, 128]
            _ok(box.uninstall())
            restored = _ok(box.check("generate", {"prompt": "abc"}))
            assert restored["output"]["token_ids"] == [26, 27, 28]
    finally:
        for key in list(sys.modules):
            if key == ext_pkg or key.startswith(f"{ext_pkg}."):
                sys.modules.pop(key, None)


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_pd_role_is_explicit_and_preserves_single_service_kv_refusal(role):
    worker, ascend = _eager_worker_stub()
    extra = {"pull_receipt_dir": "private-fixture", "pull_transfer_mode": "request"}
    transfer = worker.vllm_config.kv_transfer_config = NS(
        kv_connector="MooncakeConnectorV2", kv_role=role, kv_load_failure_policy="fail",
        kv_connector_extra_config=extra,
    )
    with pytest.raises(BoxError, match="KV transfer"):
        validate_eager_worker(worker, ascend_config=ascend)
    validate_eager_worker(worker, ascend_config=ascend, pd_role=role)
    other = "kv_producer" if role == "kv_consumer" else "kv_consumer"
    with pytest.raises(BoxError, match="Mooncake"):
        validate_eager_worker(worker, ascend_config=ascend, pd_role=other)
    for change in ({"use_layerwise": True}, {"local_decode_benchmark": True},
                   {"pull_transfer_mode": "batch"}, {"pull_receipt_dir": None}):
        transfer.kv_connector_extra_config = {**extra, **change}
        with pytest.raises(BoxError, match="Mooncake"):
            validate_eager_worker(worker, ascend_config=ascend, pd_role=role)
    if role == "kv_consumer":
        transfer.kv_connector_extra_config = extra
        transfer.kv_load_failure_policy = "recompute"
        with pytest.raises(BoxError, match="Mooncake"):
            validate_eager_worker(worker, ascend_config=ascend, pd_role=role)


def test_pd_decode_allows_graph_only_when_non_eager_and_prefill_stays_strictly_eager():
    worker, ascend = _eager_worker_stub()
    extra = {"pull_receipt_dir": "private-fixture", "pull_transfer_mode": "request"}
    worker.vllm_config.kv_transfer_config = NS(
        kv_connector="MooncakeConnectorV2",
        kv_role="kv_consumer",
        kv_load_failure_policy="fail",
        kv_connector_extra_config=extra,
    )
    # Graph mode on decode requires model_config.enforce_eager == False.
    with pytest.raises(BoxError, match="Mooncake"):
        validate_eager_worker(worker, ascend_config=ascend, allow_graph=True, pd_role="kv_consumer")
    worker.vllm_config.model_config.enforce_eager = False
    with pytest.raises(BoxError, match="Mooncake"):
        validate_eager_worker(
            worker, ascend_config=ascend, allow_graph=False, pd_role="kv_consumer"
        )
    validate_eager_worker(worker, ascend_config=ascend, allow_graph=True, pd_role="kv_consumer")

    # Alternate graph paths (xlite / static kernel) stay blocked even for decode allow_graph=True.
    ascend.xlite_graph_config = NS(enabled=True)
    with pytest.raises(BoxError, match="xlite_graph_config"):
        validate_eager_worker(worker, ascend_config=ascend, allow_graph=True, pd_role="kv_consumer")
    ascend.xlite_graph_config = NS(enabled=False)
    ascend.ascend_compilation_config = NS(enable_static_kernel=True)
    with pytest.raises(BoxError, match="enable_static_kernel"):
        validate_eager_worker(worker, ascend_config=ascend, allow_graph=True, pd_role="kv_consumer")
    ascend.ascend_compilation_config = NS(enable_static_kernel=False)

    # Prefill (kv_producer) never admits allow_graph=True regardless of enforce_eager.
    worker.vllm_config.kv_transfer_config.kv_role = "kv_producer"
    for eager in (False, True):
        worker.vllm_config.model_config.enforce_eager = eager
        with pytest.raises(BoxError, match="Mooncake"):
            validate_eager_worker(
                worker, ascend_config=ascend, allow_graph=True, pd_role="kv_producer"
            )

    # Eager mode rejects captured speculator ACLGraphs (e.g., MTP on eager prefill).
    worker.vllm_config.model_config.enforce_eager = True
    worker.model_runner.speculator = NS(
        prefill_cudagraph_manager=NS(_graphs_captured=True, graphs={1: object()})
    )
    with pytest.raises(BoxError, match="speculator.prefill_cudagraph_manager"):
        validate_eager_worker(
            worker, ascend_config=ascend, allow_graph=False, pd_role="kv_producer"
        )


def test_pd_worker_extension_box_verify_boot_enforces_graph_role_contract(tmp_path):
    from inferrsi.box.protocol import Identity
    from inferrsi.box.repos.vllm_ascend.pd import PDWorkerExtension

    mod_name = "vllm_ascend_pd_boot_test_mod"
    mod_file = tmp_path / f"{mod_name}.py"
    mod_file.write_text("def step(x):\n    return x + 1\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location(mod_name, mod_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)

    class StubBackend:
        name = "ascend"
        device_prefix = "npu"
        default_module_prefixes = (mod_name,)
        default_distributions = ()

        def __init__(self, graphs_obj=None):
            self._graphs_obj = graphs_obj

        def validate_worker(self, worker, config, *, allow_graph=False):
            return None

        def graph_recapture(self, worker, config):
            if config.effective_engine_args()["enforce_eager"]:
                return None
            return self._graphs_obj

        def device_context(self, worker):
            from contextlib import nullcontext

            return nullcontext()

        def synchronize(self, worker):
            return None

    class StubPDWorker(PDWorkerExtension):
        def __init__(self, backend):
            self.box_backend = backend
            self.rank = 0
            self.device = NS(type="npu", index=0)
            self.model_runner = NS(execute_model_state=None)
            self.vllm_config = NS(
                cache_config=NS(enable_prefix_caching=False),
                parallel_config=NS(
                    world_size=1,
                    tensor_parallel_size=1,
                    data_parallel_size=1,
                    pipeline_parallel_size=1,
                    prefill_context_parallel_size=1,
                    decode_context_parallel_size=1,
                ),
            )

        def synchronize_device(self):
            return None

    identity = asdict(Identity("inst-pd", "lease-pd", "worker-0", 0, "act-0"))

    def make_config(role, *, eager=True, compilation=None):
        engine_args = {
            "enforce_eager": eager,
            "enable_prefix_caching": False,
            "kv_transfer_config": {"kv_role": role},
        }
        if compilation is not None:
            engine_args["compilation_config"] = compilation
        return {
            "model": "m",
            "engine_args": engine_args,
            "module_prefixes": [mod_name],
            "allowed_modules": [mod_name],
            "allowed_targets": [f"{mod_name}:step"],
            "observed_distributions": [],
        }

    try:
        # 1. Eager prefill boots with graphs_enabled=False.
        prefill_worker = StubPDWorker(StubBackend(graphs_obj=None))
        boot_p = prefill_worker.box_verify_boot(
            identity, make_config("kv_producer", eager=True), native_http=True
        )
        assert boot_p["graphs_enabled"] is False
        for managed in prefill_worker.box_service.endpoint.log.modules.values():
            managed.deactivate()

        # 2. Non-eager prefill fails closed before touching WorkerService.
        bad_prefill = StubPDWorker(StubBackend(graphs_obj=NS(engine=NS(verify=lambda: None))))
        with pytest.raises(BoxError, match="kv_consumer"):
            bad_prefill.box_verify_boot(
                identity,
                make_config(
                    "kv_producer",
                    eager=False,
                    compilation={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
                ),
                native_http=True,
            )
        assert not hasattr(bad_prefill, "box_service")

        # 3. Non-eager decode with bad compilation_config fails closed.
        bad_decode_cfg = StubPDWorker(StubBackend(graphs_obj=NS(engine=NS(verify=lambda: None))))
        with pytest.raises(BoxError, match="FULL_DECODE_ONLY"):
            bad_decode_cfg.box_verify_boot(
                identity,
                make_config(
                    "kv_consumer",
                    eager=False,
                    compilation={"mode": 3, "cudagraph_mode": "FULL_DECODE_ONLY"},
                ),
                native_http=True,
            )
        assert not hasattr(bad_decode_cfg, "box_service")

        # 4. Non-eager decode where backend silently returned None fails closed and cleans up.
        silent_eager = StubPDWorker(StubBackend(graphs_obj=None))
        with pytest.raises(BoxError, match="graph recapture state differs"):
            silent_eager.box_verify_boot(
                identity,
                make_config(
                    "kv_consumer",
                    eager=False,
                    compilation={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
                ),
                native_http=True,
            )
        assert not hasattr(silent_eager, "box_service")

        # 5. Non-eager decode with Recapture graph handle boots with graphs_enabled=True.
        ok_decode = StubPDWorker(StubBackend(graphs_obj=NS(engine=NS(verify=lambda: None))))
        boot_d = ok_decode.box_verify_boot(
            identity,
            make_config(
                "kv_consumer",
                eager=False,
                compilation={"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"},
            ),
            native_http=True,
        )
        assert boot_d["graphs_enabled"] is True
    finally:
        sys.modules.pop(mod_name, None)
