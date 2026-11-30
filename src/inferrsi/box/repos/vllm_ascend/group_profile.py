"""The fixed eager engine and rank identities enrolled by the Ascend group."""

import os
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from ...protocol import BoxError, encode, source_hash
from .aclgraph_profile import DEVICE, MOE_MODULE
from .config_profile import CONFIG_VLLM_SOURCES, NPU_WORKER_MODULE, ConfigProfile
from .encoder_qualification import ENGINE_OPTIONS, IMAGE_MODULE, EncoderQualification
from .triton_profile import IHC_MODULE, TritonProfile

CORE_MODULE = "vllm.v1.engine.core"
CORE_TARGET = "EngineCore._attach_weight_version"
WORKER_MODULE = "vllm_ascend.worker.v2.model_runner"
WORKER_TARGET = "NPUModelRunner.sample"
DISTRIBUTIONS = frozenset({"vllm", "vllm-ascend", "torch", "torch-npu"})
CORE_RESET_ITEMS = ("requests", "prefix_cache")
WORKER_RESET_ITEMS = ("requests", "device_sync")


def matches_device_name(observed, expected, *, hy4):
    return observed == expected or (
        hy4 and expected == DEVICE and observed == "Ascend950DT_9574"
    )


def reject_model_redirect():
    if os.environ.get("VLLM_MODEL_REDIRECT_PATH"):
        raise BoxError("restart_required", "qualification has unsupported local model overrides")


def verify_model_inputs(model, config):
    if (
        config.model != model
        or config.tokenizer != model
        or config.hf_config_path not in (None, model)
        or config.trust_remote_code is not False
    ):
        raise BoxError("binding_mismatch", "live engine input differs from the attested mount")


@dataclass(frozen=True)
class GroupProfile:
    model: str
    vllm_root: str
    ascend_root: str
    versions: dict[str, str]
    device_name: str
    tensor_parallel_size: int
    expert_parallel: bool
    engine_options: dict
    aclgraph: bool = False
    triton: TritonProfile | dict | None = None
    controlled_config: ConfigProfile | dict | None = None
    qualify_admission: bool = False
    qualify_encoder: EncoderQualification | dict | None = None

    def __post_init__(self):
        if isinstance(self.triton, dict):
            object.__setattr__(self, "triton", TritonProfile.parse(self.triton))
        if isinstance(self.controlled_config, dict):
            object.__setattr__(self, "controlled_config", ConfigProfile(**self.controlled_config))

        if isinstance(self.qualify_encoder, dict):
            object.__setattr__(
                self, "qualify_encoder", EncoderQualification(**self.qualify_encoder)
            )

    def validate(self):
        if (
            not isinstance(self.device_name, str)
            or not self.device_name
            or type(self.tensor_parallel_size) is not int
            or self.tensor_parallel_size < 2
            or type(self.expert_parallel) is not bool
            or (self.expert_parallel and self.tensor_parallel_size != 8)
            or set(self.versions) != DISTRIBUTIONS
            or type(self.aclgraph) is not bool
            or (self.aclgraph and (not self.expert_parallel or self.device_name != DEVICE))
        ):
            raise BoxError("restart_required", "unregistered Ascend group profile")
        if type(self.qualify_admission) is not bool or (
            self.qualify_admission
            and (self.controlled_config is None or self.tensor_parallel_size != 2)
        ):
            raise BoxError("restart_required", "admission qualification requires enrolled TP2")
        if self.controlled_config is not None and (
            not isinstance(self.controlled_config, ConfigProfile)
            or self.aclgraph
            or self.triton is not None
            or self.expert_parallel
        ):
            raise BoxError("restart_required", "controlled config requires the dense eager group")
        if self.qualify_encoder is not None and (
            not isinstance(self.qualify_encoder, EncoderQualification)
            or self.controlled_config is None
            or self.controlled_config.encoder_cache_capacity is None
            or self.tensor_parallel_size != 2
            or self.qualify_admission
        ):
            raise BoxError("restart_required", "image qualification requires enrolled dense TP2")
        if self.qualify_encoder is not None:
            reject_model_redirect()
            if (
                not isinstance(self.engine_options, dict)
                or self.engine_options.keys() - ENGINE_OPTIONS
            ):
                raise BoxError(
                    "restart_required", "qualification has unsupported engine input overrides"
                )
        if self.triton is not None:
            if (
                not isinstance(self.triton, TritonProfile)
                or self.triton.mode != ("aclgraph" if self.aclgraph else "eager")
                or self.device_name != DEVICE
                or self.versions["torch-npu"] != self.triton.runtime.torch_npu
            ):
                raise BoxError(
                    "restart_required", "iHC runtime differs from the Ascend group profile"
                )
            self.triton.validate()

    def check_imports(self):
        import vllm
        import vllm_ascend

        self.validate()
        if any(version(name) != self.versions[name] for name in DISTRIBUTIONS):
            raise BoxError("restart_required", "loaded engine pair differs from the group profile")
        for module, root in ((vllm, self.vllm_root), (vllm_ascend, self.ascend_root)):
            if (
                not Path(module.__file__)
                .resolve(strict=True)
                .is_relative_to(Path(root).resolve(strict=True))
            ):
                raise BoxError("binding_mismatch", "engine package loaded outside its source root")

    def expected_sources(self):
        modules = [(CORE_MODULE, self.vllm_root), (WORKER_MODULE, self.ascend_root)]
        if self.controlled_config is not None:
            modules.extend((module, self.vllm_root) for module in CONFIG_VLLM_SOURCES)
            modules.append((NPU_WORKER_MODULE, self.ascend_root))
        if self.qualify_encoder is not None:
            modules.append((IMAGE_MODULE, self.vllm_root))
        if self.aclgraph:
            modules.extend(
                [
                    (MOE_MODULE, self.ascend_root),
                    ("vllm.models.hy_v4_flash.moe", self.vllm_root),
                    ("vllm.v1.worker.gpu.cudagraph_utils", self.vllm_root),
                    ("vllm_ascend.models.hy_v4_flash.aclgraph", self.ascend_root),
                    ("vllm_ascend.worker.v2.aclgraph_utils", self.ascend_root),
                    ("vllm_ascend.device_allocator.sleep_mem_optimized", self.ascend_root),
                ]
            )
        if self.triton is not None:
            path = Path(self.ascend_root, *IHC_MODULE.split(".")).with_suffix(".py")
            if sha256(path.read_bytes()).hexdigest() != self.triton.parent.source_sha256:
                raise BoxError("binding_mismatch", "owned launch has a different HY4 iHC source")
            modules.append((IHC_MODULE, self.ascend_root))
        return {
            name: source_hash(
                Path(root, *name.split(".")).with_suffix(".py").read_text(encoding="utf-8")
            )
            for name, root in modules
        }

    def expected_members(self):
        return {
            "core": "core",
            **{f"worker-{rank}": "worker" for rank in range(self.tensor_parallel_size)},
        }

    def validate_config(self, config):
        if self.qualify_encoder is not None:
            verify_model_inputs(self.model, config.model_config)
        from vllm.config import CompilationMode, CUDAGraphMode

        parallel = config.parallel_config
        compilation = config.compilation_config
        if (
            parallel.tensor_parallel_size != self.tensor_parallel_size
            or parallel.world_size != self.tensor_parallel_size
            or parallel.enable_expert_parallel is not self.expert_parallel
            or parallel.enable_eplb
            or parallel.enable_elastic_ep
            or parallel.distributed_executor_backend != "mp"
            or parallel.nnodes_within_dp != 1
            or config.model_config.is_moe is not self.expert_parallel
            or not config.use_v2_model_runner
            or config.speculative_config is not None
            or config.kv_transfer_config is not None
            or config.ec_transfer_config is not None
            or not config.cache_config.enable_prefix_caching
            or any(
                getattr(parallel, name) != 1
                for name in (
                    "pipeline_parallel_size",
                    "data_parallel_size",
                    "prefill_context_parallel_size",
                    "decode_context_parallel_size",
                )
            )
        ):
            raise BoxError("restart_required", "engine configuration is outside fixed TP/EP")
        graph_mode = CUDAGraphMode.FULL_DECODE_ONLY if self.aclgraph else CUDAGraphMode.NONE
        if (
            config.model_config.enforce_eager is self.aclgraph
            or compilation.cudagraph_mode != graph_mode
            or compilation.mode != CompilationMode.NONE
        ):
            raise BoxError("restart_required", "engine retains unregistered graph or compilation")
        if self.controlled_config is not None:
            self.controlled_config.validate_scheduler_config(config.scheduler_config)
            if self.qualify_admission and config.scheduler_config.policy != "fcfs":
                raise BoxError("restart_required", "qualification requires FIFO scheduling")
            if (
                compilation.cudagraph_mm_encoder
                or parallel.enable_dbo
                or config.lora_config is not None
                or config.model_config.enable_sleep_mode
                or config.model_config.supports_multimodal_inputs
                is not (self.controlled_config.encoder_cache_capacity is not None)
            ):
                raise BoxError("restart_required", "engine has an unregistered config dependency")
        if self.aclgraph and (
            compilation.decode_cudagraph_capture_request_sizes != [1]
            or compilation.max_decode_cudagraph_capture_tokens != 1
            or compilation.cudagraph_mm_encoder
            or config.scheduler_config.max_num_seqs != 1
            or config.model_config.quantization != "fp8"
            or parallel.enable_dbo
            or config.lora_config is not None
            or config.model_config.enable_sleep_mode
            or config.use_cumem_cudagraph_pool
        ):
            raise BoxError("restart_required", "engine cannot isolate the one HY4 decode graph")

    def worker_proof(self, worker):
        import torch
        from vllm.distributed.parallel_state import (
            get_ep_group,
            get_etp_group,
            get_tp_group,
            get_world_group,
        )
        from vllm_ascend.distributed.parallel_state import get_mc2_group

        self.validate_config(worker.vllm_config)
        runner = worker.model_runner
        graph_manager = getattr(runner, "cudagraph_manager", None)
        ascend = runner.ascend_config
        if (
            worker.device.type != "npu"
            or not matches_device_name(
                torch.npu.get_device_name(worker.device),
                self.device_name,
                hy4=self.aclgraph or self.triton is not None,
            )
            or torch.npu.device_count() != self.tensor_parallel_size
            or runner.is_pooling_model
            or ascend.eplb_config.dynamic_eplb
            or ascend.ascend_compilation_config.enable_npugraph_ex is not self.aclgraph
            or getattr(ascend, "xlite_graph_config", None)
            and ascend.xlite_graph_config.enabled
            or not self.aclgraph
            and getattr(graph_manager, "graphs", None)
        ):
            raise BoxError("restart_required", "worker could not prove the enrolled Ascend runtime")
        rank = torch.distributed.get_rank()
        if rank != worker.rank or not 0 <= rank < self.tensor_parallel_size:
            raise BoxError("in_doubt", "worker rank differs from its initialized world")
        expected = list(range(self.tensor_parallel_size))

        def describe(group, expected_ranks):
            proof = {
                "ranks": list(group.ranks),
                "index": group.rank_in_group,
                "backend": str(torch.distributed.get_backend(group.device_group)),
            }
            if (
                group.rank != rank
                or group.world_size != len(proof["ranks"])
                or (expected_ranks is not None and proof["ranks"] != expected_ranks)
                or not 0 <= proof["index"] < len(proof["ranks"])
                or proof["ranks"][proof["index"]] != rank
                or proof["backend"] != "hccl"
            ):
                raise BoxError("in_doubt", "live communication group differs from the profile")
            return proof

        groups = {
            "world": describe(get_world_group(), expected),
            "tp": describe(get_tp_group(), expected),
        }
        if self.expert_parallel:
            groups.update(
                ep=describe(get_ep_group(), expected),
                mc2=describe(get_mc2_group(), expected),
                etp=describe(get_etp_group(), None),
            )
        model = worker.get_model()
        layout = sha256()
        for name, parameter in model.named_parameters():
            layout.update(
                encode(
                    [
                        name,
                        parameter.untyped_storage().data_ptr(),
                        parameter.storage_offset(),
                        list(parameter.shape),
                        list(parameter.stride()),
                        str(parameter.dtype),
                        parameter.device.type,
                        parameter.device.index,
                    ]
                )
            )
        return {
            "rank": rank,
            "local_rank": worker.local_rank,
            "device": str(worker.device),
            "groups": groups,
            "layout": layout.hexdigest(),
        }
