"""The runtime and workload admitted by the single-NPU eager adapter."""

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from ...protocol import BoxError, fields, source_hash

RUNNER_MODULE = "vllm_ascend.worker.v2.model_runner"
TARGET = "NPUModelRunner.sample"
MISS_TARGET = "NPUModelRunner.pool"
WITNESS = f"{RUNNER_MODULE}:{TARGET}"
MISS_WITNESS = f"{RUNNER_MODULE}:{MISS_TARGET}"
RUNNER_SOURCE = Path("vllm_ascend/worker/v2/model_runner.py")
WORKLOADS = ("generate", "tokenize")
RESET_ITEMS = ("requests", "prefix_cache")
DISTRIBUTIONS = ("vllm", "vllm-ascend", "torch", "torch-npu")


@dataclass(frozen=True)
class RuntimeProfile:
    model: str
    vllm_root: str
    ascend_root: str
    versions: dict[str, str]

    def parent_source_hash(self) -> str:
        return source_hash((Path(self.ascend_root) / RUNNER_SOURCE).read_text(encoding="utf-8"))

    def check_package(self, name, module, root):
        expected = Path(root).resolve(strict=True)
        actual = Path(module.__file__).resolve(strict=True)
        if not actual.is_relative_to(expected):
            raise BoxError("binding_mismatch", f"{name} loaded outside the fixed source root")

    def check_versions(self):
        if set(self.versions) != set(DISTRIBUTIONS) or any(
            version(name) != self.versions[name] for name in DISTRIBUTIONS
        ):
            raise BoxError(
                "restart_required", "engine, plugin and TorchNPU versions differ from profile"
            )


def validate_worker(worker, *, none_compilation, none_graph, xlite_enabled, npugraph_enabled):
    config = worker.vllm_config
    parallel = config.parallel_config
    if (
        worker.rank != 0
        or worker.device.type != "npu"
        or any(
            getattr(parallel, name) != 1
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        )
        or parallel.enable_expert_parallel
        or not config.use_v2_model_runner
        or config.speculative_config is not None
        or config.kv_transfer_config is not None
        or worker.model_runner.is_pooling_model
    ):
        raise BoxError("restart_required", "runtime is outside the single-NPU MRv2 profile")
    compilation = config.compilation_config
    additional = config.additional_config or {}
    graph_manager = getattr(worker.model_runner, "cudagraph_manager", None)
    if (
        not config.model_config.enforce_eager
        or compilation.mode != none_compilation
        or compilation.cudagraph_mode != none_graph
        or xlite_enabled
        or npugraph_enabled
        or additional.get("xlite_graph_config", {}).get("enabled", False)
        or additional.get("ascend_compilation_config", {}).get("enable_npugraph_ex", False)
        or getattr(graph_manager, "cudagraph_mode", none_graph) != none_graph
        or getattr(graph_manager, "graphs", None)
    ):
        raise BoxError("restart_required", "runtime has an unregistered graph or compilation path")
    if not config.cache_config.enable_prefix_caching:
        raise BoxError("restart_required", "runtime cannot prove the fixed prefix cache profile")


def workload(command):
    payload = fields(command.payload, {"workload", "input"})
    parameters = payload["input"]
    if not isinstance(parameters, dict) or set(parameters) not in (
        {"prompt"},
        {"prompt", "target"},
    ):
        raise BoxError("invalid_request", "workload input fields are outside the profile")
    name, prompt = payload["workload"], parameters["prompt"]
    target = parameters.get("target", TARGET)
    if (
        name not in WORKLOADS
        or not isinstance(prompt, str)
        or not 1 <= len(prompt) <= 1024
        or target not in (TARGET, MISS_TARGET)
        or (name != "generate" and target != TARGET)
    ):
        raise BoxError("invalid_request", "workload or prompt is outside the single-NPU profile")
    return name, prompt, f"{RUNNER_MODULE}:{target}"
