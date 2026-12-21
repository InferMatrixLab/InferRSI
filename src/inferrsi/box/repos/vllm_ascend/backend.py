"""Ascend device validation and synchronization for the shared vLLM worker."""

import ast
import os
import re
import sys
from contextlib import contextmanager
from inspect import unwrap
from types import FunctionType, ModuleType

from ...kernel.branches import ActiveBranch
from ...protocol import BoxError
from .config import DEFAULT_DISTRIBUTIONS, DEFAULT_MODULE_PREFIXES
from .graphs import _is_none_mode, validate_eager_worker

_RELEASE = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")


class AscendDeviceBackend:
    name = "ascend"
    device_prefix = "npu"
    default_module_prefixes = DEFAULT_MODULE_PREFIXES
    default_distributions = DEFAULT_DISTRIBUTIONS

    def __init__(self, *, npu=None, verify_profile=None):
        self._npu = npu
        self._verify_profile = verify_profile

    @staticmethod
    def snapshot_active_branch():
        triton = sys.modules.get("vllm.triton_utils")
        envs = sys.modules.get("vllm.envs")
        if type(triton) is not ModuleType or type(envs) is not ModuleType:
            return None
        has_triton = vars(triton).get("HAS_TRITON")
        flag = "VLLM_BATCH_INVARIANT"
        getter = vars(envs).get("__getattr__")
        registry = vars(envs).get("environment_variables")
        reader = registry.get(flag) if type(registry) is dict else None
        # vLLM may wrap its original module getter in functools.cache after startup.
        getter_fn = getattr(getter, "__wrapped__", getter)
        getter_code = getattr(getter_fn, "__code__", None)
        reader_code = getattr(reader, "__code__", None)
        direct = flag in vars(envs)
        if not direct and (type(getter_fn) is not FunctionType or type(reader) is not FunctionType):
            return None
        try:
            batch_invariant = getattr(envs, flag)
        except Exception:
            return None
        if type(has_triton) is not bool or type(batch_invariant) is not bool:
            return None

        def verify(module):
            if (
                type(envs) is not ModuleType
                or type(triton) is not ModuleType
                or sys.modules.get("vllm.triton_utils") is not triton
                or sys.modules.get("vllm.envs") is not envs
                or vars(triton).get("HAS_TRITON") is not has_triton
                or vars(module).get("HAS_TRITON") is not has_triton
                or vars(module).get("envs") is not envs
                or (flag in vars(envs)) != direct
                or not direct
                and (
                    vars(envs).get("__getattr__") is not getter
                    or vars(envs).get("environment_variables") is not registry
                    or registry.get(flag) is not reader
                    or getter_fn.__code__ is not getter_code
                    or reader.__code__ is not reader_code
                )
            ):
                raise BoxError("binding_mismatch", "guard configuration binding changed")
            try:
                current = getattr(envs, flag)
            except Exception as exc:
                raise BoxError(
                    "binding_mismatch", "cannot verify effective guard configuration"
                ) from exc
            if current is not batch_invariant:
                raise BoxError("binding_mismatch", "effective guard configuration changed")

        predicate = ast.parse("HAS_TRITON and not envs.VLLM_BATCH_INVARIANT", mode="eval").body
        return ActiveBranch(
            ast.dump(predicate),
            has_triton and not batch_invariant,
            (("vllm.triton_utils.HAS_TRITON", has_triton), ("vllm.envs." + flag, batch_invariant)),
            verify,
        )

    @staticmethod
    def snapshot_class_guard():
        utils = sys.modules.get("vllm_ascend.utils")
        vllm = sys.modules.get("vllm")
        if type(utils) is not ModuleType or type(vllm) is not ModuleType:
            return None
        reader = vars(utils).get("vllm_version_is")
        if reader is None:
            return None
        function = unwrap(reader)
        if type(function) is not FunctionType:
            return None
        code = function.__code__

        def read(node, names):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and len(node.args) == 1
                and not node.keywords
                and isinstance(node.args[0], ast.Constant)
                and type(node.args[0].value) is str
                and names.get(node.func.id) is reader
                and vars(utils).get("vllm_version_is") is reader
                and sys.modules.get("vllm_ascend.utils") is utils
                and sys.modules.get("vllm") is vllm
                and unwrap(reader) is function
                and function.__code__ is code
            ):
                return None
            version = os.environ.get("VLLM_VERSION", vars(vllm).get("__version__"))
            target = node.args[0].value
            # Ascend releases differ on whether to strip local version suffixes.
            if (
                type(version) is not str
                or _RELEASE.fullmatch(version) is None
                or _RELEASE.fullmatch(target) is None
            ):
                return None
            return version == target, version

        return read

    @property
    def npu(self):
        if self._npu is None:
            import torch

            self._npu = torch.npu
        return self._npu

    def validate_worker(self, worker, config, *, allow_graph=False):
        if self._verify_profile is not None:
            self._verify_profile()
            return
        from vllm_ascend.ascend_config import get_ascend_config
        from vllm_ascend.worker.worker import NPUWorker

        if not isinstance(worker, NPUWorker):
            raise BoxError("restart_required", "worker must be an NPUWorker instance or subclass")
        args = config.effective_engine_args()
        expert_parallel = bool(args["enable_expert_parallel"])
        ep_world_size = None
        if expert_parallel:
            from vllm.distributed.parallel_state import get_ep_group

            try:
                ep_world_size = get_ep_group().world_size
            except (AssertionError, AttributeError):
                pass
        validate_eager_worker(
            worker,
            ascend_config=get_ascend_config(),
            visible_device_count=self.npu.device_count(),
            expected_tp=args["tensor_parallel_size"],
            expert_parallel=expert_parallel,
            ep_world_size=ep_world_size,
            allow_graph=allow_graph,
            pd_role=getattr(config, "pd_role", None),
        )

    def graph_recapture(self, worker, config):
        if config.effective_engine_args()["enforce_eager"]:
            return None
        compilation = getattr(worker.vllm_config, "compilation_config", None)
        if _is_none_mode(getattr(compilation, "cudagraph_mode", None)):
            return None

        from ..vllm_common.recapture import Recapture
        from .graph_engine import AscendGraphEngine

        return Recapture(AscendGraphEngine(self, worker, config))

    @contextmanager
    def device_context(self, worker):
        with self.npu.device(worker.device):
            if self.npu.current_device() != worker.device.index:
                raise BoxError("in_doubt", "worker did not bind the intended NPU device")
            yield

    def synchronize(self, worker):
        worker.synchronize_device()

    def is_stream_capturing(self):
        return self.npu.is_current_stream_capturing()

    def memory_stats(self, worker):
        return dict(self.npu.memory_stats(worker.device))
