"""The opt-in boot bounds and one registered Ascend runtime configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ...protocol import BoxError, Identity, fields, identifier

SCHEDULER_SETTING = "Scheduler.max_num_active_reqs"
SCHEDULER_MODULE = "vllm.v1.core.sched.scheduler"
SCHEDULER_CONFIG_MODULE = "vllm.config.scheduler"
ENCODER_MANAGER_MODULE = "vllm.v1.core.encoder_cache_manager"
EXECUTOR_MODULE = "vllm.v1.executor.abstract"
MP_EXECUTOR_MODULE = "vllm.v1.executor.multiproc_executor"
RUNNER_MODULE = "vllm.v1.worker.gpu.model_runner"
ENCODER_CACHE_MODULE = "vllm.v1.worker.gpu.mm.encoder_cache"
ENCODER_RUNNER_MODULE = "vllm.v1.worker.gpu.mm.encoder_runner"
NPU_WORKER_MODULE = "vllm_ascend.worker.worker"

CONFIG_VLLM_SOURCES = (
    SCHEDULER_MODULE,
    SCHEDULER_CONFIG_MODULE,
    ENCODER_MANAGER_MODULE,
    EXECUTOR_MODULE,
    MP_EXECUTOR_MODULE,
    RUNNER_MODULE,
    ENCODER_CACHE_MODULE,
    ENCODER_RUNNER_MODULE,
)


@dataclass(frozen=True)
class ConfigProfile:
    """Fixed runner slots, cold scheduler cap, and optional encoder-cache capacity."""

    runner_slots: int
    initial_active_reqs: int
    encoder_cache_capacity: int | None = None

    def __post_init__(self):
        if type(self.runner_slots) is not int or self.runner_slots < 2:
            raise BoxError("invalid_request", "controlled config needs at least two boot slots")
        self.validate_value(self.initial_active_reqs)
        capacity = self.encoder_cache_capacity
        if capacity is not None and (type(capacity) is not int or capacity <= 0):
            raise BoxError("invalid_request", "registered encoder capacity must be positive")

    def validate_value(self, value):
        if type(value) is not int or not 1 <= value <= self.runner_slots:
            raise BoxError("invalid_request", "scheduler cap is outside the registered boot slots")

    def validate_scheduler_config(self, config):
        if (
            type(config.max_num_seqs) is not int
            or config.max_num_seqs != self.runner_slots
            or type(config.max_num_active_seqs) is not int
            or config.max_num_active_seqs != self.initial_active_reqs
            or config.async_scheduling is not False
        ):
            raise BoxError(
                "restart_required", "live scheduler boot settings differ from enrollment"
            )


@dataclass(frozen=True)
class SchedulerConfigPatch:
    """A compare-and-set change to the live scheduler admission cap."""

    patch_id: str
    key: str
    expected: Identity
    expected_value: int
    value: int

    def payload(self):
        return asdict(self)

    @classmethod
    def parse(cls, value, profile: ConfigProfile) -> SchedulerConfigPatch:
        data = fields(value, {"patch_id", "key", "expected", "expected_value", "value"})
        patch = cls(**{**data, "expected": Identity.parse(data["expected"])})
        identifier(patch.patch_id)
        if patch.key != SCHEDULER_SETTING:
            raise BoxError("restart_required", "configuration key is outside the enrolled profile")
        profile.validate_value(patch.expected_value)
        profile.validate_value(patch.value)
        return patch
