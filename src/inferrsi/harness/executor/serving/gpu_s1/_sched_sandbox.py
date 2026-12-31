"""Isolate static policies, stateful callbacks and the optional vLLM V1 CPU scheduler."""

import ast
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from time import monotonic

from ....evaluator._s4_matrix import matrix
from ... import artifact_sandbox
from ..s1_common import replay
from ..s1_common.replay import DriverError, dependency_tree

endpoint = partial(replay.endpoint, driver=Path(__file__).with_name("_sched_worker.py"))

SCHEDULER = "vllm/v1/core/sched/scheduler.py"
STEP_BUDGET = 0.5
MIN_RUN = 0.05
_CLEANUP = 0.03


class InsufficientBudget(TimeoutError):
    """The remaining service budget cannot cover preparation and a single comparison."""


def dependencies(driver, *, check=False):
    if not isinstance(driver, dict) or driver.keys() != {"site_packages"}:
        raise DriverError
    return dependency_tree(driver["site_packages"], ("torch", "vllm") if check else ())


def _bind(worker, source, deadline, *, vllm=None):
    name = SCHEDULER if vllm else "policy.py"
    path = worker.work / name
    path.parent.mkdir(parents=True, exist_ok=True)
    # The sandbox sees the file only after imports and resource limits are complete.
    with path.open("xb") as output:
        output.write(source)
    if worker.exchange(vllm, deadline) != "/work/" + name:
        raise DriverError
    return lambda state: worker.exchange(state, deadline)


def scheduler_job(dep, capacity, profile):
    requests = matrix(profile)
    if not capacity:
        raise DriverError
    return dict(
        scheduler=asdict(dep.scheduler),
        block_size=dep.block_size,
        blocks=capacity,
        prefixes={r.ordinal: [r.group, r.prefix_tokens] for r in requests},
    )


def dynamic(source):
    """Only a declared top-level callback opts an explicit window into step RPC."""
    if b"decide_step" not in source:
        return False
    try:
        tree = ast.parse(source.decode("utf-8-sig"))
    except (SyntaxError, UnicodeError, RecursionError) as exc:
        raise DriverError from exc
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "decide_step":
            return True
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "decide_step" for t in targets):
                return True
    return False


def _shape(model):
    if model.is_mla:
        raise DriverError
    return {
        key: getattr(model, key)
        for key in (
            "hidden_size",
            "head_dim",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "vocab_size",
            "max_position_embeddings",
        )
    }


@dataclass
class Prepared:
    """Retain only frozen physics and unbound, single-use namespaces for this pair."""

    stack: ExitStack
    physics: dict = field(default_factory=dict)
    workers: list = field(default_factory=list)
    site: Path | None = None
    shape: dict | None = None
    seconds: float = 0.0
    import_seconds: float = 0.0
    start_seconds: float = 0.0
    failed_seconds: float = 0.0
    count: int = 0
    online_start: float = 0.0

    def begin(self, start):
        # Count time already spent by an external caller exactly once.
        self.online_start = start - self.seconds

    @contextmanager
    def preparation(self, deadline):
        start = monotonic()
        try:
            yield
            if monotonic() >= deadline:
                raise TimeoutError
        except TimeoutError as exc:
            if self.count and len(self.workers) < self.count:
                self.failed_seconds = deadline - (self.online_start or start)
            raise InsufficientBudget from exc
        finally:
            self.seconds += monotonic() - start

    def online_deadline(self, deadline):
        if deadline - monotonic() < MIN_RUN:
            raise InsufficientBudget
        return min(deadline, self.online_start + self.seconds + STEP_BUDGET - _CLEANUP)

    def launch(self, site, model, count, deadline):
        self.count = count
        shape = _shape(model)
        if self.workers and (self.site != site or self.shape != shape):
            raise DriverError
        self.site, self.shape = site, shape
        # Both trusted imports can run concurrently. No submitted file exists yet.
        start = monotonic()
        new = [
            self.stack.enter_context(endpoint(deadline, site=site, shape=shape))
            for _ in range(count - len(self.workers))
        ]
        if new:
            imported = max(worker.ready(deadline) for worker in new)
            self.import_seconds = max(self.import_seconds, imported)
            self.workers.extend(new)
            self.start_seconds += monotonic() - start


@dataclass
class Drivers:
    sources: dict
    site: Path | None = None

    @property
    def mode(self):
        return "2" if self.site else "1B"

    @contextmanager
    def callback(self, prepared, path, dep, capacity, profile, deadline):
        if path not in self.sources:
            yield None
        elif self.site:
            job = scheduler_job(dep, capacity, profile)
            worker = prepared.workers.pop()
            yield _bind(worker, self.sources[path], deadline, vllm=job)
        else:
            with endpoint(deadline) as worker:
                worker.ready(deadline)
                yield _bind(worker, self.sources[path], deadline)


def route(window, entry, routed, files, sources, driver, deadline):
    """An explicit window owns dispatch. Unmodeled R2 edits cannot use deployment scoring."""

    def edited(path):
        return (
            routed
            and path in files
            and (not isinstance(files, dict) or "R2_scheduler" in files[path])
        )

    if window:
        sources = {p: raw for p, raw in sources.items() if dynamic(raw)}
        if not sources:
            return None
        if not edited(window["entry"]):
            raise DriverError
    elif not edited(SCHEDULER):
        if routed and (not edited(entry) or any(edited(p) and p != entry for p in files)):
            raise DriverError
        return None
    elif any(p.startswith("vllm/") and p.endswith(".py") and p != SCHEDULER for p in files):
        raise DriverError
    if deadline - monotonic() < MIN_RUN:
        raise InsufficientBudget
    return Drivers(sources, None if window else dependencies(driver, check=True))


_ENTRY = b"""
_has_legacy = callable(globals().get("evaluate"))
def evaluate():
    if "limits" in globals():
        return limits()
    return "legacy" if _has_legacy else None
"""


def read_limits(source, scheduler, *, deadline):
    """Only the isolated interpreter imports the policy. The host consumes two integers."""
    (value,) = artifact_sandbox.replay(source + _ENTRY, [[]], deadline=deadline)
    if monotonic() >= deadline:
        raise TimeoutError
    if value == "legacy":
        return None
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(type(n) is not int or not 0 < n < 2**31 for n in value)
    ):
        raise DriverError
    return replace(scheduler, max_num_batched_tokens=value[0], max_seq_prefill_tokens=value[1])
