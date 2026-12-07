"""Selective graph capture and reference-preserving undo."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

from ...kernel.witness import capture_scope, capture_snapshot
from ...protocol import BoxError
from .core_hook import remaining
from .graph_guard import GraphReplayGuard


class GraphEngine(Protocol):
    @property
    def graphs(self) -> dict: ...

    def attach(self, guard: GraphReplayGuard) -> None: ...
    def snapshot(self, sizes: set[int]) -> object: ...
    def restore(self, state: object) -> None: ...
    def start(
        self,
        descriptors: tuple,
        sizes: set[int],
        *,
        allow_pool_reuse: bool = False,
    ) -> None: ...
    def start_extend(self, descriptors: tuple, sizes: set[int]) -> None: ...
    def drop_descriptors(self, descriptors: Iterable[Any]) -> None: ...
    def session(self) -> AbstractContextManager[None]: ...
    def capture(self, descriptor: Any) -> None: ...
    def synchronize(self) -> None: ...
    def is_recording(self) -> bool: ...
    def memory(self) -> dict[str, int]: ...
    def release(self, graphs: Iterable[object]) -> None: ...
    def teardown(
        self,
        extra_graphs: Iterable[object],
        sizes: set[int],
        *,
        keep_pool: bool = False,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class GraphState:
    entries: tuple[object, ...]
    native: object
    guard: tuple
    released: bool = False


@dataclass(frozen=True)
class ExtendState:
    descriptors: tuple[Any, ...]
    sizes: tuple[int, ...]


class Recapture:
    def __init__(self, engine: GraphEngine):
        self.engine = engine
        self.guard = GraphReplayGuard()
        self.descriptors = tuple(
            sorted(engine.graphs, key=lambda desc: (-desc.num_tokens, repr(desc)))
        )
        self.sizes = {desc.num_tokens for desc in self.descriptors}
        for descriptor, graph in engine.graphs.items():
            self.guard.stamp(descriptor.cg_mode, descriptor, graph)
        engine.attach(self.guard)

    def plan(self, sizes):
        wanted = set(sizes) if sizes is not None else self.sizes
        if not wanted or not wanted <= self.sizes:
            raise BoxError("invalid_request", "recapture sizes must name captured graph buckets")
        return tuple(desc for desc in self.descriptors if desc.num_tokens in wanted)

    def plan_extend(self, sizes=None):
        engine_descriptors = getattr(self.engine, "descriptors", frozenset(self.descriptors))
        engine_sizes = {desc.num_tokens for desc in engine_descriptors}
        captured = set(self.engine.graphs)
        available = tuple(
            desc for desc in self.descriptors if desc in engine_descriptors and desc not in captured
        )
        available_sizes = {desc.num_tokens for desc in available}
        if sizes is None:
            wanted = available_sizes
            if not wanted:
                raise BoxError("invalid_request", "no omitted graph buckets remain to extend")
        else:
            raw_sizes = tuple(sizes)
            if any(type(size) is not int for size in raw_sizes):
                raise BoxError("invalid_request", "extend sizes must be integers")
            wanted = set(raw_sizes)
            if not wanted:
                raise BoxError("invalid_request", "extend sizes must be non-empty")
            if not wanted <= engine_sizes:
                raise BoxError("invalid_request", "extend sizes must name initial graph buckets")
            if not wanted <= available_sizes:
                raise BoxError(
                    "invalid_request", "extend sizes must only name omitted graph buckets"
                )
        return tuple(desc for desc in available if desc.num_tokens in wanted)

    def snapshot(self):
        return GraphState(
            tuple(self.engine.graphs.values()),
            self.engine.snapshot(self.sizes),
            self.guard.snapshot(),
        )

    def released_state(self) -> GraphState:
        return GraphState((), None, (), released=True)

    def restore(self, state: GraphState):
        if state.released or state.native is None:
            raise BoxError("in_doubt", "cannot restore a released graph snapshot")
        self.engine.synchronize()
        self.engine.restore(state.native)
        self.guard.restore(state.guard)
        for desc, graph in self.engine.graphs.items():
            self.guard.check_before_replay(desc.cg_mode, desc, graph)
        self.engine.synchronize()

    def teardown(
        self, extra_graphs: Iterable[object] = (), *, keep_pool: bool = False
    ) -> dict[str, Any]:
        self.engine.synchronize()
        self.guard.advance({desc.cg_mode for desc in self.descriptors})
        return self.engine.teardown(extra_graphs, self.sizes, keep_pool=keep_pool)

    def rebuild(
        self,
        descriptors,
        targets,
        deadline,
        *,
        release_old: bool = False,
        extra_graphs: Iterable[object] = (),
        allow_pool_reuse: bool = False,
    ):
        sizes = {desc.num_tokens for desc in descriptors}
        keep_pool = bool(allow_pool_reuse and getattr(self.engine, "reuse_graph_pool", False))
        teardown_info: dict[str, Any] = {}
        if release_old:
            teardown_info = self.teardown(extra_graphs, keep_pool=keep_pool)
        before = self.engine.memory()
        counts = dict.fromkeys(targets, 0)
        recordings = dict.fromkeys(targets, 0)
        self.engine.synchronize()
        self.engine.start(descriptors, sizes, allow_pool_reuse=allow_pool_reuse)
        self.guard.advance({desc.cg_mode for desc in self.descriptors})
        try:
            with self.engine.session(), capture_scope(self.engine.is_recording):
                for desc in descriptors:
                    remaining(deadline)
                    initial = capture_snapshot(targets)
                    before_recording = capture_snapshot(targets, recorded=True)
                    self.engine.capture(desc)
                    self.engine.synchronize()
                    remaining(deadline)
                    captured = capture_snapshot(targets)
                    after_recording = capture_snapshot(targets, recorded=True)
                    entered = []
                    for target in targets:
                        counts[target] += captured[target] - initial[target]
                        recorded = after_recording[target] - before_recording[target]
                        recordings[target] += recorded
                        if recorded:
                            entered.append(target)
                    self.guard.stamp(desc.cg_mode, desc, self.engine.graphs[desc], entered)
            if set(self.engine.graphs) != set(descriptors):
                raise BoxError("rebuild_failed", "capture did not publish the selected descriptors")
        except TimeoutError:
            raise
        except BoxError as exc:
            if exc.code == "in_doubt":
                raise
            raise BoxError("rebuild_failed", "graph recapture did not complete") from exc
        except Exception as exc:
            raise BoxError("rebuild_failed", "graph recapture did not complete") from exc
        pool_reused = bool(getattr(self.engine, "last_pool_reused", False))
        result = {
            "captured_sizes": sorted(sizes),
            "eager_sizes": sorted(self.sizes - sizes),
            "code_epoch": self.guard.code_epoch,
            "pool_reused": pool_reused,
            "capture_calls": counts,
            "recorded_capture_calls": recordings,
            "memory_before": before,
            "memory_after": self.engine.memory(),
        }
        if release_old:
            result.update(teardown_info)
            result["pool_reused"] = pool_reused
            result["release_old"] = True
        return result

    def extend(self, descriptors, targets, deadline):
        selected = tuple(descriptors)
        engine_descriptors = getattr(self.engine, "descriptors", frozenset(self.descriptors))
        if not selected or len(set(selected)) != len(selected):
            raise BoxError("invalid_request", "extend descriptors must be non-empty and unique")
        before_captured = set(self.engine.graphs)
        if any(desc not in engine_descriptors for desc in selected):
            raise BoxError(
                "invalid_request", "extend descriptors must belong to initial graph buckets"
            )
        if any(desc in before_captured for desc in selected):
            raise BoxError(
                "invalid_request", "extend descriptors must only name omitted graph buckets"
            )
        sizes = {desc.num_tokens for desc in selected}
        before = self.engine.memory()
        counts = dict.fromkeys(targets, 0)
        recordings = dict.fromkeys(targets, 0)
        self.engine.synchronize()
        self.engine.start_extend(selected, sizes)
        try:
            with self.engine.session(), capture_scope(self.engine.is_recording):
                for desc in selected:
                    remaining(deadline)
                    initial = capture_snapshot(targets)
                    before_recording = capture_snapshot(targets, recorded=True)
                    self.engine.capture(desc)
                    self.engine.synchronize()
                    remaining(deadline)
                    captured = capture_snapshot(targets)
                    after_recording = capture_snapshot(targets, recorded=True)
                    entered = []
                    for target in targets:
                        counts[target] += captured[target] - initial[target]
                        recorded = after_recording[target] - before_recording[target]
                        recordings[target] += recorded
                        if recorded:
                            entered.append(target)
                    if desc not in self.engine.graphs:
                        raise BoxError(
                            "rebuild_failed", "extend capture did not publish descriptor"
                        )
                    self.guard.stamp(desc.cg_mode, desc, self.engine.graphs[desc], entered)
            current = set(self.engine.graphs)
            if not before_captured <= current:
                raise BoxError(
                    "in_doubt", "extend capture disturbed previously captured descriptors"
                )
            if current != (before_captured | set(selected)):
                raise BoxError(
                    "rebuild_failed", "extend capture did not publish the selected descriptors"
                )
        except Exception as exc:
            self.guard.drop(selected)
            if isinstance(exc, BoxError) and exc.code == "in_doubt":
                raise
            self.engine.synchronize()
            extra_new = tuple(
                dict.fromkeys(
                    (*selected, *(d for d in self.engine.graphs if d not in before_captured))
                )
            )
            self.guard.drop(extra_new)
            self.engine.drop_descriptors(extra_new)
            if isinstance(exc, TimeoutError):
                raise
            raise BoxError("rebuild_failed", "graph extend did not complete") from exc
        captured_sizes = {desc.num_tokens for desc in self.engine.graphs}
        return {
            "captured_sizes": sorted(captured_sizes),
            "extended_sizes": sorted(sizes),
            "eager_sizes": sorted(self.sizes - captured_sizes),
            "code_epoch": self.guard.code_epoch,
            "pool_reused": bool(getattr(self.engine, "last_pool_reused", False)),
            "capture_calls": counts,
            "recorded_capture_calls": recordings,
            "memory_before": before,
            "memory_after": self.engine.memory(),
        }

    def drop_extend(self, state: ExtendState | Iterable[Any]) -> dict[str, Any]:
        descriptors = tuple(state.descriptors) if isinstance(state, ExtendState) else tuple(state)
        engine_descriptors = getattr(self.engine, "descriptors", frozenset(self.descriptors))
        if not descriptors or any(desc not in engine_descriptors for desc in descriptors):
            raise BoxError("invalid_request", "drop_extend requires valid engine graph descriptors")
        self.engine.synchronize()
        self.guard.drop(descriptors)
        self.engine.drop_descriptors(descriptors)
        self.engine.synchronize()
        return self.describe()

    def describe(self):
        sizes = {desc.num_tokens for desc in self.engine.graphs}
        return {
            "captured_sizes": sorted(sizes),
            "eager_sizes": sorted(self.sizes - sizes),
            "code_epoch": self.guard.code_epoch,
            "pool_reused": bool(getattr(self.engine, "last_pool_reused", False)),
        }

    def retire(self, discarded, retained) -> list[object]:
        keep = {id(graph) for state in retained for graph in state.entries}
        keep.update(id(graph) for graph in self.engine.graphs.values())
        return list(
            {
                id(graph): graph
                for state in discarded
                for graph in state.entries
                if id(graph) not in keep
            }.values()
        )

    def release(self, discarded, retained):
        retired = self.retire(discarded, retained)
        if retired:
            self.engine.release(retired)
