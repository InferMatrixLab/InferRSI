"""Selective graph capture and reference-preserving undo."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Protocol

from ...kernel.witness import capture_scope, capture_snapshot
from ...protocol import BoxError
from .graph_guard import GraphReplayGuard, StaleGraphReplayError
from .owned import remaining

_MAX_REBUILD_ERROR_DETAIL = 240


def _truncate_detail(text: str, limit: int = _MAX_REBUILD_ERROR_DETAIL) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def _rebuild_error_reason(prefix: str, exc: Exception) -> str:
    if isinstance(exc, BoxError):
        detail = _truncate_detail(str(exc))
        if not detail:
            return prefix
        if exc.code == "rebuild_failed":
            return detail
        return f"{prefix}: {_truncate_detail(f'{exc.code}: {detail}')}"
    detail = _truncate_detail(str(exc))
    summary = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    return f"{prefix}: {_truncate_detail(summary)}"


class GraphEngine(Protocol):
    @property
    def graphs(self) -> dict: ...

    def attach(self, guard: GraphReplayGuard) -> None: ...
    def snapshot(self, sizes: set[int]) -> object: ...
    def restore(self, state: object) -> None: ...
    def start(self, descriptors: tuple, sizes: set[int]) -> None: ...
    def start_extend(self, descriptors: tuple, sizes: set[int]) -> None: ...
    def drop_descriptors(self, descriptors: Iterable[Any]) -> None: ...
    def session(self) -> AbstractContextManager[None]: ...
    def capture(self, descriptor: Any) -> None: ...
    def synchronize(self) -> None: ...
    def is_recording(self) -> bool: ...
    def memory(self) -> dict[str, int]: ...
    def release(self, graphs: Iterable[object]) -> None: ...
    def teardown(self, extra_graphs: Iterable[object], sizes: set[int]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class GraphState:
    entries: tuple[object, ...]
    native: object
    guard: tuple
    released: bool = False


def _graph_identity_matcher(graph: object) -> Callable[[object], bool]:
    try:
        ref = weakref.ref(graph)
    except TypeError:
        return lambda current: current is graph
    return lambda current: (target := ref()) is not None and current is target


@dataclass(frozen=True)
class ExtendState:
    descriptors: tuple[Any, ...]
    sizes: tuple[int, ...]
    code_epoch: int
    pool_epochs: tuple[tuple[Any, int], ...]
    _matchers: tuple[tuple[Any, Callable[[object], bool]], ...] = field(repr=False)
    _token: object = field(default_factory=object, repr=False)


class Recapture:
    def __init__(self, engine: GraphEngine):
        self.engine = engine
        self.guard = GraphReplayGuard()
        self.descriptors = tuple(
            sorted(engine.graphs, key=lambda desc: (-desc.num_tokens, repr(desc)))
        )
        self.sizes = {desc.num_tokens for desc in self.descriptors}
        self._active_extends: dict[object, ExtendState] = {}
        managed = getattr(engine, "managed_entries", None)
        if managed:
            for entry in managed:
                for descriptor, graph in entry.manager.graphs.items():
                    self.guard.stamp(descriptor.cg_mode, descriptor, graph, manager_id=entry.name)
        else:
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
        managed = getattr(self.engine, "managed_entries", None)
        if managed:
            entries = tuple(
                graph for entry in managed for graph in entry.manager.graphs.values()
            )
        else:
            entries = tuple(self.engine.graphs.values())
        return GraphState(
            entries,
            self.engine.snapshot(self.sizes),
            self.guard.snapshot(),
        )

    def released_state(self) -> GraphState:
        return GraphState((), None, (), released=True)

    def restore(self, state: GraphState):
        if state.released or state.native is None:
            raise BoxError("in_doubt", "cannot restore a released graph snapshot")
        self._active_extends.clear()
        self.engine.synchronize()
        self.engine.restore(state.native)
        self.guard.restore(state.guard)
        managed = getattr(self.engine, "managed_entries", None)
        if managed:
            for entry in managed:
                for desc, graph in entry.manager.graphs.items():
                    self.guard.check_before_replay(
                        desc.cg_mode, desc, graph, manager_id=entry.name
                    )
        else:
            for desc, graph in self.engine.graphs.items():
                self.guard.check_before_replay(desc.cg_mode, desc, graph)
        self.engine.synchronize()

    def teardown(self, extra_graphs: Iterable[object] = ()) -> dict[str, Any]:
        self._active_extends.clear()
        self.engine.synchronize()
        managed = getattr(self.engine, "managed_entries", None)
        if managed:
            for entry in managed:
                self.guard.advance(
                    {desc.cg_mode for desc in entry.descriptors}, manager_id=entry.name
                )
        else:
            self.guard.advance({desc.cg_mode for desc in self.descriptors})
        return self.engine.teardown(extra_graphs, self.sizes)

    def rebuild(
        self,
        descriptors,
        targets,
        deadline,
        *,
        release_old: bool = False,
        extra_graphs: Iterable[object] = (),
    ):
        self._active_extends.clear()
        sizes = {desc.num_tokens for desc in descriptors}
        teardown_info: dict[str, Any] = {}
        if release_old:
            teardown_info = self.teardown(extra_graphs)
        before = self.engine.memory()
        counts = dict.fromkeys(targets, 0)
        recordings = dict.fromkeys(targets, 0)
        self.engine.synchronize()
        managed = getattr(self.engine, "managed_entries", None) or ()
        rebuild_entries = tuple(
            entry
            for entry in managed
            if entry.name != "target" and getattr(entry, "rebuild_with_target", False)
        )
        full_rebuild = set(descriptors) == set(self.descriptors)
        extra_descriptors: dict[str, tuple[Any, ...]] = {}
        for entry in rebuild_entries:
            selector = getattr(entry, "select_descriptors", None)
            if callable(selector):
                extra_descriptors[entry.name] = tuple(selector(descriptors, full_rebuild))
            else:
                extra_descriptors[entry.name] = tuple(
                    sorted(
                        (desc for desc in entry.descriptors if desc.num_tokens in sizes),
                        key=lambda desc: (-desc.num_tokens, repr(desc)),
                    )
                )
        if extra_descriptors:
            self.engine.start(descriptors, sizes, extra_descriptors=extra_descriptors)
        else:
            self.engine.start(descriptors, sizes)
        self.guard.advance({desc.cg_mode for desc in self.descriptors})
        for entry in rebuild_entries:
            self.guard.advance(
                {desc.cg_mode for desc in entry.descriptors}, manager_id=entry.name
            )

        def _capture_one(
            manager_id: str,
            graphs_map: dict[Any, Any],
            desc: Any,
            invoke: Callable[[], None],
        ) -> None:
            remaining(deadline)
            initial = capture_snapshot(targets)
            before_recording = capture_snapshot(targets, recorded=True)
            invoke()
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
            if desc not in graphs_map:
                raise BoxError(
                    "rebuild_failed",
                    f"capture did not publish descriptor {desc!r} for manager {manager_id!r}",
                )
            self.guard.stamp(
                desc.cg_mode, desc, graphs_map[desc], entered, manager_id=manager_id
            )

        try:
            with self.engine.session(), capture_scope(self.engine.is_recording):
                for desc in descriptors:
                    _capture_one(
                        "target",
                        self.engine.graphs,
                        desc,
                        lambda d=desc: self.engine.capture(d),
                    )
                if set(self.engine.graphs) != set(descriptors):
                    raise BoxError(
                        "rebuild_failed", "capture did not publish the selected descriptors"
                    )
                for entry in rebuild_entries:
                    selected_extra = extra_descriptors[entry.name]
                    if selected_extra:
                        batch_capture = getattr(entry, "batch_capture_fn", None)
                        if batch_capture is not None:
                            batch_capture(
                                selected_extra,
                                lambda d, run, _entry=entry: _capture_one(
                                    _entry.name, _entry.manager.graphs, d, run
                                ),
                            )
                        else:
                            for desc in selected_extra:
                                _capture_one(
                                    entry.name,
                                    entry.manager.graphs,
                                    desc,
                                    lambda d=desc, _name=entry.name: self.engine.capture(
                                        d, manager_id=_name
                                    ),
                                )
                    if set(entry.manager.graphs) != set(selected_extra):
                        raise BoxError(
                            "rebuild_failed",
                            "capture did not publish the selected descriptors for manager "
                            f"{entry.name!r}",
                        )
        except TimeoutError:
            raise
        except BoxError as exc:
            if exc.code == "in_doubt":
                raise
            raise BoxError(
                "rebuild_failed",
                _rebuild_error_reason("graph recapture did not complete", exc),
            ) from exc
        except Exception as exc:
            raise BoxError(
                "rebuild_failed",
                _rebuild_error_reason("graph recapture did not complete", exc),
            ) from exc
        result = {
            "captured_sizes": sorted(sizes),
            "eager_sizes": sorted(self.sizes - sizes),
            "code_epoch": self.guard.code_epoch,
            "capture_calls": counts,
            "recorded_capture_calls": recordings,
            "memory_before": before,
            "memory_after": self.engine.memory(),
        }
        managed_summary = self._managed_graphs_summary()
        if managed_summary is not None:
            result["managed_graphs"] = managed_summary
        if release_old:
            result.update(teardown_info)
            result["release_old"] = True
        return result

    def extend(self, descriptors, targets, deadline) -> tuple[dict[str, Any], ExtendState]:
        selected = tuple(descriptors)
        engine_descriptors = getattr(self.engine, "descriptors", frozenset(self.descriptors))
        if not selected or len(set(selected)) != len(selected):
            raise BoxError("invalid_request", "extend descriptors must be non-empty and unique")
        before_graphs = dict(self.engine.graphs)
        before_captured = set(before_graphs)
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
            for prev_desc, prev_graph in before_graphs.items():
                if self.engine.graphs.get(prev_desc) is not prev_graph:
                    raise BoxError(
                        "in_doubt",
                        "extend capture replaced or removed a previously captured graph",
                    )
                try:
                    self.guard.check_before_replay(prev_desc.cg_mode, prev_desc, prev_graph)
                except StaleGraphReplayError as exc:
                    raise BoxError(
                        "in_doubt",
                        "extend capture invalidated a previously captured graph stamp",
                    ) from exc
            prev_desc = prev_graph = None
            if set(self.engine.graphs) != (before_captured | set(selected)):
                raise BoxError(
                    "rebuild_failed", "extend capture did not publish the selected descriptors"
                )
            memory_after = self.engine.memory()
        except Exception as exc:
            self.guard.drop(selected)
            disturbed = any(
                self.engine.graphs.get(prev_desc) is not prev_graph
                for prev_desc, prev_graph in before_graphs.items()
            )
            before_graphs.clear()
            if isinstance(exc, BoxError) and exc.code == "in_doubt":
                raise
            if disturbed:
                raise BoxError(
                    "in_doubt",
                    "extend capture replaced or removed a previously captured graph",
                ) from exc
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
            raise BoxError(
                "rebuild_failed",
                _rebuild_error_reason("graph extend did not complete", exc),
            ) from exc
        before_graphs.clear()
        state = ExtendState(
            descriptors=selected,
            sizes=tuple(sorted(sizes)),
            code_epoch=self.guard.code_epoch,
            pool_epochs=tuple(self._target_pool_epochs().items()),
            _matchers=tuple(
                (desc, _graph_identity_matcher(self.engine.graphs[desc])) for desc in selected
            ),
        )
        self._active_extends[state._token] = state
        captured_sizes = {desc.num_tokens for desc in self.engine.graphs}
        receipt = {
            "captured_sizes": sorted(captured_sizes),
            "extended_sizes": sorted(sizes),
            "eager_sizes": sorted(self.sizes - captured_sizes),
            "code_epoch": self.guard.code_epoch,
            "capture_calls": counts,
            "recorded_capture_calls": recordings,
            "memory_before": before,
            "memory_after": memory_after,
        }
        return receipt, state

    def _target_pool_epochs(self) -> dict[Any, int]:
        return {
            mode: epoch
            for (manager_id, mode), epoch in self.guard.pool_epochs.items()
            if manager_id == "target"
        }

    def drop_extend(self, state: ExtendState) -> dict[str, Any]:
        if not isinstance(state, ExtendState):
            raise BoxError("invalid_request", "drop_extend requires an ExtendState from extend()")
        if self._active_extends.get(state._token) is not state:
            raise BoxError("invalid_request", "extend state is stale or unknown")
        engine_descriptors = getattr(self.engine, "descriptors", frozenset(self.descriptors))
        if (
            not state.descriptors
            or any(desc not in engine_descriptors for desc in state.descriptors)
            or state.sizes != tuple(sorted({desc.num_tokens for desc in state.descriptors}))
        ):
            raise BoxError("invalid_request", "drop_extend requires valid engine graph descriptors")
        if (
            self.guard.code_epoch != state.code_epoch
            or self._target_pool_epochs() != dict(state.pool_epochs)
        ):
            raise BoxError(
                "invalid_request", "extend state does not match active graph generation"
            )
        for desc, matches in state._matchers:
            current = self.engine.graphs.get(desc)
            if current is None or not matches(current):
                raise BoxError(
                    "invalid_request",
                    "extend state no longer matches captured graph identity",
                )
            try:
                self.guard.check_before_replay(desc.cg_mode, desc, current)
            except StaleGraphReplayError as exc:
                raise BoxError(
                    "invalid_request",
                    "extend state no longer matches active replay stamp",
                ) from exc
        current = None
        self.engine.synchronize()
        self.guard.drop(state.descriptors)
        self.engine.drop_descriptors(state.descriptors)
        self._active_extends.pop(state._token, None)
        self.engine.synchronize()
        return self.describe()

    def _managed_graphs_summary(self) -> dict[str, dict[str, Any]] | None:
        managed = getattr(self.engine, "managed_entries", None)
        if not managed or len(managed) <= 1:
            return None
        summary: dict[str, dict[str, Any]] = {}
        for entry in managed:
            if entry.name == "target":
                continue
            all_sizes = {desc.num_tokens for desc in entry.descriptors}
            captured = {desc.num_tokens for desc in entry.manager.graphs}
            summary[entry.name] = {
                "captured_sizes": sorted(captured),
                "eager_sizes": sorted(all_sizes - captured),
                "code_epoch": self.guard.code_epochs.get(entry.name, 0),
            }
        return summary or None

    def describe(self):
        sizes = {desc.num_tokens for desc in self.engine.graphs}
        result: dict[str, Any] = {
            "captured_sizes": sorted(sizes),
            "eager_sizes": sorted(self.sizes - sizes),
            "code_epoch": self.guard.code_epoch,
        }
        managed_summary = self._managed_graphs_summary()
        if managed_summary is not None:
            result["managed_graphs"] = managed_summary
        return result

    def retire(self, discarded, retained) -> list[object]:
        keep = {id(graph) for state in retained for graph in state.entries}
        managed = getattr(self.engine, "managed_entries", None)
        if managed:
            keep.update(
                id(graph) for entry in managed for graph in entry.manager.graphs.values()
            )
        else:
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
