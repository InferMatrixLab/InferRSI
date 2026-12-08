"""Verify graph ownership and capture generation before native replay."""

from __future__ import annotations

from dataclasses import dataclass

from ...kernel.witness import is_capturing, record_replay


class StaleGraphReplayError(RuntimeError):
    """The graph no longer belongs to the active code or pool generation."""


@dataclass(frozen=True)
class GraphStamp:
    code_epoch: int
    pool_epoch: int
    graph: object
    targets: tuple[str, ...]


def _validate_manager_id(manager_id: str) -> None:
    if not isinstance(manager_id, str) or not manager_id:
        raise ValueError("manager_id must be a non-empty string")


class GraphReplayGuard:
    def __init__(self):
        self._serial = 0
        self.code_epochs: dict[str, int] = {"target": 0}
        self.pool_epochs: dict[tuple[str, object], int] = {}
        self.stamps: dict[tuple[str, object], GraphStamp] = {}
        self.replay_buckets: dict[str, int] = {}
        self.manager_replay_buckets: dict[str, dict[str, int]] = {}

    @property
    def code_epoch(self) -> int:
        return self.code_epochs.get("target", 0)

    def snapshot(self):
        return self.code_epochs.copy(), self.pool_epochs.copy(), self.stamps.copy()

    def restore(self, snapshot):
        code_epochs, pools, stamps = snapshot
        self.code_epochs = code_epochs.copy()
        self.pool_epochs = pools.copy()
        self.stamps = stamps.copy()

    def advance(self, modes, *, manager_id: str = "target"):
        _validate_manager_id(manager_id)
        # Snapshots restore a prior active epoch, but allocations never reuse it.
        self._serial += 1
        self.code_epochs[manager_id] = self._serial
        for mode in modes:
            self.pool_epochs[(manager_id, mode)] = self._serial
        for key in [k for k in self.stamps if k[0] == manager_id]:
            del self.stamps[key]

    def stamp(self, mode, descriptor, graph, targets=(), *, manager_id: str = "target"):
        _validate_manager_id(manager_id)
        self.stamps[(manager_id, descriptor)] = GraphStamp(
            self.code_epochs.get(manager_id, 0),
            self.pool_epochs.get((manager_id, mode), 0),
            graph,
            tuple(targets),
        )

    def drop(self, descriptors, *, manager_id: str = "target") -> None:
        _validate_manager_id(manager_id)
        for descriptor in descriptors:
            self.stamps.pop((manager_id, descriptor), None)

    def check_before_replay(self, mode, descriptor, graph, *, manager_id: str = "target"):
        _validate_manager_id(manager_id)
        stamp = self.stamps.get((manager_id, descriptor))
        if (
            stamp is None
            or stamp.graph is not graph
            or stamp.code_epoch != self.code_epochs.get(manager_id, 0)
            or stamp.pool_epoch != self.pool_epochs.get((manager_id, mode), 0)
        ):
            raise StaleGraphReplayError(
                f"stale graph replay for manager {manager_id!r} descriptor {descriptor!r}"
            )
        return stamp.targets

    def replay(self, mode, descriptor, graph, invoke, *, manager_id: str = "target"):
        _validate_manager_id(manager_id)
        targets = self.check_before_replay(mode, descriptor, graph, manager_id=manager_id)
        result = invoke()
        if not is_capturing():
            size = str(descriptor.num_tokens)
            buckets = self.manager_replay_buckets.setdefault(manager_id, {})
            buckets[size] = buckets.get(size, 0) + 1
            if manager_id == "target":
                self.replay_buckets[size] = self.replay_buckets.get(size, 0) + 1
            if targets:
                record_replay(targets)
        return result
