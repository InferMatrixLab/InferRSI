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


class GraphReplayGuard:
    def __init__(self):
        self._serial = 0
        self.code_epoch = 0
        self.pool_epochs = {}
        self.stamps = {}
        self.replay_buckets = {}

    def snapshot(self):
        return self.code_epoch, self.pool_epochs.copy(), self.stamps.copy()

    def restore(self, snapshot):
        self.code_epoch, pools, stamps = snapshot
        self.pool_epochs = pools.copy()
        self.stamps = stamps.copy()

    def advance(self, modes):
        # Snapshots restore a prior active epoch, but allocations never reuse it.
        self._serial += 1
        self.code_epoch = self._serial
        for mode in modes:
            self.pool_epochs[mode] = self._serial
        self.stamps.clear()

    def stamp(self, mode, descriptor, graph, targets=()):
        self.stamps[descriptor] = GraphStamp(
            self.code_epoch,
            self.pool_epochs.get(mode, 0),
            graph,
            tuple(targets),
        )

    def drop(self, descriptors) -> None:
        for descriptor in descriptors:
            self.stamps.pop(descriptor, None)

    def check_before_replay(self, mode, descriptor, graph):
        stamp = self.stamps.get(descriptor)
        if (
            stamp is None
            or stamp.graph is not graph
            or stamp.code_epoch != self.code_epoch
            or stamp.pool_epoch != self.pool_epochs.get(mode, 0)
        ):
            raise StaleGraphReplayError(f"stale graph replay for descriptor {descriptor!r}")
        return stamp.targets

    def replay(self, mode, descriptor, graph, invoke):
        targets = self.check_before_replay(mode, descriptor, graph)
        result = invoke()
        if not is_capturing():
            size = str(descriptor.num_tokens)
            self.replay_buckets[size] = self.replay_buckets.get(size, 0) + 1
            if targets:
                record_replay(targets)
        return result
