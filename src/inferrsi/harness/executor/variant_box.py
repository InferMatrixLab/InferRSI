"""Rank-local Box dispatch for a trusted, already loaded candidate.

Box installs and witnesses the dispatcher, not the candidate's JIT definitions.
The caller owns source verification, rank agreement, GPU synchronization and
worker teardown. Never reuse a worker after an unverified reversal.
"""

import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4

from inferrsi.box.control import Box
from inferrsi.box.endpoint import Endpoint
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import Identity, is_sha256, source_hash


class _LocalLab:
    """A synchronous endpoint in the process that owns the resident weights."""

    reset_items = ("probe",)

    def __init__(self, rank):
        token = uuid4().hex
        self.name = f"{__package__}._variant_{token}"
        self.probe = None
        self.endpoint = Endpoint(
            Identity(token, token, f"rank-{rank}", 0, uuid4().hex),
            {},
            {"probe": lambda _: self.probe()},
            self,
            create_module_policy=self._path,
        )

    def _path(self, name):
        if name != self.name:
            raise ValueError("unexpected dispatch module")
        return Path(__file__).with_name(name.rsplit(".", 1)[1] + ".py")

    def start(self, deadline):
        return self.endpoint.identity

    def exchange(self, data, deadline, cancellation):
        return self.endpoint.handle(data)

    def cleanup(self, deadline):
        parent, _, leaf = self.name.rpartition(".")
        return self.name not in sys.modules and leaf not in vars(sys.modules[parent])

    def snapshot(self):
        return self.probe

    def reset(self):
        self.probe = None
        return self.reset_items

    def restore(self, value):
        self.probe = value


def _details(receipt):
    if receipt["code"] != "ok":
        raise RuntimeError(f"variant Box {receipt['operation']} failed: {receipt['code']}")
    return receipt["details"]


class _Variant:
    def __init__(self, lab, box, bindings, rank, digest):
        self._lab, self._box = lab, box
        self.function = partial(sys.modules[lab.name].dispatch, MappingProxyType(bindings))
        self.restored = False
        self.witness = {
            "rank": rank,
            "sha256": digest,
            "scope": "dispatch",
            "calls": 0,
            "hit": False,
        }

    def check(self, probe):
        """Execute a real dispatch under observation. Keep tensors out of the JSON channel."""
        self.witness.update(hit=False, calls=0)
        result = []

        def observe():
            result.append(probe(self.function))

        self._lab.probe = observe
        try:
            receipt = self._box.check("probe")
        finally:
            self._lab.probe = None
        details = _details(receipt)
        hit = details["witnesses"][self._lab.name + ":dispatch"]
        if not self._box.accept_evidence(receipt) or not hit["hit"]:
            raise RuntimeError("missing Box dispatch witness")
        self.witness.update(calls=hit["calls"], hit=True, generation=self._box.identity.generation)
        return result[0]


@contextmanager
def activate(fn, digest, rank):
    """Install an immutable per-candidate dispatch, then revoke it before returning."""
    if not callable(fn) or not is_sha256(digest) or type(rank) is not int or rank < 0:
        raise ValueError("expected a callable, SHA-256 digest and nonnegative rank")
    lab = _LocalLab(rank)
    bindings = {digest: fn}
    source = (
        "def dispatch(bindings, *args, **kwargs):\n"
        f"    return bindings['{digest}'](*args, **kwargs)\n"
    )
    box = Box(lab, timeout=600)
    patch = PatchSpec(
        digest, lab.name, box.identity.instance_id, 0, None, (), source, action="create"
    )
    variant = None
    reversed_ok = False
    try:
        _details(box.install(patch))
        try:
            if _details(box.source(lab.name))["source_hash"] != source_hash(source):
                raise RuntimeError("unexpected Box dispatch source")
            variant = _Variant(lab, box, bindings, rank, digest)
            yield variant
        finally:
            _details(box.uninstall(digest))
            reversed_ok = True
    finally:
        bindings.clear()
        if not box.close():
            raise RuntimeError("unverified Box dispatch reversal; discard worker")
        if variant is not None:
            variant.restored = reversed_ok
