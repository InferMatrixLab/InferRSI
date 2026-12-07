"""An exclusively owned CPU worker for the Box conformance suite."""

import importlib
import json
import os
import random
import socket
import sys
from pathlib import Path
from threading import Event, Thread

from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.swap import ManagedModule
from inferrsi.box.protocol import MAX_MESSAGE_BYTES, Identity


class State:
    reset_items = ("requests", "prefix_cache", "rng")

    def __init__(self):
        self.requests = []
        self.prefix_cache = {}
        self.rng = random.Random(37)
        self.failure = None

    def snapshot(self):
        return self.requests.copy(), self.prefix_cache.copy(), self.rng.getstate()

    def restore(self, snapshot):
        requests, cache, rng = snapshot
        self.requests[:] = requests
        self.prefix_cache.clear()
        self.prefix_cache.update(cache)
        self.rng.setstate(rng)

    def reset(self):
        self.requests.clear()
        self.prefix_cache.clear()
        self.rng.seed(37)
        failure, self.failure = self.failure, None
        if failure == "exit":
            os._exit(79)
        if failure == "rollback":
            raise RuntimeError("injected failure after write")
        return self.reset_items


class Gate:
    def __init__(self):
        self.entered = Event()
        self.release = Event()

    def wait(self):
        self.entered.set()
        self.release.wait(timeout=15)


def serve(root, channel, identity):
    sys.path.insert(0, str(root))
    engine = importlib.import_module("fixture_model")
    direct_alias = engine.transform
    bound_alias = engine.Model().step
    state = State()
    gate = Gate()
    thread = None

    def run(payload):
        value = payload.get("value", 3)
        state.requests.append(value)
        cache_hit = value in state.prefix_cache
        state.prefix_cache[value] = True
        return {
            "value": [direct_alias(value), bound_alias(value)],
            "requests": len(state.requests),
            "cache_hit": cache_hit,
            "random": state.rng.random(),
            "boot_events": engine.boot_events,
            "marker": engine.marker,
            "pid": os.getpid(),
        }

    def arm(failure):
        state.failure = failure
        return failure

    def hold(_):
        nonlocal thread
        thread = Thread(target=engine.held, args=(gate,), daemon=True)
        thread.start()
        return gate.entered.wait(timeout=5)

    def release(_):
        gate.release.set()
        thread.join(timeout=5)
        return not thread.is_alive()

    def break_binding(_):
        engine.transform = lambda arg: arg
        return True

    endpoint = Endpoint(
        identity,
        {
            engine.__name__: ManagedModule(
                root,
                engine,
                {
                    "transform": (lambda: direct_alias,),
                    "Model.step": (lambda: bound_alias,),
                    "held": (),
                    "read_global": (),
                    "read_namespace": (),
                },
            )
        },
        {
            "run": run,
            "skip": lambda _: "skipped",
            "arm_failure": arm,
            "hold": hold,
            "release": release,
            "break_binding": break_binding,
        },
        state,
    )

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(channel))
        server.listen(1)
        ready = channel.with_suffix(".ready")
        temp = channel.with_suffix(".tmp")
        temp.write_text(json.dumps({"pid": os.getpid(), **vars(identity)}), encoding="utf-8")
        temp.replace(ready)
        while True:
            connection, _ = server.accept()
            with connection, connection.makefile("rb") as stream:
                connection.settimeout(10)
                try:
                    data = stream.readline(MAX_MESSAGE_BYTES + 2)
                    if data:
                        connection.sendall(endpoint.handle(data.rstrip(b"\n")) + b"\n")
                except OSError:
                    # A timed-out controller may have closed the connection.
                    continue


if __name__ == "__main__":
    root, channel, instance, lease, activation = sys.argv[1:]
    serve(Path(root), Path(channel), Identity(instance, lease, "cpu-worker", 0, activation))
