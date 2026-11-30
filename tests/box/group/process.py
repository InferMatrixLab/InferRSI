"""Run one group participant in its own interpreter."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import core_target
import worker_target

from inferrsi.box.group_endpoint import GroupEndpoint
from inferrsi.box.group_protocol import Member
from inferrsi.box.kernel.swap import ManagedModule
from inferrsi.box.kernel.witness import observe
from inferrsi.box.protocol import BoxError, Identity, decode
from inferrsi.box.repos.vllm_ascend.group_witness import completion_payload


class State:
    reset_items = ("prefix_cache",)

    def __init__(self, args):
        self.cache = {"warm"}
        self.resets = 0
        self.args = args

    def snapshot(self):
        return "idle"

    def reset(self):
        self.cache.clear()
        self.resets += 1
        if self.args.get("fail_apply"):
            self.args["fail_apply"] = False
            raise RuntimeError("injected reset failure after local write")
        return self.reset_items

    def restore(self, snapshot):
        assert snapshot == self.snapshot()
        self.cache.clear()


def main():
    config = json.loads(sys.argv[1])
    role, key = config["role"], config["participant"]
    target = core_target if role == "core" else worker_target
    state = State(config)
    core = core_target.EngineCore()

    def enrollment():
        return Member(
            key,
            role,
            {
                "process": os.getpid(),
                "rank": config["rank"],
                "layout": config["layout"],
                "reset_items": list(state.reset_items),
            },
        )

    def safe_point():
        if config.get("fail_sync"):
            raise BoxError("in_doubt", "injected synchronization failure")

    def weight_versions(value):
        engine_output = SimpleNamespace(weight_version=None)
        core._attach_weight_version({0: engine_output})
        return completion_payload(
            SimpleNamespace(
                request_id="cpu-external",
                outputs=[
                    SimpleNamespace(
                        token_ids=[value],
                        text="output",
                        weight_versions=[
                            SimpleNamespace(version=engine_output.weight_version, start=0, end=1),
                        ],
                    )
                ],
            ),
            "cpu-internal",
        )

    def check(command, bindings, _):
        workload = target.transform
        if role == "core" and command.payload["workload"] == "weight-versions":
            workload = weight_versions
        result = observe(workload, command.payload["input"], bindings)
        result["witnesses"] = {
            name: {**bindings[name].describe(), **witness}
            for name, witness in result["witnesses"].items()
        }
        return {
            **result,
            "request_id": command.operation_id,
            "completed": True,
            "internal_id": f"{command.operation_id}-fixture",
        }

    identity = Identity.parse(config["identity"])
    targets = {"transform": ()}
    if role == "core":
        targets["EngineCore._attach_weight_version"] = ()
    module = ManagedModule(Path(__file__).parent, target, targets)
    endpoint = GroupEndpoint(
        identity,
        enrollment,
        {target.__name__: module},
        state,
        safe_point,
        check,
    )
    print(json.dumps(endpoint.member.__dict__), flush=True)
    for line in sys.stdin.buffer:
        if line == b"audit\n":
            result = {
                "cache": sorted(state.cache),
                "resets": state.resets,
                "transform": target.transform(10),
                "activation": endpoint.identity.activation_id,
            }
        else:
            result = decode(endpoint.handle(line.rstrip(b"\n")), schema_version=2)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
