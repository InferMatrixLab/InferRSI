"""Lab that owns and verifies a private Ascend EngineCore and worker process domain."""

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

from ...group_control import GroupBox
from ...group_protocol import GROUP_SCHEMA_VERSION, Member
from ...protocol import BoxError, Identity, decode, identifier
from .aclgraph_group import GraphBox
from .adapter import exchange_on_socket
from .config_group import ConfigBox
from .group_profile import CORE_MODULE, WORKER_MODULE, GroupProfile
from .group_runtime import frame
from .triton_group import TritonBox, TritonGraphBox
from .triton_profile import IHC_PROMPT, TritonReference, output_hash


class AscendGroupLab:
    """Use a supplied Executor launch and require its cleanup evidence before reuse."""

    def __init__(
        self, profile: GroupProfile, lease_id: str, launch, *, cold=False, cold_source=None
    ):
        profile.validate()
        self.profile = profile
        if type(cold) is not bool or cold and profile.triton is None or not cold and cold_source:
            raise BoxError("invalid_request", "invalid independent iHC launch")
        self.cold, self.cold_source = cold, cold_source
        self.cold_artifact = profile.triton.cold_artifact(cold_source) if cold else None
        self.lease_id = identifier(lease_id)
        self.launch = launch
        self.sources = profile.expected_sources()
        self.launches = 0
        self.startup = self.cleanup_proof = None
        self._directory = self._domain = self._process = self._owner = None

    def box(self, *, timeout: float):
        if self.profile.controlled_config is not None:
            controller = ConfigBox
        elif self.profile.triton is not None:
            controller = TritonGraphBox if self.profile.aclgraph else TritonBox
        else:
            controller = GraphBox if self.profile.aclgraph else GroupBox
        return controller(self, self.profile.expected_members(), timeout=timeout)

    def cold_reference(self, *, timeout: float):
        """Serve the frozen workload from a fresh, owned reference process."""
        if not self.cold:
            raise BoxError("invalid_request", "iHC reference requires an independent launch")
        box = self.box(timeout=timeout)
        try:
            result = box.check("generate", {"prompt": IHC_PROMPT})
            if result["code"] != "ok" or not box.accept_evidence(result):
                raise BoxError("in_doubt", "independent iHC launch did not prove its output")
        finally:
            if box.close() is not True:
                raise BoxError("in_doubt", "independent iHC process cleanup is unproven")
        return TritonReference(
            result["identity"]["instance_id"],
            self.profile.triton.reference_key(self.cold_artifact),
            output_hash(result["details"]["output"]),
        ), result

    def start(self, deadline):
        if self._domain is not None or (
            self.cleanup_proof and not self.cleanup_proof["domain_empty"]
        ):
            raise BoxError("in_doubt", "prior Ascend group process domain has not closed")
        if self.profile.expected_sources() != self.sources:
            raise BoxError("binding_mismatch", "fixed group parent changed across launches")
        name = "ascend-hy4-aclgraph" if self.profile.aclgraph else "ascend-group"
        if self.profile.triton is not None:
            name = f"ascend-hy4-ihc-{self.profile.triton.mode}"
        elif self.profile.controlled_config is not None:
            name = "ascend-controlled-config"
        expected = Identity(
            uuid4().hex,
            self.lease_id,
            name,
            0,
            uuid4().hex,
        )
        self.launches += 1
        self.startup = None
        self._directory = TemporaryDirectory(prefix="bx-group-")
        directory = Path(self._directory.name)
        self._socket = directory / "control.sock"
        ready = directory / "ready.json"
        config = directory / "launch.json"
        config.write_text(
            json.dumps(
                {
                    "identity": asdict(expected),
                    "profile": asdict(self.profile),
                    "sources": self.sources,
                    **({"cold": True, "cold_source": self.cold_source} if self.cold else {}),
                }
            ),
            encoding="utf-8",
        )
        argv = [sys.executable, "-m", f"{__package__}.group_runtime", str(config)]
        domain = self.launch(argv, self.launches)
        self._process, self._owner = domain.__enter__()
        self._domain = domain
        while monotonic() < deadline and self._process.poll() is None:
            if ready.is_file():
                value = json.loads(ready.read_text(encoding="utf-8"))
                members = self._verify_start(value, expected)
                self.startup = {
                    "identity": asdict(expected),
                    "members": [asdict(member) for member in members],
                    "process_group_id": self._owner["process_group_id"],
                }
                return expected, members
            sleep(0.02)
        raise BoxError("in_doubt", "owned Ascend frontend did not prove the group startup")

    def _verify_start(self, value, identity):
        frontend = self._process.pid
        process_group = self._owner.get("process_group_id")
        if (
            value.get("pid") != frontend
            or frontend != process_group
            or os.getpgid(frontend) != process_group
        ):
            raise BoxError("in_doubt", "Core readiness does not belong to the owned domain")
        if "error" in value:
            raise BoxError(value["error"]["code"], value["error"]["reason"])
        if not self._socket.is_socket():
            raise BoxError("in_doubt", "group private ingress did not start")
        rows = [
            decode(row.encode("ascii"), schema_version=GROUP_SCHEMA_VERSION)
            for row in value["rows"]
        ]
        members = [Member.parse(row["member"]) for row in rows]
        if any(Identity.parse(row["identity"]) != identity for row in rows):
            raise BoxError("in_doubt", "startup participant has a different lease or activation")
        pids, devices = {frontend}, set()
        for member in members:
            pid = member.proof.get("process")
            module = CORE_MODULE if member.role == "core" else WORKER_MODULE
            if (
                type(pid) is not int
                or pid <= 0
                or pid in pids
                or os.getpgid(pid) != process_group
                or member.proof.get("source_hash") != self.sources[module]
            ):
                raise BoxError("in_doubt", "participant is outside the owned process/source domain")
            pids.add(pid)
            if member.role == "worker":
                rank, device = member.proof.get("rank"), member.proof.get("device")
                if type(rank) is not int or device != f"npu:{rank}" or device in devices:
                    raise BoxError("in_doubt", "worker cannot prove distinct rank and device")
                devices.add(device)
        return members

    def cleanup(self, deadline):
        if self._domain is not None:
            try:
                self._domain.__exit__(None, None, None)
            finally:
                self.cleanup_proof = {
                    "process_group_id": self._owner.get("process_group_id"),
                    "domain_empty": self._owner.get("domain_empty") is True,
                }
                self._domain = None
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None
        return self.cleanup_proof is None or self.cleanup_proof["domain_empty"]

    def _route(self, data, action, deadline, cancellation):
        reply = exchange_on_socket(
            self._socket,
            frame(action=action, data=data.decode("ascii")),
            deadline,
            cancellation,
        )
        return decode(reply, schema_version=GROUP_SCHEMA_VERSION)

    def exchange(self, data, deadline, cancellation):
        result = self._route(data, "exchange", deadline, cancellation)
        return [row.encode("ascii") for row in result["rows"]]

    def resume(self, command, cancellation):
        result = self._route(command.wire(), "resume", command.deadline, cancellation)
        if result != {"schema_version": GROUP_SCHEMA_VERSION, "resumed": True}:
            raise BoxError("in_doubt", "group frontend did not acknowledge resume")
