"""Persistently spend a whole-session quality risk across search and final.

Allocation k receives alpha_total / (k*(k+1)); their sum is alpha_total.
Allocations are committed before dispatch, never refunded, and reused only by
the identical protocol/source/phase/attempt. A crash with an unindexed receipt
fails closed, rather than recycling its risk. This is accounting, not a sandbox
against an owner deliberately deleting the entire session evidence directory.
"""

import uuid
from fractions import Fraction

from ..records.artifact_primitives import file_lock
from ..records.atomic_json import durable_write_json


def allocate(path, binding, risk_pct, *, execution_token, read, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path.with_suffix(path.suffix + ".lock")):
        anchor = path.with_suffix(path.suffix + ".anchor.json")
        journal = path.with_suffix(path.suffix + ".allocations")
        policy = {"protocol_sha256": binding["protocol_sha256"],
                  "alpha_total": str(Fraction(str(risk_pct)) / 100)}
        if not path.exists():
            if anchor.exists() or journal.exists():
                raise ValueError("Quality risk ledger missing; cannot reset allocated risk")
            durable_write_json(anchor, {"scope": uuid.uuid4().hex, "policy": policy},
                               exclusive=True)
            durable_write_json(path, {"anchor": read(anchor), "allocations": []}, exclusive=True)
        state = read(path)
        if read(anchor) != state["anchor"] or state["anchor"]["policy"] != policy:
            raise ValueError("Quality risk ledger scope or frozen policy changed")
        expected = []
        bindings = set()
        for k, receipt in enumerate(state["allocations"], 1):
            file = journal / f"{k:08d}.json"
            body = dict(receipt)
            checksum = body.pop("receipt_sha256")
            if (read(file) != receipt or receipt["ordinal"] != k
                    or receipt["scope"] != state["anchor"]["scope"]
                    or receipt["policy"] != policy or checksum != digest(body)
                    or receipt["binding"]["protocol_sha256"] != policy["protocol_sha256"]
                    or receipt["status"] != "spent_before_dispatch"
                    or digest(receipt["binding"]) in bindings
                    or receipt["alpha"] != str(Fraction(policy["alpha_total"]) / (k * (k + 1)))):
                raise ValueError("Quality risk allocation evidence changed")
            bindings.add(digest(receipt["binding"]))
            expected.append(file.name)
        if journal.exists() and sorted(p.name for p in journal.iterdir()) != expected:
            raise ValueError("Unindexed quality risk allocation; retain spent risk and reconcile")
        for receipt in state["allocations"]:
            if receipt["binding"] == binding:
                if receipt["execution_token"] != execution_token:
                    raise ValueError("Attempt already allocated to a different execution/order")
                return receipt
        k = len(expected) + 1
        receipt = {"scope": state["anchor"]["scope"], "policy": policy,
                   "binding": binding, "ordinal": k, "status": "spent_before_dispatch",
                   "execution_token": execution_token,
                   "alpha": str(Fraction(policy["alpha_total"]) / (k * (k + 1)))}
        receipt["receipt_sha256"] = digest(receipt)
        journal.mkdir(exist_ok=True)
        durable_write_json(journal / f"{k:08d}.json", receipt, exclusive=True)
        state["allocations"].append(receipt)
        durable_write_json(path, state)
        return receipt
