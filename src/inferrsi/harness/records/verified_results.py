"""Retain public successes and their dispatch receipts for one live worker."""

import json


class VerifiedResults:
    """Store independent JSON bytes. Callers validate the task-specific sweep first."""

    def __init__(self, epoch, binding):
        if not epoch or not binding:
            raise ValueError("a worker epoch and protocol binding are required")
        self._scope = (epoch, binding)
        self._results = {}

    def check_scope(self, request):
        if (request.get("epoch"), request.get("binding")) != self._scope:
            raise ValueError("wrong epoch or protocol for result reuse")
        if request.get("final") or not request.get("job") or not request.get("sha256"):
            raise ValueError("only identified public trials are reusable")
        return request["sha256"]

    def retain(self, request, events, report):
        key = self.check_scope(request)
        if report.get("candidate_sha256") != key or key in self._results or not events:
            raise ValueError("missing, duplicate or misbound success")
        proof = dict(request=request, events=events, report=report)
        self._results[key] = json.dumps(proof, allow_nan=False, separators=(",", ":"))

    def lookup(self, request):
        proof = self._results.get(self.check_scope(request))
        if proof is None:
            return None
        origin = json.loads(proof)
        if origin["request"]["job"] == request["job"]:
            raise ValueError("job cannot reuse itself")
        return origin

    def __len__(self):
        return len(self._results)
