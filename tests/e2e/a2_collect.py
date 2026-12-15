"""Collect once from an immutable private job snapshot. Only 'output' may leave it."""

import re

from a2_review import TASK, _decode, _digest, _encode, _require, prepare, trial


def collect(source, *, receipts, export, session):
    """Return (public Check output, private originals) after the caller authenticates the job.

    The caller owns the three roots. Keep the private byte map in restricted storage.
    Never feed it to a GitHub Check, a PR comment or a public CI artifact glob.
    """
    originals = {}

    def read(root, name):
        raw = trial.protocol_path(root, name).read_bytes()
        originals[name] = raw
        return raw

    launch = _decode(read(receipts, "ci-authorization.json"))
    retest = _decode(read(receipts, "final-retest.json"))
    campaign = read(export, "campaign-result.json")
    intake = trial.protocol_path(session, "intake.json").read_bytes()
    _require(_digest(intake) == launch["intake_sha256"] and
             _encode(_decode(intake)["ci_authorization"]) == _encode(launch["authorization"]),
             "launch.intake")
    state = _decode(trial.protocol_path(session, "state.json").read_bytes())
    initial = state["initial_reference"]
    finals = [a for a in state["attempts"] if a["kind"] == "final"]
    _require(state["state"] == "completed" and not state["pending"] and finals
             and not state.get("integrity_error") and _encode(state["final"]) == _encode(finals[-1])
             and state["final"]["attempt_id"] == finals[-1]["attempt_id"]
             == retest["final_attempt_id"], "session.final")

    def retained(kind, attempt, side):
        _require(re.fullmatch("[a-f0-9]{32}", attempt), "session.attempt")
        record, = [a for a in state["attempts"] if a["attempt_id"] == attempt]
        directory = f"{kind}/attempt-{attempt}"
        path = f"{directory}/observation.json"
        _require(record["path"] == directory and record["kind"] == kind, "session.path")
        if kind == "baseline":
            _require(initial["observation"] == path, "initial.observation")
        raw = read(session, path)
        _require(_digest(raw) == record["observation_sha256"], "observation.sha256")
        observation = _decode(raw)
        _require(observation["attempt_id"] == attempt and observation["kind"] == kind
                 and observation["path"] == directory, "observation.attempt")
        _require(_encode(observation) == _encode({k: v for k, v in record.items()
                                                   if k != "observation_sha256"}), "session.record")
        files = {}
        count = TASK["session"]["repetitions"] if kind == "baseline" else 1
        for index in range(1, count + 1):
            name = f"execution/measurement-{index:03d}-{side}/result.json"
            files[name] = read(session, f"{directory}/{name}")
        return observation, files

    baseline, base_files = retained("baseline", initial["attempt_id"], "baseline")
    final, candidate = retained("final", retest["final_attempt_id"], "candidate")
    report = _decode(campaign)
    check, = [c for c in report["checks"]
              if c["name"] == "frozen_assessment" and c["phase"] == "final"]
    _require(_encode(final["execution"]) == _encode(report["final"]["execution"])
             and final["candidate_sha256"] == report["final"]["fingerprint"], "final.observation")
    _require(_encode(final["assessment"]["evidence_files"])
             == _encode(check["observation"]["evidence_files"]), "final.files")
    output = prepare(source, launch=launch, retest=retest, campaign=campaign,
                     baseline_digests=baseline["assessment"]["evidence_files"],
                     baseline=base_files, candidate=candidate)
    return output, originals
