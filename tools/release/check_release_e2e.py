"""Require Buildkite's real A2 agent task and final retest for a release commit."""

import argparse
import json
import os
import re
from http.client import HTTPException, HTTPSConnection
from urllib.parse import urlencode, urlsplit
from uuid import UUID

BUILDS = "/v2/organizations/infermatrixlab/pipelines/inferrsi/builds"
STEP = "qwen-image-agent-a2"
SHA256 = re.compile("[0-9a-f]{64}")


class Blocked(Exception):
    """Only fixed, non-sensitive messages may reach the Actions log."""


def _get(host, path, *, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    connection = HTTPSConnection(host, timeout=20)
    try:
        connection.request("GET", path, headers=headers)
        response = connection.getresponse()
        if response.status == 302 and token and path.endswith("/download"):
            # Buildkite returns a short-lived signed storage URL. Never forward
            # the API token, print the URL, or follow another redirect.
            location = urlsplit(response.getheader("Location") or "")
            if (location.scheme != "https" or location.username is not None
                    or location.port not in (None, 443) or not location.hostname
                    or not (location.hostname == "buildkiteartifacts.com"
                            or location.hostname.endswith(".buildkiteartifacts.com")
                            or re.fullmatch(r"[a-z0-9.-]+\.s3([.-][a-z0-9-]+)?\.amazonaws\.com",
                                            location.hostname))):
                raise Blocked("Unexpected Buildkite artifact destination")
            return _get(location.hostname, location.path + "?" + location.query)
        if response.status != 200:
            raise Blocked("Buildkite evidence unavailable")
        limit = 2_000_000 if token else 64_000
        data = response.read(limit + 1)
        if len(data) > limit:
            raise Blocked("Oversized Buildkite response")
        return json.loads(data)
    finally:
        connection.close()


def _one(items, message):
    if len(items) != 1:
        raise Blocked(message)
    return items[0]


def verify(commit, branch, api):
    if not re.fullmatch("[0-9a-f]{40}", commit) or not branch:
        raise Blocked("Invalid release source")
    # Do not filter on passed state. A newer failure must supersede an older pass.
    query = urlencode({"branch": branch, "commit": commit, "per_page": 1})
    build = _one(api(f"{BUILDS}?{query}"), "No matching Buildkite build")
    number = build["number"]
    if (type(number) is not int or number < 1 or build["commit"] != commit
            or build["branch"] != branch or build.get("pull_request")
            or build["state"] != "passed" or build["blocked"] is not False
            or build["env"].get("NIGHTLY") != "1"
            or build["env"].get("INFERRSI_E2E_PREPARE_INTAKE") == "1"):
        raise Blocked("Latest build is not a successful formal main-branch run")
    job = _one([j for j in build["jobs"] if j.get("step_key") == STEP],
               "Expected one A2 experiment job")
    if (job["type"] != "script" or job["state"] != "passed" or job["soft_failed"] is not False
            or type(job["exit_status"]) is not int or job["exit_status"] != 0):
        raise Blocked("The A2 experiment did not pass")
    job_id = str(UUID(job["id"]))
    path = f"{BUILDS}/{number}/jobs/{job_id}/artifacts"
    artifacts = api(path)

    def receipt(name):
        artifact = _one([a for a in artifacts if a["path"] == f"buildkite-artifacts/{name}"],
                        "Missing or ambiguous E2E receipt")
        if artifact["job_id"] != job_id or artifact["state"] != "finished":
            raise Blocked("Unavailable or mismatched E2E receipt")
        data = api(f"{path}/{UUID(artifact['id'])}/download")
        if data["buildkite_job_id"] != job_id:
            raise Blocked("Stale E2E receipt from another job")
        return data

    launch = receipt("ci-authorization.json")
    auth = launch["authorization"]
    if (auth["rule"] != "qwen-a2-nightly" or auth["inferrsi_revision"] != commit
            or not SHA256.fullmatch(launch["intake_sha256"])
            or not SHA256.fullmatch(auth["policy_sha256"])
            or not SHA256.fullmatch(auth["launch_sha256"])
            or not re.fullmatch("[0-9a-f]{40}", launch["baseline_revision"])):
        raise Blocked("CI authorization does not match the release")
    final = receipt("final-retest.json")
    attempt = final["final_attempt_id"]
    initiator = final["final_retest_initiator"]
    if (final["baseline_revision"] != launch["baseline_revision"]
            or final["verdict"] != "PASS" or final["binding_verified"] is not True
            or not re.fullmatch("[0-9a-f]{32}", attempt)
            or initiator not in ("agent", "pytest_fallback")
            or final["attempt_initiators"][attempt] != initiator
            or not SHA256.fullmatch(final["campaign_result_sha256"])):
        raise Blocked("No verified passing final retest")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--branch", required=True)
    args = parser.parse_args()
    token = os.environ.get("BUILDKITE_READ_TOKEN")
    if not token:
        parser.exit(1, "Release blocked: missing INFERRSI_BUILDKITE_READ_TOKEN\n")
    try:
        number = verify(args.commit, args.branch,
                        lambda path: _get("api.buildkite.com", path, token=token))
    except Blocked as error:
        parser.exit(1, f"Release blocked: {error}\n")
    except (HTTPException, OSError, ValueError, KeyError, TypeError, AttributeError,
            RecursionError):
        parser.exit(1, "Release blocked: unreadable Buildkite evidence\n")
    print(f"Verified {STEP} for {args.commit} in Buildkite build #{number}")


if __name__ == "__main__":
    main()
