"""Publish a draft upstream PR from a verified InferRSI optimization artifact."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def github_pulls(upstream, *, query=None, payload=None):
    url = f"https://api.github.com/repos/{upstream}/pulls"
    if query:
        url += "?" + urlencode(query)
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with build_opener(NoRedirect()).open(request, timeout=45) as response:
        return json.load(response)


def _push_publication_branch(git, ref):
    from inferrsi.harness.records.evidence import sanitized_text

    command = [*git, "push", f"--force-with-lease={ref}:", "fork", f"HEAD:{ref}"]
    transient_errors = (
        "connection timed out", "failed to connect", "connection reset",
        "could not resolve host", "the tls connection was non-properly terminated",
    )
    for attempt in range(1, 4):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            return
        error = result.stderr
        if attempt == 3 or not any(message in error.lower() for message in transient_errors):
            diagnostic = sanitized_text(error, limit=None)
            raise RuntimeError(f"GitHub publication push failed: {diagnostic}")
        print(f"GitHub push attempt {attempt} hit a network error; retrying.", flush=True)
        time.sleep(5 * attempt)


def _ensure_publication_branch(git, ref, baseline):
    remote_branch = [*git, "ls-remote", "--heads", "fork", ref]
    if not subprocess.check_output(remote_branch):
        try:
            _push_publication_branch(git, ref)
            return
        except RuntimeError:
            if not subprocess.check_output(remote_branch):
                raise
    subprocess.run([*git, "fetch", "--depth=2", "fork", ref], check=True)
    expected_tree = subprocess.check_output([*git, "rev-parse", "HEAD^{tree}"])
    remote_tree = subprocess.check_output([*git, "rev-parse", "FETCH_HEAD^{tree}"])
    remote_parent = subprocess.check_output([*git, "rev-parse", "FETCH_HEAD^"], text=True)
    if remote_tree != expected_tree or remote_parent.strip() != baseline:
        raise ValueError("The existing publication branch differs from this baseline and patch")


def publish(settings, fork, baseline, patch, export):
    upstream = settings["repository"]
    contributor_intent = settings.get("contributor_intent")
    if not isinstance(contributor_intent, str) or not contributor_intent.strip():
        raise ValueError("Publication requires the human contributor's explicit intent")
    if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+", upstream):
        raise ValueError("Invalid upstream GitHub repository")
    owner, _, name = fork.partition("/")
    if (not re.fullmatch(r"[A-Za-z0-9-]+", owner)
            or name != upstream.split("/")[1] or fork.lower() == upstream.lower()):
        raise ValueError("INFERRSI_E2E_PR_FORK must name a writable fork as OWNER/REPO")
    branch = f"inferrsi/{baseline[:12]}-{hashlib.sha256(patch).hexdigest()[:12]}"
    head = f"{owner}:{branch}"
    query = {"head": head, "base": settings["base"], "state": "all"}
    existing = github_pulls(upstream, query=query)
    if existing:
        return existing[0]["html_url"]

    body = (
        f"{settings['summary']}\n\n"
        f"Baseline: `{baseline}`\n\n"
        "InferRSI independently retested the candidate against the frozen local baseline. "
        "The performance and request-completion gates passed.\n\n"
        f"## Contributor intent\n\n{contributor_intent.strip()}\n"
    )
    with TemporaryDirectory(prefix="pr-checkout-", dir=export.parent) as checkout:
        git = ["git", "-C", checkout, "-c", "http.version=HTTP/1.1"]
        subprocess.run([*git, "init", "--quiet"], check=True)
        subprocess.run([*git, "remote", "add", "origin", f"https://github.com/{upstream}.git"],
                       check=True)
        subprocess.run([*git, "remote", "add", "fork", f"https://github.com/{fork}.git"],
                       check=True)
        subprocess.run([*git, "fetch", "--no-tags", "--depth=1", "origin", baseline],
                       check=True)
        fetched = subprocess.check_output([*git, "rev-parse", "FETCH_HEAD"], text=True).strip()
        if fetched != baseline:
            raise ValueError("Fetched GitHub baseline differs from the experiment revision")
        subprocess.run([*git, "fsck", "--connectivity-only", "--no-dangling", "FETCH_HEAD"],
                       check=True)
        subprocess.run([*git, "switch", "-c", branch, "FETCH_HEAD"], check=True)
        subprocess.run([*git, "apply", "--index", "-p2", "-"], input=patch, check=True)
        git_name = os.environ["INFERRSI_PR_GIT_NAME"]
        git_email = os.environ["INFERRSI_PR_GIT_EMAIL"]
        commit_environment = {
            **os.environ,
            "GIT_AUTHOR_NAME": git_name,
            "GIT_AUTHOR_EMAIL": git_email,
            "GIT_COMMITTER_NAME": git_name,
            "GIT_COMMITTER_EMAIL": git_email,
        }
        subprocess.run(
            [*git, "commit", "-s", "-m", settings["title"],
             "-m", "Agent-assisted-by: Codex (implementation)"],
            env=commit_environment, check=True,
        )
        ref = f"refs/heads/{branch}"
        credential_helper = (
            "!f() { if test \"$1\" = get; then "
            "printf 'username=x-access-token\\npassword=%s\\n' \"$GH_TOKEN\"; fi; }; f"
        )
        git += ["-c", "credential.helper=", "-c", f"credential.helper={credential_helper}"]
        _ensure_publication_branch(git, ref, baseline)
        try:
            return github_pulls(upstream, payload={
                "base": settings["base"],
                "head": head,
                "draft": True,
                "title": settings["title"],
                "body": body,
            })["html_url"]
        except HTTPError as error:
            if error.code != 422:
                raise
            existing = github_pulls(upstream, query=query)
            if not existing:
                raise
            return existing[0]["html_url"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    required_env = (
        "INFERRSI_E2E_PR_FORK", "GH_TOKEN", "INFERRSI_PR_GIT_NAME", "INFERRSI_PR_GIT_EMAIL",
    )
    for name in required_env:
        if not os.environ.get(name, "").strip():
            parser.error(f"Set {name}")

    settings = json.loads(args.task.read_text(encoding="utf-8"))["upstream_pr"]
    manifest = json.loads((args.artifacts / "publication.json").read_text(encoding="utf-8"))
    patch = (args.artifacts / "vllm-omni-optimization.patch").read_bytes()
    baseline = manifest["baseline_revision"]
    if manifest.get("schema_version") != 1 or not re.fullmatch(r"[0-9a-f]{40}", baseline):
        parser.error("Invalid publication manifest or baseline revision")
    if not patch or hashlib.sha256(patch).hexdigest() != manifest["patch_sha256"]:
        parser.error("The optimization patch does not match its publication manifest")

    fork = os.environ["INFERRSI_E2E_PR_FORK"]
    with TemporaryDirectory(prefix="inferrsi-publication-") as directory:
        url = publish(settings, fork, baseline, patch, Path(directory))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(url + "\n", encoding="utf-8")
    print(url)


if __name__ == "__main__":
    main()
