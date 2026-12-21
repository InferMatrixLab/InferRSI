"""Review a measured project patch and explicitly contribute it from a GitHub fork."""

import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.parse import quote, urlencode

from ...harness.executor.candidates import describe, isolated_git_environment
from .. import delivery
from ..storage.artifacts import atomic_write_json, digest, file_lock

_LOGIN = r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,37}[a-zA-Z0-9])?"
_REPO = rf"{_LOGIN}/(?!\.{1,2}$)[a-zA-Z0-9_.-]{{1,100}}"
_SHA = r"[0-9a-f]{40}"
_FILE_MODES = {"100644", "100755"}


class UpstreamError(ValueError):
    """A failed check or a contribution that could not be completed."""


def _run(args, stage, *, cwd=None, env=None, payload=None, output=subprocess.PIPE):
    try:
        process = subprocess.run(
            args, cwd=cwd, env=env, input=payload, stdout=output, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL if payload is None else None, timeout=120, check=False,
        )
    except FileNotFoundError:
        raise UpstreamError(
            f"{stage} failed. Check that {args[0]} and the input directory exist"
        ) from None
    except (OSError, subprocess.TimeoutExpired):
        raise UpstreamError(f"{stage} could not complete") from None
    if process.returncode:
        raise UpstreamError(f"{stage} failed")
    return process.stdout


def _git(repo, *args, stage, payload=None, output=subprocess.PIPE, protocol=""):
    env = isolated_git_environment()
    env.update(GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL=protocol,
               GH_PROMPT_DISABLED="1")
    return _run(["git", "--no-pager", *args], stage, cwd=repo, env=env,
                payload=payload, output=output)


def _tree(repo, revision):
    rows = _git(repo, "ls-tree", "-rz", "--full-tree", revision, stage="Read Git tree")
    entries = {}
    for row in rows.split(b"\0")[:-1]:
        metadata, path = row.split(b"\t", 1)
        mode, _, oid = metadata.decode("ascii").split()
        entries[path.decode("utf-8")] = (mode, oid)
    return entries


def _blob_hashes(repo, oids):
    """Hash Git's exact stored bytes in one process with bounded memory use."""
    result = {}
    with TemporaryFile() as stream:
        _git(repo, "cat-file", "--batch", stage="Read measured Git blobs",
             payload=("\n".join(oids) + "\n").encode("ascii"), output=stream)
        stream.seek(0)
        for oid in oids:
            header = stream.readline().split()
            if len(header) != 3 or header[:2] != [oid.encode("ascii"), b"blob"]:
                raise UpstreamError("A measured Git blob is missing")
            remaining = int(header[2])
            hasher = hashlib.sha256()
            while remaining:
                block = stream.read(min(remaining, 1024 * 1024))
                if not block:
                    raise UpstreamError("A measured Git blob is truncated")
                hasher.update(block)
                remaining -= len(block)
            if stream.read(1) != b"\n":
                raise UpstreamError("Could not read the measured Git blob boundary")
            result[oid] = hasher.hexdigest()
    return result


def _delivery_proof(session):
    snapshot, result, _ = delivery.project(session, export_id="upstream-review")
    final = result["final"] or {}
    if not (
        result["campaign"]["task_kind"] == "project"
        and result["completion"]["status"] == "completed"
        and result["outcome"]["kind"] == "improved"
        and result["acceptance"]["delivery_accepted"] is True
        and result["acceptance"]["verdict"] == "PASS"
        and final["binding"]["kind"] == "fingerprint"
    ):
        raise UpstreamError("Contribution requires a project improvement with verified final PASS")

    manifests = []
    for key in ("baseline", "selected_candidate"):
        item = result[key]
        path = snapshot.path(item["path"])
        if not path.is_dir():
            raise UpstreamError("Contribution requires repository-relative project snapshots")
        fingerprint, manifest, _ = describe(path)
        if fingerprint != item["fingerprint"]:
            raise UpstreamError("Retained project files changed during review")
        manifests.append(manifest)

    proof = {
        "campaign_id": result["campaign"]["id"],
        "final_attempt": final["attempt_id"],
        "verdict": "PASS",
        "optimization_speedup": result["outcome"]["optimization_speedup"],
        "assessment_sha256": snapshot.entries[final["assessment_ref"]]["observed_sha256"],
        "baseline_fingerprint": result["baseline"]["fingerprint"],
        "candidate_fingerprint": result["selected_candidate"]["fingerprint"],
        "source_revisions": {source["type"]: source["revision"] for source in result["sources"]
                             if source["type"] in {"campaign", "plan", "optimization_state"}},
    }
    return proof, manifests


def _candidate_parent(repo, candidate):
    if not re.fullmatch(_SHA, candidate):
        raise UpstreamError("Supply a full 40-character candidate commit ID")
    kind = _git(repo, "cat-file", "-t", candidate, stage="Read supplied Git commit").strip()
    if kind != b"commit":
        raise UpstreamError("Candidate must be a Git commit")
    commit = _git(repo, "cat-file", "commit", candidate, stage="Read raw candidate commit")
    header = commit.partition(b"\n\n")[0]
    parents = [line[7:].decode("ascii") for line in header.splitlines()
               if line.startswith(b"parent ")]
    if len(parents) != 1 or not re.fullmatch(_SHA, parents[0]):
        raise UpstreamError("Candidate must be one commit directly on the measured baseline")
    return parents[0]


def _verified_patch(repo, baseline, candidate, manifests):
    trees = [_tree(repo, revision) for revision in (baseline, candidate)]
    before, after = trees
    changed = sorted(
        path for path in before.keys() | after.keys() if before.get(path) != after.get(path)
    )
    if not changed:
        raise UpstreamError("Candidate commit has no file changes")

    for tree, manifest in zip(trees, manifests, strict=True):
        for path in changed:
            if path in tree and path not in manifest:
                raise UpstreamError(f"Changed path is outside the measured inputs: {path!r}")

    measured = []
    for tree, manifest in zip(trees, manifests, strict=True):
        for path, descriptor in manifest.items():
            mode, oid = tree.get(path, (None, None))
            if mode not in _FILE_MODES:
                raise UpstreamError(f"Measured path is not a regular Git file: {path!r}")
            if os.name != "nt" and (mode == "100755") != bool(descriptor["mode"] & 0o100):
                raise UpstreamError(f"Git executable bit differs from measured inputs: {path!r}")
            measured.append((oid, descriptor["sha256"], path))
    if os.name == "nt":
        for path in changed:
            new_mode = after.get(path, ("100644",))[0]
            if path in after and new_mode != before.get(path, ("100644",))[0]:
                raise UpstreamError(f"Executable bit changes require a POSIX snapshot: {path!r}")

    hashes = _blob_hashes(repo, sorted({oid for oid, _, _ in measured}))
    for oid, expected, path in measured:
        if hashes[oid] != expected:
            raise UpstreamError(f"Git bytes differ from measured inputs: {path!r}")
    return changed


@contextmanager
def _isolated_source(repo):
    objects = _git(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects",
                   stage="Locate source Git objects").decode("utf-8").splitlines()
    if len(objects) != 1 or not Path(objects[0]).is_absolute():
        raise UpstreamError("Could not locate the source Git object directory")
    with TemporaryDirectory(prefix="inferrsi-source-") as directory:
        scratch = Path(directory)
        _git(scratch, "init", "--bare", "--template=", "--object-format=sha1",
             stage="Prepare isolated source Git repository")
        (scratch / "objects/info/alternates").write_bytes((objects[0] + "\n").encode("utf-8"))
        yield scratch


def _preview_patch(repo, baseline, candidate):
    # Diff the pinned objects without consulting the checkout's filters or diff configuration.
    with _isolated_source(repo) as scratch:
        patch = _git(scratch, "diff", "--binary", "--no-color", "--no-ext-diff", "--no-textconv",
                     "--no-renames", baseline, candidate, "--", stage="Read the reviewed Git patch")
    if not patch:
        raise UpstreamError("Could not produce the reviewed Git patch")
    try:
        return patch.decode("utf-8")
    except UnicodeDecodeError:
        raise UpstreamError("The reviewed Git patch cannot be displayed as UTF-8") from None


def _github(endpoint, *, stage, payload=None):
    env = {key: value for key, value in os.environ.items() if key != "GH_DEBUG"}
    env["GH_PROMPT_DISABLED"] = "1"
    args = ["gh", "api", "--hostname", "github.com", endpoint]
    if payload is not None:
        args.extend(["--method", "POST", "--input", "-"])
        payload = json.dumps(payload).encode("ascii")
    response = _run(args, stage, env=env, payload=payload)
    try:
        return json.loads(response)
    except ValueError:
        raise UpstreamError(f"{stage} returned an invalid GitHub response") from None


def _active_account():
    try:
        actor = _github("user", stage="Read GitHub CLI account")
    except UpstreamError as exc:
        raise UpstreamError(f"{exc}. Check `gh auth status --hostname github.com`") from None
    login = actor.get("login", "")
    if not re.fullmatch(_LOGIN, login):
        raise UpstreamError("The active GitHub CLI login could not be verified")
    return login.casefold()


def _check_account(account):
    if _active_account() != account:
        raise UpstreamError("Active GitHub CLI account differs from the reviewed account")


def _fork_ref(fork, branch):
    refs = _github(f"repos/{fork}/git/matching-refs/heads/{branch}", stage="Read fork branch")
    for entry in refs:
        if entry["ref"] == f"refs/heads/{branch}":
            return entry["object"]["sha"]
    return None


def _write_once_ruleset(fork, branch):
    """Check the GitHub branch rules that keep a created ref fixed."""
    rules = _github(f"repos/{fork}/rules/branches/{quote(branch, safe='')}?per_page=100",
                    stage="Read active rules for the reviewed fork branch")
    required = {"update", "deletion"}
    by_ruleset = {}
    for rule in rules:
        identifier, kind = rule.get("ruleset_id"), rule.get("type")
        if not (
            type(identifier) is int and identifier > 0 and kind in required
            and rule.get("ruleset_source_type") == "Repository"
            and rule.get("ruleset_source", "").casefold() == fork
        ):
            continue
        allows_sync = (rule.get("parameters") or {}).get("update_allows_fetch_and_merge", False)
        if kind == "update" and allows_sync is not False:
            continue
        by_ruleset.setdefault(identifier, set()).add(kind)
    for identifier, kinds in by_ruleset.items():
        if kinds != required:
            continue
        settings = _github(f"repos/{fork}/rulesets/{identifier}",
                           stage="Check bypass permissions on the fork branch ruleset")
        if (
            settings.get("id") == identifier
            and settings.get("enforcement") == "active"
            and settings.get("target") == "branch"
            and settings.get("source_type") == "Repository"
            and settings.get("source", "").casefold() == fork
            and settings.get("bypass_actors") == []
            and isinstance(settings.get("updated_at"), str) and settings["updated_at"]
        ):
            return identifier, settings["updated_at"]
    raise UpstreamError("Keep the local preview until GitHub verifies an active fork ruleset "
                        "that blocks updates and deletions without bypass or fork syncing")


def _push(repo, url, account, branch, candidate):
    # Reuse the Git objects with a fresh transport configuration for the approved fork.
    with _isolated_source(repo) as scratch:
        ref = f"refs/heads/{branch}"
        _git(scratch, "-c", "credential.helper=!gh auth git-credential",
             "-c", f"credential.username={account}", "-c", "http.followRedirects=false",
             "push", "--no-follow-tags", f"--force-with-lease={ref}:", url, f"{candidate}:{ref}",
             stage="Create the reviewed branch on the GitHub fork",
             protocol="https" if url.startswith("https://") else "file")


def _pull_receipt(item, review, status):
    base, head = item.get("base", {}), item.get("head", {})
    number = item.get("number")
    if not (
        (base.get("repo") or {}).get("full_name", "").casefold() == review["target"]
        and base.get("ref") == review["base"]
        and (head.get("repo") or {}).get("full_name", "").casefold() == review["fork"]
        and head.get("ref") == review["branch"]
        and head.get("sha") == review["candidate"]
        and type(number) is int and number > 0
    ):
        raise UpstreamError("GitHub pull request differs from the reviewed target or commit")
    if item.get("title") != review["title"] or item.get("body") != review["body"]:
        raise UpstreamError("GitHub pull request text differs from the reviewed title or body")
    return {"status": status, "review_id": review["review_id"], "candidate": review["candidate"],
            "branch": review["branch"],
            "pull_request": f"https://github.com/{review['target']}/pull/{number}",
            "state": item["state"], "draft": item["draft"]}


def _existing_pull(review):
    query = urlencode({"head": f"{review['account']}:{review['branch']}",
                       "base": review["base"], "state": "all", "per_page": 100})
    pulls = _github(f"repos/{review['target']}/pulls?{query}", stage="Check existing pull requests")
    if pulls:
        return _pull_receipt(pulls[0], review, "existing")
    return None


def _publish(repo, review):
    target, fork, account = review["target"], review["fork"], review["account"]
    candidate, branch = review["candidate"], review["branch"]
    _check_account(account)
    details = _github(f"repos/{fork}", stage="Verify the personal GitHub fork")
    parent, owner = details.get("parent", {}), details.get("owner", {})
    if not (
        details.get("full_name", "").casefold() == fork
        and details.get("fork") is True
        and owner.get("login", "").casefold() == account
        and owner.get("type") == "User"
        and parent.get("full_name", "").casefold() == target
        and parent.get("private") is False
        and details.get("permissions", {}).get("push") is True
    ):
        raise UpstreamError("Use a writable personal fork of the reviewed public GitHub repository")

    existing = _existing_pull(review)
    if existing:
        return existing
    baseline, base = review["baseline"], quote(review["base"], safe="")
    comparison = _github(f"repos/{target}/compare/{baseline}...{base}",
                         stage="Compare the measured baseline to the upstream base branch")
    if comparison.get("merge_base_commit", {}).get("sha") != baseline:
        raise UpstreamError("The measured baseline is outside the upstream base branch history")

    remote = _fork_ref(fork, branch)
    if remote is not None and remote != candidate:
        raise UpstreamError("The reviewed fork branch already points to a different commit")
    ruleset = _write_once_ruleset(fork, branch)
    if remote is None:
        try:
            _push(repo, f"https://github.com/{fork}.git", account, branch, candidate)
        except UpstreamError:
            if _fork_ref(fork, branch) != candidate:
                raise

    _check_account(account)
    if _write_once_ruleset(fork, branch) != ruleset or _fork_ref(fork, branch) != candidate:
        raise UpstreamError("The reviewed fork branch or its rules changed. Keep the local preview")
    payload = {"title": review["title"], "body": review["body"], "base": review["base"],
               "head": f"{account}:{branch}", "draft": True, "maintainer_can_modify": False}
    try:
        pull = _github(f"repos/{target}/pulls", stage="Open upstream draft pull request",
                       payload=payload)
    except UpstreamError:
        existing = _existing_pull(review)
        if existing:
            return existing
        raise UpstreamError("Draft creation could not be confirmed. Check fork and upstream "
                            "permissions, then retry the same approved review") from None
    return _pull_receipt(pull, review, "published")


def _build_review(session, repo, *, target, base, account, fork, candidate, title, body):
    if not re.fullmatch(_LOGIN, account) or not re.fullmatch(_REPO, target):
        raise UpstreamError("Supply a GitHub login and an upstream OWNER/REPO")
    account, target = account.casefold(), target.casefold()
    fork = (fork or f"{account}/{target.split('/')[1]}").casefold()
    if not re.fullmatch(_REPO, fork) or not fork.startswith(f"{account}/") or fork == target:
        raise UpstreamError("Supply the reviewed account's personal fork as OWNER/REPO")
    _git(repo, "check-ref-format", f"refs/heads/{base}", stage="Validate the upstream base branch")

    title = title.strip()
    if not title or len(title.splitlines()) != 1 or not body.strip() or "\0" in title + body:
        raise UpstreamError("Supply a single-line title and a nonempty reviewed PR body")
    proof, manifests = _delivery_proof(session)
    baseline = _candidate_parent(repo, candidate)
    changed = _verified_patch(repo, baseline, candidate, manifests)
    return {
        "schema_version": 1, "repo": str(repo), "target": target, "base": base, "account": account,
        "fork": fork, "baseline": baseline, "candidate": candidate,
        "branch": f"inferrsi/{candidate}", "title": title, "body": body, "evidence": proof,
        "changed_paths": changed, "patch": _preview_patch(repo, baseline, candidate),
    }


@contextmanager
def _locked_review(session):
    if not session.is_dir():
        raise UpstreamError("Supply an existing --session directory")
    path = session.resolve() / "upstream-review.json"
    lock = path.with_suffix(".lock")
    if path.resolve() != path or lock.resolve() != lock:
        raise UpstreamError("Upstream reviews must stay inside the session directory")
    try:
        with file_lock(lock):
            yield path
    except BlockingIOError:
        raise UpstreamError(
            "Another upstream operation is active for this session. Retry shortly"
        ) from None


def prepare_review(session: Path, repo: Path, *, target: str, base: str, account: str | None,
                   fork: str | None, candidate: str | None, title: str, body_file: Path):
    """Freeze a review of retained evidence, Git objects and the intended public payload."""
    repo = repo.resolve()
    if candidate is None:
        candidate = _git(repo, "rev-parse", "--verify", "HEAD",
                         stage="Resolve candidate HEAD").strip().decode("ascii")
    body = body_file.read_text(encoding="utf-8-sig").rstrip("\n")
    review = _build_review(
        session, repo, target=target, base=base, account=account or _active_account(),
        fork=fork, candidate=candidate, title=title, body=body,
    )
    review_id = digest(review)
    with _locked_review(session) as path:
        atomic_write_json(path, review)
    return {
        "status": "ready_for_review", "review_id": review_id, "review_path": str(path), **review,
    }


def publish_review(session: Path, approved_review: str):
    """Revalidate the saved preview and publish only the approved public payload."""
    if not re.fullmatch(r"[0-9a-f]{64}", approved_review):
        raise UpstreamError("Supply the preview's full review_id")
    with _locked_review(session) as path:
        if not path.is_file():
            raise UpstreamError("Approved upstream review was not found in this session")
        review = json.loads(path.read_bytes())
        if not isinstance(review, dict) or review.get("schema_version") != 1:
            raise UpstreamError("Unsupported upstream review format")
        if digest(review) != approved_review:
            raise UpstreamError("Review digest differs. Approve the current preview")

        repo = Path(review["repo"])
        current = _build_review(
            session, repo, target=review["target"], base=review["base"], account=review["account"],
            fork=review["fork"], candidate=review["candidate"], title=review["title"],
            body=review["body"],
        )
        if digest(current) != approved_review:
            raise UpstreamError("Reviewed evidence changed. Prepare and approve a new review")
        return _publish(repo, {"review_id": approved_review, **current})
