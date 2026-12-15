"""Compose plan, control and report operations at the command boundary."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from inferrsi.apps.storage.artifacts import write_json
from tools.skill_eval.compare import core as compare
from tools.skill_eval.pr import auto, core, retained


def main():
    parser = argparse.ArgumentParser(description="Revision-bound skill PR integration")
    parser.add_argument(
        "mode", choices=("prepare", "authorize", "execute", "pack", "publish", "control")
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    event = compare.read_json(Path(os.environ["GITHUB_EVENT_PATH"]))
    inputs = event.get("inputs", {})
    if inputs.get("action") == "plan" and args.mode not in ("prepare", "publish"):
        raise ValueError("Plan-only dispatch supports prepare and publish only")
    pr = int(inputs.get("pr") or event["pull_request"]["number"])
    repository = os.environ["GITHUB_REPOSITORY"]
    run_id = int(os.environ["GITHUB_RUN_ID"])
    if inputs.get("action") == "execute":
        raise ValueError("Legacy paid dispatch is blocked; use the audited label controller")
    if args.mode == "control":
        api = core.GitHub(repository, os.environ["GITHUB_TOKEN"])
        auto.controlled_execute(
            api, output, run_id=run_id, attempt=int(os.environ["GITHUB_RUN_ATTEMPT"])
        )
        return
    if args.mode == "execute":
        core.execute(output, compare.read_json(output / "approval.json"))
        return
    if args.mode == "pack":
        core.result_archive(output)
        return
    api = core.GitHub(repository, os.environ["GITHUB_TOKEN"])
    if args.mode == "prepare":
        current = api.pr(pr)
        subprocess.run(
            [
                "git",
                "fetch",
                "--no-tags",
                "--no-recurse-submodules",
                "https://github.com/" + repository + ".git",
                current["base"],
                f"refs/pull/{pr}/head",
            ],
            cwd=core.ROOT,
            check=True,
        )
        version = core.git(core.ROOT, "rev-parse", "HEAD").decode().strip()
        config, config_blocked = None, None
        try:
            config = auto.configuration(auto.CONFIG, now=0)
        except FileNotFoundError:
            config_blocked = "Trusted automatic configuration is missing"
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
            config_blocked = "Trusted automatic configuration is invalid or unreadable"
        provider = config["provider"] if config else None
        # An explicitly requested manual plan is not an automatic provider fallback.
        if config is None and inputs.get("action") == "plan" and inputs.get("provider_config"):
            provider = json.loads(inputs["provider_config"])
        plan = core.prepare(
            core.ROOT,
            core.MAPPING,
            {"repository": repository, "pr": pr, "version": version, **current},
            output,
            provider=provider,
            planning_blocked=config_blocked if provider is None else None,
        )
        candidate, reason = (
            False,
            (config_blocked or "Trusted provider configuration and audited PR genesis required"),
        )
        if config:
            try:
                auto.configuration(auto.CONFIG)
            except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
                reason = "Trusted automatic configuration or pricing is expired or invalid"
            else:
                try:
                    auto.eligible(api, plan, config)
                    auto.live_label(api, plan, config)
                    store, key = auto.ledger_store(api, config, pr)
                    store.read_verified(key)
                    global_store, global_key = auto.daily_store(api, config)
                    global_store.read_verified(global_key).ledger.require_active()
                    candidate = True
                    reason = "Eligible; durable reservation required before execution"
                except (ValueError, KeyError, TypeError):
                    reason = "Blocked: label/operator, suitability, budget or audited ledger"
        write_json(output / "control-status.json", {"eligible": candidate, "reason": reason})
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as handle:
            handle.write(f"auto_candidate={str(candidate).lower()}\n")
            handle.write(f"pr={pr}\nplan_sha256={core.fingerprint(plan)}\n")
            handle.write(
                "client_kind="
                + (
                    plan["provider_config"]["client"]["kind"]
                    if "provider_config" in plan
                    else "codex"
                )
                + "\n"
            )
        return
    if args.mode == "publish" and inputs.get("action") == "publish":
        if not inputs.get("source_run"):
            raise ValueError("Publish-only retry requires the original execution run ID")
        receipt = retained.publish_historical(
            api, pr, int(inputs["source_run"]), run_id, now=time.time(), output=output
        )
        print(receipt["html_url"])
        return
    plan = core.read_plan(output)
    if args.mode == "authorize":
        actor = os.environ["GITHUB_ACTOR"]
        permission = api.request("GET", f"/collaborators/{actor}/permission")["permission"]
        request = {key: inputs[key] for key in ("plan_sha256", "version", "base", "head")}
        request["budget"] = json.loads(inputs["budget"])
        approval = core.authorize(plan, request, actor, permission, api.pr(pr))
        runs = api.pages(
            "/actions/workflows/skill-eval-pr.yml/runs?event=workflow_dispatch",
            "workflow_runs",
            require_complete=True,
        )
        core.claim(plan, runs, run_id, int(os.environ["GITHUB_RUN_ATTEMPT"]))
        write_json(output / "approval.json", approval)
        return
    if inputs.get("action") == "publish" and not inputs.get("source_run"):
        raise ValueError("Publish-only retry requires the original execution run ID")
    source = (
        int(inputs["source_run"])
        if inputs.get("action") == "publish"
        else auto.retained_source(api, plan)
    )
    if source is None and os.environ.get("SKILL_EVAL_AUTO_SOURCE") == "true":
        source = run_id
    if source is not None:
        receipt = retained.publish_retained(api, output, source, run_id, time.time())
    else:
        now = time.time()
        url = f"https://github.com/{repository}/actions/runs/{run_id}"
        body = core.summary(
            plan,
            [],
            url,
            now + core.RETENTION_DAYS * 86400,
            now,
            execution_control=auto.report_control(api, plan),
        )
        receipt = api.publish(plan, body, run_id)
    print(receipt["html_url"])


if __name__ == "__main__":
    main()
