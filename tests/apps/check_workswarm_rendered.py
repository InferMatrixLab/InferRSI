"""Exercise the pinned host's model-facing bootstrap in a disposable process."""

import argparse
import asyncio
import hashlib
import json
import sys
import uuid
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


async def check_knowledge(model_text, generation: str | None, schema: int) -> None:
    """Exercise the same model-visible handoff on author and sealed packages."""
    async def call(name, arguments):
        return json.loads(await model_text(name, arguments))

    async def lookup(query, **scope):
        result = await call("inferrsi_find", {"query": query, **scope})
        assert result.get("knowledge_generation") == generation
        assert result["no_match"] is (not result["matches"])
        return {row["id"]: row["read"] for row in result["matches"]}

    def address(read):
        target = urlsplit(read["target"])
        revision, = parse_qs(target.query)["revision"]
        assert revision.startswith("sha256:")
        return read["target"].split("?", 1)[0], revision

    unpinned = await call("inferrsi_read", {"target": "package:a?layer=L0"})
    assert unpinned.get("error")
    entry = "diffusers.cuda.diffusion.group_offload_transfer_overlap"
    query = "用 InferRSI 查一下 Diffusers 分组卸载怎样让传输和计算重叠"
    matches = await lookup(query)
    if schema == 1:
        # Retained pre-migration grants still support the original full read.
        read = matches[entry]
        ref, revision = address(read)
        material = await call("inferrsi_read", read)
        assert material["id"] == entry and material["revision"] == revision
        content = material["content"].lower()
        assert "stream" in content and "prefetch" in content
        card = await call("inferrsi_read", {"target": f"{ref}?revision={revision}&layer=L1"})
        assert card["revision"] == revision
        continued = await call("inferrsi_read", card["next_read"])
        assert continued["id"] == entry and continued["revision"] == revision
        assert continued["content"] == material["content"]
        return

    assert schema == 2 and entry not in matches
    scope = {"purpose": "action", "conditions": {"backend": "cuda"}}
    if generation:
        read = (await lookup(query, **scope))[entry]
        ref, revision = address(read)
        assert ref == f"package:{entry}"
        result = await call("inferrsi_read", read)
        assert result["revision"] == revision and result["knowledge_generation"] == generation
        view, receipt = result["decision_view"], result["decision_receipt"]
        data = json.dumps(view, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        assert receipt["bytes"] == len(data)
        assert receipt["sha256"] == hashlib.sha256(data).hexdigest()
        binding = receipt["binding"]
        assert binding == view["binding"] and binding["purpose"] == "action"
        assert (binding["ref"], binding["revision"], binding["generation"]) == (
            ref, revision, generation,
        )
        assert [item["id"] for item in view["items"]] == ["measure-overlap"]
        assert [row["id"] for row in receipt["delivered"]] == ["measure-overlap"]
        assert b"stream prefetch" in data and "content" not in result
    else:
        refused = await call("inferrsi_find", {"query": query, **scope})
        assert "require an installed generation" in refused["error"] and "matches" not in refused

    # Continue a Skill, since a scoped Record has no unfiltered continuation.
    skill = "performance-ceiling-analysis"
    read = (await lookup(skill))[skill]
    ref, revision = address(read)
    first = await call("inferrsi_read", read)
    assert first["revision"] == revision
    if generation:
        assert first["status"] == "delivered" and first["bodies"]
        first = await call("inferrsi_read", {"target": f"{ref}?revision={revision}&layer=L1"})
        assert first["revision"] == revision and first["status"] == "partial"
    else:
        assert first["id"] == skill and first["content"]
    continued = await call("inferrsi_read", first["next_read"])
    assert (continued["id"], continued["revision"]) == (skill, revision)
    assert continued["content"] and continued["content"] != first.get("content")


async def rendered_launcher(
    plugin: Path, workspace: Path, generation: str | None, schema: int,
) -> str:
    """Resolve only from native model-visible ToolMessages, without an LLM call."""
    from openjiuwen.core.foundation.llm import ToolCall
    from openjiuwen.core.runner import Runner
    from openjiuwen.core.session.agent import create_agent_session
    from openjiuwen.core.single_agent.rail.base import AgentCallbackContext
    from openjiuwen.core.single_agent.schema.agent_card import AgentCard
    from openjiuwen.core.sys_operation import LocalWorkConfig, OperationMode, SysOperationCard
    from openjiuwen.harness.deep_agent import DeepAgent
    from openjiuwen.harness.rails.skills.skill_use_rail import SkillUseRail
    from openjiuwen.harness.schema.config import DeepAgentConfig
    from openjiuwen.harness.workspace.workspace import Workspace

    identity = "inferrsi-check-" + uuid.uuid4().hex
    Runner.resource_mgr.add_sys_operation(SysOperationCard(
        id=identity, mode=OperationMode.LOCAL,
        work_config=LocalWorkConfig(work_dir=str(workspace)),
    ))
    agent = DeepAgent(AgentCard(id=identity, name=identity))
    record = None
    session = None
    try:
        agent.configure(DeepAgentConfig(
            workspace=Workspace(root_path=str(workspace / "agent-workspace")),
            sys_operation=Runner.resource_mgr.get_sys_operation(identity),
            auto_create_workspace=True, enable_task_loop=False, enable_skill_discovery=True,
            rails=[SkillUseRail(skills_dir=[], skill_mode="all", include_tools=False)],
        ))
        await agent.ensure_initialized()
        record = await agent.load_plugin(str(plugin))
        tools = ("inferrsi_find", "inferrsi_read", "inferrsi_runtime_info")
        assert sorted(ref.kind.value for ref in record.refs) == ["skill"] * 2 + ["tool"] * 3
        assert all(agent.ability_manager.get(name) is not None for name in tools)
        session = create_agent_session(
            session_id=identity, card=agent.card, close_stream_on_post_run=False,
        )
        await session.pre_run(inputs={"query": "Use InferRSI in this target workspace"})

        async def model_text(name: str, arguments: dict) -> str:
            call = ToolCall(
                id=uuid.uuid4().hex, type="function", name=name, arguments=json.dumps(arguments),
            )
            ctx = AgentCallbackContext(agent=agent, session=session)
            results = await agent.ability_manager.execute(ctx, call, session)
            assert len(results) == 1
            # Discard structured results, just as the model does.
            return results[0][1].content

        skill = await model_text("skill_tool", {"skill_name": "inferrsi"})
        assert all(name in skill for name in tools)
        assert str(plugin) not in skill
        offer = " ".join(skill.split("## Offer trace feedback", 1)[1].split("## ", 1)[0].split())
        assert offer.index("final result") < offer.index("ask once per run")
        assert "“Keep private” (default)" in offer and "“Preview trace”" in offer
        assert "sharing is disabled" in offer and "offline or private work" in offer
        assert "Use a native question card when available." in offer
        assert "Do not include trace data in the question." in offer
        assert "Do not block delivery on an answer." in offer
        assert "independent of any upstream code PR." in offer
        assert "refusal or silence stop without exporting" in offer
        feedback = await model_text("skill_tool", {"skill_name": "inferrsi-feedback"})
        assert "feedback prepare" in feedback and "inferrsi_runtime_info" in feedback
        assert "--withhold-prompt" in feedback and "--approved-review" in feedback
        visible_location = await model_text("inferrsi_runtime_info", {})
        location = json.loads(visible_location)
        assert location["success"] is True
        launcher = Path(location["launcher"])
        assert launcher.is_absolute() and launcher.is_file()
        assert launcher.resolve().is_relative_to(plugin.resolve())
        rejected = json.loads(await model_text("inferrsi_runtime_info", {"command": "unused"}))
        assert rejected["success"] is False
        await check_knowledge(model_text, generation, schema)
        assert len(await agent.unload_extension(record)) == len(record.refs)
        record = None
        assert all(agent.ability_manager.get(name) is None for name in tools)
        return visible_location
    finally:
        if session is not None:
            await session.post_run()
        if record is not None:
            await agent.unload_extension(record)
        shutdown = getattr(agent, "shutdown", None)
        if shutdown is not None:
            await shutdown()
        Runner.resource_mgr.remove_sys_operation(identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-source", type=Path, required=True)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--generation")
    parser.add_argument("--record-schema", type=int, required=True, choices=(1, 2))
    args = parser.parse_args()
    sys.path.insert(0, str(args.host_source.resolve()))
    sys.dont_write_bytecode = True
    visible_result = asyncio.run(rendered_launcher(
        args.plugin, args.workspace, args.generation, args.record_schema,
    ))
    args.result.write_text(visible_result, encoding="utf-8")
