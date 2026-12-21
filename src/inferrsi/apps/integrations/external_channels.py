"""Compose app-facing external knowledge for a project."""

from pathlib import Path

from ...knowledge.atomic.channels import ChannelRegistry
from .cannbot import CHANNEL_NAME, CannbotChannel, project, read_arguments
from .project_binding import checkout_identity, grant_digest, matches_checkout

_SOURCES = (CannbotChannel,)


def external_read(
    *, locator: str | None, input_path: Path | None, page: int | None,
    expected_sha256: str | None, expected_revision: str | None,
) -> dict:
    if input_path is not None:
        from .mindie.project import read_input

        if any(value is not None for value in (locator, page, expected_sha256, expected_revision)):
            raise ValueError("Use --input alone for a native request")
        return read_input(input_path)
    if not locator:
        raise ValueError("Use --locator or --input for external Read")
    page = 1 if page is None else page
    if locator.startswith("mindie://"):
        from .mindie.navigation import MindieNavigationChannel

        return MindieNavigationChannel().read_page(
            locator, page=page, expected_sha256=expected_sha256,
            expected_revision=expected_revision,
        )
    result = project.read(
        locator.removeprefix("cannbot://"), page=page,
        expected_sha256=expected_sha256, expected_revision=expected_revision,
    )
    if result.get("has_more"):
        result["next_read_args"] = list(read_arguments(
            result["locator"], result["card_sha256"], result["revision"], page=page + 1,
        ))
    return result


def external_channels(
    *, root: Path | None = None, expected_checkout: dict | None = None, source: str | None = None,
    expected_grant_sha256: str | None = None, standalone_find: bool = False,
) -> ChannelRegistry:
    binding = {"root": root}
    if expected_checkout is not None:
        binding["expected_checkout"] = expected_checkout
    if expected_grant_sha256 is not None:
        binding["expected_grant_sha256"] = expected_grant_sha256

    if source is not None:
        from .mindie.navigation import MindieNavigationChannel

        if source != MindieNavigationChannel.name:
            raise ValueError("Unknown explicit external knowledge source")
        return ChannelRegistry([MindieNavigationChannel(**binding)])

    channels = [channel_type(**binding) for channel_type in _SOURCES]
    if standalone_find:
        from .mindie.navigation import MindieNavigationChannel

        mindie = MindieNavigationChannel(**binding)
        if mindie.declared_backend is not None:
            channels.append(mindie)
    # A project grant can declare the task backend when Find has no explicit
    # --backend. Conflicting grant defaults leave it undeclared.
    defaults = {getattr(channel, "declared_backend", None) for channel in channels} - {None}
    backend = next(iter(defaults)) if len(defaults) == 1 else None
    return ChannelRegistry(
        channels, declared_backend=backend, conflicting_defaults=len(defaults) > 1,
    )


def assistant_channels(project_id: str, policy: str | dict, *, recipient: dict,
                       export_queries: tuple[str, ...] = ()) -> ChannelRegistry:
    """Register the frozen public pins only for an explicit assistant consultation."""
    from .public_repository import PublicSource, recipient_approval

    expected = recipient_approval(project_id, policy, recipient)
    if expected is None:
        return ChannelRegistry()
    pins = [e["source"] for e in policy["sources"]] if isinstance(policy, dict) else [policy]
    return ChannelRegistry(discovery=tuple(
        PublicSource(pin, project_id, policy, expected, export_queries) for pin in pins
    ))


def freeze_project(start: Path | None = None, *, source: str) -> dict | None:
    from .mindie import project as mindie_project

    try:
        root = project.project_root(start)
        grant = (project.load_grant(root) if source == CHANNEL_NAME
                 else mindie_project._load_grant(root))
        return {
            "root": str(root),
            "checkout_identity": checkout_identity(root),
            "grant_sha256": grant_digest(grant),
        }
    except (ValueError, OSError, RuntimeError):
        return None


def _bound_checkout(plan: dict) -> dict | None:
    binding = plan.get("external_knowledge_project")
    if not isinstance(binding, dict) or not isinstance(binding.get("root"), str):
        return None
    root = Path(binding["root"])
    expected = binding.get("checkout_identity")
    expected_grant = binding.get("grant_sha256")
    if (
        not root.is_absolute() or not isinstance(expected, dict)
        or not isinstance(expected_grant, str) or len(expected_grant) != 64
        or not matches_checkout(root, expected)
    ):
        return None
    return {"root": root, "expected_checkout": expected, "expected_grant_sha256": expected_grant}


def round_provider(plan: dict):
    from .cannbot.round_knowledge import CannbotRoundKnowledge
    from .mindie.navigation import MindieNavigationChannel
    from .mindie.round_knowledge import MindieRoundKnowledge

    settings = plan["external_knowledge"]
    name = settings.get("channel")
    if name == CHANNEL_NAME:
        provider, explicit_source = CannbotRoundKnowledge, None
    elif name == MindieNavigationChannel.name:
        provider, explicit_source = MindieRoundKnowledge, name
    else:
        raise ValueError("Unknown external knowledge source in the session plan")

    channel = None
    binding = _bound_checkout(plan)
    if binding is not None:
        candidate = external_channels(**binding, source=explicit_source).named(name)
        if candidate is not None and candidate.backend == settings.get("backend"):
            channel = candidate
    return provider(channel)
