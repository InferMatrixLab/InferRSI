"""Request and optional-dependency error shared across Knowledge reads."""

from dataclasses import dataclass

from .conditions import compare_conditions

DECISION_PURPOSES = ("observation", "mechanism", "effect", "quality", "procedure", "action")


@dataclass(frozen=True)
class DecisionQuery:
    """Explicit facts and intended use. The reader supplies the delivery clock."""

    target: dict
    purpose: str

    @classmethod
    def from_request(cls, target, purpose, *, backend=None) -> "DecisionQuery":
        """Accept target facts only. The caller never supplies the clock or policy."""
        if purpose not in DECISION_PURPOSES:
            raise ValueError("Invalid Record decision purpose")
        compare_conditions({}, target)
        target = dict(target)
        for value in target.values():
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError("Target conditions must be non-empty strings or null")
        if backend is not None:
            if target.get("backend") not in (None, backend):
                raise ValueError("--backend conflicts with --conditions")
            target["backend"] = backend
        return cls(target, purpose)


@dataclass(frozen=True)
class PinnedRead:
    ref: str
    revision: str | None
    layer: str | None = None
    finding: str | None = None
    resource: str | None = None
    max_bytes: int | None = None
    compact: bool = False
    material: bool = False
    omit_resources: bool = False
    installed_library: bool = False
    decision: DecisionQuery | None = None
    registered: dict | None = None
    history: bool = False


class MissingSkillsExtra(ValueError):
    """Reading a checkout skill requires the optional metadata parser.

    A ValueError subclass, so callers that already treat a bad skill as a
    ValueError keep working, but distinct so per-item handlers can let it
    through. A missing optional dependency is a property of the install, not
    of the item being read: folding it into a per-item omission reports
    "nothing found" where the truth is "install the skills extra".
    """
