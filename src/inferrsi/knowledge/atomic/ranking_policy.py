"""Versioned scoring rules for the shared lexical Knowledge ranking."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType

# Bump when the scoring or tie-breaking semantics change.
# Newest supported format. Existing constructors and managed names stay on v1.
RANKING_VERSION = 2
SUPPORTED_RANKING_VERSIONS = (1, RANKING_VERSION)
_DEFAULT_WEIGHTS = MappingProxyType({
    "title": 5.0, "summary": 4.0, "tags": 4.0, "findings": 4.0,
    "applicability": 2.0, "body": 1.0,
})
_MISMATCH_WEIGHTS = MappingProxyType({
    "repo_mismatch_weight": 0.0,
    "scenario_mismatch_weight": 0.0,
    "backend_mismatch_weight": 1.0,  # 1/(1+1) preserves the v1 half-score
})


# Opt in together. Older v2 receipts have neither key and retain global normalization.
_SCOPE_CONTROLS = frozenset({"architecture_mismatch_weight", "neutral_normalization_weight"})
_BOUNDED = _MISMATCH_WEIGHTS.keys() | _SCOPE_CONTROLS


def _defaults(version: int, weights: Mapping[str, float]) -> dict[str, float]:
    if type(version) is not int or version not in SUPPORTED_RANKING_VERSIONS:
        raise ValueError(
            f"Ranking configuration version {version!r} differs from supported versions "
            f"{SUPPORTED_RANKING_VERSIONS}"
        )
    effective = dict(_DEFAULT_WEIGHTS)
    if version == 2:
        effective.update(_MISMATCH_WEIGHTS)
        if _SCOPE_CONTROLS <= weights.keys():
            effective.update(dict.fromkeys(sorted(_SCOPE_CONTROLS), 0.0))
    return effective


@dataclass(frozen=True)
class RankingPolicy:
    """A named set of overrides, expanded once into immutable effective weights."""

    policy_id: str = "default"
    weights: Mapping[str, float] = field(default_factory=dict)
    version: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.policy_id
        ):
            raise ValueError("Ranking policy requires a nonempty identifier")
        if not isinstance(self.weights, Mapping):
            raise ValueError("Ranking weights must be a mapping")
        effective = _defaults(self.version, self.weights)
        if self.weights.keys() - effective.keys():
            raise ValueError("Unknown ranking weight field")
        for name, value in self.weights.items():
            if type(value) not in (float, int) or not 0 <= value <= sys.float_info.max:
                raise ValueError(f"Ranking weight for {name} must be finite and nonnegative")
            if name in _BOUNDED and value > 1:
                raise ValueError(f"Ranking weight for {name} must be in [0, 1]")
            effective[name] = float(value) if value else 0.0
        object.__setattr__(self, "weights", MappingProxyType(effective))

    def configuration(self) -> dict:
        """Return the full effective rule, also suitable for service-mode receipts."""
        return {"id": self.policy_id, "version": self.version, "weights": dict(self.weights)}

    def receipt(self) -> dict:
        configuration = self.configuration()
        raw = json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {**configuration, "config_sha256": hashlib.sha256(raw).hexdigest()}

    @classmethod
    def from_configuration(cls, configuration: Mapping) -> RankingPolicy:
        """Rebuild a policy from a frozen configuration or receipt and verify it.

        The configuration must name every weight field, carry no extra fields or
        hooks, use a supported scoring version and, when it carries
        ``config_sha256``, match its own digest.
        """
        if not isinstance(configuration, Mapping):
            raise ValueError("Ranking configuration must be a mapping")
        keys = set(configuration)
        if keys - {"config_sha256"} != {"id", "version", "weights"}:
            raise ValueError("Ranking configuration requires id, version and weights only")
        version = configuration["version"]
        weights = configuration["weights"]
        if not isinstance(weights, Mapping) or weights.keys() != _defaults(version, weights).keys():
            raise ValueError(
                f"Ranking configuration must list every weight field for version {version}"
            )
        policy = cls(configuration["id"], dict(weights), version=version)
        if any(policy.weights[name] != weights[name] for name in weights):
            raise ValueError("Ranking configuration weights are not canonical")
        if "config_sha256" in configuration and (
            configuration["config_sha256"] != policy.receipt()["config_sha256"]
        ):
            raise ValueError("Ranking configuration digest does not match its weights")
        return policy


DEFAULT_RANKING_POLICY = RankingPolicy()


@dataclass(frozen=True)
class RankingSpace:
    """Caller-declared editable weights: inclusive bounds and a step per field.

    Fields absent from ``bounds`` stay fixed at ``base``'s effective weights
    (defaulting to ``DEFAULT_RANKING_POLICY``). Bounds belong to a frozen
    experiment plan; this module declares no default search range. Step
    membership is decided by exact rational divisibility of the shortest
    decimal form of each value, so ``0.3`` lies on a ``0.1`` grid regardless of
    binary rounding, and the result does not depend on magnitude or the
    caller's decimal context.
    """

    bounds: Mapping[str, tuple[float, float, float]]
    base: RankingPolicy = DEFAULT_RANKING_POLICY

    def __post_init__(self) -> None:
        if not isinstance(self.base, RankingPolicy):
            raise ValueError("Ranking space base must be a RankingPolicy")
        if not isinstance(self.bounds, Mapping) or not self.bounds:
            raise ValueError("Ranking space requires at least one editable weight field")
        if self.bounds.keys() - self.base.weights.keys():
            raise ValueError("Unknown ranking weight field in ranking space")
        canonical = {}
        for name, bound in self.bounds.items():
            if not isinstance(bound, (tuple, list)) or len(bound) != 3 or any(
                type(value) not in (float, int)
                or not -sys.float_info.max <= value <= sys.float_info.max
                for value in bound
            ):
                raise ValueError(f"Ranking space for {name} needs finite minimum, maximum and step")
            low, high, step = (float(value) for value in bound)
            if not 0 <= low <= high or step <= 0:
                raise ValueError(
                    f"Ranking space for {name} needs 0 <= minimum <= maximum, step > 0"
                )
            if name in _BOUNDED and high > 1:
                raise ValueError(f"Ranking space for {name} must be within [0, 1]")
            canonical[name] = (low + 0.0, high + 0.0, step)
        object.__setattr__(self, "bounds", MappingProxyType(dict(sorted(canonical.items()))))

    def document(self) -> dict:
        return {
            "version": self.base.version,
            "base": self.base.configuration(),
            "fixed": {k: v for k, v in self.base.weights.items() if k not in self.bounds},
            "bounds": {k: list(v) for k, v in self.bounds.items()},
        }

    def digest(self) -> str:
        raw = json.dumps(self.document(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def check(self, policy: RankingPolicy) -> RankingPolicy:
        """Return ``policy`` if every weight lies inside this space, else raise."""
        if not isinstance(policy, RankingPolicy):
            raise ValueError("Ranking space checks a RankingPolicy")
        if policy.version != self.base.version:
            raise ValueError("Ranking policy version differs from ranking space base")
        if policy.weights.keys() != self.base.weights.keys():
            raise ValueError("Ranking policy fields differ from ranking space base")
        for name, value in policy.weights.items():
            if name not in self.bounds:
                if value != self.base.weights[name]:
                    raise ValueError(
                        f"Ranking weight for {name} is fixed at {self.base.weights[name]} "
                        "in this space"
                    )
                continue
            low, high, step = self.bounds[name]
            steps = (_exact(value) - _exact(low)) / _exact(step)
            if not low <= value <= high or steps.denominator != 1:
                raise ValueError(
                    f"Ranking weight for {name} must lie on [{low}, {high}] in steps of {step}"
                )
        return policy

    def apply(self, policy_id: str, overrides: Mapping[str, float]) -> RankingPolicy:
        """Derive a candidate from ``base`` with partial ``overrides`` and check it."""
        if not isinstance(overrides, Mapping):
            raise ValueError("Ranking space overrides must be a mapping")
        if overrides.keys() - self.base.weights.keys():
            raise ValueError("Unknown ranking weight field")
        for name in overrides:
            if name not in self.bounds:
                raise ValueError(
                    f"Ranking weight for {name} is fixed at {self.base.weights[name]} in this space"
                )
        return self.check(RankingPolicy(
            policy_id, {**self.base.weights, **overrides}, version=self.base.version,
        ))


def _exact(value: float) -> Fraction:
    # The shortest decimal form, as an exact rational: no rounding, no Decimal context.
    return Fraction(Decimal(repr(float(value))))


MANAGED_RANKING_POLICIES = MappingProxyType({
    "default": DEFAULT_RANKING_POLICY,
    "applicability": RankingPolicy("applicability", {"applicability": 3}),
})


def managed_ranking_policy(name: str | Mapping) -> RankingPolicy:
    """Resolve a registered policy name, or rebuild a candidate from its frozen configuration.

    A candidate cannot reuse a registered name, so a frozen name always means the
    installed registry entry and a frozen configuration always means itself.
    """
    if isinstance(name, Mapping):
        if isinstance(name.get("id"), str) and name["id"] in MANAGED_RANKING_POLICIES:
            raise ValueError(
                f"Candidate ranking policy cannot reuse the registered name {name['id']!r}"
            )
        return RankingPolicy.from_configuration(name)
    try:
        policy = MANAGED_RANKING_POLICIES[name]
        if policy.version not in SUPPORTED_RANKING_VERSIONS:
            raise ValueError("Unsupported frozen ranking policy, use its original runtime")
        return policy
    except (KeyError, TypeError):
        raise ValueError(
            f"Unknown frozen ranking policy {name!r}, use its original runtime"
        ) from None
