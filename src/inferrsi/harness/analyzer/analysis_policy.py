"""Versioned rule-slot policy and bounded search space for paired Analyzer ranking.

An ``AnalysisPolicy`` is a parameterized, freezable, deterministically replayable
rule governing how Analyzer ranks verified paired stage hotspots inside
``compare_manifest``. Raw profile decoding, binding verification, paired
statistics, coverage-gap refusal, and the non-formal evidence boundary remain
fixed in code and cannot be overridden by any rule configuration.

This module delivers offline rule-slot policy/space primitives for paired
stage-hotspot ranking only; ``resolve_frozen_analysis_policy`` has no live
managed-session production caller yet. Live-session Manager freeze/resume
wiring and agent adoption tracking remain deferred to a later slice.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

from ..records import service_io
from ..records.optimization_log import read_regular

# Bump when paired hotspot scoring, normalization or tie-breaking semantics change.
ANALYSIS_VERSION = 1

_MAX_POLICY_FILE_BYTES = 64 << 10

_UNIT_INTERVAL_KEYS = frozenset({"min_share"})

DEFAULT_ANALYSIS_WEIGHTS = MappingProxyType({
    # H0 matches #1098 candidate_median descending via single fixed denominator sum(medians).
    "paired_candidate_share": 1.0,
    "paired_confirmed_regression": 0.0,
    "paired_uncertain_share": 0.0,
    "min_share": 0.0,
})


def _exact(value: float) -> Fraction:
    # Shortest decimal form as an exact rational: avoids binary float drift.
    return Fraction(Decimal(repr(float(value))))


@dataclass(frozen=True)
class AnalysisPolicy:
    """A named set of paired Analyzer ranking parameters expanded into immutable values."""

    policy_id: str = "default"
    weights: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.policy_id
        ):
            raise ValueError("Analysis policy requires a nonempty identifier")
        if (
            not isinstance(self.weights, Mapping)
            or self.weights.keys() - DEFAULT_ANALYSIS_WEIGHTS.keys()
        ):
            raise ValueError("Unknown analysis policy parameter")
        effective = dict(DEFAULT_ANALYSIS_WEIGHTS)
        for name, value in self.weights.items():
            if type(value) not in (float, int) or not 0 <= value <= sys.float_info.max:
                raise ValueError(
                    f"Analysis parameter {name} must be finite and nonnegative"
                )
            canonical = float(value) if value else 0.0
            if name in _UNIT_INTERVAL_KEYS and canonical > 1.0:
                raise ValueError(f"Analysis parameter {name} must lie in [0.0, 1.0]")
            effective[name] = canonical
        object.__setattr__(self, "weights", MappingProxyType(effective))

    def configuration(self) -> dict:
        """Return the full effective rule without digest keys (safe for service_reuse)."""
        return {
            "id": self.policy_id,
            "version": ANALYSIS_VERSION,
            "weights": dict(self.weights),
        }

    def receipt(self) -> dict:
        """Return the full effective rule with its canonical SHA-256 digest."""
        configuration = self.configuration()
        raw = json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {**configuration, "config_sha256": hashlib.sha256(raw).hexdigest()}

    @classmethod
    def from_configuration(cls, configuration: Mapping) -> AnalysisPolicy:
        """Rebuild a policy from a frozen configuration or receipt and verify it.

        Rejects unknown fields, algorithm/tie-break hooks, unsupported versions,
        missing parameters, non-canonical floats, and digest drift.
        """
        if not isinstance(configuration, Mapping):
            raise ValueError("Analysis configuration must be a mapping")
        keys = set(configuration)
        if keys - {"config_sha256"} != {"id", "version", "weights"}:
            raise ValueError("Analysis configuration requires id, version and weights only")
        version = configuration["version"]
        if type(version) is not int or version != ANALYSIS_VERSION:
            raise ValueError(
                f"Analysis configuration version {version!r} differs from {ANALYSIS_VERSION}"
            )
        weights = configuration["weights"]
        if not isinstance(weights, Mapping) or set(weights) != set(DEFAULT_ANALYSIS_WEIGHTS):
            raise ValueError("Analysis configuration must list every parameter")
        policy = cls(configuration["id"], dict(weights))
        if any(
            type(weights[name]) not in (float, int)
            or policy.weights[name] != weights[name]
            or math.copysign(1.0, float(weights[name])) < 0
            for name in weights
        ):
            raise ValueError("Analysis configuration parameters are not canonical")
        if "config_sha256" in configuration and (
            configuration["config_sha256"] != policy.receipt()["config_sha256"]
        ):
            raise ValueError("Analysis configuration digest does not match its parameters")
        return policy


DEFAULT_ANALYSIS_POLICY = AnalysisPolicy()

MANAGED_ANALYSIS_POLICIES = MappingProxyType({
    "default": DEFAULT_ANALYSIS_POLICY,
})


@dataclass(frozen=True)
class AnalysisSpace:
    """Experiment-declared editable Analyzer parameters: inclusive bounds and step.

    Parameters absent from ``bounds`` stay fixed at ``base``'s effective values.
    Bounds belong to a frozen experiment plan; this module declares no default
    search range. Step membership uses exact rational divisibility.
    """

    bounds: Mapping[str, tuple[float, float, float]]
    base: AnalysisPolicy = DEFAULT_ANALYSIS_POLICY

    def __post_init__(self) -> None:
        if not isinstance(self.base, AnalysisPolicy):
            raise ValueError("Analysis space base must be an AnalysisPolicy")
        if not isinstance(self.bounds, Mapping) or not self.bounds:
            raise ValueError("Analysis space requires at least one editable parameter")
        if self.bounds.keys() - DEFAULT_ANALYSIS_WEIGHTS.keys():
            raise ValueError("Unknown analysis parameter in analysis space")
        canonical = {}
        for name, bound in self.bounds.items():
            if (
                not isinstance(bound, (tuple, list))
                or len(bound) != 3
                or any(
                    type(value) not in (float, int)
                    or not -sys.float_info.max <= value <= sys.float_info.max
                    for value in bound
                )
            ):
                raise ValueError(
                    f"Analysis space for {name} needs finite minimum, maximum and step"
                )
            low, high, step = (float(value) for value in bound)
            if not 0 <= low <= high or step <= 0:
                raise ValueError(
                    f"Analysis space for {name} needs 0 <= minimum <= maximum, step > 0"
                )
            if name in _UNIT_INTERVAL_KEYS and high > 1.0:
                raise ValueError(f"Analysis space for {name} must stay within [0.0, 1.0]")
            canonical[name] = (low + 0.0, high + 0.0, step)
        object.__setattr__(self, "bounds", MappingProxyType(dict(sorted(canonical.items()))))

    def document(self) -> dict:
        return {
            "version": ANALYSIS_VERSION,
            "base": self.base.configuration(),
            "fixed": {k: v for k, v in self.base.weights.items() if k not in self.bounds},
            "bounds": {k: list(v) for k, v in self.bounds.items()},
        }

    def digest(self) -> str:
        raw = json.dumps(self.document(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def from_document(cls, document: Mapping) -> AnalysisSpace:
        """Rebuild and verify a frozen AnalysisSpace from its serialized document."""
        if not isinstance(document, Mapping):
            raise ValueError("Analysis space document must be a mapping")
        allowed = {"version", "base", "bounds", "fixed"}
        if not {"version", "base", "bounds"} <= document.keys() or document.keys() - allowed:
            raise ValueError("Analysis space document requires version, base and bounds")
        version = document["version"]
        if type(version) is not int or version != ANALYSIS_VERSION:
            raise ValueError(
                f"Analysis space version {version!r} differs from {ANALYSIS_VERSION}"
            )
        base_doc = document["base"]
        if isinstance(base_doc, str):
            base = managed_analysis_policy(base_doc)
        elif isinstance(base_doc, Mapping):
            base = AnalysisPolicy.from_configuration(base_doc)
        else:
            raise ValueError("Analysis space base must be a policy name or configuration")
        space = cls(document["bounds"], base=base)
        if "fixed" in document and document["fixed"] != space.document()["fixed"]:
            raise ValueError("Analysis space fixed parameters disagree with base policy")
        return space

    def check(self, policy: AnalysisPolicy) -> AnalysisPolicy:
        """Return ``policy`` if every parameter lies inside this space, else raise."""
        if not isinstance(policy, AnalysisPolicy):
            raise ValueError("Analysis space checks an AnalysisPolicy")
        for name, value in policy.weights.items():
            if name not in self.bounds:
                if value != self.base.weights[name]:
                    raise ValueError(
                        f"Analysis parameter {name} is fixed at {self.base.weights[name]} "
                        "in this space"
                    )
                continue
            low, high, step = self.bounds[name]
            steps = (_exact(value) - _exact(low)) / _exact(step)
            if not low <= value <= high or steps.denominator != 1:
                raise ValueError(
                    f"Analysis parameter {name} must lie on [{low}, {high}] in steps of {step}"
                )
        return policy

    def apply(self, policy_id: str, overrides: Mapping[str, float]) -> AnalysisPolicy:
        """Derive a candidate from ``base`` with partial ``overrides`` and verify it."""
        if not isinstance(overrides, Mapping):
            raise ValueError("Analysis space overrides must be a mapping")
        if overrides.keys() - DEFAULT_ANALYSIS_WEIGHTS.keys():
            raise ValueError("Unknown analysis parameter")
        for name in overrides:
            if name not in self.bounds:
                raise ValueError(
                    f"Analysis parameter {name} is fixed at {self.base.weights[name]} in this space"
                )
        return self.check(AnalysisPolicy(policy_id, {**self.base.weights, **overrides}))


def managed_analysis_policy(name_or_config: str | Mapping) -> AnalysisPolicy:
    """Resolve a registered policy name, or rebuild a candidate from configuration.

    Candidate configurations cannot reuse a registered policy name so named and
    candidate records remain unambiguous on resume and replay.
    """
    if isinstance(name_or_config, Mapping):
        if (
            isinstance(name_or_config.get("id"), str)
            and name_or_config["id"] in MANAGED_ANALYSIS_POLICIES
        ):
            raise ValueError(
                f"Candidate analysis policy cannot reuse the registered name "
                f"{name_or_config['id']!r}"
            )
        return AnalysisPolicy.from_configuration(name_or_config)
    try:
        return MANAGED_ANALYSIS_POLICIES[name_or_config]
    except (KeyError, TypeError):
        raise ValueError(
            f"Unknown frozen analysis policy {name_or_config!r}, use its original runtime"
        ) from None


def resolve_frozen_analysis_policy(
    plan: Mapping, *, service_mode: bool = False
) -> AnalysisPolicy:
    """Verify and rebuild the frozen Analyzer rule from a plan or campaign manifest.

    This resolver is verified against the four mode-specific P0 rule-slot record
    shapes, but has no live managed-session production caller yet (live freeze
    and resume wiring is deferred to Slice 3 after Manager contract sign-off):
    - Legacy / omitted: no ``analysis_policy`` and no ``analysis_policy_source`` -> H0.
    - Ordinary named: ``analysis_policy`` equals registered ``policy.receipt()``.
    - Ordinary candidate: ``analysis_policy_source == "configuration"`` and
      ``analysis_policy`` carries ``config_sha256`` and rebuilds via ``from_configuration``.
    - Service-reuse named/candidate: omits all digest/fingerprint keys (``no_fingerprints``)
      and verifies full configuration by value.
    """
    if not isinstance(plan, Mapping):
        raise ValueError("Frozen plan must be a mapping")
    has_policy = "analysis_policy" in plan
    has_source = "analysis_policy_source" in plan
    if not has_policy:
        if has_source:
            raise ValueError("Frozen plan records analysis_policy_source without analysis_policy")
        return DEFAULT_ANALYSIS_POLICY

    record = plan["analysis_policy"]
    if not isinstance(record, Mapping):
        raise ValueError("Frozen analysis_policy must be a mapping")
    if service_mode:
        service_io.no_fingerprints(dict(record))

    if has_source:
        source = plan["analysis_policy_source"]
        if source != "configuration":
            raise ValueError(f"Unsupported analysis_policy_source {source!r}")
        if not service_mode and "config_sha256" not in record:
            raise ValueError("Ordinary candidate analysis_policy requires config_sha256")
        return managed_analysis_policy(record)

    policy_id = record.get("id")
    if not isinstance(policy_id, str) or policy_id not in MANAGED_ANALYSIS_POLICIES:
        raise ValueError(f"Unknown registered analysis policy {policy_id!r}")
    registered = MANAGED_ANALYSIS_POLICIES[policy_id]
    expected = registered.configuration() if service_mode else registered.receipt()
    if dict(record) != expected:
        raise ValueError("Frozen named analysis_policy does not match the registered rule")
    return registered


def load_analysis_policy_file(path: Path) -> AnalysisPolicy:
    """Read a bounded regular JSON file into a verified candidate AnalysisPolicy."""
    raw = read_regular(path, _MAX_POLICY_FILE_BYTES)
    if len(raw) > _MAX_POLICY_FILE_BYTES:
        raise ValueError("Analysis policy file exceeds 64 KiB")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ValueError("Analysis policy file must contain UTF-8 JSON") from error
    if not isinstance(document, dict):
        raise ValueError("Analysis policy file must contain a JSON object")
    return managed_analysis_policy(document)


__all__ = [
    "ANALYSIS_VERSION",
    "DEFAULT_ANALYSIS_POLICY",
    "DEFAULT_ANALYSIS_WEIGHTS",
    "MANAGED_ANALYSIS_POLICIES",
    "AnalysisPolicy",
    "AnalysisSpace",
    "load_analysis_policy_file",
    "managed_analysis_policy",
    "resolve_frozen_analysis_policy",
]
