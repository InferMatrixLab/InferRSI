"""Validate the diagnostic contract independently of the formal sampling policy."""

from __future__ import annotations

from dataclasses import dataclass

from ..records.profile_evidence import DecoderVersion, raw_limit
from ..records.service_io import positive_number

DEFAULT_STALL = 3


def stall_streak(previous_failures, interval):
    """Count the current failure and reset after each diagnostic interval."""
    count = 0
    for failed in previous_failures:
        count = (count + 1) % interval if failed else 0
    return count + 1


def validate_trace_pattern(pattern: object) -> str:
    if (
        not isinstance(pattern, str)
        or not pattern
        or not pattern.strip()
        or len(pattern) > 128
        or "/" in pattern
        or "\\" in pattern
        or ".." in pattern
        or any(ord(ch) < 32 or ord(ch) == 127 or not ch.isprintable() for ch in pattern)
    ):
        raise ValueError("invalid profiler trace_pattern")
    return pattern


_TORCH_NPU_DIR_DECODERS = (
    DecoderVersion.TORCH_NPU_DIRECTORY,
    DecoderVersion.TORCH_NPU_DIRECTORY_V2,
)


@dataclass(frozen=True)
class ProfilerPlan:
    driver: str
    backend: str
    decoder: DecoderVersion
    workload: str
    window: dict
    scopes: tuple
    timeout: float
    limit: int
    options: dict
    metric: str
    unit: str
    trace_pattern: str | None = None
    allow_box_search: bool = False

    def __post_init__(self) -> None:
        if self.decoder in _TORCH_NPU_DIR_DECODERS and self.driver != "http":
            raise ValueError(f"{self.decoder.value} requires the http capture driver")
        if self.trace_pattern is not None:
            validate_trace_pattern(self.trace_pattern)
        elif self.decoder in _TORCH_NPU_DIR_DECODERS:
            raise ValueError(f"{self.decoder.value} requires an explicit trace_pattern")
        if type(self.allow_box_search) is not bool:
            raise ValueError("profiler allow_box_search must be boolean")
        if self.allow_box_search and self.driver != "http":
            raise ValueError("profiler allow_box_search requires the http capture driver")
        if self.allow_box_search and self.window.get("kind") != "requests":
            raise ValueError("profiler allow_box_search requires a requests window")

    @classmethod
    def parse(cls, spec, settings):
        required = {
            "version",
            "backend",
            "driver",
            "decoder_version",
            "workload",
            "window",
            "scopes",
            "timeout_seconds",
            "max_raw_bytes",
        }
        optional = {
            "activities",
            "record_shapes",
            "with_stack",
            "metric",
            "unit",
            "trace_pattern",
            "allow_box_search",
        }
        if (
            not isinstance(spec, dict)
            or not required <= spec.keys()
            or spec.keys() - required - optional
            or type(spec["version"]) is not int
            or spec["version"] != 1
            or "profile" in settings["commands"]
        ):
            raise ValueError("invalid profiler plan or conflicting commands.profile")
        decoder = DecoderVersion(spec["decoder_version"])
        driver = spec["driver"]
        if driver not in ("script", "http", "wrap"):
            raise ValueError("unsupported service capture driver")
        if driver == "wrap" and decoder not in (DecoderVersion.NSYS, DecoderVersion.MSPROF):
            raise ValueError("unsupported wrap decoder")
        if driver == "http" and decoder not in (
            DecoderVersion.KINETO_DIRECTORY,
            DecoderVersion.KINETO_SUMMARY,
            DecoderVersion.TORCH_NPU,
            DecoderVersion.TORCH_NPU_DIRECTORY,
            DecoderVersion.TORCH_NPU_V2,
            DecoderVersion.TORCH_NPU_DIRECTORY_V2,
        ):
            raise ValueError("unsupported HTTP decoder")
        if decoder in _TORCH_NPU_DIR_DECODERS and driver != "http":
            raise ValueError(f"{decoder.value} requires the http capture driver")
        trace_pattern = None
        if "trace_pattern" in spec:
            trace_pattern = validate_trace_pattern(spec["trace_pattern"])
        elif decoder in _TORCH_NPU_DIR_DECODERS:
            raise ValueError(f"{decoder.value} requires an explicit trace_pattern")
        window = spec["window"]
        if (
            not isinstance(window, dict)
            or window.keys() - {"kind", "wait", "warmup", "active"}
            or window.get("kind") not in ("steps", "requests", "seconds")
            or type(window.get("active")) is not int
            or window["active"] < 1
            or any(
                type(window.get(k, 0)) is not int or window.get(k, 0) < 0
                for k in ("wait", "warmup")
            )
        ):
            raise ValueError("invalid diagnostic window")
        names = [
            spec["backend"],
            spec["workload"],
            spec.get("metric", "duration"),
            spec.get("unit", "us"),
        ]
        scopes = spec["scopes"]
        if (
            not isinstance(scopes, list)
            or len(scopes) > 128
            or not all(isinstance(n, str) and 0 < len(n.strip()) <= 256 for n in names + scopes)
            or len(set(scopes)) != len(scopes)
        ):
            raise ValueError("invalid profiler names or scopes")
        if any(
            spec["workload"] in (s.get("workload"), s.get("id"))
            for s in settings.get("scenarios", [])
            if isinstance(s, dict)
        ):
            raise ValueError("profile workload must be separate from formal scenarios")
        limit = spec["max_raw_bytes"]
        if (
            type(limit) is not int
            or not 0 < limit <= raw_limit(decoder)
            or not positive_number(spec["timeout_seconds"])
        ):
            raise ValueError("invalid profiler timeout or decoder byte limit")
        options = {k: spec[k] for k in ("record_shapes", "with_stack", "activities") if k in spec}
        if any(
            type(options[k]) is not bool for k in ("record_shapes", "with_stack") if k in options
        ):
            raise ValueError("profiler shape and stack settings must be boolean")
        if "activities" in options and (
            not isinstance(options["activities"], list)
            or not options["activities"]
            or any(a not in ("cpu", "device") for a in options["activities"])
        ):
            raise ValueError("invalid profiler activities")
        allow_box_search = spec.get("allow_box_search", False)
        if type(allow_box_search) is not bool:
            raise ValueError("profiler allow_box_search must be boolean")
        if allow_box_search and driver != "http":
            raise ValueError("profiler allow_box_search requires the http capture driver")
        if allow_box_search and window["kind"] != "requests":
            raise ValueError("profiler allow_box_search requires a requests window")
        return cls(
            driver,
            names[0],
            decoder,
            names[1],
            window,
            tuple(scopes),
            spec["timeout_seconds"],
            limit,
            options,
            names[2],
            names[3],
            trace_pattern,
            allow_box_search,
        )
