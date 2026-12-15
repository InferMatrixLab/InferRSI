"""Expose standalone InferRSI Knowledge Find and Read to WorkSwarm."""

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qsl, quote, unquote, urlencode

from openjiuwen.core.foundation.tool import Tool, ToolCard, ToolExposure

PLUGIN = Path(__file__).resolve().parent.parent
# Windows can take over a minute to start and verify a freshly installed bundle.
LOOKUP_TIMEOUT_SECONDS = 180
READ_SWITCHES = {"installed-library", "material", "omit-resources"}
READ_OPTIONS = READ_SWITCHES | {
    "revision", "resource", "layer", "finding", "byte-range", "decision-binding",
}
TARGET_LIMIT = 8192
INVALID_TARGET = "Copy the target returned by InferRSI exactly."


def _pack_read(command: list[str]) -> dict[str, str]:
    """Turn the CLI's pinned read arguments into a single tool argument."""
    if not isinstance(command, list) or not all(isinstance(part, str) for part in command):
        raise ValueError(INVALID_TARGET)
    verb, ref, *options = command
    if verb != "read":
        raise ValueError("Expected a pinned InferRSI read.")
    fields = []
    parts = iter(options)
    for flag in parts:
        name = flag.removeprefix("--")
        if flag == name or name not in READ_OPTIONS:
            raise KeyError(flag)
        if name in READ_SWITCHES:
            value = "1"
        elif name == "byte-range":
            value = ",".join((next(parts), next(parts)))
        else:
            value = next(parts)
        fields.append((name, value))
    target = f"{quote(ref, safe=':/')}?{urlencode(fields, safe=':,')}"
    if len(target) > TARGET_LIMIT:
        raise ValueError(INVALID_TARGET)
    _read_argv(target)
    return {"target": target}


def _read_argv(target: str) -> list[str]:
    encoded_ref, separator, encoded_options = target.partition("?")
    ref = unquote(encoded_ref, errors="strict")
    if not separator or len(ref) > 512 or not re.fullmatch(r"(?:package|checkout):[^\s\0]+", ref):
        raise ValueError(INVALID_TARGET)
    pairs = parse_qsl(encoded_options, strict_parsing=True, keep_blank_values=True,
                      max_num_fields=len(READ_OPTIONS), errors="strict")
    options = dict(pairs)
    if (len(options) != len(pairs) or options.keys() - READ_OPTIONS
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", options.get("revision", ""))):
        raise ValueError(INVALID_TARGET)
    if "decision-binding" in options and (
        set(options) != {"revision", "decision-binding"} or not ref.startswith("package:")
    ):
        raise ValueError(INVALID_TARGET)

    args = ["read"]
    for name, value in options.items():
        if not value.strip() or "\0" in value:
            raise ValueError(INVALID_TARGET)
        flag = f"--{name}"
        if name in READ_SWITCHES:
            if value != "1":
                raise ValueError(INVALID_TARGET)
            args.append(flag)
        elif name == "byte-range":
            if not re.fullmatch(r"[0-9]+,[1-9][0-9]*", value):
                raise ValueError(INVALID_TARGET)
            args.extend((flag, *value.split(",")))
        else:
            args.append(f"{flag}={value}")
    return [*args, "--", ref]


def _run(args: list[str]) -> dict:
    launcher = PLUGIN / "skills/inferrsi/scripts/inferrsi.py"
    if not launcher.is_file():
        raise ValueError("InferRSI launcher is missing. Reinstall the plugin bundle.")
    # A frozen WorkSwarm executable accepts a script and runs it in its bundled Python.
    interpreter = [sys.executable] if getattr(sys, "frozen", False) else [
        sys.executable, "-I", "-X", "utf8",
    ]
    result = subprocess.run(
        [*interpreter, str(launcher), *args], cwd=PLUGIN, capture_output=True,
        encoding="utf-8", timeout=LOOKUP_TIMEOUT_SECONDS,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise ValueError(result.stderr.strip()[-1200:] or "InferRSI lookup failed.")
    return json.loads(result.stdout)


def _find(query: str, **scope) -> dict:
    args = ["find", "--no-external", "--limit", "3", "--json"]
    if scope:
        purpose, facts = scope.get("purpose"), scope.get("conditions", {})
        if (not isinstance(purpose, str) or not purpose.isalpha() or len(purpose) > 32
                or not isinstance(facts, dict)
                or any(not isinstance(k, str) or v is not None and not isinstance(v, str)
                       for k, v in facts.items())):
            raise ValueError("Pass a purpose and optional target facts, never a file path.")
        raw = json.dumps(facts, ensure_ascii=False, allow_nan=False).encode()
        if len(raw) > TARGET_LIMIT:
            raise ValueError("Target conditions exceed the available budget.")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "conditions.json"
            path.write_bytes(raw)
            result = _run([*args, "--purpose", purpose, "--conditions", str(path),
                           "--", query.strip()])
    else:
        result = _run([*args, "--", query.strip()])
    matches = []
    omissions = [{"id": item["id"], "reason": item["reason"]}
                 for item in result.get("omissions", [])]
    for item in result["items"]:
        identifier, kind = item["id"], item["kind"]
        try:
            if scope and "--decision-binding" not in item["read_args"]:
                raise ValueError(INVALID_TARGET)
            read = _pack_read(item["read_args"])
        except (KeyError, StopIteration, ValueError):
            omissions.append({"id": identifier, "reason": "no_pinned_read"})
            continue
        # Skill titles in the index contain the full skill description.
        title = identifier if kind == "skill" else item.get("title") or identifier
        matches.append({"id": identifier, "title": title, "kind": kind, "read": read})
    output = {"matches": matches, "no_match": result["no_match"]}
    if omissions:
        output["omissions"] = omissions
    if matches:
        output["next_step"] = "Call inferrsi_read with the matching read.target before answering."
    if "knowledge_generation" in result:
        output["knowledge_generation"] = result["knowledge_generation"]
    return output


def _read(target: str) -> dict:
    result = _run(_read_argv(target))
    for name in ("next_read", "source_read", "full_read"):
        if (command := result.pop(f"{name}_args", None)) is not None:
            result[name] = _pack_read(command)
    return result


class _KnowledgeTool(Tool):
    def __init__(self, name, description, argument, argument_help, max_length, operation,
                 optional=None):
        super().__init__(ToolCard(
            id=name,
            name=name,
            description=description,
            input_params={
                "type": "object",
                "additionalProperties": False,
                "required": [argument],
                "properties": {**(optional or {}), argument: {
                    "type": "string", "minLength": 1, "maxLength": max_length,
                    "description": argument_help,
                }},
            },
            exposure=ToolExposure.DIRECT,
            idempotent=True,
            parallel_safe=True,
        ))
        self._argument = argument
        self._optional = set(optional or {})
        self._max_length = max_length
        self._operation = operation

    async def invoke(self, inputs, **kwargs):
        if (not isinstance(inputs, dict) or self._argument not in inputs
                or inputs.keys() - {self._argument} - self._optional):
            return {"error": f"Check the {self._argument} and supported InferRSI arguments."}
        value = inputs[self._argument]
        if (not isinstance(value, str) or not value.strip()
                or "\0" in value or len(value) > self._max_length):
            return {"error": f"Invalid {self._argument} in InferRSI tool arguments."}
        try:
            extra = {k: v for k, v in inputs.items() if k in self._optional}
            return await asyncio.to_thread(self._operation, value, **extra)
        except (KeyError, StopIteration, TypeError, json.JSONDecodeError):
            return {"error": "Incompatible InferRSI knowledge result. Reinstall the plugin bundle."}
        except subprocess.TimeoutExpired:
            return {"error": "InferRSI knowledge lookup timed out."}
        except OSError:
            return {"error": "Could not start the installed InferRSI launcher."}
        except ValueError as exc:
            return {"error": str(exc)}

    def render_for_llm(self, output) -> str:
        if "decision_receipt" in output:
            return json.dumps(output, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return json.dumps(output, ensure_ascii=False)

    async def stream(self, inputs, **kwargs):
        yield await self.invoke(inputs, **kwargs)


class InferRSIFindTool(_KnowledgeTool):
    def __init__(self) -> None:
        super().__init__(
            "inferrsi_find",
            "Search InferRSI for inference mechanisms, faults or sources. Follow a relevant hit "
            "with inferrsi_read using its exact read.target before answering.",
            "query",
            "Include the engine and feature or symptom. Retry with the feature's common English "
            "name when a translated query finds nothing relevant.",
            1000,
            _find,
            optional={
                "purpose": {"type": "string", "description":
                            "Request a scoped observation, mechanism, effect, quality, "
                            "procedure or action. Use action before recommending changes."},
                "conditions": {"type": "object", "description":
                               "Target facts for that purpose, e.g. backend, hardware, "
                               "engine_version. Omit unknown values."},
            },
        )


class InferRSIReadTool(_KnowledgeTool):
    def __init__(self) -> None:
        super().__init__(
            "inferrsi_read",
            "Read InferRSI knowledge at the pinned revision. Use the exact read.target returned "
            "by inferrsi_find. Use next_read.target to continue a partial result.",
            "target",
            "Exact target from an InferRSI tool result.",
            TARGET_LIMIT,
            _read,
        )
