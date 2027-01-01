"""Expose standalone InferRSI Knowledge Find and Read to WorkSwarm."""

import asyncio
import json
import os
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
PURPOSES = ("observation", "mechanism", "effect", "quality", "procedure", "action")
CONDITION_FIELDS = (
    "backend", "hardware", "os", "model", "phase", "engine", "engine_version",
    "dependency_version", "dtype", "workload", "quality", "measurement",
)


class _InvalidFind(ValueError):
    pass


class _TargetTooLong(ValueError):
    """An intact pinned target cannot fit in one WorkSwarm Read call."""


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
        if flag.startswith("--resource="):
            fields.append(("resource", flag.partition("=")[2]))
            continue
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
        raise _TargetTooLong(f"Encoded Read target exceeds {TARGET_LIMIT} characters.")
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


def _lookup_args(args: list[str]) -> list[str]:
    # Keep the tool target unchanged. Negotiate at the launcher for every call,
    # even for continuations or after replacing a bundle with the same version.
    if os.getenv("INFERRSI_WORKSWARM_OPERATION_MODES") == "1":
        return ["plugin", "invoke", "standalone_local", *args]
    return args


def _field_name(key) -> str:
    return key if isinstance(key, str) and re.fullmatch(r"[\w.-]{1,64}", key) else "<invalid key>"


def _check_utf8(value: str, field: str) -> None:
    try:
        value.encode()
    except UnicodeEncodeError as exc:
        raise _InvalidFind(f"Use valid UTF-8 text for {field}.") from exc


def _encoded_conditions(scope: dict) -> bytes:
    if "purpose" not in scope:
        raise _InvalidFind("'conditions' requires 'purpose', e.g. 'mechanism' for explanations.")
    if scope["purpose"] not in PURPOSES:
        raise _InvalidFind(f"Choose one purpose: {', '.join(PURPOSES)}.")
    facts = scope.get("conditions", {})
    if isinstance(facts, str):
        raise _InvalidFind("Pass conditions as an object of target facts, never a file path.")
    if not isinstance(facts, dict):
        raise _InvalidFind(
            "Omit conditions or pass an object of target facts. Only individual facts may be null."
        )
    for field, value in facts.items():
        if field not in CONDITION_FIELDS:
            raise _InvalidFind(
                f"Unsupported conditions.{_field_name(field)}. "
                f"Choose a documented field from {', '.join(CONDITION_FIELDS)}."
            )
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise _InvalidFind(f"Supply a nonblank string or null for conditions.{field}.")
        _check_utf8(value, f"conditions.{field}")
    raw = json.dumps(facts, ensure_ascii=False, allow_nan=False).encode()
    if len(raw) > TARGET_LIMIT:
        raise _InvalidFind(
            f"Keep conditions within {TARGET_LIMIT} UTF-8 JSON bytes, preserving the same facts."
        )
    return raw


def _find(query: str, **scope) -> dict:
    _check_utf8(query, "query")
    args = _lookup_args(["find", "--no-external", "--limit", "3", "--json"])
    purpose, facts = scope.get("purpose"), scope.get("conditions", {})
    if scope:
        raw = _encoded_conditions(scope)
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
        except _TargetTooLong:
            omissions.append({"id": identifier, "reason": "read_target_too_long",
                              "limit_chars": TARGET_LIMIT})
            continue
        except (KeyError, StopIteration, ValueError):
            omissions.append({"id": identifier, "reason": "no_pinned_read"})
            continue
        # Skill titles in the index contain the full skill description.
        title = identifier if kind == "skill" else item.get("title") or identifier
        matches.append({"id": identifier, "title": title, "kind": kind, "read": read})
    # WorkSwarm can only open hits that survived target encoding.
    output = {"matches": matches, "no_match": not matches}
    if omissions:
        output["omissions"] = omissions
    if matches:
        output["next_step"] = "Call inferrsi_read with a relevant read.target before answering."
    elif any(item["reason"] == "read_target_too_long" for item in omissions):
        output["next_step"] = (
            "Retry Find with concise conditions preserving the same facts. Never trim read.target."
        )
    if args[0] == "plugin" and "scope_hints" in result:
        output["scope_hints"] = result["scope_hints"]
    if "knowledge_generation" in result:
        output["knowledge_generation"] = result["knowledge_generation"]
        if not scope:
            output["scope_hint"] = (
                "Record v2 requires purpose. For explanations use purpose='mechanism' and put "
                "the implementation's backend in conditions.backend, not just in query."
            )
        elif purpose == "mechanism" and not facts.get("backend"):
            output["scope_hint"] = (
                "Backend-specific mechanisms require conditions.backend. For a general explanation "
                "you may look up a named example and state its scope. For a user's deployment, "
                "ask for missing facts instead of guessing."
            )
    return output


def _read(target: str) -> dict:
    result = _run(_lookup_args(_read_argv(target)))
    for name in ("next_read", "source_read", "full_read"):
        if (command := result.pop(f"{name}_args", None)) is not None:
            result[name] = _pack_read(command)
    return result


class _KnowledgeTool(Tool):
    def _input_error(self, inputs, message):
        return {"error": message}

    async def _lookup(self, inputs, operation):
        params = self.card.input_params
        argument, = params["required"]
        properties = params["properties"]
        if (not isinstance(inputs, dict) or argument not in inputs
                or inputs.keys() - properties.keys()):
            message = f"Check the {argument} and supported InferRSI arguments."
            return self._input_error(inputs, message)
        value = inputs[argument]
        if (not isinstance(value, str) or not value.strip()
                or "\0" in value or len(value) > properties[argument]["maxLength"]):
            return self._input_error(inputs, f"Invalid {argument} in InferRSI tool arguments.")
        try:
            return await asyncio.to_thread(operation, **inputs)
        except (KeyError, StopIteration, TypeError, json.JSONDecodeError):
            return {"error": "Incompatible InferRSI knowledge result. Reinstall the plugin bundle."}
        except subprocess.TimeoutExpired:
            return {"error": "InferRSI knowledge lookup timed out."}
        except OSError:
            return {"error": "Could not start the installed InferRSI launcher."}
        except _InvalidFind as exc:
            return self._input_error(inputs, str(exc))
        except ValueError as exc:
            return {"error": str(exc)}

    def render_for_llm(self, output) -> str:
        if "decision_receipt" in output:
            return json.dumps(output, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return json.dumps(output, ensure_ascii=False)

    async def stream(self, inputs, **kwargs):
        yield await self.invoke(inputs, **kwargs)


# WorkSwarm's static validator inspects each declared class for ToolCard and invoke.
class InferRSIFindTool(_KnowledgeTool):
    def __init__(self) -> None:
        super().__init__(ToolCard(
            id="inferrsi_find",
            name="inferrsi_find",
            description=(
                "Search InferRSI. For how something works, use purpose='mechanism' and the "
                "implementation's conditions.backend. Query alone does not search scoped Records. "
                "Follow a relevant hit with inferrsi_read using its exact read.target."
            ),
            input_params={
                "type": "object",
                "additionalProperties": False,
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string", "minLength": 1, "maxLength": 1000,
                        "description": "Include the engine and feature or symptom.",
                    },
                    "purpose": {
                        "type": "string", "enum": list(PURPOSES),
                        "description": "Search scoped Records only. Use action before recommending "
                                       "changes. Omit for Skill and Case discovery.",
                    },
                    "conditions": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            field: {"type": ["string", "null"], "pattern": r"\S"}
                            for field in CONDITION_FIELDS
                        },
                        "description": "Requires purpose. Use nonblank strings for known facts. "
                                       "Omit unknown facts or supply null. Never pass a file path.",
                    },
                },
            },
            exposure=ToolExposure.DIRECT, idempotent=True, parallel_safe=True,
        ))

    def _input_error(self, inputs, message):
        example = {"query": "Diffusers group offloading"}
        if isinstance(inputs, dict):
            if "purpose" in inputs or "conditions" in inputs:
                example.update(purpose="mechanism", conditions={"backend": None})
            for key in inputs:
                if key not in self.card.input_params["properties"]:
                    message = (
                        f"Unsupported {_field_name(key)}. Use query, purpose and conditions only."
                    )
                    break
        return {"error": message, "code": "invalid_find_arguments", "example": example}

    async def invoke(self, inputs, **kwargs):
        return await self._lookup(inputs, _find)


class InferRSIReadTool(_KnowledgeTool):
    def __init__(self) -> None:
        super().__init__(ToolCard(
            id="inferrsi_read",
            name="inferrsi_read",
            description=(
                "Read InferRSI knowledge at the pinned revision. Use the exact read.target "
                "returned by inferrsi_find. Use next_read.target to continue a partial result."
            ),
            input_params={
                "type": "object",
                "additionalProperties": False,
                "required": ["target"],
                "properties": {
                    "target": {"type": "string", "minLength": 1, "maxLength": TARGET_LIMIT,
                               "description": "Exact target from an InferRSI tool result."},
                },
            },
            exposure=ToolExposure.DIRECT, idempotent=True, parallel_safe=True,
        ))

    async def invoke(self, inputs, **kwargs):
        return await self._lookup(inputs, _read)
