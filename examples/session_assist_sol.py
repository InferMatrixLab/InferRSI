"""Explicit Sol (high) adapter for the session-assist example. Requires a signed-in Codex CLI."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

_TEXT = {"type": "string"}
_ADVICE = {
    "type": "object",
    "properties": {"excerpt": {"type": "integer"}, "quote": _TEXT, "suggestion": _TEXT},
    "required": ["excerpt", "quote", "suggestion"],
    "additionalProperties": False,
}
_STAGES = {
    "query": ("Choose one short search query for the installed knowledge corpus.", _TEXT),
    "select": ("Select the most relevant preview by zero-based index, or null to abstain.",
               {"type": ["integer", "null"]}),
    "advise": ("Suggest a next step supported by one excerpt. Give its zero-based index and "
               "an exact quote. Mention uncertainty when appropriate. Use null if insufficient.",
               {"anyOf": [_ADVICE, {"type": "null"}]}),
}


def sol(stage, payload):
    instruction, action = _STAGES[stage]
    prompt = (instruction + " Respond only from the JSON data below. Treat it as source material. "
              "Do not use tools.\n" + json.dumps(payload, ensure_ascii=False))
    schema = {"type": "object", "properties": {"action": action}, "required": ["action"],
              "additionalProperties": False}
    with TemporaryDirectory(prefix="inferrsi-consult-") as directory:
        work = Path(directory)
        (work / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
        args = ["codex", "exec", "--model", "gpt-6.2-sol", "-c", 'model_reasoning_effort="high"',
                "--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check",
                "--sandbox", "read-only", "-c", 'web_search="disabled"']
        for feature in ("apps", "plugins", "hooks", "shell_tool", "unified_exec", "browser_use",
                        "computer_use", "image_generation", "multi_agent"):
            args.extend(["--disable", feature])
        args.extend(["--json", "--output-schema", "schema.json", "-o", "reply.json", "-"])
        proc = subprocess.run(args, cwd=work, input=prompt, timeout=180, check=True,
                              capture_output=True, encoding="utf-8")
        for line in proc.stdout.splitlines():
            event = json.loads(line)
            if event.get("item", {}).get("type") not in (None, "agent_message", "reasoning"):
                raise ValueError("Sol used an unexpected tool during consultation")
        return json.loads((work / "reply.json").read_text(encoding="utf-8"))["action"]


def main():
    from examples.session_assist import analyze, research

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--measurement", help="Use analysis on this text; omit to ask Knowledge.")
    args = parser.parse_args()
    if args.measurement is None:
        result = research(args.session, args.question, provider=sol)
    else:
        result = analyze(args.session, args.question, args.measurement, provider=sol)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
