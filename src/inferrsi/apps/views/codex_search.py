"""Extract bounded, attributable retrieval evidence from Codex rollouts."""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
from pathlib import Path

from inferrsi.harness.records.campaign_records import _identifier
from inferrsi.harness.records.evidence import (
    relative_location as _relative_location,
)
from inferrsi.harness.records.evidence import (
    sanitized_text as _text,
)

from .capture_delivery import citation_excerpts, managed_local_output, portable_find_return
from .codex_knowledge import decode as decode_knowledge
from .codex_knowledge import invocation as knowledge_invocation
from .codex_tool_returns import _literal_powershell_argv, _output_lines, _path, correlate_window

_SHELLS = ("sh", "bash", "zsh", "dash")
# Interpreters whose inline code this reader does not tokenize.
_OPAQUE_SHELLS = ("pwsh", "powershell", "cmd", "fish")
_TOOLS = ("rg", "cat", "sed", "nl")
_SHELL_OPERATORS = {"|", "||", "&&", ";", ">", ">>", "<"}
# Words that start a simple command without being its program.
_SHELL_KEYWORDS = frozenset(("!", "{", "}", "[[", "if", "then", "elif", "else", "fi", "do",
                             "done", "while", "until", "for", "case", "esac", "select",
                             "function", "time", "coproc"))
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
# Builtins that run code or another command this reader does not decode.
_CODE_BUILTINS = ("eval", "source", ".", "exec", "command", "builtin")
_MAX_PASSAGES = 12
_MAX_PASSAGE_CHARS = 400
_MAX_VISIBLE_REFS = 64
_MAX_UNRESOLVED_PATH_EXCERPTS = 4
_WINDOWS_RG_PATH = r"(?:[A-Za-z]:[/\\])?[^:]+"


def _operator_runs(operators):
    """Group the positions of adjacent unquoted operator characters."""
    runs = []
    for index in operators:
        if runs and runs[-1][-1] == index - 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    return runs


def _shell_argv(source, *, for_commands=False):
    """Tokenize a shell command after removing comments and line continuations.

    With ``for_commands``, the script is read for its command positions: an unquoted
    newline or background ``&`` between commands becomes a ``;`` token, an unquoted
    redirection or pipe operator such as ``&>`` or ``|&`` becomes one plain operator,
    and a command substitution or subshell, whose commands have no position this
    reader can check, raises ``ValueError``. A quoted or escaped ``&`` or ``&>`` stays
    an argument.
    """
    chars = []
    boundaries = []
    operators = {}
    quote = None
    escaped = comment = False
    word_start = True
    for char in source:
        if comment:
            if char != "\n":
                continue
            comment, word_start = False, True
        elif escaped:
            escaped = False
            if char == "\n":
                chars.pop()  # A backslash-newline is removed before shell tokenization.
                continue
            word_start = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif for_commands and quote != "'" and (
                char == "`" or (char == "(" and (quote is None or chars[-1:] == ["$"]))
                or (char == ")" and quote is None)):
            raise ValueError("command substitution or subshell")
        elif quote:
            if char == quote:
                quote = None
        elif char in "'\"":
            quote, word_start = char, False
        elif char == "#" and word_start:
            comment = True
            continue
        else:
            word_start = char in " \t\r\n;&|<>()"
            if char in "&|<>":
                operators[len(chars)] = char
        if char == "\n" and not quote:
            boundaries.append(len(chars))
        chars.append(char)
    command = "".join(chars)
    multiline = "\n" in command.strip()
    if for_commands:
        first, end = len(command) - len(command.lstrip()), len(command.rstrip())
        for index in boundaries:
            if first <= index < end:
                # Spaces keep the token apart from a neighbouring operator such as &&.
                chars[index] = " ; "
        for positions in _operator_runs(operators):
            run = "".join(operators[index] for index in positions)
            if run in _SHELL_OPERATORS:
                continue
            # A lone & starts a background command. Any other run, such as &>, >&, <&,
            # |& or <<, is a redirection or pipe; it becomes one plain operator so the
            # command is compound and its target is never read as a search scope.
            if run == "&":
                separator = " ; "
            elif run.startswith("|"):
                separator = " | "
            elif ">" in run:
                separator = " > "
            elif "<" in run:
                separator = " < "
            else:
                continue
            chars[positions[0]] = separator
            for index in positions[1:]:
                chars[index] = ""
        command = "".join(chars)
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>")
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer), multiline


def _material(cwd: Path, name: str, corpus: Path) -> str | None:
    # The original tree may be offline; use the recorded working directory.
    path = Path(os.path.normpath(cwd / name))
    if path.is_relative_to(corpus):
        return _relative_location(path.relative_to(corpus).as_posix())
    return None


def _rg_args(args: list[str]) -> tuple[str, list[str], str, list[str], bool] | None:
    """Decode common text/filename rg output; decline options that change its meaning."""
    patterns, operands, options = [], [], []
    mode = "text"
    context = numbered = force_filename = False
    it = iter(args)
    for arg in it:
        if arg == "--":
            operands.extend(it)
            break
        if arg == "--files":
            return "", [], "inventory", [], False
        if arg in ("-e", "--regexp"):
            pattern = next(it, None)
            if pattern is None:
                return None
            patterns.append(pattern)
        elif arg in ("-g", "--glob", "-A", "-B", "-C", "--context", "--max-count", "-m"):
            value = next(it, None)
            if value is None:
                return None
            options.extend([arg, _text(value)])
            if arg in ("-A", "-B", "-C", "--context"):
                context = True
        elif re.fullmatch(r"-[ABC][0-9]+", arg):
            options.append(_text(arg))
            context = True
        elif arg in ("--files-with-matches", "-l"):
            mode = "files"
            options.append(arg)
        elif arg in ("--no-heading", "--with-filename", "--line-number", "--ignore-case",
                     "--fixed-strings", "--word-regexp", "--smart-case", "--hidden"):
            options.append(arg)
            if arg == "--line-number":
                numbered = True
            if arg == "--with-filename":
                force_filename = True
        elif arg.startswith("-"):
            if not re.fullmatch(r"-[inSFwHs]+", arg):
                return None
            options.append(arg)
            if "n" in arg:
                numbered = True
            if "H" in arg:
                force_filename = True
        else:
            operands.append(arg)
    if not patterns and operands:
        patterns.append(operands.pop(0))
    if mode == "text" and context:
        mode = "numbered_context" if numbered else "unnumbered_context"
    elif mode == "text" and numbered:
        mode = "numbered_text"
    return ((" | ".join(patterns), operands or ["."], mode, options, force_filename)
            if patterns else None)


def _rg_observations(output, cwd, corpus, scopes, mode, with_filename):
    """Return parsed rg rows with their aggregate-output line indexes."""
    if mode == "unnumbered_context" or (mode != "files" and not with_filename):
        return [], False
    observations = []
    scope_paths = [Path(os.path.normpath(cwd / scope)) for scope in scopes]
    path_pattern = _WINDOWS_RG_PATH if cwd.drive else r"[^:]+"
    complete = True
    for index, line in enumerate(_output_lines(output)):
        if "tokens truncated" in line and ("…" in line or "..." in line):
            complete = False
            continue
        if mode == "files":
            parsed = [(line, None, None)]
        else:
            if mode == "numbered_context":
                numbered_match = re.match(rf"^{path_pattern}:\d+:", line)
                if line == "--":
                    continue
                if re.match(r"^(?:(?:[A-Za-z]:[/\\])?[^:]*-)?\d+-", line):
                    # Context text may itself contain ":42:", and filenames
                    # may contain "-2-". Neither interpretation is certain.
                    if numbered_match:
                        complete = False
                    continue
                if not numbered_match:
                    complete = False
                    continue
            numbered = mode in ("numbered_text", "numbered_context")
            pattern = (rf"^({path_pattern}):(\d+):(.*)$" if numbered
                       else rf"^({path_pattern}):(.*)$")
            patterns = [pattern]
            if cwd.drive and not numbered:
                # F:/... can also be file F followed by text starting with /.
                # Retain a source only if the recorded scopes select one parse.
                patterns.append(r"^([^:]+):(.*)$")
            parsed = [(match[1], int(match[2]) if numbered else None,
                       match[3] if numbered else match[2])
                      for pattern in patterns if (match := re.match(pattern, line))]
        scoped = []
        for path, number, text in parsed:
            candidate = Path(os.path.normpath(cwd / path))
            row = candidate, number, text
            if any(candidate.is_relative_to(scope) for scope in scope_paths) and row not in scoped:
                scoped.append(row)
        if len(scoped) != 1:
            complete = False
            continue
        candidate, number, text = scoped[0]
        ref = _material(cwd, str(candidate), corpus)
        if ref:
            observations.append({"ref": ref, "line": number, "text": text,
                                 "output_line": index})
        elif candidate.is_relative_to(corpus):
            complete = False
    return observations, complete


def _rg_hits(output, cwd, corpus, scopes, mode, with_filename):
    observations, complete = _rg_observations(output, cwd, corpus, scopes, mode, with_filename)
    hits = {}
    for observation in observations:
        hits.setdefault(observation["ref"], observation["line"])
    return [{"ref": ref, "match_line": line} for ref, line in hits.items()], complete


def _program(word):
    """Program name of a recorded argv word from either OS, lower-cased, without .exe."""
    return re.split(r"[\\/]", word)[-1].lower().removesuffix(".exe")


def _without_env(argv, *, allow_unset=False):
    """Unwrap recorded env assignments and, for submissions, explicit variable removals."""
    if _program(argv[0]) != "env":
        return argv
    rest = argv[1:]
    while (allow_unset and len(rest) >= 2 and rest[0] == "-u"
           and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", rest[1])):
        rest = rest[2:]
    while rest and "=" in rest[0] and not rest[0].startswith("-"):
        rest = rest[1:]
    return rest if rest and not rest[0].startswith("-") else None


def _shell_script(options):
    """Return a shell's inline `-c` script, or None when it runs no inline script."""
    words = iter(options)
    for word in words:
        if word == "--":
            return None  # What follows is a script file, even if it looks like -c.
        if word in ("-o", "+o"):
            next(words, None)
        elif word.startswith("-") and not word.startswith("--") and "c" in word[1:]:
            return next(words, None)
        elif not word.startswith(("-", "+")):
            return None  # A script file or another operand.
    return None


def _runs_unread_code(words):
    """True when one simple command runs code this reader did not decode.

    A shell, `env` or code-running builtin as the program does. So does a program
    outside the supported tools that is handed a shell, as in `nohup bash search.sh`.
    """
    program = _program(words[0])
    if program in (*_SHELLS, *_OPAQUE_SHELLS, "env", *_CODE_BUILTINS):
        return True
    return program not in _TOOLS and any(
        _program(word) in (*_SHELLS, *_OPAQUE_SHELLS, "env", "eval", "source")
        for word in words[1:])


def _python_heredoc(script):
    """Read one quoted Python stdin script as the equivalent visible -c argument."""
    head, newline, body = script.partition("\n")
    match = re.fullmatch(r'''(.*?)\s*<<(['"])([A-Za-z_]\w*)\2\s*''', head)
    if not newline or not match:
        return None
    try:
        argv = shlex.split(match[1])
    except ValueError:
        return None
    if (len(argv) != 2 or argv[1] != "-"
            or not re.fullmatch(r"python(?:[23](?:\.\d+)?)?", _program(argv[0]))):
        return None
    lines = body.rstrip("\r\n").split("\n")
    if lines[-1].removesuffix("\r") != match[3] or any(
            line.removesuffix("\r") == match[3] for line in lines[:-1]):
        return None
    return [argv[0], "-c", "\n".join(lines[:-1])]


def _inline_python_retrieval(argv, cwd, corpus):
    """Flag visible references to the knowledge API, tools or corpus."""
    if (len(argv) != 3 or argv[1] != "-c"
            or not re.fullmatch(r"python(?:[23](?:\.\d+)?)?", _program(argv[0]))):
        return False
    try:
        tree = ast.parse(argv[2])
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                module = node.module or ""
                names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            if any(name in ("inferrsi.knowledge", "inferrsi.apps.cli")
                   or name.startswith(("inferrsi.knowledge.", "inferrsi.apps.cli."))
                   for name in names):
                return True
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        value = node.value
        try:
            words = shlex.split(value)
        except ValueError:
            words = []
        if words and (_program(words[0]) in (*_TOOLS, "inferrsi", "inferrsi.py")
                      or knowledge_invocation(words)):
            return True
        if cwd is not None and Path(os.path.normpath(cwd / value)).is_relative_to(corpus):
            return True
    return False


def _recorded_argv(item, *, submission=False):
    original_argv = item.get("command")
    if (not isinstance(original_argv, list) or not original_argv
            or not all(isinstance(arg, str) for arg in original_argv)):
        return None, False
    argv = _without_env(original_argv, allow_unset=submission)
    if not argv:
        return None, False
    multiline = False
    shell = _program(argv[0])
    if shell in _OPAQUE_SHELLS:
        words = _literal_powershell_argv(argv) if not submission else None
        operation = knowledge_invocation(words) if words else None
        if operation and operation[0] == "collect":
            return words, False
        return None, False
    if shell in _SHELLS:
        script = _shell_script(argv[1:])
        if script is None:
            # Code this reader cannot see may still have searched.
            return None, False
        argv = _python_heredoc(script)
        if argv is None:
            try:
                argv, multiline = _shell_argv(script, for_commands=True)
            except ValueError:
                return None, False
        if submission and argv:
            argv = _without_env(argv, allow_unset=True)
            if not argv:
                return None, False
    # After one unwrap, each simple command is checked as the same command run
    # directly would be. Its program follows any reserved words and NAME=value words.
    command = []
    for word in [*argv, ";"]:
        if word in _SHELL_OPERATORS:
            if command and _runs_unread_code(command):
                return None, False
            command = []
        elif command or not (word in _SHELL_KEYWORDS or _ASSIGNMENT.match(word)):
            command.append(word)
    compound = multiline or any(word in _SHELL_OPERATORS for word in argv)
    return argv, compound


def _command(item, corpus):
    """Decode one retrieval command without replaying it."""
    argv, compound = _recorded_argv(item)
    if argv is None:
        return None, False, None
    if not argv:
        return None, True, None
    tool = _program(argv[0])
    if _inline_python_retrieval(argv, _path(item.get("cwd")), corpus):
        return None, False, None
    if compound:
        in_scope = any(_program(word) in _TOOLS or knowledge_invocation(argv[index:])
                       for index, word in enumerate(argv))
        if not in_scope:
            return None, True, None
        # Exclude only static file operations whose individual scopes are all
        # outside the corpus. A cwd change, pipe or redirection needs review.
        if any(word in ("|", ">", ">>", "<") for word in argv):
            return None, False, None
        command = []
        for word in [*argv, ";"]:
            if word in (";", "&&", "||"):
                if command:
                    if _program(command[0]) in ("cd", "pushd", "popd"):
                        return None, False, None
                    event, complete, _ = _command({**item, "command": command}, corpus)
                    if event is not None or not complete:
                        return None, False, None
                command = []
            else:
                command.append(word)
        return None, True, None
    code, output = item.get("exit_code"), item.get("aggregated_output")
    if call := knowledge_invocation(argv):
        return decode_knowledge(call, code, output)
    if tool not in _TOOLS:
        return None, not any(_program(word) in _TOOLS for word in argv), None
    cwd = _path(item.get("cwd"))
    if cwd is None:
        return None, False, None
    if not isinstance(output, str) or type(code) is not int:
        return None, False, None
    if tool == "rg":
        parsed = _rg_args(argv[1:])
        if parsed is None:
            return None, False, None
        query, scopes, mode, options, force_filename = parsed
        if mode == "inventory":
            return None, True, None
        if any(re.search(r"[$\x60*?~{}\[]", value) for value in scopes):
            return None, False, None
        paths = [Path(os.path.normpath(cwd / value)) for value in scopes]
        # Infer directory operands only from recorded coordinates or syntax,
        # never the current filesystem or the apparent shape of matched text.
        with_filename = force_filename or len(paths) > 1 or any(
            scope.endswith("/") or cwd.is_relative_to(path) or corpus.is_relative_to(path)
            for scope, path in zip(scopes, paths)
        )
        scope_refs = ["." if path == corpus or corpus.is_relative_to(path)
                      else _material(cwd, str(path), corpus) for path in paths]
        if not any(scope_refs):
            return None, True, None
        materials, complete = [], code == 1
        if code == 0:
            materials, complete = _rg_hits(output, cwd, corpus, scopes, mode, with_filename)
        event = {"action": "search", "tool": tool, "query": _text(query),
                 "scope": [scope for scope in scope_refs if scope], "options": options,
                 "exit_code": code, "materials": materials}
        spec = {"kind": "search", "tool": tool, "cwd": cwd, "scopes": scopes,
                "mode": mode, "with_filename": with_filename}
        return event, complete and (code != 0 or bool(materials)), spec
    if tool == "cat":
        names = argv[2:] if argv[1:2] == ["--"] else argv[1:]
        if any(name.startswith("-") for name in names):
            return None, False, None
    elif len(argv) == 4 and tool == "sed" and argv[1] == "-n" and re.fullmatch(
            r"\d+(?:,\d+)?p", argv[2]):
        names = argv[3:]
    elif tool == "nl" and len(argv) == 3 and argv[1] == "-ba":
        names = argv[2:]
    else:
        return None, False, None
    if any(re.search(r"[$\x60*?~{}\[]", name) for name in names):
        return None, False, None
    refs = [ref for name in names if (ref := _material(cwd, name, corpus))]
    if not refs:
        return None, True, None
    if code != 0:
        return None, False, None
    # Successful cat of multiple files has one joined stdout, so no excerpt
    # can be assigned to an individual source.
    event = {"action": "read", "tool": tool,
             "materials": [{"ref": ref} for ref in dict.fromkeys(refs)]}
    spec = {"kind": "read", "tool": tool, "refs": list(dict.fromkeys(refs))}
    if len(names) == 1 and len(refs) == 1:
        spec["source_ref"] = refs[0]
        if tool == "sed":
            selected = argv[2][:-1].split(",")
            spec["line_start"] = int(selected[0])
            spec["line_end"] = int(selected[-1])
        else:
            spec["line_start"] = 1
    return event, True, spec


def _archive_text(value, corpus, limit=_MAX_PASSAGE_CHARS):
    text = value if isinstance(value, str) else ""
    normalized_root = False
    placeholder = "NORMALIZEDKNOWLEDGEROOTTOKEN"
    roots = (corpus.as_posix(), str(corpus))
    for root in dict.fromkeys(roots):
        if root and root in text:
            text = text.replace(root, placeholder)
            normalized_root = True
    preview = _text(text, "", limit + 1)
    redacted = preview != text[:limit + 1]
    truncated = len(preview) > limit
    fields = {"text": preview[:limit].replace(placeholder, "<KNOWLEDGE_ROOT>")}
    if redacted:
        fields["redacted"] = True
    if normalized_root:
        fields["root_normalized"] = True
    if truncated:
        fields["truncated"] = True
    return fields


def _passage(ref, line, text, corpus):
    return {"ref": ref, "line": line, **_archive_text(text, corpus)}


def _unique_candidates(candidates):
    result, seen = [], set()
    for candidate in candidates:
        key = (candidate["ref"], candidate["line"], candidate["text"])
        if key not in seen:
            seen.add(key)
            result.append(candidate)
    return result


def _select_passages(candidates, event_line, selections, excerpts):
    candidates = _unique_candidates(candidates)
    requested = set(selections.get(event_line, ()))
    selected = []
    found = set()
    for index, candidate in enumerate(candidates):
        locator = (candidate["ref"], candidate["line"])
        if locator in requested:
            found.add(locator)
        if (index < _MAX_PASSAGES or locator in requested
                or any(quote in candidate["text"] for quote in excerpts.get(candidate["ref"], ()))):
            selected.append(candidate)
    missing = [key for key in selections.get(event_line, ()) if key not in found]
    return selected, len(candidates) - len(selected), missing


def _delivery(event, spec, join, corpus, event_line, selections, excerpts):
    base = {"state": "unknown", "runtime_truncated": join.get("runtime_truncated"),
            "archive_omitted": True, "passages": [], "visible_refs": []}
    issues = []
    if join.get("state") != "visible":
        return base, join.get("reason", "output_not_verified"), issues
    if spec["kind"] == "read" and "source_ref" not in spec:
        base["runtime_truncated"] = join.get("runtime_truncated")
        return base, "read_sources_not_separable", issues
    aggregate_lines = join["aggregate_lines"]
    visible_indexes = set(join["line_indexes"])
    candidates, refs = [], []
    if spec["kind"] == "knowledge":
        if not spec["decoded"] or join["runtime_truncated"]:
            return base, "command_output_incomplete", issues
        # JSON strings and result rows need their enclosing response to be
        # complete. Partial line correlation is only used for file operations.
        refs = [material["ref"] for material in event["materials"]]
        if resource := spec.get("resource"):
            path, body = resource
            ref, = refs
            bounds = event["materials"][0].get("content_range")
            extent = {"content_range": bounds} if bounds else {}
            base["visible_resources"] = [{"ref": ref, "path": path, **extent}]
            candidates = [{"ref": ref, "path": path, "line": index, "text": line}
                          for index, line in enumerate(_output_lines(body),
                                                       bounds["first_line"] if bounds else 1)
                          if line.strip()]
    elif spec["kind"] == "search":
        observations, _ = _rg_observations(
            "".join(aggregate_lines), spec["cwd"], corpus, spec["scopes"], spec["mode"],
            spec["with_filename"],
        )
        for observation in observations:
            if observation["output_line"] not in visible_indexes:
                continue
            if observation["ref"] not in refs:
                refs.append(observation["ref"])
            if observation["text"] is None:
                continue
            candidates.append({"ref": observation["ref"], "line": observation["line"],
                               "text": observation["text"]})
    else:
        ref = spec["source_ref"]
        refs.append(ref)
        marker_indexes = [
            index for index, output_line in enumerate(aggregate_lines)
            if ("tokens truncated" in output_line
                and ("…" in output_line or "..." in output_line))
        ]
        truncation_index = min(marker_indexes) if marker_indexes else None
        for index in sorted(visible_indexes):
            if index >= len(aggregate_lines):
                continue
            # A cut marker in a read stream means indexes after it no longer
            # establish source line numbers.
            if truncation_index is not None and index >= truncation_index:
                continue
            text = re.sub(r"\r?\n$", "", aggregate_lines[index])
            if spec["tool"] == "nl":
                # nl -ba restarts numbering on logical pages, but emits one row
                # per source line, including blank rows for page delimiters.
                # Unnumbered headers have padding beyond the six-column field.
                match = re.match(r"^ {0,5}[0-9]+\t", text)
                if not match:
                    continue
                text = text[match.end():]
            line_number = spec["line_start"] + index
            candidates.append({"ref": ref, "line": line_number, "text": text})
    excerpts = excerpts if event["action"] == "read" else {}
    passages, omitted, unmatched = _select_passages(candidates, event_line, selections, excerpts)
    safe_passages = []
    for item in passages:
        ref, line, text = item["ref"], item["line"], item["text"]
        passage = _passage(ref, line, text, corpus)
        if "path" in item:
            passage["path"] = item["path"]
        quoted = citation_excerpts(text, excerpts.get(ref, ()))
        if quoted:
            location = {key: item[key] for key in ("ref", "path", "line") if key in item}
            safe_passages.extend({**location, "text": quote, "quoted": True,
                                  **({"truncated": True} if quote != text else {})}
                                 for quote in quoted)
        else:
            safe_passages.append(passage)
    visible_refs = refs[:_MAX_VISIBLE_REFS]
    omitted_refs = max(0, len(refs) - len(visible_refs))
    truncated_passages = sum(item.get("truncated", False) for item in safe_passages)
    redacted_passages = sum(item.get("redacted", False) for item in safe_passages)
    normalized_passages = sum(item.get("root_normalized", False) for item in safe_passages)
    base.update({
        "state": "visible",
        "return_line": join["return_line"],
        "archive_omitted": bool(omitted or omitted_refs or truncated_passages),
        "passages": safe_passages,
        "visible_refs": visible_refs,
    })
    for key, count in (
        ("omitted_passages", omitted), ("omitted_refs", omitted_refs),
        ("truncated_passages", truncated_passages),
        ("redacted_passages", redacted_passages),
        ("root_normalized_passages", normalized_passages),
    ):
        if count:
            base[key] = count
    for ref, line in unmatched:
        issues.append({"reason": "requested_passage_not_visible",
                       "selection": {"ref": ref, "line": line}})
    return base, None, issues


def _rough_action(item):
    argv = item.get("command")
    if not isinstance(argv, list) or not argv:
        return "unknown", False
    tokens = argv
    if (isinstance(argv[0], str) and Path(argv[0]).name in _SHELLS
            and len(argv) == 3 and argv[1] in ("-c", "-lc", "-ic", "-ilc")):
        try:
            tokens, _ = _shell_argv(argv[2])
        except ValueError:
            return "unknown", False
    found = [Path(word).name for word in tokens if isinstance(word, str)
             and Path(word).name in _TOOLS]
    compound = any(word in _SHELL_OPERATORS for word in tokens)
    if compound:
        return "unknown", True
    if found:
        return ("search" if found[0] == "rg" else "read"), False
    return "unknown", False


def _safe_file_list_pipeline(item, corpus, join):
    """Retain samples only for a simple scoped rg file-list/filter pipeline."""
    if join.get("state") != "visible":
        return None
    argv = item.get("command")
    if (not isinstance(argv, list) or len(argv) != 3
            or Path(argv[0]).name not in ("sh", "bash", "zsh", "dash")
            or argv[1] not in ("-c", "-lc", "-ic", "-ilc")
            or "\n" in argv[2]):
        return None
    try:
        tokens, _ = _shell_argv(argv[2])
    except ValueError:
        return None
    if (len(tokens) == 6 and tokens[:2] == ["rg", "--files"]
            and tokens[3:5] == ["|", "rg"]):
        pattern, ignore_case = tokens[5], False
    elif (len(tokens) == 7 and tokens[:2] == ["rg", "--files"]
          and tokens[3:5] == ["|", "rg"] and tokens[5] in ("-i", "--ignore-case")):
        pattern, ignore_case = tokens[6], True
    else:
        return None
    if not pattern or pattern.startswith("-") or len(pattern) > 120:
        return None
    cwd = _path(item.get("cwd"))
    if cwd is None:
        return None
    operand = tokens[2]
    if re.search(r"[$\x60*?~{}\[]", operand):
        return None
    scope = Path(os.path.normpath(cwd / operand))
    if not scope.is_relative_to(corpus):
        return None
    scope_ref = "." if scope == corpus else _material(cwd, str(scope), corpus)
    if scope_ref is None:
        return None
    pattern_text = _text(pattern, "", 120)
    if not pattern_text:
        return None
    display_scope = "<KNOWLEDGE_ROOT>" + (f"/{scope_ref}" if scope_ref != "." else "")
    flag = " -i" if ignore_case else ""
    rendered_command = (
        f"rg --files {display_scope} | rg{flag} {shlex.quote(pattern_text)}"
    )
    command_truncated = len(rendered_command) > 240
    command_excerpt = rendered_command[:237] + "..." if command_truncated else rendered_command
    lines = join["aggregate_lines"]
    visible_indexes = set(join["line_indexes"])
    paths, seen = [], set()
    for index in sorted(visible_indexes):
        if index >= len(lines):
            continue
        text = re.sub(r"\r?\n$", "", lines[index])
        if not text or ("tokens truncated" in text and ("…" in text or "..." in text)):
            continue
        candidate_path = _path(text) or Path(os.path.normpath(cwd / text))
        if not candidate_path.is_relative_to(scope):
            continue
        ref = _material(cwd, str(candidate_path), corpus)
        if ref is None or ref in seen:
            continue
        seen.add(ref)
        paths.append({"ref": ref, "line": None, "text": text})
    excerpts = [_passage(item["ref"], None, item["text"], corpus)
                for item in paths[:_MAX_UNRESOLVED_PATH_EXCERPTS]]
    omitted = max(0, len(paths) - len(excerpts))
    return {
        "scope": scope_ref, "command_excerpt": command_excerpt,
        "excerpts": excerpts, "omitted": omitted,
        "pattern_redacted": pattern_text != pattern,
        "scope_normalized": Path(operand).is_absolute(),
        "command_truncated": command_truncated,
    }


def _operation_skeleton(item, action, event=None):
    if event:
        refs = list(event.get("scope", []))
        refs.extend(material.get("ref") for material in event.get("materials", []))
        return {"tool": event.get("tool"), "action": action,
                "scope": list(dict.fromkeys(refs))[:_MAX_VISIBLE_REFS]}
    argv = item.get("command")
    if not isinstance(argv, list) or not argv:
        return {"action": action}
    tokens = argv
    if (isinstance(argv[0], str) and Path(argv[0]).name in _SHELLS
            and len(argv) == 3 and argv[1] in ("-c", "-lc", "-ic", "-ilc")):
        try:
            tokens, _ = _shell_argv(argv[2])
        except ValueError:
            return {"action": action}
    tools = list(dict.fromkeys(
        Path(word).name for word in tokens
        if isinstance(word, str) and Path(word).name in _TOOLS
    ))
    compound = any(word in _SHELL_OPERATORS for word in tokens)
    if compound:
        return {"tools": tools, "action": "unknown", "compound": True}
    if tools:
        return {"tool": tools[0], "action": action, "scope": []}
    return {"action": action}


def _detail(event_id, trace_line, action, reason, event=None, excerpt=None, selection=None,
            command_item=None):
    descriptions = {
        "trace_scan_incomplete": "Trace scan incomplete; verify the selected lines manually.",
        "command_not_unique": "Multiple same-key commands are covered; narrow the selected window.",
        "outer_call_not_unique": "No unique enclosing call; narrow the selected window.",
        "outer_result_not_unique": "No unique result; inspect tool-return rows in the window.",
        "outer_result_has_no_text": "No text is available to verify an excerpt.",
        "output_missing_or_too_large": "Output is absent or exceeds the comparison cap.",
        "output_has_too_many_lines": "Output exceeds the line comparison cap.",
        "output_bytes_do_not_match": "Output differs from the command record; don't quote it.",
        "no_exact_output_lines": "No exact returned lines match the command record.",
        "read_sources_not_separable": "Files were concatenated; source paths cannot be assigned.",
        "requested_passage_not_visible": "Requested line is absent; choose a returned passage.",
        "unsupported_or_compound_command": "Inspect the operation and return rows before citing.",
        "command_output_incomplete": "Output is incomplete; cite only retained lines.",
        "capture_unverified": "Select the matching capture and verify its tool return.",
    }
    detail = {"trace_line": trace_line, "reason": reason,
              "action": action, "description": descriptions.get(
                  reason, "File output could not be attributed safely; inspect the selected trace."
              )}
    if event_id:
        detail["id"] = event_id
    detail["operation"] = _operation_skeleton(command_item or {}, action, event)
    if excerpt:
        detail["excerpt"] = excerpt
    if selection:
        detail["selection"] = selection
    return detail


def _matched_capture(spec, item, join, capture_outputs):
    if not capture_outputs or join.get("state") != "visible" or join["runtime_truncated"]:
        return False
    output = "".join(join["aggregate_lines"]).replace("\r\n", "\n").rstrip("\n")
    if spec["tool"] == "campaign capture-context":
        root = capture_outputs.get((spec["context_id"], output))
    elif spec["tool"] == "collect":
        root = capture_outputs.get(("collect", spec["context_id"], output))
    else:
        envelope = portable_find_return(managed_local_output(output))
        root = capture_outputs.get((None, envelope))
        if (root and spec["context_id"]
                and spec["capture"][0] != f"knowledge/{spec['context_id']}.json"):
            return False
    cwd = _path(item.get("cwd"))
    return (root is not None and cwd is not None and spec["directory"] is not None
            and (cwd / spec["directory"]).resolve() == root)


def read_window(trace: Path, lines: tuple[int, int], corpus: Path, *, archive=False,
                selections=None, excerpts=None, capture_outputs=None, exec_returns=None,
                collect_returns=None):
    """Return window, events, full transient decisions, uncertainty and detail.

    In archive mode, selections maps a command event's trace line to
    [(corpus_relative_ref, source_line_or_None), ...]. Requested lines are
    retained alongside the default first 12 passages per event. Each selected
    line must be present in the model-facing tool return.
    When matching selected captures, exec_returns receives verified complete
    serialized command results by their model-facing return line. collect_returns
    records the matched return line for each archived Collect capture ID.
    """
    first, last = lines
    if first < 1 or last < first or not corpus.is_absolute():
        raise ValueError("expected a positive inclusive line range and absolute knowledge root")
    corpus = Path(os.path.normpath(corpus))
    selected_passages = selections or {}
    events, decisions, uncertain, unresolved_details = [], {}, [], []
    commands, seen = [], set()
    with trace.open("rb") as stream:
        meta = json.loads(stream.readline())
        from .antigravity_search import is_antigravity_row
        from .antigravity_search import read_window as read_antigravity_window

        if is_antigravity_row(meta):
            return read_antigravity_window(
                trace, lines, corpus, archive=archive, selections=selections,
                excerpts=excerpts, capture_outputs=capture_outputs,
                exec_returns=exec_returns, collect_returns=collect_returns,
            )
        if not isinstance(meta, dict) or meta.get("type") != "session_meta":
            raise ValueError("expected Codex session_meta in the first trace line")
        meta_payload = meta.get("payload", {})
        if not isinstance(meta_payload, dict):
            raise ValueError("expected Codex session metadata payload")
        session = _identifier(meta_payload.get("id"), "session ID")
        meta_cwd = _path(meta_payload.get("cwd"))
        number = 1
        while number < last:
            raw = stream.readline()
            if not raw:
                raise ValueError("round boundary exceeds the available trace")
            number += 1
            if number < first:
                continue
            row = json.loads(raw)
            payload = row.get("payload", {})
            if not isinstance(payload, dict):
                continue
            if (row.get("type") == "response_item" and payload.get("type") == "message"
                    and payload.get("role") == "assistant"
                    and payload.get("phase") in ("commentary", "final_answer")):
                content = payload.get("content", [])
                text = "".join(part.get("text", "") for part in content
                               if isinstance(part, dict) and isinstance(part.get("text"), str))
                if text:
                    # Full strings are transient quote-validation input. Callers
                    # must select a reviewed quote before serialization.
                    decisions[number] = text
            if row.get("type") != "event_msg" or payload.get("type") != "item_completed":
                continue
            item = payload.get("item", {})
            if not isinstance(item, dict) or item.get("type") != "CommandExecution":
                continue
            event_id = _identifier(item.get("id"), "command event ID")
            if event_id in seen:
                continue
            seen.add(event_id)
            event, complete, spec = _command(item, corpus)
            # A selected capture represents its own Find or Read exactly once. With
            # no selected capture the CLI return is still evidence in its own right.
            if spec and spec.get("capture") and capture_outputs and (
                    "reference", *spec["capture"]) in capture_outputs:
                spec = {**spec, "kind": "captured_search",
                        "tool": event["tool"], "action": event["action"]}
                event, complete = None, False
            commands.append((number, item, event_id, event, complete, spec))
            if event is not None:
                events.append(dict(event, trace_line=number, event_id=event_id))
            if not complete:
                uncertain.append(number)
    window = {"session": session, "lines": [first, last]}
    if archive:
        window["archive"] = True
    # Verify direct CLI delivery for local coverage too, without retaining
    # source passages in the local ledger. Historical file events stay v1.
    reviewed_commands = (commands if archive else [
        row for row in commands if row[-1] and row[-1]["kind"] in ("knowledge", "captured_search")
    ])
    to_join = commands if exec_returns is not None else reviewed_commands
    if to_join:
        joinable = [(line, item, event_id) for line, item, event_id, _, _, _ in to_join]
        joins = correlate_window(trace, joinable, meta_cwd, (first, last),
                                 exec_returns=exec_returns)
        event_by_line = {event["trace_line"]: event for event in events}
        for line, item, event_id, event, complete, spec in reviewed_commands:
            if spec and spec["kind"] == "captured_search":
                join = joins.get(event_id, {})
                if _matched_capture(spec, item, join, capture_outputs):
                    uncertain.remove(line)
                    if spec["tool"] == "collect" and collect_returns is not None:
                        collect_returns.setdefault(spec["context_id"], join["return_line"])
                elif archive:
                    unresolved_details.append(_detail(
                        f"file-{line}", line, spec.get("action", "search"), "capture_unverified",
                        {"tool": spec["tool"]},
                    ))
                continue
            if event is None:
                if not complete:
                    action, compound = _rough_action(item)
                    detail = _detail(f"file-{line}", line, action,
                                     "unsupported_or_compound_command",
                                     command_item=item)
                    if compound:
                        detail["description"] = (
                            "Compound file operation; review its call and result before citing."
                        )
                    safe_list = _safe_file_list_pipeline(
                        item, corpus, joins.get(event_id, {"state": "unknown"})
                    )
                    if safe_list:
                        detail["description"] = (
                            "Samples are filenames only; no content or match count is attributed."
                        )
                        detail["operation"] = {
                            "tools": ["rg", "rg"], "action": "file_list_filter",
                            "scope": [safe_list["scope"]], "compound": True,
                        }
                        detail["command_excerpt"] = safe_list["command_excerpt"]
                        detail["excerpt"] = safe_list["excerpts"]
                        detail["return_line"] = joins[event_id]["return_line"]
                        detail["runtime_truncated"] = joins[event_id]["runtime_truncated"]
                        if safe_list["pattern_redacted"]:
                            detail["command_redacted"] = True
                        if safe_list["scope_normalized"]:
                            detail["command_root_normalized"] = True
                        if safe_list["command_truncated"]:
                            detail["command_excerpt_truncated"] = True
                        excerpt_truncated = sum(
                            passage.get("truncated", False) for passage in safe_list["excerpts"]
                        )
                        if safe_list["omitted"] or excerpt_truncated:
                            detail["archive_omitted"] = True
                    unresolved_details.append(detail)
                continue
            public_event = event_by_line[line]
            public_id = f"file-{line}"
            if archive:
                public_event["id"] = public_id
                public_event["event_id"] = public_id
            join = joins.get(event_id, {"state": "unknown", "runtime_truncated": None,
                                        "reason": "outer_call_not_unique"})
            delivery, problem, selection_issues = _delivery(
                public_event, spec, join, corpus, line, selected_passages, excerpts or {}
            )
            if (delivery["state"] == "unknown" or not complete
                    or delivery["runtime_truncated"]):
                if line not in uncertain:
                    uncertain.append(line)
            if not archive:
                # A local record retains only observed locators and states.
                public_event["delivery"] = {
                    key: delivery[key] for key in ("state", "return_line", "runtime_truncated",
                                                   "visible_refs", "visible_resources")
                    if key in delivery
                }
                continue
            public_event["delivery"] = delivery
            for issue in selection_issues:
                unresolved_details.append(_detail(
                    public_id, line, public_event["action"], issue["reason"], public_event,
                    selection=issue.get("selection"),
                ))
            reason = None
            if not complete:
                reason = "command_output_incomplete"
            elif problem:
                reason = problem
            elif delivery["runtime_truncated"]:
                reason = "command_output_incomplete"
            elif delivery["state"] == "unknown":
                reason = join.get("reason", "output_missing_or_too_large")
            if reason:
                excerpt = delivery["passages"][0] if delivery["passages"] else None
                unresolved_details.append(_detail(
                    public_id, line, public_event["action"], reason, public_event, excerpt
                ))
    if archive:
        event_lines = {event["trace_line"] for event in events}
        for event_line, requested in selected_passages.items():
            if event_line not in event_lines and requested:
                unresolved_details.append(_detail(
                    None, event_line, "unknown", "requested_passage_not_visible"
                ))
    return window, events, decisions, sorted(uncertain), unresolved_details
