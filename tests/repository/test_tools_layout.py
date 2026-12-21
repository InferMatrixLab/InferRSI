"""Checkout-only invariants for the repository tools index and its consumers."""

import ast
import graphlib
import json
import os
import re
import shutil
import subprocess
from importlib.util import resolve_name
from pathlib import Path

import pytest
import yaml

from tools.governance.check_knowledge_model_policy import ROUTING_POLICY_INPUTS
from tools.skill_eval.compare import core as compare
from tools.skill_eval.pr import core as pr

ROOT = Path(__file__).resolve().parents[2]
INDEX = "tools/README.md"
ROW = re.compile(r"^\| \[([^]]+)]\(\1\) \| (file|module|shell|support|spec|input) "
                 r"\| [^|]+ \| (?:`([^`]+)`|—) \|$", re.M)
CROSS_DOMAIN = {
    ("tools.doc_navigation.snapshot", "tools.knowledge.git_read"),
    ("tools.knowledge.lifecycle_inputs", "tools.evidence.evidence_archives"),
    ("tools.knowledge.lifecycle_release", "tools.release.stage_release_knowledge"),
    ("tools.knowledge.lifecycle_submission", "tools.evidence.optimization_records"),
    ("tools.skill_eval.pr.core", "tools.governance.github_errors"),
}
WHITE_BOX = ("tools.run_store_reentry.check", "tests.harness.run_store_child")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8")


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def tracked(*paths):
    for entry in git("ls-files", "-sz", "--", *paths).split("\0"):
        if entry:
            meta, path = entry.split("\t")
            yield path, meta.split()[0]


def check_index(files, text):
    paths = [name for name, mode in files]
    assert all(mode == "100644" for name, mode in files)
    assert len(paths) == len({name.casefold() for name in paths})
    assert [name for name in paths if name.count("/") == 1] == [INDEX]
    rows = ROW.findall(text)
    # The registered inventory left tools, but its former basename is still part of #1402.
    inventory = "trace/inventory.json"
    link = "../" + inventory
    external = [row for row in rows if row[0] == link]
    assert external == [(link, "input", "evidence_inventory.json")]
    assert list(tracked(inventory)) == [(inventory, "100644")]
    assert (ROOT / inventory).is_file()
    owned = ["tools/" + name for name, _, _ in rows if name != link]
    assert sorted(owned) == sorted(set(paths) - {INDEX})
    previous = [old for _, _, old in rows if old]
    assert len(set(previous)) == len(previous) == 65
    for path, kind, _ in rows:
        assert path.split("/")[0] not in {"misc", "utils"}
        assert not (ROOT / "tools" / path).is_symlink()
        if kind in {"module", "file"}:
            assert path.endswith(".py") and '__name__ == "__main__"' in read("tools/" + path), path
            assert not path.endswith("/__main__.py") or kind == "module"
        if kind == "shell":
            assert path.endswith(".sh") and read("tools/" + path).startswith("#!/"), path


def test_index_matches_git():
    check_index(list(tracked("tools")), read(INDEX))


@pytest.mark.parametrize("mutation", [
    "root", "case", "symlink", "duplicate", "missing", "entry", "inventory",
])
def test_index_rejects_unowned_or_unusable_tools(mutation):
    files = list(tracked("tools"))
    text = read(INDEX)
    if mutation == "root":
        files.append(("tools/another.py", "100644"))
    elif mutation == "case":
        files.append((files[-1][0].upper(), "100644"))
    elif mutation == "symlink":
        files[-1] = (files[-1][0], "120000")
    elif mutation == "duplicate":
        text += "\n" + ROW.search(text)[0]
    elif mutation == "missing":
        files.pop()
    elif mutation == "inventory":
        text = text.replace("../trace/inventory.json", "../trace/retired.json")
    else:
        text = text.replace("| support |", "| module |")
    with pytest.raises(AssertionError):
        check_index(files, text)


def imports(source, filename, owner, modules):
    """Resolve relative package imports, from-imports and script-local fallbacks."""
    tree = ast.parse(source, filename=filename)
    package = owner.rpartition(".")[0]
    aliases = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        prefix = ""
        if isinstance(node, ast.ImportFrom):
            prefix = resolve_name("." * node.level + (node.module or ""), package)
        for alias in node.names:
            name = alias.name
            if alias.asname:
                aliases[alias.asname] = name
            target = f"{prefix}.{name}" if prefix else name
            if prefix in modules and target not in modules:
                target = prefix
            if owner.startswith("tools.") and f"{package}.{name}" in modules and not prefix:
                target = f"{package}.{name}"
            if target.split(".")[0] == "tests" and owner.startswith("tools."):
                assert (owner, prefix or name) == WHITE_BOX, (filename, target)
            if target.split(".")[0] != "tools":
                continue
            assert owner.startswith("tools."), (filename, target)
            assert target in modules and not target.endswith(".__main__"), (owner, target)
            if target.split(".")[1] != owner.split(".")[1]:
                assert (owner, target) in CROSS_DOMAIN, (owner, target)
            yield target

    # Runtime has other loaders for external tasks. Reject direct or aliased
    # references to checkout tools, including Path joins and split literals.
    loaders = {"__import__", "import_module", "spec_from_file_location", "SourceFileLoader",
               "run_path", "run_module"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = getattr(fn, "id", getattr(fn, "attr", ""))
        if aliases.get(name, name) in loaders:
            literals = (v.value for v in ast.walk(node) if isinstance(v, ast.Constant)
                        and isinstance(v.value, str))
            assert not owner.startswith("tools.") and not any(
                re.search(r"\btools(?:[/\\.]+|$)", value) for value in literals
            ), (filename, node.lineno)


def graph(sources):
    modules = {path[:-3].replace("/", "."): path for path in sources}
    edges = {name: set(imports(sources[path], path, name, modules))
             for name, path in modules.items()}
    tuple(graphlib.TopologicalSorter(edges).static_order())
    return edges


def closure(edges, entry):
    pending = [entry]
    seen = set()
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending.extend(edges[name])
    return {name.replace(".", "/") + ".py" for name in seen}


def test_tool_dependency_boundaries_and_frozen_closure():
    sources = {name: read(name) for name, _ in tracked("tools") if name.endswith(".py")}
    edges = graph(sources)
    for path, _ in tracked("src"):
        if path.endswith(".py"):
            assert not list(imports(read(path), path, path[:-3].replace("/", "."), edges))
    comparison = closure(edges, "tools.skill_eval.compare.__main__")
    assert comparison <= set(compare.CONTROLLERS)
    assert (closure(edges, "tools.skill_eval.pr.__main__") | set(compare.CONTROLLERS)
            | {pr.CASES, pr.AUTO_CONFIG}) <= set(pr.CONTROLLERS)


@pytest.mark.parametrize("statement", [
    "from tools.fake import helper", "import tools.fake.helper as h",
    "from importlib import import_module as load\nload('tools.fake.helper')",
    "import runpy\nrunpy.run_path(root / 'tools' / 'fake' / 'helper.py')",
])
def test_runtime_cannot_load_tools(statement):
    with pytest.raises(AssertionError):
        list(imports(statement, "app.py", "inferrsi.app", {"tools.fake.helper"}))


def test_forbidden_imports_and_cycles():
    sources = {"tools/a/first.py": "from . import second",
               "tools/a/second.py": "from tools.a.first import value"}
    with pytest.raises(graphlib.CycleError):
        graph(sources)
    for bad in ("import tests.helper", "from tools.a.missing import fn",
                "import tools.b.command", "__import__(variable)"):
        with pytest.raises(AssertionError):
            graph({"tools/a/first.py": bad, "tools/b/command.py": ""})


WORKFLOWS = ".github/workflows/"
POLICY = ".github/knowledge-model-policy.json"
POLICY_SCRIPT = "tools/governance/run_knowledge_model_policy.sh"
CHECKER = "tools/governance/check_knowledge_model_policy.py"
ERRORS = "tools/governance/github_errors.py"
POLICY_INPUTS = {POLICY, POLICY_SCRIPT, CHECKER, ERRORS, "docs/knowledge-model-policy.md",
                 WORKFLOWS + "knowledge-model-policy.yml"}
SKILL_PATHS = {
    "src/inferrsi/knowledge/data/skill_library/**",
    "tests/fixtures/skill-comparison/**", WORKFLOWS + "skill-eval-pr.yml", ERRORS,
    *(f"tools/skill_eval/{area}/**" for area in ("pr", "compare", "historical", "cloud")),
}


def workflow(name):
    return yaml.safe_load(read(WORKFLOWS + name + ".yml"))


def check_routing(fixed, declared, paths):
    assert POLICY_INPUTS <= set(fixed)
    assert POLICY_INPUTS <= set(declared)
    assert set(paths) == SKILL_PATHS


def test_both_trusted_input_lists_and_every_trigger_are_required():
    fixed = ROUTING_POLICY_INPUTS
    declared = set(json.loads(read(POLICY))["policy_paths"])
    paths = set(workflow("skill-eval-pr")[True]["pull_request_target"]["paths"])
    check_routing(fixed, declared, paths)
    for path in POLICY_INPUTS:
        with pytest.raises(AssertionError):
            check_routing(fixed - {path}, declared, paths)
        with pytest.raises(AssertionError):
            check_routing(fixed, declared - {path}, paths)
    for path in SKILL_PATHS:
        with pytest.raises(AssertionError):
            check_routing(fixed, declared, paths - {path})
    assert not {"paths", "paths-ignore"} & workflow("ci-ready")[True]["pull_request"].keys()


def test_privileged_jobs_only_run_trusted_revisions():
    for name, ref in (("knowledge-model-policy", "main"),
                      ("skill-eval-pr", "${{ github.workflow_sha }}")):
        checkouts = [step["with"]["ref"] for job in workflow(name)["jobs"].values()
                     for step in job["steps"]
                     if step.get("uses", "").startswith("actions/checkout@")]
        assert checkouts and set(checkouts) == {ref}
    runner = read(POLICY_SCRIPT)
    assert runner.index("git checkout --quiet origin/main") < runner.index("python " + CHECKER)
    assert runner.count("python " + CHECKER) == 2


def check_commands(text, files):
    # Include unquoted Shell, quoted copy sources, PowerShell and module invocations.
    for path in re.findall(r"tools/[\w./${}*-]+", text):
        if path.endswith("/**"):
            assert any(name.startswith(path[:-2]) for name in files), path
        elif "${host}" in path:
            for host in ("codex", "workswarm", "dsh", "antigravity"):
                assert path.replace("${host}", host) in files, path
        else:
            assert path in files, path
    for module in re.findall(r"-m\s+(tools\.[\w.]+)", text):
        stem = module.replace(".", "/")
        assert {stem + ".py", stem + "/__main__.py"} & files, module


def test_workflows_and_shell_resolve_real_tools():
    files = {name for name, _ in tracked("tools")}
    for path, _ in tracked(WORKFLOWS, POLICY_SCRIPT):
        check_commands(read(path), files)
    release = read(WORKFLOWS + "release.yml")
    assert 'cp tests/repository/check_installed.py tools/release/check_release.py ' in release
    assert '$RELEASE_SOURCE/tools/plugins/build_${host}_plugin.py' in release
    for name, entry in (("pr", "pr"), ("qualify", "cloud.qualify"),
                        ("cloud-replay", "cloud.replay"), ("historical", "historical.job")):
        text = read(WORKFLOWS + "skill-eval-" + name + ".yml")
        assert "-m tools.skill_eval." + entry + " " in text


@pytest.mark.parametrize("bad", [
    'cp "$SOURCE/tools/release/gone.py" .', "bash tools/governance/gone.sh",
    "python -m tools.skill_eval.missing", 'python "tools/plugins/old_${host}_plugin.py"',
])
def test_unresolved_workflow_commands_fail(bad):
    with pytest.raises(AssertionError):
        check_commands(bad, set())


@pytest.mark.parametrize(("runner", "trusted", "expected"), [
    ("old", "old", 0), ("new", "new", 0), ("old", "new", 1), ("new", "old", 1),
])
def test_policy_runner_across_main_cutover(tmp_path, runner, trusted, expected):
    """A job racing a main change must retry/fail closed, never use stale code."""
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Bash required for the trusted runner")
    old = "tools/" + Path(CHECKER).name
    source = tmp_path / "source"
    job = tmp_path / "job"
    source.mkdir()

    def fixture_git(cwd, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
             "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", *args], cwd=cwd,
        ).decode().strip()

    fixture_git(source, "init", "-q", "-b", "main")
    checker = source / (old if trusted == "old" else CHECKER)
    checker.parent.mkdir(parents=True)
    checker.write_text(
        "import pathlib, sys\n"
        "pathlib.Path('seen').write_text(sys.argv[sys.argv.index('--policy-sha') + 1])\n",
        encoding="utf-8",
    )
    fixture_git(source, "add", ".")
    fixture_git(source, "commit", "-qm", "trusted")
    sha = fixture_git(source, "rev-parse", "HEAD")
    fixture_git(tmp_path, "clone", "-q", "source", "job")
    for rel in (CHECKER, old):
        path = job / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("from pathlib import Path\nPath('stale').touch()\n", encoding="utf-8")
    fixture_git(job, "add", ".")
    fixture_git(job, "commit", "-qm", "stale checkout")
    script = read(POLICY_SCRIPT)
    (job / "runner.sh").write_bytes(
        (script if runner == "new" else script.replace(CHECKER, old)).encode()
    )
    run = subprocess.run(
        [bash, "runner.sh", "--dry-run"], cwd=job, capture_output=True,
        env={**os.environ, "RUNNER_TEMP": ".", "GITHUB_EVENT_NAME": "pull_request_target"},
    )
    assert run.returncode == expected, run.stderr
    assert fixture_git(job, "rev-parse", "HEAD") == sha
    assert not (job / "stale").exists()
    if expected == 0:
        assert (job / "seen").read_text() == sha
    else:
        assert not (job / "seen").exists()
        assert b"incomplete after 3 attempts" in run.stderr
