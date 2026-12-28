import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from stream_pool_cpu import host_kv as kv
from stream_pool_cpu import prepare_kv, task

from inferrsi.harness.manager.stream_pool import admission
from tests.fixtures.service_reuse import begin, settings, submit
from tests.fixtures.service_reuse import campaign as campaign
from tests.fixtures.stream_pool.host_boundary import reset_count

INPUTS = os.environ.get("INFERRSI_KV_CPU_INPUTS")
CUSTOM_MODULES = (
    "vllm/v1/core/sched/scheduler.py",
    "vllm/v1/core/kv_cache_manager.py",
    "vllm/v1/core/kv_cache_coordinator.py",
)


def edit(project, file, before, after):
    target = project / "kv_cache" / (file + ".py")
    text = target.read_text()
    assert text.count(before) == 1
    target.write_text(text.replace(before, after))


def optimize(project):
    edit(project, "scheduler", "    def schedule(",
         "    def _eligible_count(self, running: int, waiting: int) -> int:\n"
         "        return running + waiting\n\n    def schedule(")
    edit(project, "scheduler", "num_eligible_reqs = num_running + num_waiting",
         "num_eligible_reqs = self._eligible_count(num_running, num_waiting)")
    edit(project, "scheduler", "        blocks, num_local, shared_prefix_boundary = (\n"
         "            self.kv_cache_manager.get_computed_blocks(request)",
         "        cache = self.kv_cache_manager\n"
         "        blocks, num_local, shared_prefix_boundary = (\n"
         "            cache.get_computed_blocks(request)")
    edit(project, "kv_cache_manager",
         "return self.enable_caching and not request.skip_reading_prefix_cache",
         "return not request.skip_reading_prefix_cache and self.enable_caching")
    edit(project, "single_type_kv_cache_manager", "return cow_blocks + new_blocks",
         "cow_blocks.extend(new_blocks)\n            return cow_blocks")
    edit(project, "block_pool",
         "ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)",
         "queue = self.free_block_queue\n        ret = queue.popleft_n(num_blocks)")
    edit(project, "kv_cache_utils", "if n == 0:", "if not n:")


def inject(project, fault):
    manager = "single_type_kv_cache_manager"
    if fault == "resume_mapping":
        cursor = "req.num_output_tokens + req.num_output_placeholders"
        edit(project, "scheduler", cursor, "0 if idx >= num_running_reqs else " + cursor)
    elif fault == "missing_resume":
        loop = "for idx, req in enumerate(itertools.chain(running_reqs, resumed_reqs)):"
        edit(project, "scheduler", loop, loop + "\n            if idx >= num_running_reqs:\n"
             "                continue")
    elif fault == "batch_budget":
        build = "        scheduler_output = SchedulerOutput("
        edit(project, "scheduler", build, "        total_num_scheduled_tokens += 1\n" + build)
    elif fault == "runner_mapping":
        progress = "num_computed_tokens.append(req.num_computed_tokens)"
        edit(project, "scheduler", progress,
             "num_computed_tokens.append(req.num_computed_tokens + 1)")
    elif fault == "stale_cache":
        evict = "                self._maybe_evict_cached_block(block)"
        edit(project, "block_pool", evict, "                if num_blocks != 1:\n    " + evict)
    elif fault in {"double_release", "free_queue_leak"}:
        tail = "        self.fake_free_list_tail.prev_free_block = last_block\n\n"
        if fault == "double_release":
            edit(project, "kv_cache_utils", tail,
                 tail + "        last_block.next_free_block = last_block\n")
        else:
            connect = "        last_block.next_free_block = self.fake_free_list_tail"
            edit(project, "kv_cache_utils", connect,
                 "        last_block = last_block.prev_free_block\n" + connect)
    elif fault == "active_block_reclaimed":
        pop = "        self._partial_hit_reqs.pop(request_id, None)\n        return req_blocks"
        edit(project, manager, pop,
             '        if request_id == "A" and self.req_to_blocks.get("B"):\n'
             '            req_blocks = [self.req_to_blocks["B"][0]] + req_blocks\n' + pop)
    elif fault in {"block_alias", "shared_prefix_write"}:
        wrong = 'self.req_to_blocks["A"][1]' if fault == "block_alias" else "req_blocks[0]"
        site = "\n            req_blocks.extend(new_blocks)\n"
        edit(project, manager, site, site + '            if request_id == "B":\n'
             '                req_blocks[-1] = ' + wrong + "\n")


@pytest.fixture
def trees(tmp_path):
    source, project = tmp_path / "original", tmp_path / "project"
    overlay = project / "kv_cache"
    overlay.mkdir(parents=True)
    for path in kv.SCOPE:
        owner = Path(path).stem.title().replace("_", "")
        text = f"class {owner}:\n    def allocate(self, blocks):\n        return blocks\n"
        if owner == "Scheduler":
            text = ("from vllm.v1.core.kv_cache_manager import KvCacheManager\n"
                    "class Scheduler:\n"
                    "    def __init__(self):\n        self.manager = KvCacheManager()\n"
                    "    def schedule(self, blocks):\n        return blocks\n"
                    "    def runner(self, req):\n        return req.all_token_ids.copy()\n")
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        shutil.copyfile(target, overlay / target.name)
    return source, project


def test_unchanged_modules_are_extracted_once(trees, monkeypatch):
    source, project = trees
    extracted = []
    extract = kv.kv_scope._host_functions

    def observe(module, original=None):
        extracted.append(module)
        return extract(module, original)

    monkeypatch.setattr(kv.kv_scope, "_host_functions", observe)
    edit(project, "block_pool", "return blocks", "return list(blocks)")
    targets = {}
    monkeypatch.setattr(kv, "compile", lambda *_a, **_k: pytest.fail("recompiled"), raising=False)
    assert len(kv.admit(source, project, targets=targets)) == 1
    assert targets == {"vllm/v1/core/block_pool.py": [3]}
    assert len(extracted) == len(kv.SCOPE) + 1


def test_multi_admission_freezes_all_changed_bytes(trees):
    source, project = trees
    assert not kv.admit(source, project)
    for filename in ("kv_cache_manager", "block_pool"):
        edit(project, filename, "return blocks", "return list(blocks)")
    changed = kv.admit(source, project)
    assert set(changed) == {"vllm/v1/core/block_pool.py", "vllm/v1/core/kv_cache_manager.py"}
    edit(project, "block_pool", "list(blocks)", "blocks")
    assert all(b"list(blocks)" in data for data in changed.values())
    assert all(b"list(blocks)" not in (source / name).read_bytes() for name in changed)


def test_plan_selects_host_modules_from_the_archive(trees, tmp_path, monkeypatch):
    source, _ = trees
    extra = "vllm/v1/core/kv_cache_coordinator.py"
    (source / extra).write_text("def merge(blocks):\n    return blocks\n")
    archive = tmp_path / "vllm.tar.gz"
    with tarfile.open(archive, "w:gz") as files:
        for path in set(kv.SCOPE) | set(task.load(task.HERE / "profile.json")["sources"]) | {extra}:
            data = (source / path).read_bytes() if (source / path).exists() else b""
            item = tarfile.TarInfo("vllm-example/" + path)
            item.size = len(data)
            files.addfile(item, io.BytesIO(data))
    root = tmp_path / "prepared"
    modules = CUSTOM_MODULES
    prepare_kv.prepare(root, archive, "example", multi=True, host_modules=modules)
    monkeypatch.setattr(task, "HERE", root / "protocol")
    profile = task.load(task.HERE / "profile.json")
    assert profile["host_modules"] == sorted(modules)
    project = root / "project"
    edit(project, "kv_cache_coordinator", "return blocks",
         "return _copy(blocks)\n\ndef _copy(blocks):\n    return list(blocks)")
    edit(project, "scheduler", "return blocks",
         "pool = self.manager\n        return pool._take(blocks)")
    edit(project, "kv_cache_manager", "return blocks",
         "return blocks\n\n    def _take(self, blocks):\n        return tuple(blocks)")
    assert set(kv.admit(source, project, profile["host_modules"])) == set(modules)
    edit(project, "kv_cache_manager", "tuple(blocks)", "blocks.cuda()")
    with pytest.raises(admission.MissingEvidence):
        kv.admit(source, project, profile["host_modules"])


@pytest.mark.parametrize("module", [
    "/tmp/scheduler.py", "vllm/v1/core/../worker.py", "vllm/v1/core/__init__.py",
    "vllm/v1/worker/model.py", "vllm/v1/core/missing.py", "vllm/v1/core/sched/scheduler.py",
])
def test_invalid_or_ambiguous_frozen_module(trees, module):
    source, _ = trees
    with pytest.raises(admission.MissingEvidence):
        kv.host_modules(source, [*kv.SCOPE, module])


@pytest.mark.parametrize("bad", [
    "extra", "missing", "link", "hardlink", "import torch", "blocks[0].free_blocks(blocks)",
    "self.kv_cache_manager.allocate_slots(blocks)", "itertools()",
    "sorted(blocks, key=self.connector)", "sorted(blocks, **{'key': self.connector})",
    "req = self.connector\n        req.all_token_ids.copy()", "len = blocks[0]\n        len()",
    "self.manager.missing(blocks)", "self.manager = blocks", "self.__dict__",
    "manager = self.manager\n        manager = blocks[0]\n        manager.allocate(blocks)",
    "self.manager.allocate(blocks.cuda())", "self.manager.allocate(blocks, **blocks[0])",
    "[len() for len in blocks]", "manager = self.manager\n        manager.__class__()",
])
def test_mixed_or_unverified_edit_stops_before_replay(trees, tmp_path, monkeypatch, bad):
    source, project = trees
    edit(project, "kv_cache_manager", "return blocks", "return list(blocks)")
    path = project / "kv_cache/scheduler.py"
    if bad == "extra":
        (project / "kernel.cu").touch()
    elif bad in {"link", "hardlink", "missing"}:
        path.unlink()
        original = source / "vllm/v1/core/sched/scheduler.py"
        if bad == "link":
            path.symlink_to(original)
        elif bad == "hardlink":
            path.hardlink_to(original)
    else:
        edit(project, "scheduler", "return blocks", bad + "\n        return blocks")
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


def assert_stops_before_replay(source, project, tmp_path, monkeypatch, *, reason=None):
    load = task.load
    monkeypatch.setattr(task, "load", lambda *args: load(*args) | {"host_modules": kv.SCOPE})
    monkeypatch.setattr(task, "unpack", lambda _, dest, __: shutil.copytree(source, dest))
    monkeypatch.setattr(kv.replay, "inventory", lambda *_: pytest.fail("unexpected worker setup"))
    monkeypatch.setattr(kv.host, "verify_isolation", lambda *_: pytest.fail("unexpected probe"))
    monkeypatch.setattr(kv.host, "replay", lambda *_a, **_k: pytest.fail("unexpected replay"))
    result = tmp_path / "result.json"
    assert kv.precheck(project, tmp_path, result, continue_on_coverage=True) == 2
    raw = json.loads((tmp_path / "kv-observations.json").read_bytes())
    assert (raw["S2"], raw["dispatch"]) == ("INCONCLUSIVE", "stop")
    assert "S0" not in raw and not result.exists()
    if reason is not None:
        assert raw["reason"] == reason


@pytest.mark.parametrize("before,after", [
    ("b or a", "a or b"), ("a and b", "b and a"),
    ("self.b or self.a", "self.a or self.b"), ("self.a and self.b", "self.b and self.a"),
])
def test_boolean_operands_can_select_different_mutable_objects(
    trees, tmp_path, monkeypatch, before, after,
):
    source, project = trees
    path = source / kv.SCOPE[0]
    reference = f"""class Scheduler:
    def schedule(self):
        a = self.a = [0]
        b = self.b = [0]
        alias = self.pick(a, b)
        alias[0] = 1
        if a[0]:
            self.connector.reset_cache()

    def pick(self, a, b) -> bool:
        return {before}
"""
    if not before.startswith("self."):
        reference = reference.replace("self.a = ", "").replace("self.b = ", "")
        reference = reference.replace(" -> bool:", ":")
    candidate = reference.replace(before, after)
    assert (reset_count(reference), reset_count(candidate)) == (0, 1)
    path.write_text(reference)
    (project / "kv_cache" / path.name).write_text(candidate)
    assert_stops_before_replay(source, project, tmp_path, monkeypatch,
                               reason="unverified host call guard")


def test_negated_plain_flags_allow_reordering_but_not_changed_truth(trees, tmp_path, monkeypatch):
    source, project = trees
    path = source / kv.SCOPE[0]
    reference = """class Scheduler:
    def __init__(self, enabled: bool, skipped: bool):
        self.enabled = enabled
        self.skipped = skipped

    def schedule(self):
        if not self.pick():
            self.connector.reset_cache()

    def pick(self) -> bool:
        return self.enabled and not self.skipped
"""
    path.write_text(reference)
    target = project / "kv_cache" / path.name
    target.write_text(reference.replace("self.enabled and not self.skipped",
                                        "not self.skipped and self.enabled"))
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]
    edit(project, "scheduler", "not self.skipped and", "not self.skipped or")
    assert_stops_before_replay(source, project, tmp_path, monkeypatch,
                               reason="unverified host call guard")


@pytest.mark.parametrize("params,body", [
    ("self", "if self.rows:\n            return self.rows\n        return []"),
    ("self, *args", "return self.rows"),
    ("self", "return self.nested()"),
    ("self, n=1", "return self.rows if n == 0 else self.pick(n - 1)"),
])
@pytest.mark.parametrize("write", ["alias[0] = 1", "alias[:] = [1]"])
def test_uncertain_receiver_alias_stops_before_replay(
    trees, tmp_path, monkeypatch, params, body, write,
):
    source, project = trees
    path = source / kv.SCOPE[0]
    reference = f"""class Scheduler:
    def schedule(self):
        self.rows = [0]
        alias = self.pick()
        if self.rows[0]:
            self.connector.reset_cache()

    def pick({params}):
        {body}

    def nested(self):
        if self.rows:
            return self.rows
        return []
"""
    path.write_text(reference)
    candidate = reference.replace("alias = self.pick()", f"alias = self.pick()\n        {write}")
    copied = candidate.replace("alias = self.pick()", "alias = list(self.pick())")
    assert [reset_count(src) for src in (reference, copied, candidate)] == [0, 0, 1]
    target = project / "kv_cache" / path.name
    target.write_text(copied)
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]
    target.write_text(candidate)
    assert_stops_before_replay(source, project, tmp_path, monkeypatch,
                               reason="unverified host call guard")


@pytest.mark.parametrize("field", ["self.rows[0]", "self.active"])
def test_uncertain_helper_may_write_its_receiver(trees, tmp_path, monkeypatch, field):
    source, project = trees
    path = source / kv.SCOPE[0]
    reference = f"""class Scheduler:
    def schedule(self):
        self.rows = [0]
        self.active = 0
        self.prepare()
        if {field}:
            self.connector.reset_cache()

    def prepare(self):
        if self.rows:
            {field} = 0
"""
    candidate = reference.replace(f"            {field} = 0", f"            {field} = 1")
    assert (reset_count(reference), reset_count(candidate)) == (0, 1)
    path.write_text(reference)
    (project / "kv_cache" / path.name).write_text(candidate)
    assert_stops_before_replay(source, project, tmp_path, monkeypatch,
                               reason="unverified host call guard")


@pytest.mark.parametrize("call", [
    "external(rows)", "self.external.keep(rows)", "self.external.keep(items=rows)",
    "self.external.keep([], rows)", "self.external.keep(rows).copy()",
])
@pytest.mark.parametrize("initial,write,guard", [
    ("[]", "alias += [1]", "rows"),
    ("[0]", "alias[0] = 1", "rows[0]"),
    ("[0]", "alias[:] = [1]", "rows[0]"),
])
def test_unresolved_inherited_result_may_alias_an_input(
    trees, tmp_path, monkeypatch, call, initial, write, guard,
):
    source, project = trees
    path = source / kv.SCOPE[0]
    body = (f"rows = {initial}\n        alias = {call}\n"
            f"        if {guard}:\n            self.external.send(rows)")
    path.write_text(path.read_text().replace("return blocks", body))
    shutil.copyfile(path, project / "kv_cache" / path.name)
    edit(project, "scheduler", f"alias = {call}", f"alias = list({call})\n        {write}")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]
    edit(project, "scheduler", f"list({call})", call)
    assert_stops_before_replay(source, project, tmp_path, monkeypatch,
                               reason="unverified host call guard")


def test_opaque_result_does_not_link_independent_arguments(trees):
    source, project = trees
    path = source / kv.SCOPE[0]
    body = ("rows = []\n        other = []\n        alias = external(other, rows)\n"
            "        if rows:\n            self.external.send(rows)")
    path.write_text(path.read_text().replace("return blocks", body))
    shutil.copyfile(path, project / "kv_cache" / path.name)
    edit(project, "scheduler", "if rows:", "other += [1]\n        if rows:")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]


@pytest.mark.parametrize("write", ["items[:] = [1]", "items += [1]"])
def test_changed_helper_write_depends_on_argument_identity(trees, tmp_path, monkeypatch, write):
    source, project = trees
    path = source / kv.SCOPE[0]
    body = ("rows = []\n        self.populate(rows)\n"
            "        if rows:\n            self.external.send(rows)")
    path.write_text(path.read_text().replace("return blocks", body)
                    + "    def populate(self, items):\n        pass\n")
    shutil.copyfile(path, project / "kv_cache" / path.name)
    edit(project, "scheduler", "pass", write)
    assert_stops_before_replay(source, project, tmp_path, monkeypatch,
                               reason="unverified host call guard")
    for file in (path, project / "kv_cache" / path.name):
        file.write_text(file.read_text().replace("populate(rows)", "populate(list(rows))"))
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]


@pytest.mark.parametrize("edit_body", [
    "alias = self._keep(rows)\nalias.append(1)",
    "alias = self._indirect(rows)\nalias[:] = [1]",
    "alias = self._keep(rows)\nlist.append(alias, 1)",
    "box = [self._keep(rows)]\nbox[0].append(1)",
    "self._mutate(rows)",
    "alias = self.manager.allocate(rows)\nalias[:] = [1]",
    "alias = (lambda x: x)(rows)\nalias.append(1)",
])
def test_inherited_external_call_stays_unreachable_before_replay(
    trees, tmp_path, monkeypatch, edit_body,
):
    source, project = trees
    path = source / kv.SCOPE[0]
    body = "rows = []\n        if rows:\n            self.external.send(rows)"
    helpers = ("    def _keep(self, items):\n        return items\n"
               "    def _indirect(self, items):\n        return self._keep(items)\n"
               "    def _mutate(self, items):\n        items[:] = [1]\n")
    path.write_text(path.read_text().replace("return blocks", body) + helpers)
    shutil.copyfile(path, project / "kv_cache" / path.name)
    edit(project, "scheduler", "if rows:", edit_body.replace("\n", "\n        ")
         + "\n        if rows:")
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


@pytest.mark.parametrize("module", ["scheduler", "kv_cache_manager"])
def test_only_callee_changed_can_expose_an_unchanged_call(trees, tmp_path, monkeypatch, module):
    source, project = trees
    path = source / kv.SCOPE[0]
    peer = "self" if module == "scheduler" else "self.manager"
    body = (f"rows = []\n        alias = {peer}.select(rows)\n        alias[:] = [1]\n"
            "        if rows:\n            self.external.send(rows)")
    path.write_text(path.read_text().replace("return blocks", body))
    target = source / next(name for name in kv.SCOPE if Path(name).stem == module)
    target.write_text(target.read_text()
                      + "    def select(self, items):\n        return items[:]\n")
    for file in {path, target}:
        shutil.copyfile(file, project / "kv_cache" / file.name)
    edit(project, module, "return items[:]", "return items")
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


def test_forwarded_predicate_keeps_its_underlying_dependency(trees, tmp_path, monkeypatch):
    source, project = trees
    path = source / kv.SCOPE[0]
    body = "if self.enabled(blocks):\n            self.external.send(blocks)"
    path.write_text(path.read_text().replace("return blocks", body)
                    + "    def enabled(self, blocks):\n"
                    + "        return self.manager.allocate(blocks)\n")
    shutil.copyfile(path, project / "kv_cache" / path.name)
    edit(project, "scheduler", "self.manager.allocate(blocks)", "self.manager.forward(blocks)")
    edit(project, "kv_cache_manager", "    def allocate(",
         "    def forward(self, blocks):\n        return self.allocate(blocks)\n\n"
         "    def allocate(")
    assert set(kv.admit(source, project)) == set(kv.SCOPE[:2])
    edit(project, "kv_cache_manager", "return blocks", "return True")
    assert_stops_before_replay(source, project, tmp_path, monkeypatch,
                               reason="unverified host call guard")


@pytest.mark.parametrize("guard", ["self.enabled()", "ready"])
def test_changed_predicate_cannot_enable_an_inherited_call(trees, tmp_path, monkeypatch, guard):
    source, project = trees
    path = source / kv.SCOPE[0]
    body = ("ready = self.enabled()\n        " if guard == "ready" else "")
    body += f"if {guard}:\n            self.external.send(blocks)"
    path.write_text(path.read_text().replace("return blocks", body)
                    + "    def enabled(self):\n        flag = False\n        return flag\n")
    shutil.copyfile(path, project / "kv_cache" / path.name)
    edit(project, "scheduler", "flag = False", "flag = True")
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


@pytest.mark.parametrize("guard", ["self.enabled()", "ready"])
@pytest.mark.parametrize("module", ["scheduler", "kv_cache_manager"])
@pytest.mark.parametrize("leaf", [
    "return False", "if False:\n            return True\n        return False",
])
def test_changed_predicate_propagates_through_unchanged_wrappers(
    trees, tmp_path, monkeypatch, guard, module, leaf,
):
    source, project = trees
    path = source / kv.SCOPE[0]
    peer = "self" if module == "scheduler" else "self.manager"
    body = ("ready = self.enabled()\n        " if guard == "ready" else "")
    body += f"if {guard}:\n            self.external.send(blocks)"
    path.write_text(path.read_text().replace("return blocks", body)
                    + "    def enabled(self):\n        return self.wrapper()\n"
                    + f"    def wrapper(self):\n        return {peer}.predicate()\n")
    target = source / next(name for name in kv.SCOPE if Path(name).stem == module)
    target.write_text(target.read_text() + f"    def predicate(self):\n        {leaf}\n")
    for file in {path, target}:
        shutil.copyfile(file, project / "kv_cache" / file.name)
    edit(project, "scheduler", "if " + guard, "unused = 0\n        if " + guard)
    assert kv.admit(source, project)
    edit(project, module, leaf, leaf.replace("False", "True", 1))
    assert_stops_before_replay(source, project, tmp_path, monkeypatch,
                               reason="unverified host call guard")


@pytest.mark.parametrize("before,after", [
    ("return False", "return True"),
    ("if rows:\n        return True\n    return False",
     "if not rows:\n        return True\n    return False"),
])
def test_existing_module_predicate_is_checked_before_dispatch(
    trees, tmp_path, monkeypatch, before, after,
):
    source, project = trees
    path = source / kv.SCOPE[0]
    body = "rows = []\n        if enabled(rows):\n            self.external.send(rows)"
    path.write_text(path.read_text().replace("return blocks", body)
                    + f"\ndef enabled(rows):\n    {before}\n")
    shutil.copyfile(path, project / "kv_cache" / path.name)
    edit(project, "scheduler", before, after)
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


@pytest.mark.parametrize("addition", [
    "@staticmethod\n    def _extra():\n        return 1",
    "def _extra(self, data=load()):\n        return data",
    "def _extra(self, data):\n        return data[0]()",
    "def _extra(self, data):\n        return self.manager.cuda(data)",
    "def _extra(self, data):\n        return getattr(self, data)",
    "def _extra(self, data):\n        return data.__class__",
    "def _extra(self, data):\n        return self.connector",
    "def __getattr__(self, data):\n        return data",
])
def test_unverified_helpers_stop_even_if_not_yet_called(trees, addition):
    source, project = trees
    edit(project, "scheduler", "return blocks", "return blocks\n\n    " + addition)
    with pytest.raises(admission.MissingEvidence):
        kv.admit(source, project)


def test_runner_receiver_cannot_be_rebound(trees):
    source, project = trees
    edit(project, "scheduler", "return req.all_token_ids.copy()",
         "req = self.connector\n        return req.all_token_ids.copy()")
    with pytest.raises(admission.MissingEvidence, match="receiver bindings"):
        kv.admit(source, project)


@pytest.mark.parametrize("binding", ["current = req", "owner = req\n        current = owner"])
def test_inherited_call_requires_the_same_receiver_source(trees, binding):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    runner = "return req.all_token_ids.copy()"
    original = binding + "\n        return current.all_token_ids.copy()"
    scheduler.write_text(scheduler.read_text().replace(runner, original))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", binding, binding.replace("= req", "= self.connector"))
    with pytest.raises(admission.MissingEvidence, match="receiver bindings"):
        kv.admit(source, project)


@pytest.fixture(params=["constructed", "injected"])
def host_peers(trees, request):
    source, project = trees
    if request.param == "injected":
        scheduler = source / kv.SCOPE[0]
        scheduler.write_text(scheduler.read_text().replace(
            "__init__(self):\n        self.manager = KvCacheManager()",
            "__init__(self, manager: KvCacheManager):\n        self.manager = manager",
        ))
        shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    return trees


@pytest.mark.parametrize("call", [
    "self.reset()", "self.forward()", "self.manager.release()", "self.manager.forward()",
    "manager = self.manager\n        manager.release()", "self._helper()",
])
def test_new_calls_cannot_inherit_unverified_effects(host_peers, call):
    source, project = host_peers
    for name, methods in {
        "scheduler": ("    def reset(self):\n        self.connector.reset_cache()\n"
                      "    def forward(self):\n        self.reset()\n"),
        "kv_cache_manager": ("    def release(self):\n        self.connector.reset_cache()\n"
                             "    def forward(self):\n        self.release()\n"),
    }.items():
        path = source / next(p for p in kv.SCOPE if Path(p).stem == name)
        path.write_text(path.read_text() + methods)
        shutil.copyfile(path, project / "kv_cache" / path.name)
    edit(project, "scheduler", "return blocks", call + "\n        return blocks")
    if call == "self._helper()":
        edit(project, "scheduler", "    def runner(",
             "    def _helper(self):\n        return self.reset()\n    def runner(")
    with pytest.raises(admission.MissingEvidence):
        kv.admit(source, project)


def test_new_call_to_a_verified_host_leaf(host_peers):
    source, project = host_peers
    edit(project, "scheduler", "return blocks", "return self.manager.allocate(blocks)")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]


@pytest.mark.parametrize("replacement", [
    "", "enabled = True\n        if not enabled:\n            return\n        ",
    "if not enabled:\n            pass\n        ",
])
def test_existing_call_cannot_lose_an_early_exit(trees, replacement):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    guard = "if not enabled:\n            return\n        "
    scheduler.write_text(scheduler.read_text() + (
        f"    def reset(self, enabled):\n        {guard}self.connector.reset_cache()\n"
    ))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", guard, replacement)
    with pytest.raises(admission.MissingEvidence):
        kv.admit(source, project)


@pytest.mark.parametrize("reverse", [False, True])
def test_conditional_return_and_complementary_branch(trees, reverse):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    branch = "if blocks:\n            self.connector.reset_cache()"
    early = "if not blocks:\n            return\n        self.connector.reset_cache()"
    before, after = (early, branch) if reverse else (branch, early)
    scheduler.write_text(scheduler.read_text().replace("return blocks", before))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", before, after)
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]
    edit(project, "scheduler", after, after.replace("blocks", "not blocks"))
    with pytest.raises(admission.MissingEvidence):
        kv.admit(source, project)


def test_local_operations_do_not_require_path_equivalence(trees, monkeypatch):
    source, project = trees
    edit(project, "scheduler", "return blocks",
         "items = list(blocks)\n        if items:\n            items.reverse()\n"
         "        return items")
    monkeypatch.setattr(kv.kv_scope.host_effects, "verify_guards",
                        lambda *_: pytest.fail("nonlocal call"))
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]


@pytest.mark.parametrize("body,before,after", [
    ("if blocks:\n    if blocks[0]:\n        return\nCALL", "return", "pass"),
    ("if not blocks:\n    pass\nelif blocks[0]:\n    return\nCALL", "return", "pass"),
    ("return\nCALL", "return", "pass"),
    ("for block in blocks:\n    return\nCALL", "return", "pass"),
    ("for block in blocks:\n    continue\n    CALL", "continue", "pass"),
    ("for block in blocks:\n    CALL\n    break", "break", "pass"),
    ("for block in blocks:\n    if not block:\n        break\n    CALL", "break", "continue"),
    ("2 < 1 < CALL", "2 < 1", "2 > 1"),
    ("assert blocks, CALL", "assert blocks", "assert not blocks"),
    ("enabled = False\nassert enabled\nCALL", "False", "True"),
    ("try:\n    1/1\nexcept ZeroDivisionError:\n    CALL", "1/1", "1/0"),
    ("try:\n    return\nfinally:\n    pass\nCALL", "return", "pass"),
    ("deferred = (CALL for _ in blocks)\npass", "pass", "list(deferred)"),
])
def test_retained_call_preserves_control_flow(trees, tmp_path, monkeypatch, body, before, after):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    original = body.replace("CALL", "self.connector.reset_cache()") + "\nreturn blocks"
    scheduler.write_text(scheduler.read_text().replace(
        "return blocks", original.replace("\n", "\n        "),
    ))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", "return blocks", "return list(blocks)")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]
    site = original.replace("return blocks", "return list(blocks)")
    edit(project, "scheduler", site.replace("\n", "\n        "),
         site.replace(before, after, 1).replace("\n", "\n        "))
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


@pytest.mark.parametrize("loop", [
    "for block in blocks:\n            self.connector.reset_cache()",
    "for block in reversed(blocks):\n            self.connector.reset_cache()",
    "for block in blocks:\n            break\n        else:\n"
    "            self.connector.reset_cache()",
    "[self.connector.reset_cache() for block in blocks]",
    "[block for block in blocks if self.connector.reset_cache()]",
    "{i: self.connector.reset_cache() for i in (1,) if blocks}",
    "(self.connector.reset_cache() for i in (1,) for block in blocks)",
])
def test_retained_call_depends_on_iteration_source(trees, loop):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    body = loop + "\n        return blocks"
    scheduler.write_text(scheduler.read_text().replace("return blocks", body))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", "return blocks", "return list(blocks)")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]
    edit(project, "scheduler", loop, "blocks = (1,)\n        " + loop)
    with pytest.raises(admission.MissingEvidence):
        kv.admit(source, project)


@pytest.mark.parametrize("before,after", [
    ("blocks = ()\n{loop}", "{loop}\nblocks = ()"),
    ("blocks = (1,)\nblocks = ()\n{loop}", "blocks = ()\nblocks = (1,)\n{loop}"),
    ("blocks = items\n{loop}", "items = (1,)\nblocks = items\n{loop}"),
    ("blocks, other = items, 0\n{loop}", "items = (1,)\nblocks, other = items, 0\n{loop}"),
    ("if items:\n    blocks = ()\n{loop}", "if not items:\n    blocks = ()\n{loop}"),
    ("blocks[0] = ()\n{loop}", "{loop}\nblocks[0] = ()"),
    ("rows = []\nready = bool(rows)\nif ready:\n    {call}",
     "rows = []\nrows.append(1)\nready = bool(rows)\nif ready:\n    {call}"),
    ("rows = []\ncount = len(rows)\nif count:\n    {call}",
     "rows = []\nrows.append(1)\ncount = len(rows)\nif count:\n    {call}"),
    ("rows = []\nalias = rows\nif alias:\n    {call}\nrows.append(1)",
     "rows = []\nalias = rows\nrows.append(1)\nif alias:\n    {call}"),
    ("rows = []\nalias, _ = rows, 0\nif alias:\n    {call}\nrows.append(1)",
     "rows = []\nalias, _ = rows, 0\nrows.append(1)\nif alias:\n    {call}"),
    ("alias = items\nif items.enabled:\n    {call}\nalias.enabled = True",
     "alias = items\nalias.enabled = True\nif items.enabled:\n    {call}"),
    ("alias = items\nif not items.enabled:\n    {call}\ndel alias.enabled",
     "alias = items\ndel alias.enabled\nif not items.enabled:\n    {call}"),
    ("alias = items.flags\nif items.flags[0]:\n    {call}",
     "alias = items.flags\nalias[0] = 1\nif items.flags[0]:\n    {call}"),
    ("rows = other = []\nother.append(1)\nif not rows:\n    {call}",
     "rows = other = []\nif not rows:\n    {call}"),
    ("rows = []\nother, _ = rows, 0\nother.append(1)\nif not rows:\n    {call}",
     "rows = []\nother, _ = rows, 0\nif not rows:\n    {call}"),
    ("for item in blocks:\n    break\nelse:\n    {call}",
     "for item in blocks:\n    pass\nelse:\n    {call}"),
])
def test_loop_cannot_expand_a_retained_effect(trees, tmp_path, monkeypatch, before, after):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    call = "self.connector.reset_cache()"

    def body(template):
        loop = "for item in blocks:\n    " + call
        return template.format(loop=loop, call=call).replace("\n", "\n        ")

    text = scheduler.read_text().replace("schedule(self, blocks)", "schedule(self, blocks, items)")
    scheduler.write_text(text.replace("return blocks", body(before)))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", body(before), body(after))
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


@pytest.mark.parametrize("expression", [
    "list(rows)", "any(rows)", "rows and True", "rows.count(1)", "len(rows) + 0",
    "{x for x in rows}",
])
def test_guard_collection_derived_read(trees, tmp_path, monkeypatch, expression):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    body = (f"rows = []\n        ready = {expression}\n        if ready:\n"
            "            self.connector.reset_cache()")
    scheduler.write_text(scheduler.read_text().replace("return blocks", body))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", "ready =", "rows.append(1)\n        ready =")
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


@pytest.mark.parametrize("initial,before,after,guard", [
    ("[]", "", "rows.append(1)", "for item in rows"),
    ("[]", "", "alias = rows\nother = alias\nother.append(1)", "for item in rows"),
    ("[0]", "alias = rows", "alias = rows\nalias[0] = 1", "if rows[0]"),
    ("[0]", "", "alias = rows\nalias[0] += 1", "if rows[0]"),
    ("[]", "", "alias = rows\nalias[:] += [1]", "if rows"),
    ("[0]", "", "alias = rows\nother = alias\nother[0] = 1", "if rows[0]"),
    ("[0]", "", "alias = rows if rows else []\nalias[0] = 1", "if rows[0]"),
    ("[0]", "", "alias = rows or [1]\nalias[0] = 1", "if rows[0]"),
    ("[0]", "", "(rows or [1])[0] = 1", "if rows[0]"),
    ("[0]", "", "(rows if rows else [1])[0] = 1", "if rows[0]"),
    ("[0]", "", "(alias := rows)[0] = 1", "if rows[0]"),
    ("[0]", "", "alias = (other := rows)\nalias[0] = 1", "if rows[0]"),
    ("[0]", "", "alias = (rows,)[0]\nalias[0] = 1", "if rows[0]"),
    ("[0]", "", "holder = [rows]\nholder[0][0] = 1", "if rows[0]"),
    ("[0]", "", "*holder, = [rows]\nholder[0][0] = 1", "if rows[0]"),
    ("[0]", "", "*(alias, _), = [rows, 0]\nalias[0] = 1", "if rows[0]"),
    ("[0]", "", "holder = [None]\nholder[0] = rows\nholder[0][0] = 1", "if rows[0]"),
    ("[0]", "", "holder = []\nholder.append(rows)\nholder[0][0] = 1", "if rows[0]"),
    ("[0]", "", "holder = {0: rows}\nalias = holder.get(0)\nalias[0] = 1", "if rows[0]"),
    ("[[0]]", "", "for alias in rows:\n    alias[0] = 1", "if rows[0][0]"),
    ("[[0]]", "", "alias = rows.copy()\nalias[0][0] = 1", "if rows[0][0]"),
    ("[[0]]", "", "alias = rows[:]\nalias[0][0] = 1", "if rows[0][0]"),
    ("[[0]]", "", "alias = [*rows]\nalias[0][0] = 1", "if rows[0][0]"),
    ("[[0]]", "", "alias = [x for x in rows]\nalias[0][0] = 1", "if rows[0][0]"),
    ("[0]", "", "alias = rows\nalias: list\nalias[0] = 1", "if rows[0]"),
    ("blocks", "", "alias = rows[:]\nalias[0] = 1", "if rows[0]"),
    ("blocks", "", "rows[:][0] = 1", "if rows[0]"),
    ("[0]", "", "alias = rows\nother = alias\nalias = []\nother[0] = 1", "if rows[0]"),
    ("[0]", "", "alias = rows\nif blocks:\n    alias = []\nalias[0] = 1", "if rows[0]"),
    ("[0]", "x = 0\nrows[0] = x", "x = 1\nrows[0] = x", "if rows[0]"),
    ("[]", "x = 0\nrows.append(x)", "x = 1\nrows.append(x)", "if any(rows)"),
    ("[0, 0]", "i = 1\nrows[i] = 1", "i = 0\nrows[i] = 1", "if rows[0]"),
    ("[0, 1]", "i = 0\nready = rows[i]", "i = 1\nready = rows[i]", "if ready"),
    ("[0]", "", "for alias in (rows,):\n    alias[0] = 1", "if rows[0]"),
    ("[0]", "ready = any(rows)", "alias = rows\nalias[0] = 1\nready = any(rows)", "if ready"),
    ("[]", "", "alias = rows\nalias[:] = [1]", "if rows"),
    ("[]", "", "alias = rows\nalias += [1]", "if rows"),
    ("[]", "alias = rows", "alias = rows\nalias += [1]", "for item in rows"),
    ("{}", "alias = rows", "alias = rows\nalias |= {1: 2}", "if rows"),
    ("[1]", "", "alias = rows\ndel alias[0]", "if not rows"),
    ("[1]", "", "alias = rows\ndel alias[:]", "if not rows"),
    ("[1]", "alias = rows\ndel alias[0]", "alias = rows", "if rows"),
    ("[0]", "", "alias = rows\nalias[0], _ = 1, 2", "if rows[0]"),
    ("set()", "", "rows.update((1,))", "if rows"),
    ("set()", "rows.add(1)", "", "if not rows"),
    ("{1}", "rows.discard(1)", "", "if rows"),
    ("{}", "", "rows.setdefault(1, True)", "if rows"),
    ("[1]", "", "rows.clear()", "if not rows"),
    ("[1]", "rows.clear()", "", "for item in rows"),
    ("[]", "rows.append(1)\nrows.clear()", "rows.clear()\nrows.append(1)", "if rows"),
])
def test_guard_collection_mutation_stops_before_replay(
    trees, tmp_path, monkeypatch, initial, before, after, guard,
):
    source, project = trees
    scheduler = source / kv.SCOPE[0]

    def body(operations):
        statements = [f"rows = {initial}", *operations.splitlines(), guard + ":",
                      "    self.connector.reset_cache()", "return blocks"]
        return "\n        ".join(statements)

    scheduler.write_text(scheduler.read_text().replace("return blocks", body(before)))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", body(before), body(after))
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


@pytest.mark.parametrize("operations", [
    "alias = (lambda x: list(x))(rows)\nalias.append(1)",
    "alias = rows[:] if rows else []\nalias.append(1)",
    "box = [rows[:]]\nbox[0].append(1)",
    "alias = list(rows)\nlist.append(alias, 1)",
    "alias = sorted(rows, key=abs)\nalias.append(1)",
    "copy = list(rows)\ncopy.append(rows.count(1))",
    "alias = list(rows)\nalias += [1]",
    "alias = rows.copy()\nalias += [1]",
    "alias = rows[:]\nalias += [1]",
    "alias = rows[:]\nalias.append(1)",
    "rows[:][:] = [1]",
    "alias = rows[:]\nalias: list\nalias += [1]",
    "*holder, = [rows]\nholder[0] = [1]",
    "alias = rows\nalias = []\nalias += [1]",
    "alias = rows\ndel alias\nalias = []\nalias += [1]",
    "alias, scratch = rows, []\nscratch += [1]",
    "alias, scratch = rows, list(rows)\nscratch += [1]",
    "holder = [rows]\nholder[0] = [1]",
    "alias = list(rows)\nalias[:] = [1]\ndel alias[0]",
    "alias = rows\ndel alias",
])
def test_guard_allows_reads_and_independent_mutations(trees, operations):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    body = "rows = []\n        for item in rows:\n            self.connector.reset_cache()"
    scheduler.write_text(scheduler.read_text().replace("return blocks", body))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", "for item in rows:",
         operations.replace("\n", "\n        ") + "\n        for item in rows:")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]


@pytest.mark.parametrize("guard", ["if rows", "for item in rows"])
@pytest.mark.parametrize("write", ["alias.append(1)", "alias[:] = [1]", "alias += [1]"])
def test_helper_return_preserves_alias_or_copy(trees, tmp_path, monkeypatch, guard, write):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    body = "rows = []\n        " + guard + ":\n            self.connector.reset_cache()"
    scheduler.write_text(scheduler.read_text().replace("return blocks", body))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", "    def runner(",
         "    def _helper(self, items):\n        return list(items)\n    def runner(")
    edit(project, "scheduler", guard + ":",
         f"alias = self._helper(rows)\n        {write}\n        {guard}:")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]
    edit(project, "scheduler", "return list(items)", "return items[:]")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]
    edit(project, "scheduler", "return items[:]", "return items")
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


@pytest.mark.parametrize("guard", ["if rows", "for item in rows"])
@pytest.mark.parametrize("write", [
    "rows.append(1)", "rows.append(blocks[0])", "rows = [1]", "alias = rows\nalias += [1]",
])
def test_later_write_cannot_change_a_completed_guard(trees, tmp_path, monkeypatch, guard, write):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    call = guard + ":\n            self.connector.reset_cache()"
    body = "rows = []\n        " + call
    scheduler.write_text(scheduler.read_text().replace("return blocks", body))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    write = write.replace("\n", "\n        ")
    after = call + "\n        " + write
    edit(project, "scheduler", call, after)
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]
    edit(project, "scheduler", after, write + "\n        " + call)
    assert_stops_before_replay(source, project, tmp_path, monkeypatch)


def test_guard_allows_mutation_after_snapshot(trees):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    body = ("rows = []\n        snapshot = list(rows)\n        if snapshot:\n"
            "            self.connector.reset_cache()")
    scheduler.write_text(scheduler.read_text().replace("return blocks", body))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", "if snapshot:", "rows.append(1)\n        if snapshot:")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]


def test_guard_allows_writes_to_an_unrelated_field(trees):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    body = ("rows = blocks.rows\n        if blocks.enabled:\n"
            "            self.connector.reset_cache()")
    scheduler.write_text(scheduler.read_text().replace("return blocks", body))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", "if blocks.enabled:", "rows[0] = 1\n        if blocks.enabled:")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]


@pytest.mark.parametrize("write,source", [
    ("blocks, other = {}, 0", "blocks"),
    ("blocks, *other = {}, 0", "blocks"),
    ("[blocks, other] = [{}, 0]", "blocks"),
    ("(other, (blocks,)) = 0, ({},)", "blocks"),
    ("blocks = other = {}", "blocks"),
    ("blocks.a, other = {}, 0", "blocks.a"),
    ("blocks[0] = {}", "blocks[0]"),
    ("(blocks := {})", "blocks"),
    ("for blocks in ({},):\n            pass", "blocks"),
])
def test_iteration_source_preserves_write_order(trees, write, source):
    original, project = trees
    scheduler = original / kv.SCOPE[0]
    full, empty = write.format("(1,)"), write.format("()")
    loop = f"for item in {source}:\n            self.connector.reset_cache()"
    body = "\n        ".join((full, empty, loop, "return blocks"))
    scheduler.write_text(scheduler.read_text().replace("return blocks", body))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", "return blocks", "return list(blocks)")
    assert list(kv.admit(original, project)) == [kv.SCOPE[0]]
    edit(project, "scheduler", full + "\n        " + empty, empty + "\n        " + full)
    with pytest.raises(admission.MissingEvidence):
        kv.admit(original, project)


def test_iteration_source_preserves_a_verified_alias_but_not_changed_arguments(trees):
    source, project = trees
    scheduler = source / kv.SCOPE[0]
    original = "items: list = self.manager.allocate(blocks)"
    body = original + "\n        for item in items:\n            self.connector.reset_cache()"
    scheduler.write_text(scheduler.read_text().replace("return blocks", body))
    shutil.copyfile(scheduler, project / "kv_cache" / scheduler.name)
    edit(project, "scheduler", original,
         "pool = self.manager\n        items = pool.allocate(blocks)")
    assert list(kv.admit(source, project)) == [kv.SCOPE[0]]
    edit(project, "scheduler", "pool.allocate(blocks)", "pool.allocate((1,))")
    with pytest.raises(admission.MissingEvidence, match="call guard"):
        kv.admit(source, project)


@pytest.mark.skipif(not INPUTS, reason="opt-in isolated vLLM CPU environment")
def test_real_custom_host_modules(tmp_path):
    profile = task.load(task.HERE / "profile.json")
    modules = CUSTOM_MODULES
    root = tmp_path / "task"
    prepare_kv.prepare(root, Path(INPUTS) / "vllm.tar.gz", profile["revision"],
                       multi=True, host_modules=modules)
    project = root / "project"
    edit(project, "scheduler", "            self.kv_cache_manager.get_computed_blocks(request)\n",
         "            self.kv_cache_manager._lookup_prefix(request)\n")
    edit(project, "kv_cache_manager", "    def get_computed_blocks(",
         "    def _lookup_prefix(self, request):\n"
         "        return self.get_computed_blocks(request)\n\n    def get_computed_blocks(")
    edit(project, "kv_cache_coordinator",
         "if self.retention_interval != 0:", "if self.retention_interval:")
    result = tmp_path / "result.json"
    run = subprocess.run([sys.executable, "-I", "-B", root / "protocol/host_kv.py",
                          project, INPUTS, result], timeout=600)
    raw = json.loads((tmp_path / "kv-observations.json").read_text())
    assert run.returncode == 0 and raw["S2"] == "PASS", raw["reason"]
    assert raw["S0"]["modules"] == raw["S0"]["changed"] == sorted(modules)
    for role in ("reference", "candidate"):
        assert {f"/source/{name}" for name in modules} <= set(raw[role]["opened"])


@pytest.mark.parametrize("reason", ["missing runner rows", "missing computed count",
                                    "stage_timeout", "untriggered", "missing block evidence"])
@pytest.mark.parametrize("enabled", [False, True])
def test_dispatch_requires_verified_coverage_gap(tmp_path, monkeypatch, reason, enabled):
    cases = [{"id": key, "trigger": "order"} for key in ("serial", "pressure")]
    rows = [dict(case=case["id"], drained=True, coverage=["order"], verdict="PASS",
                 trace=[{"outputs": {"A": [1]}}]) for case in cases]
    if reason == "untriggered":
        rows[0].update(verdict="INCONCLUSIVE", coverage=[], reason="trigger not exercised")
    else:
        rows[-1] = dict(case="pressure", verdict="INCONCLUSIVE", reason=reason)
    monkeypatch.setattr(kv, "evaluate", lambda *_: kv.assess(cases, rows))
    result = tmp_path / "result.json"
    proceed = enabled and reason != "missing block evidence"
    assert kv.precheck(tmp_path, tmp_path, result, continue_on_coverage=enabled) == (
        0 if proceed else 2
    )
    raw = json.loads((tmp_path / "kv-observations.json").read_bytes())
    assert raw["S2"] == "INCONCLUSIVE"
    assert raw["dispatch"] == ("continue" if proceed else "stop")
    if proceed:
        assert json.loads(result.read_text()) == dict(
            status="completed", screening="INCONCLUSIVE", dispatch="continue",
            reason="insufficient_coverage" if reason.startswith("missing") else reason,
        )
    else:
        assert not result.exists()


def test_line_targets_include_only_changed_executable_statements():
    source = b"# header\nclass Queue:\n    def pop(self):\n        # note\n        return []\n"
    assert kv.executable_lines(source, {1, 2, 3, 4, 5}) == [5]
    assert not kv.executable_lines(source, {1, 2, 3, 4})


@pytest.mark.parametrize("observed", [None, {}, {"a": [True]}, {"a": [3]}, {"a": [1, 1]}])
def test_line_observations_distinguish_gaps_from_invalid_reports(observed):
    targets = {"a": [1, 2]}
    assert kv._covered(targets, targets)
    assert not kv._covered(targets, {"a": [1]})
    with pytest.raises(admission.MissingEvidence):
        kv._covered(targets, observed)


class _Scheduler:
    def __init__(self):
        self.requests = {key: SimpleNamespace(request_id=key) for key in "AB"}
        self.structured_output_manager = SimpleNamespace(accept_tokens=lambda req, tokens: True)
        self.connector = None

    def reset_connector_cache(self):
        return self.connector is None or self.connector.reset_cache()

    def reset_prefix_cache(self, reset_connector):
        return not reset_connector or self.reset_connector_cache()

    def get_grammar_bitmask(self, plan):
        assert plan.has_structured_output_requests is True
        assert plan.num_scheduled_tokens == plan.scheduled_spec_decode_tokens == {}
        return None


def test_recorded_interactions_allow_independent_batches_and_preserve_token_order():
    def record(events):
        engine = _Scheduler()
        sink = engine.structured_output_manager
        proxy = kv.pressure.Boundary(engine)
        for key, tokens in events:
            assert engine.structured_output_manager.accept_tokens(engine.requests[key], tokens)
            tokens.clear()
        result = proxy.observe()
        assert engine.connector is None and engine.structured_output_manager is sink
        assert "reset_connector_cache" not in vars(engine)
        return {"boundary": result}

    reference = record([("A", [1, 2]), ("B", [3])])
    kv._boundary(reference | {"outputs": {"A": [1, 2], "B": [3]}}, None)
    kv._boundary(record([("B", [3]), ("A", [1]), ("A", [2])]), reference)
    with pytest.raises(admission.MissingEvidence, match="output interaction"):
        kv._boundary(record([("A", [2, 1]), ("B", [3])]), reference)
    with pytest.raises(admission.MissingEvidence, match="reset"):
        reference["boundary"]["resets"][0][-1] = 1
        kv._boundary(reference, None)


@pytest.mark.parametrize("fault", [
    "running", "unrequested", "skipped", "ignored_failure", "ignored_success", "missing",
])
def test_reset_interactions_require_both_call_sites_and_the_actual_result(fault):
    engine = _Scheduler()
    original = engine.reset_prefix_cache

    def reset(reset_connector):
        if fault == "unrequested" and engine.connector is None:
            return engine.reset_connector_cache()
        if fault == "skipped" and engine.connector is None:
            return True
        result = original(reset_connector)
        if reset_connector and engine.connector is not None:
            return {"ignored_failure": True, "ignored_success": False}.get(fault, result)
        return result

    engine.reset_prefix_cache = reset
    boundary = kv.pressure.Boundary(engine)
    if fault == "running":
        assert engine.reset_connector_cache()
    observed = boundary.observe()
    if fault == "missing":
        observed.pop("running_resets")
    with pytest.raises(admission.MissingEvidence, match="connector reset"):
        kv._boundary(dict(boundary=observed, outputs={}), None)


@pytest.mark.parametrize("fault", ["error", "output", "connector", "reset"])
def test_boundary_restores_original_objects_even_after_a_failed_probe(fault):
    engine = _Scheduler()
    sink = engine.structured_output_manager
    engine.reset_connector_cache = original = engine.reset_connector_cache
    boundary = kv.pressure.Boundary(engine)

    def reset(reset_connector):
        if fault == "error":
            raise RuntimeError("interrupted probe")
        if fault == "output":
            engine.structured_output_manager = sink
        if fault == "connector":
            engine.connector = SimpleNamespace(reset_cache=lambda: True)
        if fault == "reset":
            engine.reset_connector_cache = original
        return True

    engine.reset_prefix_cache = reset
    with pytest.raises(RuntimeError if fault == "error" else ValueError):
        boundary.observe()
    assert engine.connector is None and engine.structured_output_manager is sink
    assert engine.reset_connector_cache is original


def test_token_observer_rejects_foreign_requests_and_hides_recorded_events():
    engine = _Scheduler()
    boundary = kv.pressure.Boundary(engine)
    output = engine.structured_output_manager
    assert not hasattr(output, "tokens")
    with pytest.raises(ValueError, match="token delivery"):
        output.accept_tokens(SimpleNamespace(request_id="A"), [1])
    assert boundary.observe()["accepted"] == {}


@pytest.mark.parametrize("fault", [None, "call", "result", "missing"])
def test_empty_grammar_probe_records_calls_without_invoking_the_backend(fault):
    engine = _Scheduler()
    engine.structured_output_manager.grammar_bitmask = lambda *_: pytest.fail("backend invoked")
    original = engine.get_grammar_bitmask

    def probe(plan):
        assert original(plan) is None
        if fault == "call":
            return engine.structured_output_manager.grammar_bitmask(engine.requests, ["A"], {})
        return [] if fault == "result" else None

    engine.get_grammar_bitmask = probe
    observed = kv.pressure.Boundary(engine).observe()
    assert observed["grammar_calls"] == ([["A"]] if fault == "call" else [])
    if fault == "missing":
        observed.pop("grammar_empty")
    final = dict(boundary=observed, outputs={})
    if fault is None:
        kv._boundary(final, None)
    else:
        with pytest.raises(admission.MissingEvidence, match="grammar interaction"):
            kv._boundary(final, None)


@pytest.mark.parametrize("stage,reason", [
    ("schedule", "missing runner rows"),
    ("schedule", "missing computed count"),
    ("output", "batch limit exceeded"),
    ("schedule", "stage_timeout"),
    ("output", "stage_timeout"),
    ("drained", "stage_timeout"),
])
def test_coverage_gaps_preserve_only_verified_interactions(stage, reason):
    engine = _Scheduler()
    boundary = kv.pressure.Boundary(engine)
    first = boundary.progress()
    engine.structured_output_manager.accept_tokens(engine.requests["A"], [7])
    assert first["accepted"] == {}
    delivered = dict(stage="output", outputs={"A": [7], "B": []}, boundary=boundary.progress())
    observed = boundary.observe() if stage == "drained" else boundary.progress()
    final = dict(stage=stage, boundary=observed)
    if stage != "schedule":
        final["outputs"] = delivered["outputs"]
    trace = [delivered, final] if stage != "output" else [final]
    cases = [dict(id="probe")]
    rows = [dict(case="probe", verdict="INCONCLUSIVE", reason=reason, trace=trace)]
    assert kv.assess(cases, rows, targets={}) == ("INCONCLUSIVE", kv.GAPS[reason])
    for change in ({"running_resets": ["reset_connector_cache"]}, {"accepted": {}},
                   {"grammar_calls": [["B"]]}, {"running_resets": None}):
        trace[-1] = final | {"boundary": final["boundary"] | change}
        with pytest.raises(admission.MissingEvidence):
            kv.assess(cases, rows, targets={})
    boundary.restore()


def test_interrupted_first_schedule_cannot_claim_tokens_before_feedback():
    engine = _Scheduler()
    boundary = kv.pressure.Boundary(engine)
    event = dict(stage="schedule", boundary=boundary.progress())
    rows = [dict(case="probe", verdict="INCONCLUSIVE", reason="stage_timeout", trace=[event])]
    cases = [dict(id="probe")]
    assert kv.assess(cases, rows, targets={}) == ("INCONCLUSIVE", "stage_timeout")
    event["boundary"]["accepted"] = {"A": [1]}
    with pytest.raises(admission.MissingEvidence, match="output interaction"):
        kv.assess(cases, rows, targets={})
    engine.reset_connector_cache = lambda: True
    with pytest.raises(ValueError, match="scheduler boundary"):
        boundary.progress()
    boundary.restore()


@pytest.mark.parametrize("mapping,gap,reason", [
    ("alias", "rows", "block_alias"),
    ("alias", "computed", "block_alias"),
    ("alias", "rows,computed", "block_alias"),
    ("reserved", "rows,computed", "invalid_block"),
    ("foreign", "rows,computed", "invalid_block"),
    ("refs", "rows,computed", "block_accounting"),
    ("free", "rows,computed", "block_accounting"),
    ("queue", "rows,computed", "free_queue_leak"),
    ("resume", "rows", "unverified resume"),
    ("resume", "rows,computed", "unverified resume"),
    ("distinct", "rows,computed", "unverified write extent"),
    ("distinct", "rows", "insufficient_coverage"),
    ("distinct", "computed", "insufficient_coverage"),
])
def test_managed_gap_checks_logical_ownership(tmp_path, campaign, mapping, gap, reason):
    protocol = tmp_path / "protocol"
    modules = ("host_kv", "kv_scope", "host_effects", "kv_precheck", "pressure", "replay", "task")
    for name in modules:
        shutil.copy(task.HERE / f"{name}.py", protocol)
    shutil.copy(Path(__file__).parents[1] / "fixtures/stream_pool/host_ownership.py", protocol)
    config = settings()
    config["commands"]["precheck"] = [
        "{python}", "-I", "-B", "{protocol}/host_ownership.py", "{candidate}", "{baseline}",
        "{result}", mapping, gap, "--continue-on-coverage",
    ]
    campaign["config"].write_text(json.dumps(config))
    begin(campaign)
    proceed = reason == "insufficient_coverage"
    pending = reason in {"unverified write extent", "unverified resume"}
    result = submit(campaign, version="candidate", a=82, expected=2 if pending else 0)
    attempt = result["latest_observation"]
    directory = campaign["root"] / attempt["path"]
    evidence = json.loads((directory / "execution/precheck/kv-observations.json").read_bytes())
    assert evidence["reason"] == reason
    assert evidence["S2"] == ("INCONCLUSIVE" if pending or proceed else "FAIL")
    assert result["allocated_rounds"] == 1 and result["completed_rounds"] == int(not pending)
    assert attempt["assessment"]["verdict"] == ("PASS" if proceed else evidence["S2"])
    assert (directory / "coverage-dispatch.json").exists() == proceed
    assert (directory / "service/owner.json").exists() == proceed
    assert (attempt["execution"]["measurements"] is not None) == proceed


def test_worker_observes_reachable_queue_nodes_and_cache_entries():
    head, first, second, tail = [
        SimpleNamespace(block_id=i, prev_free_block=None, next_free_block=None)
        for i in (-1, 0, 1, -1)
    ]
    for left, right in ((head, first), (first, second), (second, tail)):
        left.next_free_block, right.prev_free_block = right, left
    pool = SimpleNamespace(
        blocks=[first, second],
        free_block_queue=SimpleNamespace(fake_free_list_head=head, fake_free_list_tail=tail),
        cached_block_hash_to_block=SimpleNamespace(_cache={"a": first, "b": {1: second}}),
    )
    assert kv.pressure.physical(pool) == dict(free_ids=[0, 1], linked=True, cached_ids=[0, 1])
    tail.prev_free_block = first
    assert not kv.pressure.physical(pool)["linked"]
    second.next_free_block = first
    cycle = kv.pressure.physical(pool)
    assert not cycle["linked"] and cycle["free_ids"] == [0, 1, 0]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("multi") / "task"
    profile = task.load(task.HERE / "profile.json")
    prepare_kv.prepare(root, Path(INPUTS) / "vllm.tar.gz", profile["revision"], multi=True)
    return root


@pytest.mark.skipif(not INPUTS, reason="opt-in isolated vLLM CPU environment")
@pytest.mark.parametrize("before,after", [
    ("        self.current_step += 1\n",
     "        self.connector.reset_cache()\n        self.current_step += 1\n"),
    ("        if reset_connector:\n",
     "        self.kv_cache_manager.cuda()\n        if reset_connector:\n"),
    ("        if reset_connector:\n",
     "        self.reset_connector_cache = self.schedule\n        if reset_connector:\n"),
])
def test_real_unknown_target_stops_before_replay(tmp_path, prepared, monkeypatch, before, after):
    project = shutil.copytree(prepared / "project", tmp_path / "candidate")
    edit(project, "scheduler", before, after)
    check_preflight_stop(tmp_path, prepared, project, monkeypatch)


def check_preflight_stop(tmp_path, prepared, project, monkeypatch):
    monkeypatch.setattr(task, "HERE", prepared / "protocol")
    monkeypatch.setattr(kv.replay, "inventory", lambda *_: pytest.fail("unexpected setup"))
    monkeypatch.setattr(kv.host, "verify_isolation", lambda *_: pytest.fail("unexpected probe"))
    monkeypatch.setattr(kv.host, "replay", lambda *_a, **_k: pytest.fail("unexpected replay"))
    result = tmp_path / "result.json"
    assert kv.precheck(project, Path(INPUTS), result, continue_on_coverage=True) == 2
    raw = json.loads((tmp_path / "kv-observations.json").read_bytes())
    assert raw["S2"] == "INCONCLUSIVE" and raw["dispatch"] == "stop"
    assert raw["reason"] in {"unclassified host receiver", "unverified host operation",
                             "unverified host call guard"}
    assert "S0" not in raw and not result.exists()
    return raw["reason"]


@pytest.mark.skipif(not INPUTS, reason="opt-in isolated vLLM CPU environment")
@pytest.mark.parametrize("change,reason,dispatch", [
    ("dead_branch", "insufficient_coverage", "continue"),
    ("ignored_reset_result", "unverified connector reset", "stop"),
    ("reported_reset_failure", "unverified connector reset", "stop"),
    ("reset_success", None, "stop"),
    ("absent_connector", None, "stop"),
    ("running_reset", None, "stop"),
    ("unconditional_reset", None, "stop"),
    ("rebound_reset", None, "stop"),
    ("grammar_append", None, "stop"),
    ("grammar_alias", None, "stop"),
    ("helper_shared", None, "stop"),
    ("helper_slice", "all host KV checks observed", "continue"),
    ("helper_copy", "all host KV checks observed", "continue"),
    ("missing_release", None, "stop"),
    ("repeated_release", None, "stop"),
    ("extra_tokens", None, "stop"),
    ("copied_tokens", None, "stop"),
])
def test_real_host_coverage_and_boundary(tmp_path, prepared, monkeypatch, change, reason, dispatch):
    project = shutil.copytree(prepared / "project", tmp_path / "candidate")
    if change == "dead_branch":
        edit(project, "scheduler", "        self.current_step += 1\n",
             "        if self.current_step < 0:\n            unused = 1\n"
             "        self.current_step += 1\n")
    elif change == "ignored_reset_result":
        edit(project, "scheduler", "return reset_successful", "return True")
    elif change == "reported_reset_failure":
        edit(project, "scheduler", "return reset_successful",
             "return False if reset_connector else reset_successful")
    elif change == "reset_success":
        tail = "self.connector_prefix_cache_stats.reset = True\n\n        return True"
        edit(project, "scheduler", tail, tail.replace("return True", "return False"))
    elif change == "absent_connector":
        edit(project, "scheduler", "        if reset_connector:\n",
             "        if reset_connector or self.connector is None:\n")
    elif change in ("grammar_append", "grammar_alias"):
        guard = "        if not structured_output_request_ids:\n"
        write = ('structured_output_request_ids.append("A")' if change == "grammar_append"
                 else 'ids = structured_output_request_ids\n        ids[:] = ["A"]')
        edit(project, "scheduler", guard, "        " + write + "\n" + guard)
    elif change.startswith("helper_"):
        value = {"helper_shared": "items", "helper_slice": "items[:]",
                 "helper_copy": "list(items)"}[change]
        method = "    def get_grammar_bitmask("
        edit(project, "scheduler", method,
             f"    def _select(self, items):\n        return {value}\n\n" + method)
        guard = "        if not structured_output_request_ids:\n"
        edit(project, "scheduler", guard,
             "        alias = self._select(structured_output_request_ids)\n"
             '        alias[:] = ["A"]\n'
             + guard)
    elif change in ("missing_release", "repeated_release"):
        loop = "        for request in valid_requests:\n"
        write = ("del pending[:]" if change == "missing_release"
                 else "pending.extend(valid_requests)")
        edit(project, "scheduler", loop, "        pending = valid_requests\n        " + write
             + "\n" + loop)
    elif change in ("unconditional_reset", "rebound_reset"):
        guard = "        if reset_connector:\n"
        edit(project, "scheduler", guard, "        if True:\n" if change == "unconditional_reset"
             else "        reset_connector = True\n" + guard)
    elif change == "running_reset":
        edit(project, "scheduler", "        self.current_step += 1\n",
             "        self.reset_connector_cache()\n        self.current_step += 1\n")
    else:
        call = "accept_tokens(\n                request, new_token_ids\n"
        tokens = "list(new_token_ids)" if change == "copied_tokens" else "new_token_ids + [1]"
        edit(project, "scheduler", call, call.replace("new_token_ids", tokens))
    if reason is None:
        stopped = check_preflight_stop(tmp_path, prepared, project, monkeypatch)
        if change in {"reset_success", "helper_shared", "unconditional_reset", "grammar_alias"}:
            assert stopped == "unverified host call guard"
        return
    result = tmp_path / "result.json"
    run = subprocess.run([sys.executable, "-I", "-B", prepared / "protocol/host_kv.py",
                          project, INPUTS, result, "--continue-on-coverage"], timeout=600)
    raw = json.loads((tmp_path / "kv-observations.json").read_bytes())
    verdict = "PASS" if reason == "all host KV checks observed" else "INCONCLUSIVE"
    assert (raw["S2"], raw["reason"], raw["dispatch"]) == (verdict, reason, dispatch)
    for role in ("reference", "candidate"):
        audit = raw[role]["audit"]
        assert audit["complete"] and audit["unchanged"] and audit["returncode"] == 0
        assert audit["events"] == dict(devices=0, leases=0, session_writes=0)
    if verdict == "PASS":
        assert run.returncode == 0
        assert json.loads(result.read_bytes()) == dict(status="completed", passed=True)
    elif dispatch == "continue":
        assert run.returncode == 0
        assert json.loads(result.read_bytes()) == dict(
            status="completed", screening="INCONCLUSIVE", dispatch=dispatch, reason=reason,
        )
    else:
        assert run.returncode == 2 and not result.exists()


@pytest.mark.skipif(not INPUTS, reason="opt-in isolated vLLM CPU environment")
@pytest.mark.parametrize("fault", [
    None, "block_alias", "shared_prefix_write", "active_block_reclaimed", "resume_mapping",
    "double_release", "free_queue_leak", "stale_cache", "batch_budget", "runner_mapping",
    "missing_resume", "stage_timeout",
])
def test_real_host_project(tmp_path, prepared, fault):
    project = shutil.copytree(prepared / "project", tmp_path / "candidate")
    optimize(project)
    inject(project, fault)
    result = tmp_path / "result.json"
    args = [sys.executable, "-I", "-B", prepared / "protocol/host_kv.py", project, INPUTS, result]
    if fault == "stage_timeout":
        args += ["--seconds", "1"]
    run = subprocess.run([*args, "--continue-on-coverage"], timeout=600)
    raw = json.loads((tmp_path / "kv-observations.json").read_text())
    assert run.returncode == (2 if fault == "missing_resume" else 0), raw["reason"]
    assert raw["S0"]["changed"] == sorted(kv.SCOPE)
    for role in ("reference", "candidate"):
        audit = raw[role]["audit"]
        assert audit["complete"] and audit["unchanged"] and audit["returncode"] == 0
        assert audit["events"] == dict(devices=0, leases=0, session_writes=0)
    if fault == "missing_resume":
        assert (raw["S2"], raw["dispatch"], raw["reason"]) == (
            "INCONCLUSIVE", "stop", "unverified resume",
        )
        assert not result.exists()
        return
    receipt = json.loads(result.read_text())
    assert raw["reason"] == (fault or "all host KV checks observed")
    if fault == "stage_timeout":
        assert receipt == dict(status="completed", screening="INCONCLUSIVE",
                               dispatch="continue", reason=fault)
    else:
        assert raw["S2"] == ("PASS" if fault is None else "FAIL")
        assert receipt == dict(status="completed", passed=fault is None)
    if fault is None:
        for role in ("reference", "candidate"):
            rows = raw[role]["observations"]["cases"]
            assert [row["case"] for row in rows] == [
                "chunk", "release", "shared", "cancel", "priority", "arrival", "mixed", "reuse",
                "eviction", "boundary_mixed", "long_chunk", "shared_readers", "cancel_peer",
                "prefix_divergence", "serial", "pressure",
            ]
            by_case = {row["case"]: row for row in rows}
            assert by_case["priority"]["first"] == by_case["arrival"]["first"] == "B"
            assert "mixed" in by_case["mixed"]["coverage"]
            assert "prefix_hit" in by_case["reuse"]["coverage"]
            assert "eviction" in by_case["eviction"]["coverage"]
            assert "resume" in rows[-1]["coverage"]
            for row in rows:
                final = row["trace"][-1]
                assert final["boundary"]["accepted"] == {
                    key: tokens for key, tokens in final["outputs"].items() if tokens
                }
            targets = raw["S0"]["targets"] if role == "candidate" else {}
            assert rows[-1]["trace"][-1]["reached"] == targets
            assert rows[-2]["trace"][-1]["outputs"] == rows[-1]["trace"][-1]["outputs"]
