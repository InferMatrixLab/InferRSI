from textwrap import indent

import pytest
from stream_pool_cpu import kv_scope

from inferrsi.harness.manager.stream_pool.admission import MissingEvidence
from tests.fixtures.stream_pool.host_boundary import reset_count

SCHEDULER = "vllm/v1/core/sched/scheduler.py"
REFERENCE = """class Scheduler:
    def schedule(self):
        rows = []
        if rows:
            self.connector.reset_cache()
"""


def observe(helpers, argument, write="alias += [1]", *, reference=REFERENCE):
    operations = indent(f"alias = {argument}\n{write}\n", "        ")
    candidate = reference.replace("        if rows:", operations + "        if rows:") + helpers
    kv_scope.validate_host({SCHEDULER: reference}, {SCHEDULER: candidate})
    return reset_count(reference), reset_count(candidate)


@pytest.mark.parametrize("parameters,arguments,body", [
    ("items, flag", "rows, 0", "return {value}"),
    ("items, flag", "rows, 0", "out = {value}\nreturn out"),
    ("items", "rows", "out = {value}\nitems = []\nreturn out"),
    ("flag, items", "items=rows, flag=0", "first = {value}\nout = first\nreturn out"),
    ("flag, *, items", "0, items=rows", "out: list = {value}\nreturn out"),
    ("items, /, flag=0", "rows", "_, out = flag, {value}\nreturn out"),
    ("items, *, flag=0", "items=rows", "out = items\nout = {value}\nreturn out"),
])
@pytest.mark.parametrize("write", ["alias.append(1)", "alias += [1]", "alias[:] = [1]"])
def test_returned_collection_tracks_argument_bindings(parameters, arguments, body, write):
    helper = f"    def _helper(self, {parameters}):\n" + indent(body, "        ") + "\n"
    call = f"self._helper({arguments})"
    for copy in ("list(items)", "items[:]"):
        assert observe(helper.format(value=copy), call, write) == (0, 0)
    with pytest.raises(MissingEvidence, match="call guard"):
        observe(helper.format(value="items"), call, write)


def test_nested_helpers_preserve_the_selected_argument():
    helpers = """    def _helper(self, first, second):
        selected = choose(items=second, other=first)
        return selected
def choose(other, items):
    out = items
    return out
"""
    assert observe(helpers, "self._helper(rows, [])", "alias.append(1)") == (0, 0)
    with pytest.raises(MissingEvidence, match="call guard"):
        observe(helpers, "self._helper([], rows)")


@pytest.mark.parametrize("statement", [
    "self.connector.reset_cache()",
    "list = items",
])
def test_unknown_helper_calls_still_stop_before_replay(statement):
    helper = f"""    def _helper(self, items, flag):
        {statement}
        return list(items)
"""
    with pytest.raises(MissingEvidence):
        observe(helper, "self._helper([], 0)")


def test_recursive_helper_returns_a_shared_argument():
    helper = """    def _helper(self, items, count):
        return items if not count else self._helper(items, count - 1)
"""
    with pytest.raises(MissingEvidence, match="call guard"):
        observe(helper, "self._helper(rows, 1)")


def test_repeated_local_references_do_not_require_expanding_the_full_expression():
    body = "        items = items or items\n" * 30
    helper = "    def _helper(self, items):\n" + body + "        return items\n"
    with pytest.raises(MissingEvidence, match="call guard"):
        observe(helper, "self._helper(rows)")


@pytest.mark.parametrize("write", ["alias.append(1)", "alias += [1]", "alias[:] = [1]"])
@pytest.mark.parametrize("value,count", [("items", 1), ("items[:]", 0), ("list(items)", 0)])
def test_existing_helper_must_preserve_the_call_guard(value, count, write):
    reference = REFERENCE + f"    def _existing(self, items):\n        return {value}\n"
    if count:
        with pytest.raises(MissingEvidence, match="call guard"):
            observe("", "self._existing(rows)", write, reference=reference)
    else:
        assert observe("", "self._existing(rows)", write, reference=reference) == (0, 0)


@pytest.mark.parametrize("value", ["self", "self.connector", "items or self.connector"])
def test_existing_helper_cannot_turn_an_external_object_into_a_local_collection(value):
    reference = REFERENCE + f"    def _existing(self, items):\n        return {value}\n"
    with pytest.raises(MissingEvidence, match="unclassified host receiver"):
        observe("", "self._existing(rows)", "alias.append(1)", reference=reference)
