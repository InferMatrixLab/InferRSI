from textwrap import indent

import pytest
from stream_pool_cpu import kv_scope

from inferrsi.harness.manager.stream_pool.admission import MissingEvidence

SCHEDULER = "vllm/v1/core/sched/scheduler.py"
REFERENCE = """class Scheduler:
    def schedule(self):
        rows = []
        if rows:
            self.connector.reset_cache()
"""


def validate(helpers, argument, write="alias += [1]"):
    operations = indent(f"alias = {argument}\n{write}\n", "        ")
    candidate = REFERENCE.replace("        if rows:", operations + "        if rows:") + helpers
    kv_scope.validate_host({SCHEDULER: REFERENCE}, {SCHEDULER: candidate})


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
        validate(helper.format(value=copy), call, write)
    with pytest.raises(MissingEvidence):
        validate(helper.format(value="items"), call, write)


def test_nested_helpers_preserve_the_selected_argument():
    helpers = """    def _helper(self, first, second):
        selected = choose(items=second, other=first)
        return selected
def choose(other, items):
    out = items
    return out
"""
    validate(helpers, "self._helper(rows, [])", "alias.append(1)")
    with pytest.raises(MissingEvidence):
        validate(helpers, "self._helper([], rows)")


@pytest.mark.parametrize("statement", [
    "self.connector.reset_cache()",
    "list = items",
])
def test_return_projection_preserves_original_scope_and_effect_checks(statement):
    helper = f"""    def _helper(self, items, flag):
        {statement}
        return list(items)
"""
    with pytest.raises(MissingEvidence):
        validate(helper, "self._helper([], 0)")


def test_recursive_projection_preserves_possible_shared_arguments():
    helper = """    def _helper(self, items, count):
        return items if not count else self._helper(items, count - 1)
"""
    with pytest.raises(MissingEvidence):
        validate(helper, "self._helper(rows, 1)")


def test_repeated_local_references_do_not_require_expanding_the_full_expression():
    body = "        items = items or items\n" * 30
    helper = "    def _helper(self, items):\n" + body + "        return items\n"
    with pytest.raises(MissingEvidence):
        validate(helper, "self._helper(rows)")
