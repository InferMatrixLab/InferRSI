"""Binding fingerprints compare code contents across reference counts and processes."""

import os
import subprocess
import sys
from pathlib import Path
from types import CodeType

from inferrsi.box.kernel import swap
from inferrsi.box.kernel.swap import _code_hash

_NESTED_SOURCE = """\
def outer(value):
    def inner(item):
        return item in {"alpha", "beta", "gamma"}
    return (inner(value), (0.125, -0.75j, "two words"))
"""


def _compile(source, filename):
    return compile(source, filename, "exec", dont_inherit=True)


def test_retaining_constant_references_preserves_fingerprint():
    source = 'def target():\n    return ("two words", 0.125, -0.75j)\n'
    code = _compile(source, "model.py")
    target = next(item for item in code.co_consts if isinstance(item, CodeType))
    constants = next(item for item in target.co_consts if isinstance(item, tuple))

    original = _code_hash(code)
    retained = list(constants)
    assert _code_hash(code) == original
    assert retained == list(constants)


def test_fingerprint_is_stable_across_process_hash_seeds():
    script = (
        "import sys\n"
        "from inferrsi.box.kernel.swap import _code_hash\n"
        "print(_code_hash(compile(sys.argv[1], 'model.py', 'exec', dont_inherit=True)))\n"
    )
    source_root = Path(swap.__file__).resolve().parents[3]
    digests = [
        subprocess.check_output(
            [sys.executable, "-c", script, _NESTED_SOURCE],
            env={**os.environ, "PYTHONPATH": str(source_root), "PYTHONHASHSEED": seed},
            text=True,
            timeout=15,
        ).strip()
        for seed in ("0", "1", "72", "255")
    ]
    assert digests == [_code_hash(_compile(_NESTED_SOURCE, "model.py"))] * len(digests)


def test_nested_code_and_constants_distinguish_effective_changes():
    code = _compile(_NESTED_SOURCE, "hot/model.py")
    expected = _code_hash(code)
    assert _code_hash(_compile(_NESTED_SOURCE, "cold/independent.py")) == expected

    for old, new in (
        ("alpha", "delta"),
        ("0.125", "0.375"),
        ('0.125, -0.75j, "two words"', '-0.75j, 0.125, "two words"'),
        ("return item in", "return item not in"),
    ):
        candidate = _compile(_NESTED_SOURCE.replace(old, new), "hot/model.py")
        assert _code_hash(candidate) != expected


def test_slice_constants_keep_bounds_and_type():
    code = _compile("result = None", "model.py")
    bounds = (1, 3, None)
    slice_code = code.replace(co_consts=(slice(*bounds),))
    assert _code_hash(slice_code) == _code_hash(
        code.replace(co_filename="copy.py", co_consts=(slice(*bounds),))
    )
    assert _code_hash(slice_code) != _code_hash(code.replace(co_consts=(slice(1, 4),)))
    assert _code_hash(slice_code) != _code_hash(code.replace(co_consts=(bounds,)))
