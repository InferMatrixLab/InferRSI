"""Locate the two installed packages before allowing a new CO-RSI attempt."""

import platform
import sys
import sysconfig
from hashlib import sha256
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path

import inferrsi

# Sorted paths and content hashes of corsi/ from the pinned wheel in verified-wheels.md.
REVISION = "2b6556770586e130d79762999679bf1f0e49e21b"
PAYLOAD = "a9f02fb687fcd7a58df4b6bab1836b1ab9e7eb69be3c62788f155e358bd9477a"
REPAIR = ("Install profile=corsi with hashes in a fresh Linux x86_64 CPython 3.11 venv "
          "and run python -m pip check. Keep any existing state.")


def _payload(root):
    digest = sha256()
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix()):
        if "__pycache__" in path.parts or path.is_dir():
            continue
        digest.update(path.relative_to(root.parent).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def check():
    try:
        return _locate()
    except (OSError, ValueError, TypeError, LookupError) as exc:
        raise ImportError(str(exc)) from exc


def _locate():
    if (sys.platform != "linux" or platform.machine() != "x86_64"
            or sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 11)):
        raise ValueError("unsupported CO-RSI platform")
    installed = Path(sysconfig.get_path("purelib")).resolve()
    result = {}
    for name, version in (("corsi", "0.0.1"), ("inferrsi", inferrsi.__version__)):
        dist = distribution(name)
        spec = find_spec(name)
        expected = installed / name / "__init__.py"
        if dist.version != version:
            raise ValueError(f"expected {name} {version}, found {dist.version}")
        if (not spec or not spec.origin or Path(spec.origin).resolve() != expected
                or Path(dist.locate_file(f"{name}/__init__.py")).resolve() != expected
                or not expected.is_file()):
            raise ValueError(f"unexpected {name} module path")
        if name in sys.modules:
            actual = getattr(sys.modules[name], "__file__", None)
            if not actual or Path(actual).resolve() != expected:
                raise ValueError(f"unexpected loaded {name} module path")
        result[name] = {"module": str(expected), "version": dist.version}
    if _payload(installed / "corsi") != PAYLOAD:
        raise ValueError("unexpected CO-RSI package contents")
    result["corsi"]["revision"] = REVISION
    return result
