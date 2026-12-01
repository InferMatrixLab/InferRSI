"""Enable the opt-in Box hook and run the next sitecustomize on the Python path."""

import importlib
import os
import sys
from importlib.machinery import PathFinder
from pathlib import Path


def _chain():
    here = Path(__file__).resolve()
    for entry in sys.path:
        spec = PathFinder.find_spec("sitecustomize", [entry or os.getcwd()])
        if spec and spec.loader and spec.origin and Path(spec.origin).resolve() != here:
            module = sys.modules[__name__]
            module.__spec__, module.__loader__, module.__file__ = spec, spec.loader, spec.origin
            spec.loader.exec_module(module)
            break


if os.environ.get("INFERRSI_BOX_SOCKET"):
    importlib.import_module("inferrsi.box.repos.vllm_common.core_hook").install()
_chain()
