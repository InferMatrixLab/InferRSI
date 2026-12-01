"""CPU stand-ins for native JIT source updates, compilation, and launch hooks."""

import ast
import inspect
from collections import defaultdict
from textwrap import dedent


class FakeJit:
    def __init__(self, fn):
        self.fn = fn
        self.raw_src, self.starting_line_number = inspect.getsourcelines(fn)
        lines = dedent("".join(self.raw_src))
        self._src = lines[lines.index("def ") :]
        self.def_file_line_number = fn.__code__.co_firstlineno + 1
        self.pre_run_hooks = []
        self.device_caches = defaultdict(lambda: ({}, {}, "binder"))
        self.used_global_vals = {}
        self.hash = None
        self.compiles = 0

    def parse(self):
        return ast.parse(self._src)

    def _unsafe_update_src(self, value):
        self._src = value
        self.hash = None
        self.device_caches.clear()
        self.used_global_vals.clear()

    def implementation(self):
        namespace = self.fn.__globals__.copy()
        for node in ast.walk(self.parse()):
            if isinstance(node, ast.Name):
                binding = namespace.get(node.id)
                if isinstance(binding, FakeTuner):
                    binding = binding.fn
                if isinstance(binding, FakeJit) and binding is not self:
                    namespace[node.id] = binding.implementation()
        exec(self._src, namespace)
        return namespace[self.fn.__name__]

    def __call__(self, *args):
        return self.implementation()(*args)

    def run(self, *args):
        for hook in self.pre_run_hooks:
            hook(*args)
        cache = self.device_caches[0][0]
        if "binary" not in cache:
            cache["binary"] = self.implementation()
            self.used_global_vals["source"] = self._src
            self.hash = self._src
            self.compiles += 1
        return cache["binary"](*args)


class FakeTuner:
    def __init__(self, fn):
        self.fn = fn
        self.cache = {}

    def __call__(self, *args):
        return self.fn(*args)

    def run(self, *args):
        self.cache.setdefault(args, object())
        return self.fn.run(*args)
