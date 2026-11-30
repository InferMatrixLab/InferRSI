"""The pinned Triton-Ascend JIT and NPU launch boundary."""

from __future__ import annotations

import linecache
import os
from collections import defaultdict
from contextlib import contextmanager
from ctypes import CDLL, POINTER, byref, c_int, c_void_p
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from types import ModuleType, SimpleNamespace

from ...protocol import BoxError, encode, source_hash
from .triton_profile import (
    BLOCK,
    CHANNELS,
    CONSTANTS,
    HIDDEN,
    IHC_KERNEL,
    OPTIONS,
    POINTERS,
    TritonBinary,
    TritonRuntime,
)


def _file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _toolchain():
    from triton.backends.ascend.utils import (
        _get_bisheng_path,
        _get_bishengir_opt_path,
        _get_npucompiler_path,
        _get_triton_mlir_opt_path,
    )

    return (
        _get_bisheng_path(),
        _get_npucompiler_path()[0],
        _get_bishengir_opt_path()[0],
        _get_triton_mlir_opt_path(),
    )


def _compiler_hash():
    return source_hash(":".join(_file_hash(path) for path in _toolchain()))


def _live_target():
    from triton.backends.ascend.driver import NPUDriver
    from triton.backends.ascend.utils import get_cann_version
    from triton.compiler.compiler import make_backend
    from triton.runtime.driver import driver

    target = driver.active.get_current_target()
    if not isinstance(driver.active, NPUDriver) or target.backend != "npu":
        raise BoxError("restart_required", "active driver is outside Triton-Ascend")
    backend = make_backend(target)
    cann = get_cann_version()
    runtime = TritonRuntime(
        target.arch,
        _compiler_hash(),
        source_hash(backend.hash()),
        ".".join(map(str, cann)) if cann else "",
        version("triton-ascend"),
        version("torch-npu"),
    )
    return target, type(backend), runtime


def measure_triton_runtime():
    """Measure the same live device and compiler identity enrollment will require."""
    runtime = _live_target()[2]
    runtime.validate()
    return runtime


class NativeTriton:
    """Load Triton only inside the owned worker's device context."""

    def __init__(self, worker, profile):
        import torch
        import triton
        from triton.compiler.compiler import ASTSource, CompiledKernel
        from triton.runtime.cache import FileCacheManager
        from triton.runtime.driver import driver
        from triton.runtime.jit import JITFunction

        self.worker, self.profile = worker, profile
        self.torch, self.triton = torch, triton
        self.driver, self.knobs = driver, triton.knobs
        self.jit_type, self.binary_type, self.source_type = JITFunction, CompiledKernel, ASTSource
        self.cache_type = FileCacheManager
        self.device = worker.device.index
        self.target, self.backend_type, self.runtime = _live_target()
        self.cache_root = Path(self.knobs.cache.dir).resolve()
        self.launcher = None
        self.sources = {}
        if self.runtime != profile.runtime:
            raise BoxError("restart_required", "live compiler, CANN or native SoC differs")
        # The pinned NPU driver has already loaded this CANN library.
        library = CDLL("libascendcl.so", mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
        self._current = library.aclrtGetCurrentContext
        self._current.argtypes = [POINTER(c_void_p)]
        self._current.restype = c_int
        self._unload = library.aclrtBinaryUnLoad
        self._unload.argtypes = [c_void_p]
        self._unload.restype = c_int
        self.context = self._context()
        self.verify_context()

    def verify_compiler(self):
        self.verify_context()
        if _compiler_hash() != self.runtime.compiler_sha256:
            raise BoxError("restart_required", "Triton toolchain changed since enrollment")

    def _context(self):
        context = c_void_p()
        if self._current(byref(context)) != 0 or not context.value:
            raise BoxError("in_doubt", "CANN did not prove the current device context")
        return context.value

    def verify_context(self):
        from triton.knobs import HookChain
        from triton.runtime._async_compile import active_mode

        runtime = self.knobs.runtime
        hooks = (
            runtime.kernel_load_start_hook,
            runtime.kernel_load_end_hook,
            runtime.launch_enter_hook,
            runtime.launch_exit_hook,
        )
        if (
            self.worker.device.type != "npu"
            or self.driver.active.get_current_device() != self.device
            or self.driver.active.get_current_target() != self.target
            or self._context() != self.context
            or runtime.interpret
            or runtime.debug
            or runtime.override_arch is not None
            or runtime.jit_cache_hook is not None
            or runtime.jit_post_compile_hook is not None
            or runtime.add_stages_inspection_hook is not None
            or any(type(hook) is not HookChain or hook.calls for hook in hooks)
            or self.knobs.compilation.override
            or self.knobs.compilation.dump_ir
            or self.knobs.compilation.instrumentation_mode
            or self.knobs.compilation.listener is not None
            or active_mode.get() is not None
            or self.knobs.cache.manager_class not in (None, self.cache_type)
            or self.knobs.cache.remote_manager_class is not None
            or os.environ.get("TRITON_COMPILE_ONLY", "").lower() not in ("", "0", "false")
            or any(linecache.cache.get(name) != entry for name, entry in self.sources.items())
        ):
            raise BoxError(
                "restart_required", "active Triton runtime cannot isolate the registered launch"
            )

    @contextmanager
    def compilation_cache(self, directory):
        self.verify_context()
        with self.knobs.cache.scope():
            self.knobs.cache.dir = str(directory)
            if Path(self.knobs.cache.dir).resolve() != directory.resolve():
                raise BoxError("in_doubt", "Triton did not install the private generation cache")
            yield

    def clone(self, path, source, name):
        # Only the registered definition is compiled here. It sees no engine
        # globals or imports from the submitted module.
        path.write_text(source, encoding="utf-8")
        filename = f"/__inferrsi__/hy4-ihc/{source_hash(source)}/ihc.py"
        entry = (len(source), None, source.splitlines(keepends=True), filename)
        if filename in linecache.cache and linecache.cache[filename] != entry:
            raise BoxError("in_doubt", "private iHC compiler source filename lost its identity")
        linecache.cache[filename] = self.sources[filename] = entry
        module = ModuleType(name)
        namespace = vars(module)
        namespace.update(triton=self.triton, tl=self.triton.language, __file__=str(path))
        exec(compile(source, filename, "exec", dont_inherit=True), namespace)
        return module, namespace[IHC_KERNEL]

    def verify_jit(self, jit):
        if (
            type(jit) is not self.jit_type
            or jit.debug
            or jit.noinline is not None
            or jit.launch_metadata is not None
            or jit.version is not None
            or jit.do_not_specialize
            or jit.do_not_specialize_on_alignment
            or jit.pre_run_hooks
            or type(jit.device_caches) is not defaultdict
            or getattr(jit.device_caches.default_factory, "__self__", None) is not jit
            or set(jit.device_caches) - {self.device}
        ):
            raise BoxError("restart_required", "iHC target is not the registered bare JIT")

    def caches(self, jit, *, initialize=False):
        self.verify_jit(jit)
        if initialize:
            row = jit.device_caches[self.device]
        else:
            row = jit.device_caches.get(self.device)
        if (
            type(row) is not tuple
            or len(row) != 5
            or type(row[0]) is not dict
            or type(row[1]) is not dict
            or row[0] is row[1]
            or row[2] != self.target
            or type(row[3]) is not self.backend_type
            or row[3].target != self.target
            or not callable(row[4])
        ):
            raise BoxError("binding_mismatch", "unexpected iHC compile or specialization cache")
        return row

    def empty_marker(self):
        return self.torch.zeros(1, dtype=self.torch.int32, device=self.worker.device)

    def is_capturing(self):
        return self.torch.npu.is_current_stream_capturing()

    def example(self, tokens):
        torch = self.torch
        return (
            torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=self.worker.device),
            torch.empty(
                (tokens, CHANNELS, HIDDEN), dtype=torch.bfloat16, device=self.worker.device
            ),
            torch.empty((tokens, CHANNELS), dtype=torch.float32, device=self.worker.device),
        )

    def arguments(self, hidden, residual, gates, marker):
        torch = self.torch
        tokens = hidden.shape[0]
        if (
            tokens <= 0
            or (marker is not None and tokens not in self.profile.token_counts)
            or tuple(hidden.shape) != (tokens, HIDDEN)
            or tuple(residual.shape) != (tokens, CHANNELS, HIDDEN)
            or tuple(gates.shape) != (tokens, CHANNELS)
            or hidden.dtype != torch.bfloat16
            or residual.dtype != torch.bfloat16
            or gates.dtype != torch.float32
            or any(
                tensor.device != self.worker.device or not tensor.is_contiguous()
                for tensor in (hidden, residual, gates)
            )
        ):
            raise BoxError("restart_required", "iHC launch inputs are outside the registered ABI")
        output = torch.empty_like(residual)
        pointers = (hidden, residual, gates, output)
        if marker is not None:
            pointers += (marker,)
        return output, pointers + (HIDDEN, CHANNELS, BLOCK), (tokens, CHANNELS, HIDDEN // BLOCK)

    def binding(self, jit, row, args, *, candidate):
        _, _, _, backend, binder = row
        kwargs = {
            **OPTIONS,
            "debug": False,
            "instrumentation_mode": self.knobs.compilation.instrumentation_mode,
        }
        bound, specialization, launch_options = binder(*args, **kwargs)
        parsed, signature, constants, attrs = jit._pack_args(
            backend, kwargs, bound, specialization, launch_options
        )
        pointers = {**POINTERS, **({"marker": "*i32"} if candidate else {})}
        keys = tuple({**pointers, **CONSTANTS})
        if (
            tuple(bound) != keys
            or signature != {**pointers, **{key: "constexpr" for key in CONSTANTS}}
            or constants
            != {(index,): CONSTANTS[key] for index, key in enumerate(keys) if key in CONSTANTS}
            or any(
                type(getattr(parsed, key, None)) is not type(value) or getattr(parsed, key) != value
                for key, value in OPTIONS.items()
            )
        ):
            raise BoxError("binding_mismatch", "native iHC binder returned a different ABI")
        return (tuple(specialization), str(launch_options)), signature, constants, attrs, parsed

    def binary(self, jit, compiled, binding):
        _, signature, constants, attrs, options = binding
        if (
            type(compiled) is not self.binary_type
            or type(compiled.src) is not self.source_type
            or compiled.src.fn is not jit
            or compiled.src.signature != signature
            or compiled.src.constants != constants
            or compiled.src.attrs != attrs
            or compiled.metadata.target != self.target
            or compiled.metadata.kernel_name != IHC_KERNEL
            or compiled.kernel is not compiled.asm.get("npubin")
            or type(compiled.kernel) is not bytes
            or not compiled.kernel
        ):
            raise BoxError("binding_mismatch", "loaded iHC npubin is not the bound specialization")
        specialization = sha256(
            encode(
                {
                    "signature": signature,
                    "constants": sorted(constants.items()),
                    "attrs": sorted(attrs.items()),
                    "options": options.hash(),
                }
            )
        ).hexdigest()
        return TritonBinary(
            specialization,
            compiled.hash,
            sha256(compiled.kernel).hexdigest(),
            compiled.metadata.kernel_name,
        )

    def warmup(self, jit, grid, args):
        return jit.run(*args, grid=grid, warmup=True, **OPTIONS)

    @staticmethod
    def verify_disk_binary(compiled):
        files = [file for name, file in compiled.metadata_group.items() if name.endswith(".npubin")]
        if len(files) != 1 or Path(files[0]).read_bytes() != compiled.kernel:
            raise BoxError("in_doubt", "private iHC npubin bytes changed after compilation")

    def preload(self, compiled, *, candidate=False):
        # CompiledKernel.run calls the pinned driver's load_binary with precisely
        # compiled.kernel and leaves the native function used by the launcher.
        if not candidate:
            _ = compiled.run
            return self.handles(compiled)
        if Path(self.knobs.cache.dir).resolve() != self.cache_root:
            raise BoxError("in_doubt", "native launcher is outside its stable worker cache")
        from triton.backends.ascend.driver import (
            NPULauncher,
            generate_npu_header_src,
            make_launcher,
        )

        signature = {
            compiled.src.fn.arg_names.index(name): kind
            for name, kind in compiled.src.signature.items()
        }
        signature_key = source_hash(
            generate_npu_header_src()
            + "\0"
            + make_launcher(compiled.src.constants, signature, compiled.metadata)
        )
        if self.launcher is None:
            launcher = compiled.run
            if type(launcher) is not NPULauncher:
                raise BoxError("in_doubt", "native iHC launcher has the wrong ABI")
            handles = self.handles(compiled)
            path = Path(launcher.get_launcher_so_path()).resolve(strict=True)
            if not path.is_relative_to(self.cache_root):
                raise BoxError("in_doubt", "iHC launcher loaded outside its stable worker cache")
            launch_abi = SimpleNamespace(compile_only=False, launch=launcher.launch)

            def launch(*args):
                return NPULauncher.__call__(launch_abi, *args)

            compiled._run = launch
            self.launcher = (signature_key, launch, path, _file_hash(path))
            return handles
        expected, launcher, path, digest = self.launcher
        if signature_key != expected or _file_hash(path) != digest:
            raise BoxError("restart_required", "candidate requires a different iHC launcher ABI")
        if (
            compiled.metadata.shared
            > self.driver.active.utils.get_device_properties(self.device)["max_shared_mem"]
        ):
            raise BoxError("restart_required", "iHC launcher requires a different device workspace")
        # Reuse the loaded host launcher. A second NPULauncher would load the
        # extension again. The device binary still receives a new CANN handle.
        (
            compiled.module,
            compiled.function,
            compiled.n_regs,
            compiled.n_spills,
            compiled.n_max_threads,
        ) = self.driver.active.utils.load_binary(
            compiled.metadata.kernel_name,
            compiled.kernel,
            compiled.metadata.shared,
            self.device,
            compiled.metadata.mix_mode,
        )
        compiled._run = launcher
        return self.handles(compiled)

    def unload(self, compiled, handles):
        self.verify_context()
        self.synchronize()
        if self.handles(compiled) != handles or self._unload(c_void_p(handles[0])) != 0:
            raise BoxError("in_doubt", "CANN could not retire the owned iHC binary")
        compiled.module = compiled.function = compiled._run = None

    @staticmethod
    def handles(compiled):
        if (
            type(compiled.module) is not int
            or compiled.module <= 0
            or type(compiled.function) is not int
            or compiled.function <= 0
        ):
            raise BoxError("in_doubt", "native iHC binary was not loaded")
        return compiled.module, compiled.function

    def launch_compiled(self, compiled, item, grid, args):
        stream = self.driver.active.get_current_stream(self.device)
        metadata = compiled.launch_metadata(grid, stream, *args)
        item.launcher(
            *grid,
            stream,
            item.handles[1],
            compiled.packed_metadata,
            metadata,
            self.knobs.runtime.launch_enter_hook,
            self.knobs.runtime.launch_exit_hook,
            *args,
        )

    def synchronize(self):
        self.worker.synchronize_device()

    def nd_marker(self, marker, *, clear=False):
        self.synchronize()
        if clear:
            marker.zero_()
            self.synchronize()
        return int(marker.item())
