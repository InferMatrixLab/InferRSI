"""Actual scorer context and fixed local artifact bindings for classic VBench."""

import json
import os
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from ..artifacts import sha256
from . import vbench

BOOTSTRAP = """import importlib.util, runpy, sys
package = sys.argv[1]
spec = importlib.util.spec_from_file_location(
    'inferrsi', package + '/__init__.py', submodule_search_locations=[package])
module = importlib.util.module_from_spec(spec)
sys.modules['inferrsi'] = module
spec.loader.exec_module(module)
entry = sys.argv[2]
sys.argv = sys.argv[2:]
runpy.run_path(entry, run_name='__main__')
"""
CACHE_FILES = (
    "clip_model/ViT-B-32.pt", "clip_model/ViT-L-14.pt",
    "umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth", "amt_model/amt-s.pth",
    "raft_model/models/raft-things.pth", "dino_model/dino_vitbase16_pretrain.pth",
    "dino_model/facebookresearch_dino_main/hubconf.py",
    "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth",
    "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth", "grit_model/grit_b_densecap_objectdet.pth",
    "caption_model/tag2text_swin_14m.pth", "ViCLIP/ViClip-InternVid-10M-FLT.pth",
    "ViCLIP/bpe_simple_vocab_16e6.txt.gz",
)


def scorer_command(protocol, arguments, *, python, scratch, entry="score.py"):
    return (python, "-I", "-B", "-X", "pycache_prefix=" + str(scratch / "pycache"), "-c",
            BOOTSTRAP, str(Path(__file__).resolve().parents[2]), str(protocol / entry),
            *arguments)


def runtime_tree(root, excluded=()):
    root = Path(root)
    if root.is_file():
        return {"sha256": sha256(root), "execute_bits": root.stat().st_mode & 0o111}
    files = {}
    for parent, directories, names in os.walk(root):
        directories[:] = sorted(d for d in directories if d not in
                                {"__pycache__", ".git", ".pytest_cache"}
                                and not any((Path(parent) / d).is_relative_to(path)
                                            for path in excluded))
        for name in directories:
            if (Path(parent) / name).is_symlink():
                raise ValueError("Scoring runtime directory links must be materialized")
        for name in sorted(names):
            path = Path(parent) / name
            if (not path.is_file()
                    or any(path.is_relative_to(exclude) for exclude in excluded)):
                continue
            files[path.relative_to(root).as_posix()] = {
                "sha256": sha256(path), "execute_bits": path.stat().st_mode & 0o111,
                "link_target": os.readlink(path) if path.is_symlink() else None,
            }
    return {"sha256": vbench.digest(files), "files": len(files)}


def imported_paths():
    paths = []
    for module in tuple(sys.modules.values()):
        namespace = vars(module) if module is not None else {}
        paths.extend(Path(entry).resolve() for entry in namespace.get("__path__", ()))
        origin = namespace.get("__file__")
        if origin:
            path = Path(origin).resolve()
            paths.append(path)
    # Every package path and origin is checked by runtime_identity. Keeping
    # redundant covered origins avoids quadratic comparisons while preserving
    # the same coverage requirement, including origins imported before parents.
    return list(dict.fromkeys(paths))


def editable_roots():
    roots = set()
    for distribution in metadata.distributions(path=sys.path):
        document = distribution.read_text("direct_url.json")
        if not document:
            continue
        direct = json.loads(document)
        if direct.get("dir_info", {}).get("editable") is not True:
            continue
        url = urlsplit(direct["url"])
        if url.scheme != "file" or url.netloc not in ("", "localhost"):
            raise ValueError("Editable scorer dependencies require local installation roots")
        roots.add(Path(url2pathname(url.path)).resolve())
    for entry in sys.path:
        directory = Path(entry)
        if directory.is_dir():
            for link in directory.glob("*.egg-link"):
                root = Path(link.read_text(encoding="utf-8").splitlines()[0])
                roots.add((directory / root).resolve())
    if any(not root.is_dir() for root in roots):
        raise ValueError("An installed editable scorer root is unavailable")
    return sorted(roots)


def runtime_identity(protocol, cache, *, extra_roots=()):
    roots = {}
    excluded = (protocol.resolve(), cache.resolve())
    order = [str(Path(entry).resolve()) for entry in sys.path
             if not any(Path(entry).resolve().is_relative_to(root) for root in excluded)]
    declared = [Path(entry).resolve() for entry in extra_roots]
    if any(not root.is_dir() for root in declared):
        raise ValueError("Explicit scorer runtime roots must be existing directories")
    paths = list(dict.fromkeys([Path(entry).resolve() for entry in sys.path]
                              + [Path(__file__).resolve().parents[2]]
                              + editable_roots() + declared))
    for imported in imported_paths():
        if (imported.exists() and not any(imported.is_relative_to(root)
                                         for root in (*paths, *excluded))):
            raise ValueError("Imported scorer source is outside qualified runtime roots: "
                             + str(imported) + "; register its editable install or use "
                             "--scorer-runtime-root before preparation")
    for path in paths:
        if any(path.is_relative_to(root) for root in excluded):
            continue
        key = str(path)
        # The stdlib root can contain site-packages; hash each tree only once.
        if key not in roots and not any(path != other and path.is_relative_to(other)
                                        for other in paths if other.is_dir()):
            roots[key] = runtime_tree(path, excluded) if path.exists() else None
    tools = {}
    for name in ("ffmpeg", "ffprobe"):
        executable = shutil.which(name)
        tools[name] = ({"path": str(Path(executable).resolve()), "sha256": sha256(executable)}
                       if executable else None)
    return {"python": {"executable": str(Path(sys.executable).resolve()),
                        "sha256": sha256(sys.executable), "version": sys.version,
                        "prefix": sys.prefix, "base_prefix": sys.base_prefix,
                        "isolated": sys.flags.isolated,
                        "bytecode": "fresh_prefix_no_write"},
            "search_order": order, "search_roots": roots, "decoders": tools,
            "platform": [platform.system(), platform.release(), platform.machine()],
            "environment": {name: os.environ.get(name) for name in (
                "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                "ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES",
                "ASCEND_DEVICE_ID", "DEVICE_ID", "LOCAL_RANK",
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "WORLD_SIZE", "RANK")}}


def cache_snapshot(path):
    path = Path(path).resolve()
    files = vbench.executable_files_identity(path)
    missing = set(CACHE_FILES) - files.keys()
    if missing:
        raise ValueError("Prepared scorer cache is missing artifacts: "
                         + ", ".join(str(path / name) for name in sorted(missing)))
    return {"path": str(path), "files": files}


def fixed_bindings(plan, protocol):
    cache = Path(plan["scorer_cache"]["path"])
    actual = cache_snapshot(cache)
    if actual != plan["scorer_cache"]:
        raise ValueError("Actual scorer cache/code/weights differ from the frozen artifact set")
    def model(name):
        return str(cache / name)
    config = protocol / "scorer/vbench/third_party/amt/cfgs/AMT-S.yaml"
    if not config.is_file():
        raise ValueError("Missing frozen AMT scorer configuration")
    grit = {"model_weight": model("grit_model/grit_b_densecap_objectdet.pth")}
    viclip = {"pretrain": model("ViCLIP/ViClip-InternVid-10M-FLT.pth")}
    bindings = {
        "background_consistency": [model("clip_model/ViT-B-32.pt"), False],
        "human_action": [model("umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth")],
        "temporal_flickering": [],
        "motion_smoothness": {"config": str(config), "ckpt": model("amt_model/amt-s.pth")},
        "dynamic_degree": {"model": model("raft_model/models/raft-things.pth")},
        "subject_consistency": {"repo_or_dir": model("dino_model/facebookresearch_dino_main") + "/",
                                "path": model("dino_model/dino_vitbase16_pretrain.pth"),
                                "model": "dino_vitb16", "source": "local", "read_frame": False},
        "aesthetic_quality": [model("clip_model/ViT-L-14.pt"), model("aesthetic_model/emb_reader")],
        "imaging_quality": {"model_path": model("pyiqa_model/musiq_spaq_ckpt-358bb6af.pth")},
        "scene": {"pretrained": model("caption_model/tag2text_swin_14m.pth"),
                  "image_size": 384, "vit": "swin_b"},
        "appearance_style": {"name": model("clip_model/ViT-B-32.pt")},
        **{name: dict(grit) for name in ("object_class", "multiple_objects", "color",
                                       "spatial_relationship")},
        **{name: dict(viclip) for name in ("temporal_style", "overall_consistency")},
    }
    normalized = {**bindings, "motion_smoothness": {
        "config": "protocol:scorer/vbench/third_party/amt/cfgs/AMT-S.yaml",
        "config_sha256": sha256(config), "ckpt": model("amt_model/amt-s.pth")}}
    return bindings, {"cache_path": str(cache), "cache_sha256": vbench.digest(actual["files"]),
                      "bindings": normalized,
                      "scorer_source_sha256": vbench.digest(
                          vbench.executable_files_identity(protocol / "scorer/vbench"))}


def worker_environment(plan, scratch):
    cache = Path(plan["scorer_cache"]["path"])
    selected = os.environ.get("VBENCH_CACHE_DIR")
    if selected and Path(selected).resolve() != cache.resolve():
        raise ValueError("Selected VBench cache differs from the frozen scorer cache")
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment.update(VBENCH_CACHE_DIR=str(cache), TORCH_HOME=str(cache / "torch"),
                       HF_HOME=str(cache / "huggingface"),
                       HF_HUB_CACHE=str(cache / "huggingface/hub"),
                       HF_ASSETS_CACHE=str(cache / "huggingface/assets"),
                       TRANSFORMERS_CACHE=str(cache / "huggingface/hub"),
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       HOME=str(scratch / "home"), USERPROFILE=str(scratch / "home"),
                       XDG_CACHE_HOME=str(scratch / "cache"),
                       CUDA_CACHE_PATH=str(scratch / "cuda"),
                       TORCH_EXTENSIONS_DIR=str(scratch / "extensions"),
                       TRITON_CACHE_DIR=str(scratch / "triton"))
    return environment


def block_implicit_downloads():
    allowed = {str(Path(value).resolve()) for name in ("ffmpeg", "ffprobe")
               if (value := shutil.which(name))}

    def guard(event, arguments):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "urllib.Request",
                     "os.system"}:
            raise RuntimeError("Scoring workers require offline, preloaded artifacts")
        if event in {"subprocess.Popen", "os.exec", "os.posix_spawn"}:
            executable = shutil.which(os.fsdecode(arguments[0]))
            if not executable or str(Path(executable).resolve()) not in allowed:
                raise RuntimeError("Scoring workers may launch only the frozen media decoders")

    sys.addaudithook(guard)
