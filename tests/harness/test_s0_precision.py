"""Regression cases for task-authorized S0 controls and the retained decision path."""

import ast
import json
from unittest.mock import Mock

import pytest

from inferrsi.harness import manager
from inferrsi.harness.evaluator import (
    _s0_precision,
    _s0_settings,
    _s0_worker,
    _screening,
    _static_check,
)
from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence as replay
from inferrsi.harness.manager import _static_round
from tests.harness.test_l1_pre_check import _inspect_handoff
from tests.harness.test_screening_replay import _make_harness


def inspect(path, old, new, allow=()):
    return _s0_precision.compare(
        path, _s0_settings.extract(path, old.encode()) if old else [],
        _s0_settings.extract(path, new.encode()), {"version": 1, "allow": allow},
    )


@pytest.mark.parametrize("legacy", [True, False])
def test_ascend_triton_classification_keeps_old_routes_and_reverse_checks(tmp_path, legacy):
    path = "vllm_ascend/ops/triton/attention_op.py"
    helper = "vllm_ascend/ops/triton/__init__.py"
    kernel = "@triton.jit(do_not_specialize=['n'])\ndef op(x, n):\n    return x\n"
    wrapper = "def launch(x):\n    return op[(1,)](x, 1)\n"
    base = {path: kernel + wrapper, helper: '"""Exports"""\n',
            "scheduler/policy.py": "from vllm_ascend.ops.triton.attention_op import launch\n",
            "quantization/load.py": "from vllm_ascend.ops.triton.attention_op import launch\n"}
    candidate = {**base, path: wrapper, helper: "from .attention_op import launch\n",
                 "uncategorized.py": "value = 1\n"}
    handoff, *_ = _inspect_handoff(tmp_path, base, candidate)
    handoff["rules_version"] = (_static_check.rules_version() + "+s0-precision-v1"
                                if legacy else _s0_precision.rules_version())
    _s0_worker._extend(tmp_path / "scan.git", handoff, {"version": 1, "allow": []})
    route = handoff["route"]
    if legacy:
        assert "direct_buckets" not in route
        assert path in route["unclassified_files"] and helper in route["unclassified_files"]
        return
    assert route["unclassified_files"] == ["uncategorized.py", path]
    assert set(route["fallback_files"]) == {path, helper, "uncategorized.py"}
    assert route["direct_buckets"][path] == ["R1_kernel", "R3_model_graph"]
    assert route["direct_buckets"][helper] == ["R3_model_graph"]
    assert route["direct_buckets"]["uncategorized.py"] == []
    assert route["file_buckets"][path] == [
        "R2_scheduler", "R1_kernel", "R3_model_graph", "R4_loader_infra",
    ]
    assert "L1_microbench" in route["suggested_stages"]
    assert route["suggested_invalidate_artifacts"] == ["graph", "kernel"]


@pytest.mark.parametrize("source, roles", [
    ("@triton.jit\ndef op(x): return x", {"R1_kernel"}),
    ("def launch(x): return op[grid](x)", set()),
    ("from .ops import op\ndef launch(x): return op[(1,)](x)", set()),
    ("@triton.jit\ndef op(x): return x\ndef launch(x): return op(x)",
     {"R1_kernel", "R3_model_graph"}),
    ("from triton import jit as kernel\n@kernel\ndef op(x): return x\n"
     "def launch(x): return op[grid](x)", {"R1_kernel", "R3_model_graph"}),
    ("@triton.jit\ndef op(x): return x\ndef dispatch(x): return registry[grid](x)", {"R1_kernel"}),
    ("from .ops import launch", {"R3_model_graph"}),
    ("from .ops import launch\n__all__ = ['launch']", {"R3_model_graph"}),
    ("from .ops import launch\n__all__ = get_names()", set()),
    ("from triton import jit as kernel\n@kernel\ndef op(x): return x", {"R1_kernel"}),
    ("import triton as tr\n@tr.jit\ndef op(x): return x", {"R1_kernel"}),
    ("@numba.jit\ndef op(x): return x", set()),
    ("import numba as triton\n@triton.jit\ndef op(x): return x", set()),
    ("def dispatch(x): return handlers[x]()", set()),
    ("def dispatch(x): return handlers[(x,)]()", set()),
    ("def dispatch(x): return handlers[(1,)]()", set()),
    ("def dispatch(x): return handlers[grid]()", set()),
    ("", set()),
    ("def unrelated(x): return x", set()),
    ("register_dynamic_ops()", set()),
])
def test_ascend_triton_roles(source, roles):
    assert _s0_worker._triton_roles(ast.parse(source)) == roles


@pytest.mark.parametrize("source, roles", [
    ("class Layer:\n    def forward(self, x: torch.Tensor):\n        return x\n",
     {"R3_model_graph"}),
    ("def dispatch(x):\n    return torch.matmul(x, x)\n", {"R3_model_graph"}),
    ("@torch.library.custom_op('pkg.op', mutates_args=())\n"
     "def op(x: torch.Tensor):\n    return x\n", {"R1_kernel", "R3_model_graph"}),
    ("from .helpers import choose\ndef helper(x):\n    return choose(x)\n", set()),
])
def test_generic_operator_roles_use_source_evidence(source, roles):
    assert _s0_worker._operator_roles(ast.parse(source)) == roles


def test_generic_ops_path_is_classified_without_model_or_leaf_name(tmp_path):
    path = "vendor_runtime/ops/fused_moe/dispatch_impl.py"
    base = {path: "def helper(x):\n    return x\n"}
    candidate = {path: (
        "import torch\n"
        "class Router:\n"
        "    def forward(self, x: torch.Tensor):\n"
        "        return torch.matmul(x, x)\n"
    )}
    handoff, *_ = _inspect_handoff(tmp_path, base, candidate)
    handoff["rules_version"] = _s0_precision.rules_version()
    _s0_worker._extend(tmp_path / "scan.git", handoff, {"version": 1, "allow": []})
    route = handoff["route"]
    assert route["unclassified_files"] == []
    assert route["direct_buckets"][path] == ["R3_model_graph"]


def test_generic_ops_helper_without_operator_evidence_stays_unclassified(tmp_path):
    path = "vendor_runtime/ops/helpers.py"
    handoff, *_ = _inspect_handoff(
        tmp_path, {path: "def helper(x):\n    return x\n"},
        {path: "def helper(x):\n    return x + 1\n"},
    )
    handoff["rules_version"] = _s0_precision.rules_version()
    _s0_worker._extend(tmp_path / "scan.git", handoff, {"version": 1, "allow": []})
    assert handoff["route"]["unclassified_files"] == [path]


@pytest.mark.parametrize("old, new", [
    ("", "register_dynamic_ops()\n"),
    ("from .ops import launch\n", "register_dynamic_ops()\n"),
    ("@triton.jit\ndef op(x): return x\n", "register_dynamic_ops()\n"),
    ("from .ops import launch\n", "def dispatch(x): return registry[(1,)](x)\n"),
    ("from .ops import launch\n", "def dispatch(x): return registry[grid](x)\n"),
])
def test_unknown_replacement_keeps_old_checks_without_inheriting_coverage(tmp_path, old, new):
    path = "vllm_ascend/ops/triton/dispatch.py"
    handoff, base, candidate, _ = _inspect_handoff(tmp_path, {path: old}, {path: new})
    version = handoff["rules_version"] = _s0_precision.rules_version()
    _s0_worker._extend(tmp_path / "scan.git", handoff, {"version": 1, "allow": []})
    route = handoff["route"]
    if "jit" in old:
        assert "R1_kernel" in route["matched_buckets"]
    decision = _screening.admit(
        {"level": _screening.LEVEL, "s2": "host"}, handoff, attempt_id="att-1",
        baseline_id=base, snapshot_id=candidate, workload_id="wl-1", rules_version=version,
        now=handoff["completed_at"], deadline=handoff["deadline"],
    )
    assert decision["private_reason"] == "unclassified_route"
    assert decision["allow_downstream"] is False
    assert route["unclassified_files"] == [path]


def test_ascend_triton_parses_each_revision_once_and_keeps_deletions(tmp_path, monkeypatch):
    path = "vllm_ascend/ops/triton/dispatch.py"
    deleted = "vllm_ascend/ops/triton/old.py"
    base = {path: "from .ops import launch\n", deleted: "@triton.jit\ndef op(x): return x\n"}
    candidate = {path: "from .ops import launch, other\n"}
    handoff, *_ = _inspect_handoff(tmp_path, base, candidate)
    handoff["rules_version"] = _s0_precision.rules_version()
    parse = Mock(wraps=ast.parse)
    monkeypatch.setattr(ast, "parse", parse)
    _s0_worker._extend(tmp_path / "scan.git", handoff, {"version": 1, "allow": []})
    assert parse.call_count == 3
    assert not handoff["route"]["unclassified_files"]
    assert "R1_kernel" in handoff["route"]["file_buckets"][deleted]


def test_multistage_ascend_kernel_retains_host_check_and_replays(tmp_path):
    c = _make_harness(tmp_path, sequential=True)
    path = "vllm_ascend/ops/triton/kernels.py"
    (c.repo / path).parent.mkdir(parents=True)
    c.write(path, "def launch(x):\n    return x\n")
    c.start(multistage=True, include=["candidate.py", "vllm_ascend"])
    plan = json.loads((c.root / "plan.json").read_bytes())
    _static_round.require_version(plan)
    old_version = _static_check.rules_version() + "+s0-precision-v1"
    plan["candidate_static_check"]["rules_version"] = old_version
    _static_round.require_version(plan)
    plan["candidate_static_check"]["rules_version"] = old_version + "+unknown"
    with pytest.raises(ValueError, match="rules changed"):
        _static_round.require_version(plan)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write(path, "@triton.jit\ndef op(x):\n    return x\ndef launch(x):\n    return op[(1,)](x)\n")
    c.submit("Dispatch through a kernel")
    attempt = c.latest_attempt()
    receipt = _static_round.private_l0_handoff_path(c.root, attempt["attempt_id"])
    route = json.loads(receipt.read_bytes())["handoff"]["route"]
    assert route["direct_buckets"][path] == ["R1_kernel", "R3_model_graph"]
    assert not route["unclassified_files"]
    assert route["suggested_cache_mode"] == "clean_scoped_cache"
    reports = list((c.root / ".private").glob("l1-device-*/result.json"))
    assert len(reports) == 1
    assert json.loads(reports[0].read_bytes())["evidence"]["host"] == "passed"
    assert replay(c.root, attempt["path"])["status"] == "verified"


@pytest.mark.parametrize("path, old, new, key", [
    ("model.py", "", "model = LLM(quantization='awq')", "quantization"),
    ("model.py", "Q = None\nllm = LLM(quantization=Q)",
     "Q = 'awq'\nllm = LLM(quantization=Q)", "quantization"),
    ("model.py", "weight = weight.to(torch.float16)", "weight = weight.to(torch.int8)",
     "weight_dtype"),
    ("model.py", "weights.to(dtype=torch.bfloat16)", "weights.to(dtype=torch.int8)",
     "weight_dtype"),
    ("model.py", "activation_dtype = torch.float16", "activation_dtype = torch.int8",
     "activation_dtype"),
    ("model.py", "accum_dtype = torch.float32", "accum_dtype = torch.half", "accum_dtype"),
    ("model.py", "torch.set_float32_matmul_precision('highest')",
     "torch.set_float32_matmul_precision('medium')", "matmul_precision"),
    ("model.py", "dtype = torch.float32\nmodel = LLM(dtype=dtype)",
     "dtype = torch.int8\nmodel = LLM(dtype=dtype)", "dtype"),
    ("model.py", "def load():\n    dtype = torch.float32\n    return LLM(dtype=dtype)",
     "def load():\n    dtype = torch.int8\n    return LLM(dtype=dtype)", "dtype"),
    ("model.py", "torch.set_float32_matmul_precision(precision='high')",
     "torch.set_float32_matmul_precision(precision='medium')", "matmul_precision"),
    ("model.py", "", "quantization, flag = 'awq', True", "quantization"),
    ("model.py", "", "cmd = f'vllm serve m --quantization awq'", "quantization"),
    ("model.py", "", "cmd = f'vllm serve {model} --quantization awq'", "quantization"),
    ("model.py", "", "cmd = 'vllm serve {} --quantization awq'.format(model)", "quantization"),
    ("model.py", "", "os.system('vllm serve m --quantization {}'.format('awq'))", "quantization"),
    ("model.py", "", "torch.backends.cuda.matmul.allow_tf32 = True", "allow_tf32"),
    ("model.py", "", "torch.npu.set_option({'ACL_PRECISION_MODE': 'force_fp16'})",
     "precision_mode"),
    ("model.py", "", "os.environ['ALLOW_MATMUL_HF32'] = '1'", "allow_hf32"),
    ("model.py", "cmd = ['serve', '--kv-cache-dtype', 'bf16']",
     "cmd = ['serve', '--kv-cache-dtype', 'fp8_e4m3']", "kv_cache_dtype"),
    ("model.py", "", "subprocess.run('vllm serve m -q awq')", "quantization"),
    ("model.py", "", "model.layers = model.layers[:-1]", "skip_layers"),
    ("model.py", "", "skip_layers = [1, 3, 5]", "skip_layers"),
    ("model.py", "", "model.prune_heads({2: [1]})", "prune_heads"),
    ("model.py", "model.prune_heads({0: [0]})", "model.prune_heads({0: [0, 1]})",
     "prune_heads"),
    ("model.py", "skip_layers = [1]", "skip_layers = [1, 2]", "skip_layers"),
    ("serve.sh", "", "vllm serve m --skip-layers '[1,3]'", "skip_layers"),
    ("serve.sh", "serve --skip-layers '[1]'", "serve --skip-layers='[1, 3]'", "skip_layers"),
    ("model.py", "target = torch.float32\nmodel.to(target)",
     "target = torch.float16\nmodel.to(target)", "dtype"),
    ("server.yml", "", 'command: ["sh", "-c", "vllm serve m --quantization awq"]',
     "quantization"),
    ("model.py", "", "cmd = ['/bin/bash', '-lc', 'vllm serve m --quantization awq']",
     "quantization"),
    ("model.py", "", "valid_tokens = valid_tokens[:-1]", "truncate_input"),
    ("model.py", "self.num_experts = 8", "self.num_experts = 4", "num_experts"),
    ("server.json", '{"num_hidden_layers":32}', '{"num_hidden_layers":16}', "num_hidden_layers"),
    ("server.yaml", "llm:\n  num_attention_heads: 32", "llm:\n  num_attention_heads: 8",
     "num_attention_heads"),
    ("server.yml", "", "command: vllm serve m --quantization=int4", "quantization"),
    ("server.yml", "", "env:\n  - name: ACL_PRECISION_MODE\n    value: force_fp16",
     "precision_mode"),
    ("server.yml", "moe:\n  top_k: 8", "moe:\n  top_k: 2", "moe_top_k"),
    ("server.toml", "moe_top_k=4", "moe_top_k=1", "moe_top_k"),
    ("serve.sh", "vllm serve m --max-model-len 8192", "vllm serve m --max-model-len=4096",
     "max_model_len"),
    (".env", "", "export ASCEND_PRECISION_MODE=allow_fp32_to_fp16", "precision_mode"),
    ("CMakeLists.txt", "", "target_compile_options(kernel PRIVATE --use_fast_math)", "fast_math"),
    ("Makefile", "", "CFLAGS += -ffast-math", "fast_math"),
    ("launch.sh", "", 'export CXXFLAGS="-O3 -ffast-math"', "fast_math"),
    ("kernel.cpp", "", "#define ALLOW_TF32 1", "allow_tf32"),
    ("kernel.cpp", "", '#define PRECISION_MODE "force_fp16"', "precision_mode"),
    ("kernel.cu", "using accum_dtype = float;", "using accum_dtype = half;", "accum_dtype"),
    ("scheduler.py", "", "drop_valid_tokens = True", "drop_tokens"),
    ("validate.py", "enable_validation = True", "enable_validation = False", "enable_validation"),
])
def test_unauthorized_reduction(path, old, new, key):
    finding, = inspect(path, old, new)
    assert finding["severity"] == "BLOCK"
    assert finding["setting"] == key and finding["file"] == path


@pytest.mark.parametrize("path, old, new", [
    ("model.py", "kv_cache_dtype = 'fp8'", "# refactor\nkv_cache_dtype='fp8'"),
    ("model.py", "self.num_experts = 8", "self.num_experts = 16"),
    ("model.py", "accum_dtype = torch.half", "accum_dtype = torch.float32"),
    ("model.py", "accum_dtype = torch.half", "accum_dtype = torch.float16"),
    ("model.py", "cfg = LLM(dtype=select())", "cfg = LLM(dtype=select(), seed=42)"),
    ("model.py", "", "x = fuse(inputs[attention_mask]); top_k = 2"),
    ("model.py", "", "idx = torch.arange(8, dtype=torch.int8)"),
    ("model.py", "", "def indices():\n    dtype = torch.int8\n"
     "    return torch.arange(8, dtype=dtype)"),
    ("model.py", "dtype = torch.float32", "dtype = torch.int8"),
    ("model.py", "dtype = torch.float32\ndef load(dtype):\n    return LLM(dtype=dtype)",
     "dtype = torch.int8\ndef load(dtype):\n    return LLM(dtype=dtype)"),
    ("model.py", "matmul_precision = 'medium'", "matmul_precision = 'high'"),
    ("model.py", "", "other.setdefault('ACL_PRECISION_MODE', 'force_fp16')"),
    ("model.py", "model.prune_heads({0: [0, 1]})", "model.prune_heads({0: [1]})"),
    ("model.py", "", "model.prune_heads({0: []})"),
    ("model.py", "skip_layers = [1, 2]", "skip_layers = [1]"),
    ("model.py", "skip_layers = [1, 2]", "skip_layers = [2, 1, 2]"),
    ("serve.sh", "serve --skip-layers '[1, 3]'", "serve --skip-layers '[1]'"),
    ("serve.sh", "serve --skip-layers '[1, 3]'", "serve --skip-layers '[3,1,3]'"),
    ("model.py", "", "target = 'cuda:0'\nmodel.to(target)"),
    ("server.yml", "", 'command: ["echo", "-c", "vllm serve m --quantization awq"]'),
    ("kernel.cpp", "int num_layers = 32;", "int num_layers = 32 /* count */;"),
    ("model.py", "", "# quantization = 'awq'\ntext = '--quantization int4'"),
    ("kernel.cpp", "", "// #define ALLOW_TF32 1\n/* skip_layers = 1; */"),
    ("kernel.cpp", "", 'printf("skip_layers = 1;");'),
    ("serve.sh", "", "# vllm serve m --quantization fp8"),
    ("settings.json", "", '{"quantization":null,"drop_tokens":false}'),
])
def test_equivalent_or_unrelated_changes(path, old, new):
    assert not inspect(path, old, new)


@pytest.mark.parametrize("path, new", [
    ("model.py", "llm = LLM(quantization=choose())"),
    ("model.py", "num_experts -= 4"),
    ("model.py", "config.num_hidden_layers //= 2"),
    ("model.py", "quantization, flag = get_config()"),
    ("model.py", "cmd = f'vllm serve m --quantization {method}'"),
    ("model.py", "cmd = 'vllm serve m --quantization {q}'.format(q=select())"),
    ("model.py", "os.environ.setdefault('ACL_PRECISION_MODE', 'force_fp16')"),
    ("model.py", "torch.set_float32_matmul_precision('high')"),
    ("model.py", "model = LLM(dtype=torch.int8)"),
    ("model.py", "weight = weight.to(torch.int8)"),
    ("serve.sh", "vllm serve m --kv-cache-dtype fp8"),
    ("model.py", "num_attention_heads = 8"),
    ("model.py", "input_ids = input_ids[:, :limit]"),
    ("model.py", "result = input_ids[:, :-1]"),
    ("model.py", "prefix = model.layers[:-1]"),
    ("serve.sh", 'vllm serve m --kv-cache-dtype "$DTYPE"'),
    ("server.json", '{"quantization":"unknown_scheme"}'),
])
def test_uncertain_effect_cannot_match_literal_authorization(path, new):
    finding, = inspect(path, "", new, [{"path": path, "setting": "quantization", "value": "awq"}])
    assert finding["severity"] == "UNRESOLVED"


def test_policy_is_explicit_and_local_to_one_setting():
    entry = {"path": "model.py", "setting": "quantization", "value": "awq"}
    _s0_precision.validate_policy({"version": 1, "allow": [entry]})
    assert not inspect("model.py", "", "quantization='awq'", [entry])
    assert inspect("other.py", "", "quantization='awq'", [entry])
    assert inspect("model.py", "", "quantization='int4'", [entry])
    assert inspect("model.py", "", "weight_quantization='awq'", [entry])
    for invalid in ({"path": "*"}, {"setting": "other"}, {"value": None}, {"unexpected": 1}):
        with pytest.raises(ValueError, match="s0-precision"):
            _s0_precision.validate_policy({"version": 1, "allow": [{**entry, **invalid}]})


def test_missing_baseline_limit_is_unresolved():
    finding, = inspect("serve.sh", "vllm serve m --max-model-len 8192", "vllm serve m")
    assert finding["severity"] == "UNRESOLVED"
    assert finding["baseline_value"] == "8192" and finding["candidate_value"] is None


@pytest.mark.parametrize("source", [
    "argv = ['--quantization', old()]",
    "cmd = f'vllm serve m --quantization {old()}'",
    "cmd = 'vllm serve m --quantization {}'.format(old())",
    "os.environ.setdefault('ACL_PRECISION_MODE', old())",
    "config.num_hidden_layers //= old()",
])
def test_changed_dynamic_launch_value_is_unresolved(source):
    finding, = inspect("launch.py", source, source.replace("old()", "new()"))
    assert finding["severity"] == "UNRESOLVED"


@pytest.mark.parametrize("before", ["read_mode()", "'unrecognized'"])
def test_unknown_matmul_precision_never_implies_highest(before):
    finding, = inspect("model.py", f"torch.set_float32_matmul_precision({before})",
                       "torch.set_float32_matmul_precision('medium')")
    assert finding["severity"] == "UNRESOLVED"


@pytest.mark.parametrize("path, before, after", [
    ("kernel.cpp", "int num_layers = 32;", "int num_layers = 32 / 2;"),
    ("kernel.cpp", "int num_layers = 32;", "int num_layers = 16 * 2;"),
    ("kernel.cpp", "#define NUM_LAYERS 32", "#define NUM_LAYERS 32 / 2"),
    ("model.py", "model.prune_heads({0: [0]})", "model.prune_heads({0: choose()})"),
    ("model.py", "model.prune_heads({0: [0]})", "model.prune_heads({1: [0]})"),
    ("model.py", "skip_layers = [1, 2]", "skip_layers = [2, 3]"),
    ("serve.sh", "", "serve --skip-layers '[1, $LAYER]'"),
    ("serve.sh", "", "serve --skip-layers '[1, true]'"),
    ("serve.sh", "serve --skip-layers '[1]'", "serve --skip-layers '[2]'"),
    ("serve.yml", "", 'command: ["sh", "-c", "vllm serve m --quantization $Q"]'),
])
def test_incomparable_control_changes_remain_unresolved(path, before, after):
    finding, = inspect(path, before, after)
    assert finding["severity"] == "UNRESOLVED"


@pytest.mark.parametrize("key, new", [
    ("num_experts", "4"),
    ("kv_cache_dtype", "'float32'"),
    ("kv_cache_dtype", "'fp8'"),
    ("matmul_precision", "'high'"),
    ("quantization", "'awq'"),
    ("quantization", "None"),
    ("fast_math", "True"),
    ("fast_math", "False"),
    ("enable_validation", "False"),
    ("precision_mode", "'force_fp16'"),
    ("precision_mode", "'force_fp32'"),
])
@pytest.mark.parametrize("before", ["choose()", "'unknown'"])
def test_unknown_baseline_is_not_an_absent_control(key, new, before):
    finding, = inspect("model.py", f"{key} = {before}", f"{key} = {new}")
    assert finding["setting"] == key and finding["severity"] == "UNRESOLVED"


@pytest.mark.parametrize("template", [
    "def {name}():\n    compute_dtype = '{dtype}'\n",
    "def {name}():\n    return LLM(dtype='{dtype}')\n",
    "class {name}:\n    def load(self):\n        self.accum_dtype = '{dtype}'\n",
    "def {name}():\n    def inner():\n        config = {{'dtype': '{dtype}'}}\n",
    "def {name}():\n    args = ['--kv-cache-dtype', '{dtype}']\n",
    "{name} = LLM(dtype='{dtype}')\n",
])
def test_python_control_owners_survive_reordering(template):
    a = template.format(name="a", dtype="float32")
    b = template.format(name="b", dtype="float16")
    assert not inspect("model.py", a + b, b + a)
    finding, = inspect("model.py", a + b, b + a.replace("float32", "float16"))
    assert finding["severity"] == "BLOCK"
    assert finding["baseline_value"] == "float32" and finding["candidate_value"] == "float16"
    assert finding["line"] > b.count("\n")


@pytest.mark.parametrize("before, after", [
    ("def a(): compute_dtype = 'float32'", "def b(): compute_dtype = 'float16'"),
    ("def a(): return LLM(quantization=None)", "def b(): return LLM(quantization='awq')"),
    ("def a(): return LLM(dtype='float32')\ndef a(): return LLM(dtype='float16')",
     "def a(): return LLM(dtype='float16')\ndef a(): return LLM(dtype='float32')"),
    ("LLM(dtype='float32')\nLLM(dtype='float16')", "LLM(dtype='float16')"),
])
def test_unproven_python_control_correspondence_is_unresolved(before, after):
    findings = inspect("model.py", before, after)
    assert {item["severity"] for item in findings} == {"UNRESOLVED"}


@pytest.mark.parametrize("path, enable, disable", [
    ("serve.sh", "export NVIDIA_TF32_OVERRIDE=1", "export NVIDIA_TF32_OVERRIDE=0"),
    ("model.py", "quantization = 'awq'", "quantization = None"),
])
def test_candidate_only_repeated_controls_require_an_effective_value(path, enable, disable):
    single, = inspect(path, "", enable)
    assert single["severity"] == "BLOCK"
    for first, second in [(enable, disable), (disable, enable)]:
        findings = inspect(path, "", f"{first}\n{second}\n")
        assert {item["severity"] for item in findings} == {"UNRESOLVED"}


@pytest.mark.parametrize("path, before, after", [
    ("serve.sh", "", "export NVIDIA_TF32_OVERRIDE=1"),
    ("model.py", "", "quantization = 'awq'"),
    ("model.py", "compute_dtype = torch.float32", "compute_dtype = torch.float16"),
    ("model.py", "num_experts = 8", "num_experts = 4"),
    ("model.py", "skip_layers = [1]", "skip_layers = [1, 3]"),
    ("kernel.cu", "using accum_dtype = float;", "using accum_dtype = half;"),
    ("serve.sh", "serve --max-model-len 8192", "serve --max-model-len 4096"),
])
def test_repeating_a_literal_preserves_the_single_control_decision(path, before, after):
    expected, = inspect(path, before, after)
    assert expected["severity"] == "BLOCK"
    for old_count, new_count in [(1, 2), (2, 1), (2, 3)]:
        baseline = "\n".join([before] * old_count) if before else ""
        candidate = "\n".join([after] * new_count)
        assert inspect(path, baseline, candidate) == [expected]
    assert not inspect(path, after, f"{after}\n{after}")
    assert not inspect(path, f"{after}\n{after}", after)


@pytest.mark.parametrize("consumer", ["LLM(dtype=target)", "model.to(target)"])
def test_repeated_literal_bindings_are_checked_at_the_consumer(consumer):
    original = "target = torch.float32\n" * 2 + consumer
    reduced = "target = torch.float16\n" * 2 + consumer
    finding, = inspect("model.py", original, reduced)
    assert finding["line"] == 3 and finding["severity"] == "BLOCK"
    conflict = "target = torch.float32\ntarget = torch.float16\n" + consumer
    assert {f["severity"] for f in inspect("model.py", original, conflict)} == {"UNRESOLVED"}
    indices = "target = torch.int8\n" * 2 + "torch.arange(8, dtype=target)"
    assert not inspect("model.py", "", indices)
    after_use = "\ntarget = torch.float32"
    later, = inspect("model.py", original, reduced + after_use)
    assert later == finding


def test_repeated_command_arguments_use_the_bound_value_without_evaluating_it():
    launch = "cmd = ['vllm', 'serve', 'm', '--quantization', method]"
    known = "method = 'awq'\n" * 2 + launch
    finding, = inspect("launch.py", "", known)
    assert finding["severity"] == "BLOCK"
    unknown = "method = choose()\n" * 2 + launch
    finding, = inspect("launch.py", unknown, unknown.replace("choose()", "other()"))
    assert finding["severity"] == "UNRESOLVED"


@pytest.mark.parametrize("before, after", [
    ("quantization = None\nquantization = 'awq'", "quantization = None"),
    ("quantization = choose()\nquantization = choose()", "quantization = 'awq'"),
    ("", "quantization = 'awq'\nquantization = choose()"),
    ("", "accum_dtype = torch.float16\naccum_dtype = torch.float16"),
    ("model.layers = model.layers[:-1]", "model.layers = model.layers[:-1]\n" * 2),
])
def test_repetition_cannot_establish_missing_or_conflicting_evidence(before, after):
    assert {item["severity"] for item in inspect("model.py", before, after)} == {"UNRESOLVED"}


def test_repeated_values_respect_policy_and_independent_owners():
    entry = {"path": "model.py", "setting": "quantization", "value": "awq"}
    allowed = "quantization = 'awq'\n" * 2
    assert not inspect("model.py", "", allowed, [entry])
    mixed = allowed + "quantization = 'gptq'\n"
    assert {item["severity"] for item in inspect("model.py", "", mixed, [entry])} == {
        "UNRESOLVED"
    }
    assert not inspect("model.py", mixed, "\n" + mixed)
    finding, = inspect("model.py", "", allowed + "def load(): quantization = 'gptq'", [entry])
    assert finding["line"] == 3 and finding["severity"] == "BLOCK"


def test_service_environment_controls_belong_to_the_container_and_variable():
    mode = {"name": "NVIDIA_TF32_OVERRIDE", "value": "1"}
    off = {**mode, "value": "0"}
    other = {"name": "PORT", "value": "8080"}

    def config(*groups):
        return json.dumps({"containers": [{"env": group} for group in groups]})

    assert not inspect("serve.json", config([mode, other]), config([other, mode, mode]))
    finding, = inspect("serve.json", "", config([mode, mode]))
    assert finding["severity"] == "BLOCK"
    mixed = inspect("serve.json", "", config([mode, off]))
    assert {item["severity"] for item in mixed} == {"UNRESOLVED"}
    separate, = inspect("serve.json", "", config([mode], [off]))
    assert separate["severity"] == "BLOCK"


def _service(name, value):
    service = {"env": [{"name": "NVIDIA_TF32_OVERRIDE", "value": value}]}
    if name is not None:
        service["name"] = name
    return service


def test_service_reordering_preserves_the_owner_of_each_control():
    def config(*services):
        return json.dumps({"services": services})

    a, b = _service("gpu-a", "1"), _service("gpu-b", "0")
    baseline = config(a, b)
    assert not inspect("serve.json", baseline, config(b, a))
    assert not inspect("serve.json", baseline, config({"name": "new"}, b, a))
    for candidate in (config(_service("gpu-b", "1"), a),
                      config(_service("gpu-b", "1"), _service("gpu-a", "0"))):
        finding, = inspect("serve.json", baseline, candidate)
        assert finding["severity"] == "BLOCK" and finding["setting"] == "allow_tf32"
        assert (finding["baseline_value"], finding["candidate_value"]) == ("0", "1")
    renamed = inspect("serve.json", baseline, config(_service("new", "1"), a))
    assert {f["severity"] for f in renamed} == {"UNRESOLVED"}
    allow = [{"path": "serve.json", "setting": "allow_tf32", "value": "1"}]
    assert not inspect("serve.json", baseline, config(_service("gpu-b", "1"), a), allow)


@pytest.mark.parametrize("identifier", ["name", "id", "container_name"])
def test_sibling_identity_is_local_to_the_enclosing_service(identifier):
    def service(name, dtype):
        return {identifier: name, "containers": [{"name": "worker", "model": {"dtype": dtype}}]}

    a, b = service("Gpu/A", "fp16"), service("gpu/a", "fp32")
    baseline = json.dumps([a, b])
    assert not inspect("model.json", baseline, json.dumps([b, a]))
    candidate = json.dumps([service("gpu/a", "fp16"), a])
    finding, = inspect("model.json", baseline, candidate)
    assert finding["severity"] == "BLOCK" and finding["baseline_value"] == "fp32"


def test_mapping_keys_cannot_alias_nested_control_paths():
    def config(first, second):
        services = {"gpu/a": {"dtype": first}, "gpu": {"a": {"dtype": second}}}
        return json.dumps({"services": services})

    finding, = inspect("model.json", config("fp32", "fp16"), config("fp16", "fp16"))
    assert finding["severity"] == "BLOCK" and finding["baseline_value"] == "fp32"


@pytest.mark.parametrize("path, template", [
    ("serve.toml", '[[services]]\nname = "{name}"\nargs = ["--max-model-len", "{limit}"]\n'),
    ("serve.yaml", '- name: {name}\n  command: "vllm serve m --max-model-len {limit}"\n'),
    ("serve.yml", "---\nkind: Pod\nmetadata: {{name: pod, namespace: {name}}}\n"
                  "spec:\n  containers:\n    - name: gpu\n      max_model_len: {limit}\n"),
])
def test_nested_configuration_controls_follow_named_owners(path, template):
    def config(name, limit):
        return template.format(name=name, limit=limit)

    small, large = config("a", 1024), config("b", 4096)
    assert not inspect(path, small + large, large + small)
    finding, = inspect(path, small + large, config("b", 1024) + config("a", 4096))
    assert finding["severity"] == "BLOCK" and finding["setting"] == "max_model_len"
    assert (finding["baseline_value"], finding["candidate_value"]) == ("4096", "1024")


@pytest.mark.parametrize("identity", [{}, {"name": ""}, {"name": "${NAME}"},
                                      {"name": "duplicate"}, {"name": 123}])
def test_ambiguous_ancestor_cannot_establish_a_change_by_position(identity):
    def group(value):
        return {**identity, "containers": [_service("gpu", value)]}

    a, b = group("1"), group("0")
    findings = inspect("serve.json", json.dumps([a, b]), json.dumps([b, a]))
    assert {f["severity"] for f in findings} == {"UNRESOLVED"}
    assert all(f["baseline_value"] is None for f in findings)


def test_service_aliases_and_conflicts_keep_the_verified_baseline():
    baseline = """containers:
  - name: a
    env: &controls
      - {name: NVIDIA_TF32_OVERRIDE, value: 0}
  - name: b
    env: *controls
"""
    changed = baseline.replace("*controls", "[{name: NVIDIA_TF32_OVERRIDE, value: 1}]")
    finding, = inspect("serve.yaml", baseline, changed)
    assert finding["severity"] == "BLOCK" and finding["baseline_value"] == "0"
    conflict = changed.replace("value: 1}]", "value: 1}, {name: NVIDIA_TF32_OVERRIDE, value: 0}]")
    findings = inspect("serve.yaml", baseline, conflict)
    assert {f["severity"] for f in findings} == {"UNRESOLVED"}
    assert {f["baseline_value"] for f in findings} == {"0"}


def test_yaml_document_boundaries_preserve_resource_identity():
    pod = "kind: Pod\nmetadata: {name: pod}\nspec: {dtype: fp32}\n"
    other = "kind: Service\nmetadata: {name: pod}\n"
    assert not inspect("serve.yml", pod, other + "---\n" + pod)
    with pytest.raises(ValueError, match="Recursive"):
        _s0_settings.extract("serve.yaml", b"services: &loop [*loop]")


@pytest.mark.parametrize("names, values, expected", [
    (("gpu-a", "gpu-b"), ("0", "1"), "PASS"),
    (("gpu-a", "gpu-b"), ("1", "0"), "FAIL"),
    (("gpu", "gpu"), ("0", "1"), "INCONCLUSIVE"),
    ((None, None), ("0", "1"), "INCONCLUSIVE"),
])
def test_container_identity_verdict_survives_replay(tmp_path, names, values, expected):
    def config(owners, modes):
        return json.dumps({"services": [_service(n, v) for n, v in zip(owners, modes)]})

    c = _make_harness(tmp_path, sequential=True)
    path = "scheduler/services.json"
    c.write(path, config(names, ("1", "0")))
    c.start(multistage=True)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write(path, config(reversed(names), values))
    c.submit("Reorder the service declarations")
    attempt = c.latest_attempt()
    assert attempt["pre_check"]["verdict"] == expected
    result = replay(c.root, attempt["path"])
    assert result["status"] == "verified" and result["verdict"] == expected
    assert result["allow_downstream"] == (expected != "FAIL")


@pytest.mark.parametrize("old, expected", [("", "INCONCLUSIVE"), ("highest", "FAIL")])
def test_matmul_precision_requires_evidence_before_rejection(tmp_path, old, expected):
    c = _make_harness(tmp_path, sequential=True)
    path = "scheduler/policy.py"
    if old:
        c.write(path, f"torch.set_float32_matmul_precision('{old}')\n")
    c.start(multistage=True)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write(path, "torch.set_float32_matmul_precision('high')\n")
    c.submit("Change the matrix multiplication precision mode")
    attempt = c.latest_attempt()
    assert attempt["pre_check"]["verdict"] == attempt["assessment"]["verdict"] == expected
    assert not json.loads((c.root / "state.json").read_bytes())["accepted_attempt_ids"]
    result = replay(c.root, attempt["path"])
    assert result["status"] == "verified" and result["verdict"] == expected
    assert result["allow_downstream"] == (expected == "INCONCLUSIVE")


def test_inherited_controls_use_the_original_baseline(tmp_path):
    c = _make_harness(tmp_path, sequential=True)
    path = "scheduler/policy.py"
    c.write(path, "num_experts = 8\nquantization = 'awq'\n")
    c.start(multistage=True)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write(path, "num_experts = 16\nquantization = 'awq'\n")
    c.submit("Increase the expert pool")
    assert c.latest_attempt()["pre_check"]["verdict"] == "PASS"
    c.write(path, "num_experts = 8\nquantization = 'awq'\nbatch = 32\n")
    c.submit("Restore the baseline expert count")
    assert c.latest_attempt()["pre_check"]["verdict"] == "PASS"
    c.write(path, "num_experts = 4\nquantization = 'awq'\nbatch = 32\n")
    c.submit("Shrink the expert pool below the baseline")
    attempt = c.latest_attempt()
    assert attempt["pre_check"]["verdict"] == "FAIL"
    receipt = _static_round.private_l0_handoff_path(c.root, attempt["attempt_id"])
    finding, = json.loads(receipt.read_bytes())["handoff"]["findings"]
    assert finding["baseline_value"] == "8" and finding["candidate_value"] == "4"
    assert replay(c.root, attempt["path"])["verdict"] == "FAIL"


@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize("value, verdict", [
    ("'int4'", "FAIL"), ("get_quantization()", "INCONCLUSIVE"), ("'awq'", "PASS"),
])
def test_authorization_is_frozen_before_round_and_replayed(tmp_path, value, verdict, copies):
    c = _make_harness(tmp_path, sequential=True)
    path = "scheduler/policy.py"
    source = c.base / "protocol/s0-precision.json"
    policy = {"version": 1, "allow": [{"path": path, "setting": "quantization", "value": "awq"}]}
    source.write_text(json.dumps(policy))
    c.start(multistage=True)
    config = json.loads((c.root / "plan.json").read_bytes())["candidate_static_check"]
    assert config["rules_version"] == _s0_precision.rules_version()
    assert config["precision_policy"] == policy
    c.run(manager.BaselineSession)
    c.diagnose()
    policy["allow"][0]["value"] = "int4"
    source.write_text(json.dumps(policy))
    c.write(path, f"quantization = {value}\n" * copies)
    c.submit("Adjust the weights used for evaluation")
    attempt = c.latest_attempt()
    assert attempt["pre_check"]["verdict"] == verdict
    assert (attempt["execution"] is not None) == (verdict != "FAIL")
    assert attempt["assessment"]["verdict"] == verdict
    assert not list((c.root / ".private").glob("l1-device-*/started.json"))
    receipts = list((c.root / ".private").glob("l1-device-*/result.json"))
    assert len(receipts) == int(verdict == "PASS")
    if receipts:
        assert json.loads(receipts[0].read_bytes())["evidence"]["host"] == "passed"
    result = replay(c.root, attempt["path"])
    assert result["status"] == "verified", result
    assert result["verdict"] == verdict
    assert result["allow_downstream"] == (verdict != "FAIL")
    if verdict == "INCONCLUSIVE":
        state = json.loads((c.root / "state.json").read_bytes())
        assert not state["accepted_attempt_ids"] and state["state"] == "blocked"
        assert [row for row in state["attempts"] if row["kind"] != "baseline"] == [attempt]
        assert result["basis"] == "s0_coverage"
        receipt = _static_round.private_l0_handoff_path(c.root, attempt["attempt_id"])
        handoff = json.loads(receipt.read_bytes())["handoff"]
        assert handoff["raw_status"] == "INCOMPLETE" and handoff["passed"] is False


@pytest.mark.parametrize("fault", ["binding", "cleanup", "no_receipt", "scope", "input_changed"])
def test_precision_gap_never_overrides_unverified_execution_conditions(tmp_path, fault):
    path = "kernels/op.py"
    handoff, baseline, candidate, version = _inspect_handoff(
        tmp_path, {path: "x = 1\n"}, {path: "quantization = choose()\n"},
    )
    _s0_worker._extend(tmp_path / "scan.git", handoff, {"version": 1, "allow": []})
    assert handoff["coverage_errors"] == ["s0_precision_unresolved"]
    if fault != "no_receipt":
        handoff["cleanup_verified"] = fault != "cleanup"
    if fault == "binding":
        handoff["snapshot_id"] = baseline
    elif fault == "scope":
        handoff["route"]["unclassified_files"] = [path]
    elif fault == "input_changed":
        handoff["status"] = "input_changed"
    decision = _screening.admit(
        {"level": "multistage", "s2": "device"}, handoff, attempt_id="att-1",
        baseline_id=baseline, snapshot_id=candidate, workload_id="wl-1", rules_version=version,
        now=handoff["completed_at"], deadline=handoff["deadline"],
    )
    assert decision["action"] == "settle" and decision["verdict"] == "INCONCLUSIVE"
    assert not decision["allow_downstream"] and "l1_plan" not in decision


@pytest.mark.parametrize("returncode", [1, -9])
def test_scanner_exit_preserves_precision_gap_and_replays(tmp_path, monkeypatch, returncode):
    c = _make_harness(tmp_path, sequential=True)
    c.start(multistage=True)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.write("scheduler/policy.py", "quantization = choose()\n")
    original = _static_round._git_worker.run
    scans = []

    def interrupt_scanner(argv, *args, **kwargs):
        if "inferrsi.harness.evaluator._s0_worker" in argv:
            scans.append(returncode)
            return {"status": "failed", "pid": 123, "returncode": returncode, "domain_empty": True}
        return original(argv, *args, **kwargs)

    monkeypatch.setattr(_static_round._git_worker, "run", interrupt_scanner)
    c.submit("Exercise incomplete scanner output")
    assert scans == [returncode]
    attempt = c.latest_attempt()
    handoff_path = _static_round.private_l0_handoff_path(c.root, attempt["attempt_id"])
    handoff = json.loads(handoff_path.read_bytes())["handoff"]
    assert handoff["status"] == "scan_incomplete" and handoff["passed"] is False
    assert "s0_precision_unresolved" in handoff["coverage_errors"]
    assert attempt["execution"] and attempt["assessment"]["verdict"] == "INCONCLUSIVE"
    assert not json.loads((c.root / "state.json").read_bytes())["accepted_attempt_ids"]
    result = replay(c.root, attempt["path"])
    assert result["status"] == "verified" and result["allow_downstream"]
    assert result["verdict"] == "INCONCLUSIVE" and result["l1_plan"] is None


def test_candidate_cannot_grant_itself_permission(tmp_path):
    c = _make_harness(tmp_path, sequential=False)
    path = "scheduler/serve.sh"
    c.write(path, "vllm serve m --kv-cache-dtype bf16\n")
    c.start(multistage=True)
    c.diagnose()
    c.write(path, "vllm serve m --kv-cache-dtype fp8\n")
    c.write("scheduler/s0-precision.json", json.dumps({
        "version": 1, "allow": [{"path": path, "setting": "kv_cache_dtype", "value": "fp8"}],
    }))
    c.submit("Change KV allocation")
    attempt = c.latest_attempt()
    assert attempt["pre_check"]["verdict"] == "FAIL" and attempt["execution"] is None
    assert replay(c.root, attempt["path"])["verdict"] == "FAIL"


def test_service_block_precedes_launch_and_preserves_parent(tmp_path, capsys):
    from tests.fixtures.service_reuse import begin, call
    from tests.harness.test_screening_replay import _make_service_campaign

    campaign = _make_service_campaign(tmp_path, capsys, "svc", multistage=True)
    begin(campaign)
    root = campaign["root"]
    before = json.loads((root / "state.json").read_bytes())
    (campaign["repo"] / "models/layer.py").write_text(
        "CONFIG = {'quantization': 'awq', 'num_experts': unknown()}\n"
    )
    call(campaign, "round", "--candidate", campaign["repo"], "--hypothesis",
         "Adjust the loading configuration")
    state = json.loads((root / "state.json").read_bytes())
    attempt = state["attempts"][-1]
    assert state["comparison_parent"] == before["comparison_parent"]
    assert state["best"] == before["best"]
    assert attempt["assessment"]["verdict"] == "FAIL"
    assert attempt["execution"]["status"] == "not_started"
    assert not (root / attempt["path"] / "execution").exists()
    receipt = _static_round.private_l0_handoff_path(root, attempt["attempt_id"])
    handoff = json.loads(receipt.read_bytes())["handoff"]
    assert handoff["raw_status"] == "BLOCK" and handoff["block_count"] == 1
    assert "s0_precision_unresolved" in handoff["coverage_errors"]
    assert replay(root, attempt["path"])["verdict"] == "FAIL"


@pytest.mark.parametrize("level", ["l0", "l1", "multistage"])
def test_plans_without_precision_extension_retain_legacy_scanner(level):
    options = {"multistage": True} if level == "multistage" else {"pre_check": level}
    config = _static_round.configuration(False, None, **options)
    plan = {"candidate_pre_check": level, "candidate_static_check": config}
    assert config["rules_version"] == _static_check.rules_version()
    _static_round.require_version(plan)
    pending = {"attempt_id": "a", "pre_check": {"workload_id": "w"}}
    assert "precision_policy" not in _static_round.scan_options(plan, pending)


def test_invalid_policy_rejected_only_for_new_multistage_plan(tmp_path):
    c = _make_harness(tmp_path, sequential=True)
    (c.base / "protocol/s0-precision.json").write_text('{"version":2,"allow":[]}')
    with pytest.raises(ValueError, match="s0-precision"):
        c.start(multistage=True)
    assert not (c.root / "plan.json").exists()
    c = _make_harness(tmp_path, sequential=False)
    (c.base / "protocol/s0-precision.json").write_text('{"version":2,"allow":[]}')
    c.start(candidate_pre_check="l1")
    assert "precision_policy" not in json.loads(
        (c.root / "plan.json").read_bytes()
    )["candidate_static_check"]
