"""Graph hazard attribution and isolated FakeTensor observations."""

import ast
import os
import time

import pytest

from inferrsi.harness.executor.serving.gpu_s1 import diff_graph_sources, graph_diff
from inferrsi.harness.executor.serving.gpu_s1.graph_diff import validate_trace
from inferrsi.harness.executor.serving.s1_common._graph_worker import _OPS, changed_ops, site

_BASE = "def forward(x, flag=False):\n    return x\n"


def test_shared_tensor_operations_match_gpu_costs():
    assert _OPS == graph_diff._COSTS.keys()


def _diff(body, **kwargs):
    source = "def forward(x, flag=False):\n    " + body.replace("\n", "\n    ")
    return diff_graph_sources(_BASE, source, **kwargs)


@pytest.mark.parametrize(
    "op",
    [
        "x.item()",
        "x.cpu()",
        "x.to(device='cpu')",
        "torch.cuda.synchronize()",
        "torch._dynamo.graph_break()",
        "x.numpy()",
        "x.tolist()",
    ],
)
def test_guarded_sync_is_never_priced_as_an_unconditional_step(op):
    report = _diff(f"if flag:\n    {op}\nreturn x")
    assert report.tier == "tier_a_risk" and report.advice == "unknown"
    assert report.conditional_ops and report.analysis_mode == "static_ast"
    assert not report.overlay.cliff_reasons
    assert (
        report.overlay.delta_host_syncs_per_step == report.overlay.delta_graph_breaks_per_step == 0
    )
    assert _diff(f"if True:\n    {op}").tier == "tier_a_cliff"
    assert _diff(f"if False:\n    {op}").tier == "tier_c_microarch"


@pytest.mark.parametrize(
    "body",
    [
        "return x.item() if flag else x",
        "return flag and x.cpu()",
        "if flag:\n    return x\nreturn x.cpu()",
        "for y in x:\n    y.item()",
        "return [v.cpu() for v in x]",
        "if flag:\n    if x:\n        x.cpu()",
        "try:\n    return x\nexcept Exception:\n    x.cpu()",
        "match flag:\n    case 0: return x\n    case 1: x.cpu()",
        "with torch.no_grad():\n    if flag:\n        return x\n    return x.cpu()",
        "with torch.no_grad():\n    if flag:\n        return x\nreturn x.cpu()",
        "for y in x:\n    if flag:\n        return x\nreturn x.cpu()",
        "while flag:\n    break\nelse:\n    return x.cpu()",
        "return 0 < flag < x.item()",
        "assert flag, x.item()",
    ],
)
def test_conditional_paths(body):
    assert _diff(body).tier == "tier_a_risk"


def test_guaranteed_operations_and_control_flow():
    assert _diff("if x.item():\n    return x").tier == "tier_a_cliff"
    assert _diff("return True and x.cpu()").tier == "tier_a_cliff"
    assert _diff("return False and x.cpu()").tier == "tier_c_microarch"
    assert _diff("if flag:\n    return x.item()\nreturn x.item()").tier == "tier_a_cliff"
    assert _diff("if flag:\n    x.cpu()\nelse:\n    x.cpu()").overlay.delta_host_syncs_per_step == 1
    assert _diff("if flag:\n    x.item()\nx.cpu()").tier == "tier_a_cliff"
    assert _diff("if flag:\n    return x\nelse:\n    return x\nx.cpu()").tier == "tier_c_microarch"
    assert _diff("def unused():\n    return x.cpu()\nreturn x").tier == "tier_c_microarch"
    assert _diff("with ctx():\n    return x\nreturn x.cpu()").tier == "tier_c_microarch"
    assert _diff("try:\n    return x.cpu()\nfinally:\n    pass").tier == "tier_a_cliff"
    assert _diff("try:\n    return x\nfinally:\n    x.cpu()").tier == "tier_a_cliff"
    assert _diff("assert True, x.cpu()").tier == "tier_c_microarch"
    assert _diff("assert False, x.cpu()").tier == "tier_a_cliff"
    assert _diff("return 0 < x.item() < flag").tier == "tier_a_cliff"
    assert _diff("return 0 < 1 < x.item()").tier == "tier_a_cliff"
    assert _diff("return 1 < 0 < x.item()").tier == "tier_c_microarch"
    assert (
        _diff("if flag:\n    x.cpu()\n" + "# padding\n" * 500, deadline=time.monotonic() + 3).tier
        == "tier_a_risk"
    )


@pytest.mark.parametrize("loop", ["for y in x", "while flag"])
@pytest.mark.parametrize("transfer", ["break", "continue"])
def test_loop_local_transfers_do_not_skip_following_sync(loop, transfer):
    body = f"{loop}:\n    if flag:\n        {transfer}\nreturn x.cpu()"
    assert _diff(body).tier == "tier_a_cliff"


def test_async_with_propagates_early_return():
    source = (
        "async def forward(x, flag):\n    async with ctx():\n"
        "        if flag: return x\n    return x.cpu()"
    )
    assert diff_graph_sources(_BASE, source).tier == "tier_a_risk"


def test_only_new_conditional_risks_override_clone_savings():
    parent = "def forward(x, flag): return x.cpu() if flag else x.clone()"
    moved = "\n\n" + parent.replace("x.clone()", "x")
    assert diff_graph_sources(parent, moved).advice == "improvement"
    assert diff_graph_sources(parent, moved.replace("if flag", "if not flag")).tier == "tier_a_risk"
    parent = "def forward(x, flag):\n    if flag: x.cpu()\n    return x.clone()"
    report = diff_graph_sources(parent, _BASE)
    assert report.advice == "improvement" and report.overlay.layer_edits == {"clone": -1}


def test_trace_entry_selects_a_single_changed_method_on_both_sides():
    helper = "class M:\n    def helper(self, x): return x\n"
    edited = helper.rstrip() + ".contiguous()\n"
    ordinary = _BASE.replace("return x", "return x.clone()")
    sync = _BASE.replace("return x", "return x.cpu()")
    assert changed_ops(helper + _BASE, edited + ordinary, None, False)["trace_entry"] == "M.helper"
    assert changed_ops(helper + _BASE, edited + sync, None, False)["trace_entry"] is None
    assert changed_ops(_BASE, ordinary, None, False)["trace_entry"] is None
    assert changed_ops(_BASE, edited + _BASE, None, False)["trace_entry"] is None
    assert changed_ops(_BASE, "def bad(", None, False) == {"error": "candidate_syntax_error"}


def _call_sites(source, attr):
    return sorted(
        site(node)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == attr
    )


def test_confirmed_sync_adds_only_its_own_site():
    old = "def forward(x, flag):\n    return x.cpu()"
    new = old.replace("return", "if flag: x.cpu()\n    return")
    optional, required = _call_sites(new, "cpu")
    observed = changed_ops(old, new, None, False, [{}, {optional: True}])
    assert observed["delta"] == {"cpu": 1} and not observed["risks"]
    skipped = changed_ops(old, new, None, False, [{}, {required: True}])
    assert not skipped["delta"] and skipped["risks"] == ["cpu"]
    both = new.replace("if flag: x.cpu()", "if flag: return x.cpu()")
    traced = {_call_sites(both, "cpu")[0]: True}
    common = changed_ops(old, both, None, False, [{}, traced])
    assert not common["delta"] and not common["risks"]


def test_completed_trace_excludes_unexecuted_copies_but_keeps_sync_risk():
    new = (
        "def forward(x, flag):\n    if flag: return x.contiguous()\n"
        "    return x.t().contiguous().cpu()"
    )
    first, _ = _call_sites(new, "contiguous")
    trace = {first: True, "__complete__": True}
    report = changed_ops(_BASE, new, None, False, [{}, trace])
    assert not report["delta"] and report["risks"] == ["cpu"]
    clone = new.replace("cpu()", "clone()")
    assert changed_ops(_BASE, clone, None, False, [{}, trace])["delta"] == {"clone": 1}
    trace[first] = False
    assert changed_ops(_BASE, new, None, False, [{}, trace])["delta"] == {"contiguous": 1}
    trace[first], trace["__complete__"] = True, False
    assert changed_ops(_BASE, new, None, False, [{}, trace])["delta"] == {"contiguous": 1}


def test_conditional_sites_do_not_cancel_across_methods():
    parent = "def prefill(x, flag):\n    return x.cpu() if flag else x"
    candidate = parent.replace("prefill", "decode")
    assert diff_graph_sources(parent, candidate).tier == "tier_a_risk"


def test_missing_torch_preserves_static_evidence(tmp_path):
    config = {"site_packages": str(tmp_path / "missing")}
    report = _diff("if flag:\n    return x.cpu()\nreturn x.contiguous()", fake_tensor=config)
    assert report.tier == "tier_a_risk" and report.analysis_mode == "static_ast"
    assert report.fallback_reason == "driver_incompatible"
    assert report.overlay.layer_edits == {"contiguous": 1}
    for bad in (
        {"site_packages": "."},
        dict(config, inputs=[{"shape": [True]}]),
        dict(config, inputs=[{"shape": [3], "stride": []}]),
        dict(config, inputs=[{"shape": [4], "dtype": 123}]),
        dict(config, inputs=[{"shape": [4], "dtype": "not_a_dtype"}]),
    ):
        with pytest.raises(ValueError):
            validate_trace(bad)


def test_trace_timeout_reserves_static_analysis_budget(monkeypatch, tmp_path):
    deadline = time.monotonic() + 3

    def timeout(config, sources, job, stop):
        assert stop < deadline
        raise TimeoutError

    monkeypatch.setattr(graph_diff, "_trace_pair", timeout)
    report = _diff(
        "return x.cpu()", fake_tensor={"site_packages": str(tmp_path)}, deadline=deadline
    )
    assert report.analysis_mode == "static_ast" and report.fallback_reason == "trace_timeout"
    assert report.tier == "tier_a_cliff"


@pytest.mark.skipif(
    not os.getenv("INFERRSI_TEST_TORCH_SITE_PACKAGES"),
    reason="requires an isolated PyTorch environment",
)
def test_fake_tensor_tracks_individual_calls_and_preserves_unobserved_risks():
    config = dict(
        site_packages=os.environ["INFERRSI_TEST_TORCH_SITE_PACKAGES"],
        inputs=[{"shape": [4, 8]}, True],
    )

    def trace(body):
        return _diff(body, fake_tensor=config, deadline=time.monotonic() + 30)

    report = trace(
        "assert x.is_cuda and not __import__('os').environ['CUDA_VISIBLE_DEVICES']\n"
        "return x.contiguous().t().contiguous()"
    )
    assert report.analysis_mode == "fake_tensor"
    assert report.overlay.layer_edits == {"contiguous": 1}
    assert trace("return x.contiguous()").tier == "tier_c_microarch"
    assert trace("return x[0, 0].item() if flag else x").tier == "tier_a_cliff"
    assert trace("return x if flag else x.cpu()").tier == "tier_a_risk"
    failed = trace("return missing(x).contiguous()")
    assert failed.analysis_mode == "static_ast" and failed.overlay.layer_edits == {"contiguous": 1}


def test_trace_selects_only_a_changed_function_with_observable_calls(monkeypatch, tmp_path):
    config = {"site_packages": str(tmp_path)}
    jobs = []

    def record(config, sources, job, stop):
        jobs.append(job)
        return [{"__complete__": True}] * 2

    monkeypatch.setattr(graph_diff, "_trace_pair", record)
    parent = _BASE + "class M:\n    def helper(self, x): return x\n"
    for source in (parent + "# note", parent.replace("return x", "return x.clone()")):
        assert diff_graph_sources(parent, source, fake_tensor=config).analysis_mode == "static_ast"
    assert not jobs
    candidate = parent.rstrip() + ".contiguous()\n"
    report = diff_graph_sources(parent, candidate, activation_dtype="bf16", fake_tensor=config)
    assert report.analysis_mode == "fake_tensor"
    assert [(j["entrypoint"], j["dtype"]) for j in jobs] == [("M.helper", "bfloat16")]
    assert (
        _diff("return x.clone()", activation_dtype="float32").overlay.delta_bytes_per_token
        == 8 * 4096
    )


@pytest.mark.skipif(
    not os.getenv("INFERRSI_TEST_TORCH_SITE_PACKAGES"),
    reason="requires an isolated PyTorch environment",
)
def test_fake_tensor_distinguishes_live_sites_from_environment_and_exception_paths():
    config = dict(
        site_packages=os.environ["INFERRSI_TEST_TORCH_SITE_PACKAGES"],
        inputs=[{"shape": [4, 8]}, True],
    )

    def trace(body, parent="return x"):
        def source(code):
            return _BASE + "def helper(x, flag):\n    " + code.replace("\n", "\n    ")

        return diff_graph_sources(
            source(parent),
            source(body),
            fake_tensor=config,
            activation_dtype="bf16",
            deadline=time.monotonic() + 30,
        )

    layout = trace("if flag:\n    return x.contiguous()\nreturn x.t().contiguous()")
    assert layout.analysis_mode == "fake_tensor" and not layout.overlay.features
    live = trace("if flag:\n    x.sum().item()\nreturn x.sum().item()", "return x.sum().item()")
    assert live.overlay.delta_host_syncs_per_step == 1 and live.tier == "tier_a_cliff"
    assert trace("return x.cpu() if x.dtype == torch.float16 else x").tier == "tier_a_risk"
    config["inputs"][0]["dtype"] = "float16"
    assert trace("return x.cpu() if x.dtype == torch.float16 else x").tier == "tier_a_cliff"
    host = trace("return x if torch.cuda.is_available() else x.cpu()")
    assert host.analysis_mode == "static_ast" and host.tier == "tier_a_risk"
    for handler in ("except Exception:", "except:"):
        caught = trace(
            f"try:\n    return x.cpu()\n{handler}\n    return x.item()", "return x.cpu()"
        )
        assert caught.analysis_mode == "fake_tensor" and caught.tier == "tier_a_risk"
        assert caught.conditional_ops == ("item",)
