"""CPU checks for the OneRec iterative candidate format and isolated NPU patch scope."""

from pathlib import Path

import pytest

from tests.benchmark.engineering_task_support import load_task_module

opt = load_task_module("vllm-gr-onerec-npu", "optimization")
RUNNER = "vllm_gr/platforms/npu/runner.py"
HELPER = "vllm_gr/platforms/npu/helper.py"
MODIFY = f"""diff --git a/{RUNNER} b/{RUNNER}
--- a/{RUNNER}
+++ b/{RUNNER}
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
"""
ADD = f"""diff --git a/{HELPER} b/{HELPER}
new file mode 100644
--- /dev/null
+++ b/{HELPER}
@@ -0,0 +1 @@
+EXTRA = 3
"""


@pytest.fixture
def source(tmp_path, monkeypatch):
    """Exercise LF inputs even when Git defaults to CRLF conversion."""
    config = tmp_path / "gitconfig"
    config.write_bytes(b"[core]\n\tautocrlf = true\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    root = tmp_path / "baseline"
    (root / RUNNER).parent.mkdir(parents=True)
    (root / "vllm_gr/__init__.py").touch()
    (root / RUNNER).write_bytes(b"VALUE = 1\n")
    yield root
    assert (root / RUNNER).read_bytes() == b"VALUE = 1\n"
    assert not (root / HELPER).exists()


def test_cumulative_patch_is_applied_to_a_disposable_copy(tmp_path, source):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(MODIFY + ADD), encoding="utf-8")
    patch = opt.read_patch(candidate)
    assert patch == (MODIFY + ADD).encode()
    with opt.patched_source(source, patch) as engine:
        assert engine != source
        assert (engine / RUNNER).read_bytes() == b"VALUE = 2\n"
        assert (engine / HELPER).read_bytes() == b"EXTRA = 3\n"
        assert (source / RUNNER).read_bytes() == b"VALUE = 1\n"
    assert not engine.exists()


def test_only_the_byte_identical_baseline_represents_the_control(tmp_path):
    original = Path(opt.__file__).with_name("baseline.py").read_bytes()
    candidate = tmp_path / "candidate.py"
    candidate.write_bytes(original)
    assert opt.read_patch(candidate) == b""
    candidate.write_bytes(original + b"\n")
    with pytest.raises(opt.InvalidPatch):
        opt.read_patch(candidate)


@pytest.mark.parametrize(
    "value", ["''", "None", repr(MODIFY.encode()), "open({marker!r}, 'w').close()"]
)
def test_read_patch_never_executes_candidates(tmp_path, value):
    marker = tmp_path / "executed"
    candidate = tmp_path / "candidate.py"
    candidate.write_text(value.format(marker=str(marker)), encoding="utf-8")
    with pytest.raises(opt.InvalidPatch):
        opt.read_patch(candidate)
    assert not marker.exists()


@pytest.mark.parametrize(
    "patch",
    [
        pytest.param(MODIFY + ADD.replace("/npu/", "/gpu/"), id="gpu"),
        pytest.param(ADD.replace("/npu/", "/"), id="shared"),
        pytest.param(ADD.replace("helper.py", "helper.txt"), id="non-python"),
        pytest.param(MODIFY.replace("+VALUE = 2", "+VALUE = 1"), id="empty-change"),
        pytest.param(MODIFY.replace("+VALUE = 2", "+VALUE ="), id="invalid-python"),
        pytest.param(MODIFY.replace("-VALUE = 1", "-VALUE = 0"), id="stale-base"),
        pytest.param(
            MODIFY.replace("--- a/", "old mode 100644\nnew mode 100755\n--- a/"), id="chmod"
        ),
        pytest.param(
            ADD.replace("100644", "120000").replace("EXTRA = 3", "runner.py")
            + "\\ No newline at end of file\n",
            id="symlink",
        ),
        pytest.param(
            f"diff --git a/{RUNNER} b/{HELPER}\nsimilarity index 100%\n"
            f"rename from {RUNNER}\nrename to {HELPER}\n",
            id="rename",
        ),
        pytest.param(
            f"diff --git a/{RUNNER} b/{RUNNER}\ndeleted file mode 100644\n"
            f"--- a/{RUNNER}\n+++ /dev/null\n@@ -1 +0,0 @@\n-VALUE = 1\n",
            id="delete",
        ),
    ],
)
def test_reject_unsafe_or_ineffective_patch(source, patch):
    with pytest.raises(opt.InvalidPatch), opt.patched_source(source, patch.encode()):
        pytest.fail("Invalid candidate reached the evaluator")
