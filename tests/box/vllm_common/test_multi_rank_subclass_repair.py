"""CPU worker-group contracts for repairing an enrolled base with rank-local subclasses."""

from dataclasses import replace

import pytest
from test_native_http_lab import MODULE, _launch_http, _ok, _patch, _visible


@pytest.mark.parametrize("derived", ["inherited", "dependent"])
def test_rank_local_subclass_controls_group_admission(tmp_path, monkeypatch, derived):
    monkeypatch.setenv("BOX_FIXTURE_DERIVED_LAYER", derived)
    lab, box = _launch_http(
        tmp_path, "Cuda", ranks=2, enable_prefix_caching=False, structural=True
    )
    try:
        parent = _ok(box.source(MODULE))
        spec = _patch(box, "base-repair")
        old_return = "return token + self.base_offset"
        source = (
            parent["source"]
            .replace("self.base_offset = 0", "self.base_offset = 0\n        self.extra = 5")
            .replace(old_return, old_return + " + self.extra")
        )
        receipt = box.install(replace(spec, source=source, targets=(), repairs={"TokenLayer": {}}))
        if derived == "inherited":
            installed = _ok(receipt)
            for rank in range(2):
                assert installed["participants"][f"workers/rank{rank}"]["instance_repairs"] == {
                    f"{MODULE}:TokenLayer.__init__": {"instances": 1, "field_writes": 1}
                }
            _visible(lab, [6, 7])
            _ok(box.uninstall())
        else:
            assert receipt["code"] == "restart_required", receipt
            assert set(receipt["details"]["participants"]) == {"workers/rank1"}
            assert receipt["details"]["reason"] == "a computed field needs an explicit repair"
        assert _ok(box.source(MODULE))["structure_hash"] == parent["structure_hash"]

        # Generation invokes adjust on both workers, including the rank whose vote succeeded.
        probe = parent["source"].replace(
            old_return,
            'assert tuple(vars(self)) in (("base_offset",), ("base_offset", "cached_offset"))\n'
            "        " + old_return,
        )
        _ok(box.install(replace(_patch(box, "probe"), source=probe, targets=())))
        _visible(lab, [1, 2])
        _ok(box.uninstall())
    finally:
        assert box.close()
