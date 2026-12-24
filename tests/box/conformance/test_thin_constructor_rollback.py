"""CPU rollback contracts for published thin initializers."""

import pytest

from inferrsi.box.protocol import BoxError, decode
from tests.box.conformance import test_thin_constructor as thin
from tests.box.conformance.test_structural_transactions import command

lab = thin.lab
pristine_fields = thin.pristine_fields
pytestmark = pytest.mark.parametrize("lab", [thin.SOURCE], indirect=True)


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("failure", ["enrollment", "reset"])
def test_failed_install_checks_constructor_ownership(lab, monkeypatch, failure, retain):
    box, endpoint, mod, root, state = lab
    aliases = []

    def fail(*_):
        if retain:
            aliases.append(mod.Layer.__init__)
        raise ValueError("injected failure after constructor publication")

    if failure == "enrollment":
        monkeypatch.setattr(endpoint.log.modules[mod.__name__], "_enroll", fail)
    else:
        monkeypatch.setattr(state, "reset", fail)
    spec = thin.thin_patch(box, mod, "self, config", "super().__init__(config)\n        self.x = 1")
    receipt = box.install(spec)
    assert receipt["code"] == ("in_doubt" if retain else "rolled_back")
    assert box.isolated is retain
    assert "__init__" not in vars(mod.Layer)
    assert all("x" not in vars(obj) for obj in root["layers"])


@pytest.mark.parametrize("retain", [False, True])
def test_group_reversal_checks_committed_constructor_ownership(lab, retain):
    box, endpoint, mod, root, _ = lab
    spec = thin.thin_patch(box, mod, "self, config", "super().__init__(config)\n        self.x = 1")
    cmd = command(box, "install", spec.payload())
    plan = endpoint.preflight_mutation(cmd)
    checkpoint = endpoint.log.checkpoint(plan[0])
    assert decode(endpoint.apply_prepared(cmd, plan, checkpoint=checkpoint))["code"] == "ok"
    if retain:
        aliases = [mod.Layer.__init__]
        with pytest.raises(BoxError) as error:
            endpoint.log.reverse(checkpoint)
        assert error.value.code == "in_doubt" and aliases[0] is not mod.Parent.__init__
    else:
        assert endpoint.log.reverse(checkpoint)["restored_request_state"] is True
    assert "__init__" not in vars(mod.Layer)
    assert all("x" not in vars(obj) for obj in root["layers"])
