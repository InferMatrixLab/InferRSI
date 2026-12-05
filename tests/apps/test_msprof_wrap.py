"""Exercise msprof launch permissions and post-exit export without a device."""

import os
import stat
import subprocess
from unittest.mock import patch

import pytest

from inferrsi.apps.host.profilers import WrapBackend


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="msprof control uses a POSIX FIFO")
def test_msprof_exports_dynamic_data_in_a_private_directory(tmp_path):
    directory = tmp_path / "profile"
    backend = WrapBackend("msprof", "msprof-tar-v1", directory, "test")
    previous = os.umask(0o002)
    try:
        backend.launch(["service"])
    finally:
        os.umask(previous)
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700

    with patch.object(subprocess, "run") as run:
        assert backend.export(17) == (directory, "msprof_*.json")
    args, kwargs = run.call_args
    assert args == (["msprof", "--export=on", "--output=" + str(directory)],)
    assert kwargs["check"] and kwargs["timeout"] == 17
