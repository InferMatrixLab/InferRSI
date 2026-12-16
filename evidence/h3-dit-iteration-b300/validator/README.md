# Independent review

Run `check.py <omni_root> <measured_task_dir>` against the two frozen revisions in [the patch record](../patch/README.md). Its digest list predates the measurement. The driver and host were not permitted to alter the four externally owned time/accuracy gates. The current launcher's source differs as documented in the patch record.

Use `python evidence/h3-dit-iteration-b300/validator/replay.py` to recompute the retained observations with the standard library. It checks the evidence for internal consistency. It cannot authenticate the hardware or an untrusted host. The GPU procedure and additional held-out checks are documented in [the runnable example](../../../examples/minimax_h3_iteration/README.md).
