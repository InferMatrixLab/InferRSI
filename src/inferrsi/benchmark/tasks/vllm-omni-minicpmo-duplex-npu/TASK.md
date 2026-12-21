# MiniCPM-o 4.5 native full-duplex speech on one Ascend NPU

Reduce the median client time from the first audio append to the first returned
PCM packet. Keep the three-stage deployment, checkpoint, reference voice,
input timing and WebSocket protocol fixed. The client continues sending PCM
during the reply. A valid session needs a complete model response, non-silent
audio, a matching final transcript and a clean session close.

Each run starts a fresh server. Each sample opens a new WebSocket, uses
`listen_only` and sends 70 chunks of 16 kHz mono PCM16 at 200 ms intervals.
The pinned upstream recording is padded with silence to 14 seconds. This
checks overlapping transport during the reply. It does not test barge-in.
The client commits the complete input, waits for `response.done` with
`completed` status and closes the session. A timeout or premature disconnect
aborts the run and tears down its server.

One monotonic clock timestamps each append at send start and each message
on receipt before parsing. Offline replay validates every PCM payload. Time
to first audio starts at the first append and ends at receipt of the first
decodable 24 kHz packet. Connection setup and teardown are excluded. The
last input append and `response.output_audio.done` mark separate boundaries.
For timed samples the first packet must precede both the actual and scheduled
last append. Replay reports maximum input timing drift and rejects a slip of
one chunk or more. Missing evidence is INCONCLUSIVE and earns no score.
Both captures must identify the same device model and runtime package
versions, including the vLLM core and vllm-ascend separately.

Use the pinned 0.34 Day 0 branch in task.json. It retains the upstream MRv2
duplex implementation and starts with eager execution, single-step decoding
and CFM fusion disabled. Submit a cumulative Git diff as a string literal
in candidate.py. Only Python sources under vllm_omni/ and the execution
options in the NPU section of the pinned deployment may change. These cover
graph replay, CFM batching and fusion, and the release eight-token ngram
profiles. Keep the supplied baseline checkout clean. Do not change the
model, precompute a response, special-case the fixture, replay cached results,
change the client or move work outside the timer.

The evaluator starts a fresh server and excludes one warmup from the three
timed sessions. A valid improvement must survive a fresh final evaluation.
An empty patch is a control with score 1. The functional checks do not measure
speech fidelity, recognition accuracy or production readiness.
