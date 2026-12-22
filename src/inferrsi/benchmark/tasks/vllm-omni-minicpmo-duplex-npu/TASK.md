# MiniCPM-o 4.5 native full-duplex speech on one Ascend NPU

Minimize median time to first packet (TTFP) after the user finishes speaking.
Median sustained real-time factor (RTF) must be below 1. Keep the three-stage
deployment, checkpoint, reference voice,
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

One monotonic clock timestamps the simulated capture start (`input.start`),
each append at send start and each message on receipt before parsing. The
first block is sent at 200 ms. Offline replay validates every 24 kHz PCM16
packet and computes both metrics per session.

- TTFP runs from 5,190 ms after capture start to first audio packet receipt.
  This fixed endpoint is the end of the last 10 ms non-overlapping window
  with RMS at least −40 dBFS in the pinned recording (160 samples per window,
  full scale 32,768). The final speech block is due at 5,200 ms. TTFP includes
  the remaining capture and send delay. A reply before that block is sent
  or a silent first packet invalidates the sample.
- Sustained RTF divides the elapsed time between first and last audio packet
  receipts by the playback duration of all packets **after** the first
  (48 PCM bytes per ms). It requires at least two packets and a positive
  interval. The first packet's latency and audio, completion events and
  connection teardown are excluded.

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
timed sessions. The score is baseline median TTFP divided by candidate median
TTFP. Only a score above 1 with median RTF strictly below 1 is eligible.
A valid improvement must survive a fresh final evaluation. An empty patch
is a control with score 1. The functional checks do not measure
speech fidelity, recognition accuracy or production readiness.
