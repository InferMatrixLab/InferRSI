# Ask for help inside one optimization session

An optimization Agent can delegate one question and keep working in the same session. The experimental session CLI provides two optional helpers. The caller selects the model for each consultation. Apps supplies the provider only when the caller opts in. Manager decides what it can see, runs the permitted operations and returns a short suggestion with a citation. Ordinary session commands keep their existing entry points.

| Helper | When the caller asks | What Manager gives the helper | What comes back |
| --- | --- | --- | --- |
| Knowledge | After diagnosis in a project that allows knowledge. “Where is CPU quota documented?” | The question. The helper proposes a query, sees the readable local Find previews and selects one hit. Manager runs the pinned Read supplied by that Find. | A suggestion citing bytes from a delivered resource, its revision and the session Read receipt. |
| Analysis | When the caller has a measurement summary. “Copy took 8 ms and compute took 2 ms. What should I measure next?” | The question and up to the first 4 KiB of the supplied measurement. The helper can suggest checking overlap and point to the observation it used. | A suggestion citing bytes from that input and its digest. The caller decides whether to record a diagnosis through the existing workflow. |

```mermaid
flowchart LR
    P[Current Agent or CLI host] -->|1. Ask one question| M[Session Manager]
    M -->|2K. Question or previews| K[Knowledge subagent]
    K -->|3K. Query or chosen hit| M
    M -->|4K. Scoped Find or pinned Read| R[Knowledge]
    R -->|5K. Hits or delivered bytes| M
    M -->|6K. Delivered excerpts| K
    K -->|7K. Suggestion and quote| M
    M -->|2A. Measurement excerpt| A[Analysis subagent]
    A -->|3A. Hypothesis and quote| M
    M -->|8K or 4A. Checked citation and advice| P
```

On the knowledge branch, steps 2K–5K run once for Find and once for Read. Manager sends the delivered excerpts to the knowledge helper for its suggestion. On the analysis branch, the measurement can be discussed before the first diagnosis. Only the caller can adopt a suggestion and proceed through diagnosis, candidate edits or a round. For instance, the caller can pass its chosen bottleneck and evidence file to `inferrsi session diagnose`. The existing [Analyzer](../src/inferrsi/harness/analyzer/__init__.py) checks the supplied draft and Manager records it. A matching quote establishes what the helper saw. Its interpretation still needs review.

## Try the two paths

Run the example tests after installing InferRSI's development dependencies:

```bash
python -m pytest -q tests/apps/test_session_assist.py
```

The tests create real sessions and use scripted model replies. For the default provider, sign into the Codex CLI. Point the installed InferRSI CLI at an active session. Each command opts into one consultation. With no model options, both commands use GPT-6.2 Sol (high) through Codex:

```bash
inferrsi session assist knowledge --session "$SESSION" \
  --question "Which cgroup v2 files show CPU quota or throttling?"

inferrsi session assist analysis --session "$SESSION" \
  --question "What should I measure before optimizing copies?" \
  --measurement "Copy occupied 8 ms and compute occupied 2 ms. Overlap was not recorded."
```

Knowledge consultation uses the same `--limit N` as Find (default 5). For example, `--limit 50` lets the helper consider up to 50 previews and choose one source to read.

To use another Codex model, pass `--model MODEL_ID` on either command. To use a hosted model or your own inference server, supply its OpenAI-compatible Chat Completions base URL and the model ID registered there. For example:

```bash
inferrsi session assist knowledge --session "$SESSION" --question "Which source explains KV reuse?" \
  --provider-base-url "$MODEL_BASE_URL" --model "$KNOWLEDGE_MODEL" --api-key-env MODEL_API_KEY
```

The HTTPS adapter reads the credential from the named environment variable (default `OPENAI_API_KEY`). An unauthenticated loopback HTTP server also works; omit `--api-key-env` there. A compatible endpoint must return a JSON object containing the requested action. For another model, reasoning effort uses the provider's default unless the caller passes `--effort`.

The [model adapters](../src/inferrsi/apps/integrations/session_assist.py) use a fresh ephemeral Codex invocation or a Chat Completions request per call, with a maximum of 180 seconds per model call. All calls share the session cutoff for starting final evaluation. The host stops waiting and terminates the local provider process at the earlier deadline, including when an HTTP response is still streaming. The Manager supplies each turn’s inputs and retains the search and read handles. The knowledge adapter handles three calls. For `query` it returns search text. For `select` it receives an ordered list of previews and returns a zero-based index or `None`. For `advise`, both adapters receive the question and a list of excerpt strings. They return `None` to abstain, or an object such as:

```json
{"excerpt": 0, "quote": "copy 8 ms", "suggestion": "Measure copy/compute overlap before changing the transfer path."}
```

The CLI invokes the selected model only on an explicit `session assist` request. An explicit abstention or empty delivery returns `no_evidence`. Manager rejects unknown indices, invented quotes and stale session scope. A provider error propagates to the caller. A knowledge consultation can leave normal Find/Read receipts, even if the model abstains or fails. An analysis consultation creates no diagnosis.

## Scope of the draft

This synchronous prototype targets a single active caller. It bounds the knowledge path to one local Find, one pinned Read and one advice call. Advice can cite up to the first 4 KiB of each of three text resources in the delivery. Offsets are UTF-8 byte offsets in the cited receipt resource or the original measurement text. Analysis accepts up to 64 KiB of UTF-8 measurement text and sends the longest complete-character prefix that fits in 4 KiB. Put the observation you want analyzed in that prefix.

Every analysis result includes `measurement.input_bytes` for the full input, `sent_bytes` and `sent_sha256` for the exact prefix sent, and `truncated` when some input was omitted. For example, if a multibyte character crosses the limit, `sent_bytes` can be 4,095. An empty or whitespace-only measurement, or a blank prefix, skips the model call and reports zero bytes sent. These fields also appear on `no_evidence`. When advice includes a citation, its `sha256` still identifies the full original input.

The Manager rechecks session scope between calls and before returning. Durable request IDs, atomic admission across multiple callers, cancellation and cost accounting remain open for concurrent or unattended use. A configured provider sees the question and permitted excerpts; Apps owns provider selection, permission to send those data and credentials. The external task Agent, existing Analyzer checks and Evaluator retain their current responsibilities.

[Manager implementation](../src/inferrsi/harness/manager/_session_assist.py) · [Executable examples](../tests/apps/test_session_assist.py)
