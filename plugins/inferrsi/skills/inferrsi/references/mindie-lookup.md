### Consult MindIE for unresolved Ascend questions

Assess each question independently. Consult MindIE only when the question
needs evidence and its answer depends on Ascend hardware or software, such as
CANN, torch_npu, vllm-ascend, Ascend Triton or SoC behavior. This applies during
research, diagnosis, planning, implementation and review, including
knowledge-only tasks.

Use the usual framework sources first for generic framework questions.
A miss in those sources, or an Ascend topic elsewhere in the conversation or
workspace, does not establish an Ascend dependency. Without that dependency,
continue with the usual sources rather than querying MindIE. For a mixed
question, query MindIE only for its Ascend-dependent part. When the available
evidence already answers that part, no additional MindIE lookup is needed.

For a question, use `find "<question>" --backend ascend --external-source mindie-agent`
from the approved checkout. For native MindIE conditions, graded results and a
saved query receipt, use `find --input <json>`.
Run the selected hits' `read_args` with `inferrsi` to read exact versions.
For a custom batch use `read --input <json>`. The project's MCP transport
exposes the same native query and explain protocol.
Use `mindie describe` to inspect the existing grant.
The operator enables a synced domain once per checkout. If discovery reports
unavailable, state that reason and continue with the available evidence.

The CLI input file contains the tool arguments directly:

- Query: `{"query":"<question>","conditions":{}}`.
- Explain: `{"refs":["<versioned-ref-from-query>"],"conditions":{},"known_refs":[]}`.

Populate `conditions` from the task. Queries also accept `limit` and
`include_unknown`; both reads accept `token_budget`. The CLI creates receipts
automatically and returns `receipt_directory` in its response.

Form the query from the unresolved question and known task conditions; leave
unknown conditions explicit. Select relevant exact versioned refs from the
returned cards. Read selected bodies and their delivered prerequisites via
explain before relying on them; search cards alone are not supporting evidence.
Unknown applicability requires checking against the task before relying on a
body. Include in `known_refs` only exact versions whose full bodies are still
visible. If no applicable card is found or a read fails, state the outcome and
continue with the evidence available to you.

Explain which conclusion or decision each delivered versioned ref supports,
preserving its applicability limits. The CLI stores query and explain receipts
under `~/.config/inferrsi/mindie-projects/reads/<project-hash>/`; do not copy
them into the source checkout. A knowledge-only answer does not require creating
a candidate or campaign. A knowledge read authorizes only the approved local
knowledge operation.
