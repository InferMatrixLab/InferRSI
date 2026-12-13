# Direction policy after a search plateau

An Agent-chosen search can spend its remaining rounds on one kind of change.
An optional **direction policy** takes over round admission once the search has
plateaued: every later round must cite the decision the controller issued and
name the mechanism it implements, so the retained records show which mechanism
each attempt tested and what it earned (Refs
[#947](https://github.com/InferMatrixLab/InferRSI/issues/947)).

The policy is opt-in and covers packaged-task sessions only. It changes who
chooses the next round. It does not change assessment, budgets, the final
retest or the evidence a round retains. Sessions started without a policy keep
their existing behavior.

## Declare a policy

A policy is a UTF-8 JSON file of at most 64 KiB. Its full value is frozen into
`plan.json` under `direction_policy` with the rule `version` and a
`config_sha256`, in the same way a candidate ranking configuration is frozen, so
a resumed session rebuilds the rule from the plan and never from the file.

```json
{
  "schema_version": 1,
  "id": "ucb",
  "mechanisms": [
    {"id": "operator-fusion", "skills": ["host-overhead-optimization"]},
    {"id": "kv-cache-reuse", "skills": []},
    {"id": "graph-layout", "skills": []}
  ],
  "plateau": {"window": 3, "epsilon": 0.05},
  "attempt_cap": 12,
  "alpha": 0.05
}
```

| Field | Rule |
| --- | --- |
| `id` | `ucb`, the only accepted policy. |
| `mechanisms` | At least one, each once, with a lowercase `id` and a list of distinct `skills` ids. The list order breaks ties and sequences the first attempts. `skills` is shown to the Agent in each decision; the policy does not resolve it. |
| `plateau` | `window` (integer ≥ 1) and `epsilon` (0 ≤ ε < 1) of the rule that hands the search to the policy. |
| `attempt_cap` | Positive integer: attempts admitted under the policy before only `final` remains. At least one per declared mechanism. |
| `alpha` | Positive exploration coefficient that keeps the bonus finite through the attempt cap. |

A policy takes these six fields and no other. A missing one, an extra one, or a
boolean where a number is required is refused before the session directory is
created.

Start the session with `--round-mode up_to` and the policy file. The round
budget must cover the plateau window plus one attempt per mechanism, and
`attempt_cap` cannot exceed it:

```bash
inferrsi session start benchmark qwen21-denoise-npu \
  --session ./outputs/qwen-rsi \
  --round-mode up_to --rounds 20 \
  --direction-policy ./direction-ucb.json \
  --max-minutes 240 --evaluation-timeout-seconds 1200 \
  --condition current-agent-with-rsi \
  --evaluation-prefix 'npu run --gpus 1 --timeout 18m --wait 1m --' \
  --evaluation-args '--pairs 2 --samples 3 --warmups 1'
```

`up_to` is required because the attempt cap ends the search before the round
budget; `final` then needs its explicit `--reason`, as for any other early
final. Without `--round-mode`, a packaged session keeps `exact` rounds.

## Three phases

`session status` reports the policy under `direction_policy` with its `phase`.

**armed.** Rounds proceed as usual and need no declaration. After each settled
round the controller evaluates the plateau rule on the conclusive rounds
(`completed` or `candidate_failure` with no `INCONCLUSIVE` verdict). Interrupted
and inconclusive rounds leave the window unchanged. The gain compares the verified
best with the incumbent immediately before the last `window` conclusive rounds:

- `minimize` uses `(incumbent_before_window - best) / incumbent_before_window`
- `maximize` uses `(best - incumbent_before_window) / best`

A packaged task scores a speedup, so a gain is the relative speedup over that
incumbent, not the difference of two ratios. The policy becomes **active** when
the gain is at most `epsilon`. The hit records what it compared, so the gain can
be recomputed: `incumbent_before_window`, `best` and the `denominator` it divided
by. The fields `incumbent_before_window_sha256` and `best_sha256` identify the
two retained candidates, even if their scores coincide. `session status` shows
the gain for the current window alongside this checkpoint.

**active.** The controller issues one decision for the next round. The Agent
implements it and cites it when submitting:

```bash
inferrsi session status --session ./outputs/qwen-rsi
# Copy direction_policy.receipt.id into RECEIPT and use the returned mechanism_id.
RECEIPT='<receipt-id-from-session-status>'
inferrsi session round --session ./outputs/qwen-rsi \
  --candidate ./outputs/qwen-rsi/work/candidate.py \
  --hypothesis 'Fuse the RMS norm and linear projection of each decoder layer' \
  --direction-receipt "$RECEIPT" --mechanism-id operator-fusion
```

A decision is bound to its session, round number, current diagnosis, reference
epoch and incumbent digest. One decision admits one attempt. Admission
consumes it before anything is retained or run. A missing declaration, a
replayed or superseded receipt, or a mechanism the decision did not select is
refused, and a refusal consumes nothing.

**exhausted.** After `attempt_cap` admitted attempts, or when no declared
mechanism remains available, no further round is admitted. Run `final` with
`--reason`.

The decision kinds are `singleton` (one available mechanism), `initialization`
and `score_based`. UCB tries each untried available mechanism first in
declaration order, then picks the highest
`mean_reward + alpha * sqrt(2 * ln(1 + N) / n)` with declaration order breaking
ties, where `N` is the number of conclusive attempts of the epoch and `n` the
mechanism's. UCB draws no random number: every decision is reproduced from the
frozen policy and the retained rounds when the session is reloaded.

## Reward, statistics and epochs

A conclusive round rewards its mechanism with the relative gain of its outcome:
an adopted candidate earns the gain over the incumbent it replaced, clamped to
`[0, 1]`. Candidate failures and quality rejections earn zero. A result with an
`INCONCLUSIVE` verdict cannot replace the incumbent, even when execution completed.
An inconclusive, interrupted or unrun attempt earns nothing and
is not a pull of the mechanism, but the admitted attempt still counts against
the cap.

Each `session diagnose` replaces the outstanding receipt. A change in the
declared bottleneck or reference epoch resets the statistics and available
mechanisms. The controller compares the trimmed `--bottleneck` text exactly.
Reuse the same wording when adding evidence for the same bottleneck. Each
reset records `reason`, `diagnosis_id` and `reference_epoch` under `epoch_resets`.
An ordinary improvement of the incumbent keeps the statistics.

Each round record carries its `direction_policy` binding: `receipt`, `epoch`,
`kind`, the declared `mechanism_id`, the `available` and `excluded` mechanisms,
and after settlement `conclusive` and `reward`. `summary.json` reports the policy
with:

- `exposures`: the admitted attempts by decision kind. Only a round is an
  exposure. A decision spent on an exclusion, or left outstanding when the search
  ended, tested nothing and is not one.
- `effective_exposures`: the attempts with a `score_based` decision, which is a
  choice between already-tried feasible mechanisms. Initialization and singleton
  attempts are reported beside it and never counted in it.
- `epoch_resets`, per-mechanism `arms`, the directed `sequence`, and a
  `round_robin_replay` under each round's available set. The replay counts its
  own choices on conclusive rounds and starts fresh in each epoch.

On every load the controller recomputes attempts, exposures and statistics from
the retained records, and checks each round against the decision it cites. A
repeated settlement, an edited counter or a rebound round is refused.

## Infeasible directions and the available set

No applicability filter exists in this version. Each decision offers every
declared mechanism minus the mechanisms excluded as infeasible in the current
epoch, and logs that fallback: `availability` is `all_declared` or
`declared_minus_exclusions`, with the `excluded` ids beside the `available` set.

When the selected direction cannot be implemented, record the evidence instead
of submitting a round:

```bash
inferrsi session exclude-mechanism --session ./outputs/qwen-rsi \
  --direction-receipt "$RECEIPT" --mechanism-id operator-fusion \
  --reason 'The fused kernel is unavailable for this sequence length on this build'
```

The exclusion spends the outstanding decision, not an attempt: the controller
records the mechanism, the decision and the reason, then issues a new decision
from the remaining mechanisms. Only the selected direction of the outstanding
decision can be excluded, and only with a nonempty reason. An excluded mechanism
keeps its statistics. At the next epoch every declared mechanism becomes
available again. The exclusion stays in the log.

When no declared mechanism remains, the policy stops with
`stop.reason = no_available_mechanism`. `final` is then the next action, and the
verified incumbent is the candidate it retests. A stopped policy stays stopped.

`final` can also end the search at any time in `up_to` mode. Cancelling a probe
that way never changes the incumbent: the final retests the best retained
candidate, and an outstanding decision expires with the search.

## Choose an exploration coefficient

The UCB bonus shrinks with the number of attempts, and its scale is set by
`alpha`. With gains of a few percent, a bonus larger than the gains makes the
rule follow the bonus, which is round-robin order; a bonus far below them makes
it follow the first success.

```bash
python tools/experiments/direction_alpha_replay.py --attempts 8 12 20 --alphas 0.02 0.05 0.1 0.5 1
```

The tool prints three tables computed with the session's own rule. `bonus` gives
the bonus for a least-pulled mechanism under balanced round-robin allocation,
and `alpha_for_gain` the coefficient at which the bonus equals a gain of
2%, 5% or 10%. `rows` compare each coefficient on synthetic success-and-gain
scenarios: mean collected reward with its Monte Carlo error, the pull pattern to
expect (`mean_pulls` per mechanism beside the pulls of the round-robin
diagnostic), expected reward relative to always using the best fixed mechanism,
how often the sequence departs from round-robin, and the number of score-based
decisions. `published`
reproduces with the same rule the pull patterns that were computed by hand on the
governing Issue before this tool existed, and says whether each one matches.

Synthetic gains are capped at one. Both sides of the reward comparison account
for the success rate on the first attempt and on later attempts. The tables show
the scale at which `alpha` has an effect; they do not choose `alpha` for a task
and are not device evidence.

## Scope

- Ordinary packaged-task sessions. Service-reuse, sequential project and AB/BA
  sessions refuse direction declarations and mechanism exclusions.
- The available set is every declared mechanism minus the recorded exclusions.
  Filtering mechanisms by skill, hardware or retrieved applicability is not
  modelled, and no exclusion happens without recorded evidence. A feasibility
  clarification is not modelled either: a direction leaves the available set only
  through a recorded exclusion.
- Only the UCB rule is selectable. The `uniform` and `agent` rules of the RFC's
  device comparison need their own scope decision, as does any way of continuing
  one settled history under several rules.
- The policy starts no process and changes no budget. Time, rounds and the
  final retest keep their existing owners.
