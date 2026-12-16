# Trial records

The fixed-panel and fresh-search identifiers distinguish comparable replay visits from independent proposal generation. Each successful measurement retains raw rows. Failed requests have a stage and a reason, and reused results refer to their original source. Never add duplicate rows to the independent measurement count.

- [Summary and chronological phase events](summary.json) include time and usage as reported, with no raw model messages.
- [Primary trial table](trials.jsonl) includes 28 fixed requests, four panel finals, six generated proposals and two native finals. The resident service records rejection stage and input size for a failed full check. It does not retain an invalid score.
- [Rejected cold output rows](failed-checks.json) include the first failing measurement for each cold numerical rejection. Nonfinite errors are represented by null. Never use these samples for a speedup.
- [Rank diagnostics](profile.json) are untimed single-block profiles and calibration measurements. Kernel families can overlap and are intentionally anonymized.
- [Device crossover](crossover.json) retains the second cold validation with assignments exchanged. [Layer audit](layers/) stores only times and tensor hashes. The additional probes and [Apps startup check](launcher-smoke.json) do not enter primary scoring.
- [Idle check](idle-smoke.json) records a separate B300 integration run after the rank-wait change. The controller waited 13 seconds after observing readiness, submitted the first source and repeated it. The trace records the resulting dispatch, rollback and reuse. It does not measure a long-idle timeout or count individual heartbeats.
