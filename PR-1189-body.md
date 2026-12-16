## Summary

Adds two first-party **planning** playbooks for fixed-budget **parallel-round** optimization (disjoint Lanes + outer Round barrier + joint close), and extends `optimization-search-policy` with measured-path / median / device-branch / gate-size checks.

| Playbook | Role |
| --- | --- |
| `parallel-round-campaign` | Per-lane editing rules: globs, init-once rejection, boot-debug budget, joint close on every device group that fits |
| `campaign-round-operator` | Operator checklist: freeze a Test, incumbent sampling schedule, measure, close, pitfalls that waste a Round |

**Scope (this PR):** image / latency-style Tests with an explicit **Round** budget (for example duplex OmniInteract gates). Evidence comes from Ascend image campaigns and BigIntShift-style parallel rounds.

**Out of scope / different harness:** InferRSI **Continuous Lane** (#1333 / #1197) reuses Lane ids but **not** this Round contract. Both playbooks now include a short cross-ref: CL progress is **charged attempts**, M0 promotes, CannBench `official_score` jobs, stage watchdog (+ optional multi-operator chain)—not stack-and-joint each outer round. CL operators should use the #1197 contract tree and CL babysit material, not this checklist.

This supersedes the skill portion of dirty #1003 on current `main` (joint-replica close harness work already landed via #1031).

### Follow-up head (`1683ae24`)

- Distinguish Continuous Lane from parallel-round in both new playbooks (table + refusal to run Round steps on `lanes4_cl` unless asked).
- Fix `test_hardware_filters_include_only_matching_and_shared_skills` backend counts **87 / 79 / 71** (two new `common` planning skills).

Joint-close alignment with landed `joint_pairs.py` / frozen `minimum_pairs` + `min_improvement_pct` remains the open reviewer thread from December; this head does not resolve that design pass.

## Knowledge authorship declaration

Material AI assistance was used to draft and edit:

- `src/inferrsi/knowledge/data/skill_library/playbooks/planning/parallel-round-campaign/SKILL.md`
- `src/inferrsi/knowledge/data/skill_library/playbooks/planning/campaign-round-operator/SKILL.md`
- `src/inferrsi/knowledge/data/skill_library/playbooks/planning/optimization-search-policy/SKILL.md`
- compiled catalog inputs and skill-coverage regenerated from those sources

Human review and campaign evidence from Ascend image Tests and Continuous Lane babysit runs guided what was kept for the CL cross-ref.

```knowledge-model-policy
{
  "schema_version": 1,
  "head_sha": "1683ae24a7556998702b5a1f8dc2f580b5e51c68",
  "human_only": true,
  "material_ai_authors": []
}
```

Set `human_only` to `false` and list admitted `material_ai_authors` if you want CI to reflect AI drafting on this head instead of human-only after review.

## Test plan

- [ ] `python tools/build_skill_index.py --source-revision --check`
- [ ] `python tools/build_skill_coverage.py --check`
- [ ] `pytest tests/knowledge/test_skill_index.py` (including hardware filter counts)
- [ ] knowledge skill-index / skill-library / source-snapshot tests

## Links

- Related: #1197 Continuous Lane contract, #1333 harness
- Flow diagram (external): numberwan.github.io campaign-round flow (removed from repo docs in `e746f7f`)