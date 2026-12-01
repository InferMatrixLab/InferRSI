# #715 first-party Task compatibility rehearsal on three surfaces

This isolated Windows rehearsal used eight fixture grants to exercise the existing v0.3.4 command surface on wheel, Codex and WorkSwarm. The public receipt contains package references already present in the official history, command arguments, exit codes, byte counts and SHA-256 digests. The captured payloads and rehearsal packages remain in the isolated verification environment.

- The repository code was `1cd61e94f24ec530a3f07b6ac3f8b177428cb1ce`. The staged fixture commit was `6678e0cc93936da4f8352c7d325e05a874b6f7d5`. The receipt records the generation, seal manifest and three installation artifact digests.
- On each surface, eight references ran fifteen scenarios each. Across the 360 runs, the verifier rehashed all 720 recorded output streams. On each surface the 48 unmodified vs explicit generation pairs matched byte for byte. Across all three surfaces, each of the 104 non-wrong-selector scenarios also had identical raw streams.
- The group checks verify every member in original order, including the scoped Record, and refuse delivery a single byte below the group budget. All 48 wrong-selector attempts delivered zero body bytes. The wheel rejects an invalid generation before emitting JSON. The two host wrappers report the requested revision as unavailable.
- Formal release acceptance remains 0/107. The fixture grants apply to this isolated rehearsal. Record the actual release and its audience authorization per package before counting any result toward formal acceptance.

The earlier [official v0.3.4 and shared-candidate baseline](../715-eight-task-callers/README.md) records the historical inputs. [Receipt](receipt.json) SHA-256 is `e28bb6f8477fcdaa9169aaa2d33d2ea5103dfbe812f1bd52fcbaab94d15805ce`.
