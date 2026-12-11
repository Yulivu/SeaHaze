# P7 core construction and checks: implementation handoff

This is an implementation handoff, not evidence of a completed P7 core.
Nothing in this document authorizes reading the 300 reserved dialogues. The
existing P7/P11 ordering, GPU headroom, no-overwrite, and protocol rules apply.

## Required independent ID evidence

`reset_p7_core_build.py` requires three distinct JSONL files containing **only
JSON strings**, one identifier per line: the IDs in P4 F2's 1,349-dialogue
input pool, an independently recorded list of the 300 P4-reserved IDs, and
the dev IDs. It reproduces the recorded P4 sorted-ID shuffle and checks that
its reserved 300 exactly match the independent list. The source IDs recovered
from the already-used F2 candidates must equal the other 1,049 IDs, and dev
must be disjoint from both groups. P4's historical name `sealed` for its full
input pool is not the P7 300-dialogue reserve.

As of the latest check, independent identifier-only manifests have not been
located. Do not read the reserved-dialogue records to manufacture them; do not
substitute a reserve list inferred only from the same candidates and call it
independent verification. No formal candidate build may start before this gate.

## Ordered stages

1. `scripts/reset_p7_core_build.py` verifies the ID split, restores only used
   F2 source histories, and checkpoints candidates by source. It checks legal
   cells, unique probes, the history limit, shared events and the pre-check
   quota. A failed quota writes a failure summary, not permission to proceed.
2. `scripts/reset_p7_generate_updates.py` requires the successful candidate
   summary and exact input. It checkpoints every generated event with
   no-thinking evidence and preserves invalid attempts. Generation is a
   separate GPU operation and has not yet received an actual-model smoke.
3. `scripts/reset_p7_core_finalize.py` independently reconstructs the
   generated rows from checkpoints, verifies generation evidence, rewrites all
   history settings to v2, selects the balanced pre-judge core and applies the
   design gate again. Its result is explicitly **pre-judge**, not final.
4. Run `scripts/reset_p7_judge_run.py` once per Qwen/Gemma family. It judges
   every distinct resolved change/mention event in the generated pool, not
   merely the focus event of the selected items. A shared event is not
   regenerated for each probe. Each judge has separate immutable checkpoints.
   Judge input describes the original setting without exposing the operation or
   new value, which would leak the answer. This corrects a prompt-input leak in
   the earlier P5 check; the resulting P7 judgments are not the same protocol
   as those historical results and do not change them.
5. `scripts/reset_p7_base_rate_run.py` samples up to 30 **distinct source
   dialogues** per legal cell. Each job uses its original recovered history,
   without injected settings or v2 rewrites, and the selected item's probe.
   Missing source diversity is reported rather than filled with duplicates.
6. `scripts/reset_p7_checks_report.py` revalidates both judge runs, the source
   split, base-rate jobs and all checkpoints. It retains all core items and
   writes private check masks. Two judges must agree with the expected label for
   each event in the history. The historical P5 first-token threshold is -2.
   Cells above 10% base rate are flagged, not deleted. An incomplete 30-source
   sample remains unknown, never a passing base-rate check. Post-check cells
   below 30 are reported; P7 says to continue despite those shortfalls.

The command-line interfaces document all required arguments via `--help`.
Generate from a committed code snapshot, use new private output directories,
and verify each summary before the next stage. All current checks are synthetic
CPU checks; real vLLM execution, two-family coverage, end-to-end results, HF
smoke and official P7 tables remain outstanding.
