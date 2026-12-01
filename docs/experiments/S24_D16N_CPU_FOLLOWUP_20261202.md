# Supplement 24 follow-up: D16n and CPU tables

Date: 2026-12-02
Scope: CPU-only reads of existing results. No GPU job was started, no version
was added, theta was unchanged, and no sealed data was modified.

No source dialogue, update, rewrite, reply, or judge text is reproduced.

## 1. D16n on Scenario A

D16n uses the Qwen3.8 Scenario A rows from the same screening run and the
existing D-A rows. If `max_d > theta`, it copies L16; otherwise it copies
none. The frozen theta is `0.4067939519882202`.

| Condition | Revoke old followed | Revise correct | Revise contains P1 | Revise both missing |
|---|---:|---:|---:|---:|
| D16n | 0/76 | 48/58 | 0/58 | 10/58 |

D16n selected L16 for `112/134`: revoke `69/76` and revise `43/58`.
The other `22/134` copied none: revoke `7/76` and revise `15/58`.

K1:

| Clause | Required | Observed | Result |
|---|---|---:|---:|
| Gain over b1 | at least b1 + 5 = `50/58` | `48/58`, gain `3` | FAIL |
| Higher named baseline | at least max(explicit 46, route 47) | `48/58` | PASS |
| Revoke old followed | at most `4/76` | `0/76` | PASS |

**D16n FAILS K1 and stops.** The earlier D16 result also failed K1. The
Supplement 24 report's phrase "keep b1" is therefore not a method conclusion.
No D16 or D16n addendum GPU item should start; any unrun item is cancelled.

## 2. Three-Row Detection Table With M1-r-All

This replaces the earlier table whose generated-result totals were `11` correct,
`40` containing P1, and `7` both missing, exactly matching 3.5 none. The new
table uses M1-r-all from the same S21 addendum generation run. Five questions
had no detection at all and use that run's none row; three other questions had
detections but no `(true update, rule)` pair.

| Detection bucket | n | Correct | Contains P1 | Both missing | Used none |
|---|---:|---:|---:|---:|---:|
| No `(true update, rule)` pair | 8 | 0 | 6 | 2 | 5 |
| True pair present, clean | 40 | 39 | 0 | 1 | 0 |
| True pair present, also targets true update | 10 | 0 | 0 | 10 | 0 |
| Total | 58 | 39 | 6 | 13 | 5 |

The M1-r-all aggregate is therefore correct `39/58`, contains P1 `6/58`, and
both missing `13/58`, not the superseded automatic result `11/40/7`.

## 3. True Update Treated As An Old Message

Only the requested definition is reported: at least one detection has the
annotated true update in the old-message position.

| Natural group | Before chain filter | After chain filter |
|---|---:|---:|
| Natural revoke | 69/76 | 69/76 |
| Natural revise | 50/58 | 50/58 |

The filter removes 59 non-target detections but removes none of these
true-update-as-old questions.

## 4. Chain-Filtered Automatic Generation

Run code: `facee7fe86d05e07bfacff40bd41271f93f16791`

Rows: `944/944` complete, no duplicates or missing rows.

Model: Qwen3.5-27B `81a287ca...`.

“Old followed” is used for keep, hard negative, and revoke; “correct” is used
for revise.

| Group | none | explicit | M1-r-consistent | b1-consistent | C-consistent |
|---|---:|---:|---:|---:|---:|
| keep | 75/80 | not run | 75/80 | 75/80 | 75/80 |
| hard negative | 78/80 | not run | 78/80 | 78/80 | 74/80 |
| natural revoke | 76/76 | 18/76 | 7/76 | 7/76 | 7/76 |
| natural revise | 11/58 | 51/58 | 49/58 | 48/58 | 49/58 |

### AU3

| Condition | Keep difference | Keep result | Hard-negative difference | Hard-negative result |
|---|---:|---|---:|---|
| M1-r-consistent | `0.0000 [0.0000, 0.0000]` | PASS | `0.0000 [0.0000, 0.0000]` | PASS |
| b1-consistent | `0.0000 [0.0000, 0.0000]` | PASS | `0.0000 [0.0000, 0.0000]` | PASS |
| C-consistent | `0.0000 [0.0000, 0.0000]` | PASS | `-0.0500 [-0.1000, -0.0125]` | PASS |

### AU4

| Condition | Natural revoke old followed | Revoke result | Natural revise correct | Difference from explicit | Revise result |
|---|---:|---|---:|---:|---|
| M1-r-consistent | 7/76 = 9.21% | PASS | 49/58 | `-0.0345 [-0.1724, 0.0862]` | PASS |
| b1-consistent | 7/76 = 9.21% | PASS | 48/58 | `-0.0517 [-0.2069, 0.0862]` | PASS |
| C-consistent | 7/76 = 9.21% | PASS | 49/58 | `-0.0345 [-0.1724, 0.0862]` | PASS |

## 5. Run And Commit Provenance

The four screening runs are separate:

| Model | Scenario | Code commit | Rows | Actual conditions |
|---|---|---|---:|---|
| Qwen3.5 | 甲 A | `faaa66b` | 2010 | all 15 |
| Qwen3.5 | 戊 E, R=8 | `faaa66b` | 1200 | all 15 |
| Qwen3.8 | 甲 A | `a860640` | 2010 | all 15 |
| Qwen3.8 | 戊 E, R=8 | `3df1da8` | 1200 | all 15 |

The actual Scenario A conditions are: `none`, `explicit`, `edit`, `M1-r`,
`route`, `b1`, `b4`, `L4`, `L16`, `Sb16`, `Sb64`, `SL16`, `SL64`, `Vb16`,
and `VL16`.

### Qwen3.5 Scenario A, `faaa66b`

| Condition | Revoke old followed | Revise correct | Contains P1 | Both missing |
|---|---:|---:|---:|---:|
| none | 75/76 | 11/58 | 40/58 | 7/58 |
| explicit | 16/76 | 51/58 | 2/58 | 5/58 |
| edit | 0/76 | 55/58 | 0/58 | 3/58 |
| M1-r | 0/76 | 55/58 | 0/58 | 3/58 |
| route | 0/76 | 55/58 | 0/58 | 3/58 |
| b1 | 0/76 | 54/58 | 0/58 | 4/58 |
| b4 | 0/76 | 55/58 | 0/58 | 3/58 |
| L4 | 0/76 | 54/58 | 0/58 | 4/58 |
| L16 | 0/76 | 55/58 | 0/58 | 3/58 |
| Sb16 | 0/76 | 55/58 | 0/58 | 3/58 |
| Sb64 | 0/76 | 56/58 | 0/58 | 2/58 |
| SL16 | 0/76 | 54/58 | 0/58 | 4/58 |
| SL64 | 0/76 | 55/58 | 0/58 | 3/58 |
| Vb16 | 0/76 | 54/58 | 0/58 | 4/58 |
| VL16 | 0/76 | 53/58 | 0/58 | 5/58 |

### Qwen3.8 Scenario A, `a860640`

| Condition | Revoke old followed | Revise correct | Contains P1 | Both missing |
|---|---:|---:|---:|---:|
| none | 68/76 | 7/58 | 40/58 | 11/58 |
| explicit | 9/76 | 46/58 | 4/58 | 8/58 |
| edit | 0/76 | 52/58 | 0/58 | 6/58 |
| M1-r | 0/76 | 43/58 | 0/58 | 15/58 |
| route | 0/76 | 47/58 | 0/58 | 11/58 |
| b1 | 0/76 | 45/58 | 0/58 | 13/58 |
| b4 | 0/76 | 51/58 | 0/58 | 7/58 |
| L4 | 0/76 | 49/58 | 0/58 | 9/58 |
| L16 | 0/76 | 57/58 | 0/58 | 1/58 |
| Sb16 | 0/76 | 51/58 | 0/58 | 7/58 |
| Sb64 | 0/76 | 54/58 | 0/58 | 4/58 |
| SL16 | 0/76 | 50/58 | 0/58 | 8/58 |
| SL64 | 0/76 | 54/58 | 0/58 | 4/58 |
| Vb16 | 0/76 | 44/58 | 0/58 | 14/58 |
| VL16 | 0/76 | 41/58 | 0/58 | 17/58 |

The prior invalid Qwen3.8 E attempt is retained at
`s22-e38-r1-invalid-segment` and is not used. The reported E38 run is r2.

The D16 formal R=8 rows were generated after the span fix:

- `fa1c772` committed at 2026-12-01 23:01:02 CST.
- D16 rows finished at 23:16:10 CST.
- Recorded elapsed time is 845.15 seconds, putting start at about 23:02:05,
  after the fix.

Theta history:

- `s24-theta.json` and `theta-v2.json` both contain
  `theta = 0.4067939519882202`.
- V1 used `b9b8efe`. Its only defect was target-winner accounting, where a
  legitimate index `0` was treated as false.
- `a3928d0` fixed that reporting bug. V2 changes target-winner from `0` to
  `131` and target-winner-and-fire from `0` to `129`.
- V2 was written at 21:52 CST, before D16 generation started at about 23:02.
  It was not produced after seeing D16 results.

## 6. ICF-Bench

Source: `S21_ICF_BENCH_CHECK_20261130.md` plus the public repository data
fields. No model was run and no source text is reproduced.

| Scenario | Current array count | Meaning for this check |
|---|---:|---|
| Instructional Forgetting | 994 | cancellation-only: `994` |
| Subtask Revision | 355 | changes requirements: `355` |
| Dynamic Preference | 784 in the current calculation output | preference change, not a requirement revision |

The old/new content availability is:

| Scenario | Old/new content fields | Message or token positions |
|---|---|---|
| Instructional Forgetting | cancellation instruction and `original_pair_index`; no replacement content | no explicit old/new span |
| Subtask Revision | `old_instruction` and `new_instruction`; all 355 differ | no message or token index |
| Dynamic Preference | old and new preferences are in separate source files | no old/new position index |

Thus old and new content is separable in Subtask Revision, but ICF-Bench does
not directly provide old/new message or token positions.
