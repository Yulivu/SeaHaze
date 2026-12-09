# P5 clean-directory demo validation

Date: 2026-12-09. Aggregate values only; no reply text is included.

## Validation

- Source code was cloned from a fresh Git bundle into a new directory.
- The demo used the saved 200-item set and 400 API rows for none/latest.
- The three saved open-model row files were joined by item ID.
- The regenerated aggregate matched the delivered report for all eight
  source-condition values.
- Twelve targeted tests passed in the clean clone.

## Values

| Source | none | latest |
|---|---:|---:|
| API | 0.4250 | 0.4600 |
| Qwen | 0.4050 | 0.4400 |
| Gemma | 0.4350 | 0.4650 |
| Mistral | 0.3100 | 0.3050 |

## Deviation

The first clean-directory attempt used a 223-item development-demo file rather
than the 200-item `s7` set. Only 26 API item IDs intersected, all eight checks
failed as expected, and the failed directory was preserved. The second attempt
used the correct 200-item set with 400/400 API row intersection and passed
8/8 aggregate checks.
