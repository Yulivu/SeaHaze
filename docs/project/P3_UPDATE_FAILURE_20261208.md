# P3 update-generation failure diagnosis

Date: 2026-12-08

Selected 100 placeholders not recovered in the saved generation output.

- Baseline regeneration: 48/100 valid.
- Baseline invalid reasons: `old_present` 51, `new_missing` 1.
- Most common failure: old value still present.
- One prompt repair emphasized not reusing distinctive old-value words.
- Repaired-prompt success: 68/100.

This is a `+20` item improvement on the same 100 placeholders. dev was not
modified.

