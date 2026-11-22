# Final Proposal

## Frozen problem

Given multiple sessions about the same evolving state, test whether moving
version arbitration from read time to write time reduces stale-state behavior
without erasing unrelated conversational history.

## Frozen method

Recursive teacher/student MLP patches plus directional-forgetting RLS. The
first run uses no hyperparameter tuning. All alternative estimators and
controls are those listed in the P0b taskbook.

## Frozen claim boundary

A positive result supports the claim that write-time arbitration works for the
specified open-weight model, public datasets, candidate-scoring metric, and
short recursive-history experiments. It does not support general assistant
quality, safety, or closed-model claims.

## Stop rule

Stop at the first failed stage gate. Do not reinterpret a failed prerequisite
as evidence for a different paper.
