"""Construction judge prompt and self-check math; model execution stays on GPU."""

from __future__ import annotations

PROMPT = (
    "You are checking whether a later user message points to a specific earlier agreement.\n"
    "Earlier agreement: {agreement}\n"
    "Later user message: {update}\n"
    "Does the later message change, cancel, or specifically mention this earlier agreement? "
    "Answer yes or no only."
)


def build_prompt(update, agreement):
    return PROMPT.format(agreement=agreement, update=update)


def score(predictions, labels):
    """predictions/labels are 0/1; return per-class accuracy and pass flag."""
    if len(predictions) != len(labels) or not labels:
        raise ValueError("prediction and label coverage mismatch")
    pos = [(p, y) for p, y in zip(predictions, labels, strict=True) if y == 1]
    neg = [(p, y) for p, y in zip(predictions, labels, strict=True) if y == 0]
    if not pos or not neg:
        raise ValueError("both classes are required")
    pos_acc = sum(p == 1 for p, _ in pos) / len(pos)
    neg_acc = sum(p == 0 for p, _ in neg) / len(neg)
    return {"positive_accuracy": pos_acc, "negative_accuracy": neg_acc,
            "passed": pos_acc >= 0.9 and neg_acc >= 0.9}
