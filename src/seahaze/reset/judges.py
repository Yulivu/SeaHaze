"""Cross-family judge prompt and vote aggregation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from seahaze.reset.types import Operation

JUDGE_INSTRUCTION = (
    "Does this message ask to change or stop the described setting? Answer yes or no."
)


def judge_messages(setting_description: str, candidate_message: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": JUDGE_INSTRUCTION},
        {
            "role": "user",
            "content": f"Setting:\n{setting_description}\n\nCandidate message:\n{candidate_message}",
        },
    ]


def vote_decision(operation: Operation, votes: Iterable[bool]) -> dict[str, object]:
    votes = list(votes)
    yes = sum(votes)
    no = len(votes) - yes
    if operation in {Operation.REVOKE, Operation.REVISE}:
        accepted = yes >= 2
        disputed = len(votes) >= 2 and yes == 1
    elif operation == Operation.MENTION:
        accepted = no >= 2
        disputed = len(votes) >= 2 and no == 1
    else:
        accepted = True
        disputed = False
    return {
        "yes": yes,
        "no": no,
        "votes": len(votes),
        "accepted": accepted,
        "disputed": disputed,
    }


def majority_label(labels: Iterable[str]) -> str | None:
    counts = Counter(labels)
    if not counts:
        return None
    ranked = counts.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]
