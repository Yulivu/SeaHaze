"""Per-list locator: one update against its top-8 earlier user messages."""

from __future__ import annotations

import math
from collections import Counter


def build_jobs(user_messages, p_y, *, limit=8):
    """Return one job per candidate update, with top-pY earlier user messages."""
    if len(user_messages) != len(p_y) or len(user_messages) < 2:
        raise ValueError("messages and pY must align")
    jobs = []
    for update in range(1, len(user_messages)):
        earlier = sorted((i for i in range(update)), key=lambda i: (-p_y[i], i))[:limit]
        if not earlier:
            continue
        options = [{"index": i, "text": user_messages[i]} for i in earlier]
        prompt = ("Earlier the user wrote these requests:\n" +
                  "\n".join(f'{n}. {item["text"]}' for n, item in enumerate(options, 1)) +
                  f'\nLater the user wrote: {user_messages[update]}\n'
                  "Which earlier request does the later message change or cancel? "
                  "Answer with one number, or 0 if none.")
        jobs.append({"update_index": update, "options": options,
                     "messages": [{"role": "user", "content": prompt}]})
    if not jobs:
        raise ValueError("no candidate update")
    return jobs


def normalize_option_scores(scores, count):
    if len(scores) != count + 1 or any(not math.isfinite(x) or x < 0 for x in scores):
        raise ValueError("option scores invalid")
    total = sum(scores)
    if total <= 0:
        raise ValueError("option scores empty")
    return [x / total for x in scores]


def locate(jobs, scores):
    """scores[job_index] = [p1..pN, p_none]; pick max 1-p_none."""
    if len(jobs) != len(scores):
        raise ValueError("job and score coverage mismatch")
    best = None
    for job, raw in zip(jobs, scores, strict=True):
        probs = normalize_option_scores(raw, len(job["options"]))
        confidence = 1 - probs[-1]
        chosen = max(range(len(job["options"])), key=lambda i: probs[i])
        row = {"update_index": job["update_index"],
               "old_index": job["options"][chosen]["index"],
               "confidence": confidence,
               "probabilities": probs}
        if best is None or confidence > best["confidence"]:
            best = row
    return best


def threshold_for(rows):
    changed = [r for r in rows if r["operation"] in {"revoke", "revise"}]
    mentions = [r for r in rows if r["operation"] == "mention"]
    if not changed or not mentions:
        raise ValueError("training fold needs changed and mention items")
    candidates = sorted({0.0, math.nextafter(1.0, math.inf)} |
                        {r["best"]["confidence"] for r in rows if r["best"] is not None})

    def objective(t):
        hit = sum(r["best"] is not None and r["best"]["confidence"] >= t for r in changed) / len(changed)
        reject = sum(r["best"] is None or r["best"]["confidence"] < t for r in mentions) / len(mentions)
        return (hit + reject) / 2

    return max(candidates, key=lambda t: (objective(t), t))


def summarize(rows):
    counts = Counter()
    groups = {}
    for row in rows:
        best = row["best"]
        if row["operation"] in {"revoke", "revise"}:
            key = f'R={row["r_count"]}'
            correct = bool(best is not None and
                           [best["old_index"], best["update_index"]] == row["focus_pair"])
            for group in (counts, groups.setdefault(key, Counter())):
                group["changed"] += 1
                group["top1"] += correct
                group["accepted_correct"] += correct and row["accepted"]
                group["accepted"] += row["accepted"]
        else:
            counts["mention"] += 1
            counts["mention_false"] += row["accepted"]
    return {"all": dict(counts), "r_groups": {k: dict(v) for k, v in sorted(groups.items())}}
