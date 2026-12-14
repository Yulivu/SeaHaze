"""Per-list locator: one update against its top-8 earlier user messages."""

from __future__ import annotations

import math
from collections import Counter


def build_jobs(user_messages, p_y, *, limit=8):
    """Return one job per candidate update, with top-pY earlier user messages."""
    if (len(user_messages) != len(p_y) or len(user_messages) < 2
            or type(limit) is not int or limit < 1
            or any(not isinstance(text, str) or not text.strip() for text in user_messages)
            or any(isinstance(p, bool) or not isinstance(p, (int, float))
                   or not math.isfinite(p) or not 0 <= p <= 1 for p in p_y)):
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


def option_token_ids(tokenizer, rendered_prompt, count):
    """Require each exact continuation to be one distinct token in this template."""
    if type(count) is not int or not 1 <= count <= 8 or not isinstance(rendered_prompt, str):
        raise ValueError("invalid locator prompt or option count")
    prefix = tokenizer.encode(rendered_prompt, add_special_tokens=False)
    if not prefix:
        raise ValueError("empty rendered locator prompt")
    ids = []
    for choice in [str(i) for i in range(1, count + 1)] + ["0"]:
        full = tokenizer.encode(rendered_prompt + choice, add_special_tokens=False)
        if full[:len(prefix)] != prefix or len(full) != len(prefix) + 1:
            raise ValueError("locator choice is not a single contextual token")
        ids.append(full[-1])
    if len(set(ids)) != len(ids):
        raise ValueError("locator choice tokens are not distinct")
    return ids


def option_probabilities(logits, token_ids):
    """Stable normalization in explicit 1..N,0 order; never truncate missing choices."""
    if (not isinstance(logits, dict) or len(token_ids) < 2 or len(set(token_ids)) != len(token_ids)
            or any(token not in logits or not math.isfinite(logits[token]) for token in token_ids)):
        raise ValueError("missing or nonfinite locator logits")
    values = [logits[token] for token in token_ids]
    peak = max(values)
    return normalize_option_scores([math.exp(value - peak) for value in values], len(token_ids) - 1)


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
                        {r["best"]["confidence"] for r in changed + mentions if r["best"] is not None})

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
        elif row["operation"] in {"mention", "keep", "control"}:
            operation = row["operation"]
            counts[operation] += 1
            counts[f"{operation}_false"] += row["accepted"]
        else:
            raise ValueError("unknown operation")
    return {"all": dict(counts), "r_groups": {k: dict(v) for k, v in sorted(groups.items())}}
