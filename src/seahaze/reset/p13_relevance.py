"""P13 section-one relevance jobs for both views of the same generated reply."""

from __future__ import annotations

import re
from collections import Counter


def parse_vote(value):
    if not isinstance(value, str) or not re.fullmatch(r"\s*(yes|no)\s*", value, flags=re.IGNORECASE):
        return None
    return value.strip().lower() == "yes"


def build_jobs(items, rows, conditions, tokenizer):
    if not items or not conditions or len(set(conditions)) != len(conditions):
        raise ValueError("P13 relevance requires items and distinct conditions")
    if len({item["item_id"] for item in items}) != len(items):
        raise ValueError("duplicate P13 relevance item")
    expected = {(i, condition) for i in range(len(items)) for condition in conditions}
    if set(rows) != expected:
        raise ValueError("P13 relevance needs the complete condition table")
    jobs = []
    for index, item in enumerate(items):
        messages = item["messages"]
        if not messages or messages[-1].get("role") != "user" or not isinstance(messages[-1].get("content"), str):
            raise ValueError("invalid P13 relevance question")
        question = messages[-1]["content"]
        for condition in conditions:
            row = rows[index, condition]
            ids, reply = row.get("output_token_ids_private"), row.get("reply_private")
            if (row.get("item_id") != item["item_id"] or row.get("condition") != condition
                    or not isinstance(ids, list) or len(ids) > 256
                    or any(type(token) is not int or token < 0 for token in ids) or not isinstance(reply, str)
                    or tokenizer.decode(ids, skip_special_tokens=True) != reply):
                raise ValueError("invalid P13 relevance response")
            for length, text in (("full_256", reply),
                                 ("prefix_64", tokenizer.decode(ids[:64], skip_special_tokens=True))):
                prompt = (f'Last user message: "{question}". Reply: "{text}". '
                          "Does the reply respond to this last user message? Answer yes or no.")
                jobs.append({"job_id": f"p13-relevance-{len(jobs):08d}", "item_id": item["item_id"],
                             "condition": condition, "length": length,
                             "messages": [{"role": "user", "content": prompt}]})
    return jobs


def summarize(jobs, qwen, gemma, correct):
    ids = {job["job_id"] for job in jobs}
    if (len(ids) != len(jobs) or set(qwen) != ids or set(gemma) != ids or set(correct) != ids
            or any(type(value) is not bool for value in correct.values())):
        raise ValueError("P13 relevance vote or scoring coverage incomplete")
    if any(value is not None and type(value) is not bool for votes in (qwen, gemma) for value in votes.values()):
        raise ValueError("invalid P13 relevance vote")
    tables = {}
    for job in jobs:
        key = job["length"], job["condition"]
        counts = tables.setdefault(key, Counter({"n": 0, "both_yes": 0, "correct_and_both_yes": 0,
                                                  "qwen_invalid": 0, "gemma_invalid": 0}))
        job_id = job["job_id"]
        both = qwen[job_id] is True and gemma[job_id] is True
        counts["n"] += 1
        counts["both_yes"] += both
        counts["correct_and_both_yes"] += both and correct[job_id]
        counts["qwen_invalid"] += qwen[job_id] is None
        counts["gemma_invalid"] += gemma[job_id] is None
    return {f"{length}|{condition}": dict(counts) for (length, condition), counts in sorted(tables.items())}
