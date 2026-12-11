"""P12 majority decisions with a third judge only for split correctness."""

from __future__ import annotations

from collections import Counter, defaultdict


def truth(job):
    return 0 if job["operation"] == "mention" else job["target"]


def split_ids(jobs, first, second):
    ids = {job["item_id"] for job in jobs}
    if len(ids) != len(jobs) or set(first) != ids or set(second) != ids:
        raise ValueError("first two judge coverages must be complete")
    for job in jobs:
        count, target = job.get("r_count"), job.get("target")
        if (job.get("operation") not in {"revoke", "revise", "mention"}
                or type(count) is not int or count < 1
                or type(target) is not int or not 1 <= target <= count):
            raise ValueError("invalid conditional-judge truth metadata")
        for vote in (first[job["item_id"]], second[job["item_id"]]):
            if vote is not None and (type(vote) is not int or not 0 <= vote <= count):
                raise ValueError("invalid conditional-judge first-stage vote")
    return {job["item_id"] for job in jobs
            if (first[job["item_id"]] == truth(job)) != (second[job["item_id"]] == truth(job))}


def summarize(jobs, first, second, third):
    required = split_ids(jobs, first, second)
    if set(third) != required:
        raise ValueError("third judge must cover exactly the split-correctness events")
    decisions, grouped, confusion = {}, defaultdict(list), Counter()
    for job in jobs:
        key, desired = job["item_id"], truth(job)
        votes = [first[key], second[key]] + ([third[key]] if key in third else [])
        if any(v is not None and (not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= job["r_count"])
               for v in votes):
            raise ValueError("invalid judge vote")
        decisions[key] = sum(value == desired for value in votes) >= 2
        wrong = Counter(value for value in votes if value is not None and value != desired)
        for choice, count in wrong.items():
            if count >= 2:
                kind = "none" if choice == 0 else job["candidate_types"][choice - 1]
                confusion[(job["dataset"], job["reset_type"], kind)] += 1
        for group in ((job["dataset"], "all"), (job["dataset"], "LxR", job["ambiguity"], job["r_count"]),
                      (job["dataset"], "type", job["reset_type"])):
            grouped[group].append((job, votes))

    def stats(rows):
        result = {"events": len(rows), "third_judged": sum(len(votes) == 3 for _, votes in rows)}
        for name, selected in (("changed", [(j, v) for j, v in rows if j["operation"] != "mention"]),
                               ("mention", [(j, v) for j, v in rows if j["operation"] == "mention"])):
            result[f"{name}_n"] = len(selected)
            result[f"{name}_majority"] = sum(decisions[j["item_id"]] for j, _ in selected)
            result[f"{name}_per_judge"] = {
                judge: {"judged": sum(len(v) > index for _, v in selected),
                        "correct": sum(len(v) > index and v[index] == truth(j) for j, v in selected),
                        "zero": sum(len(v) > index and v[index] == 0 for _, v in selected),
                        "invalid": sum(len(v) > index and v[index] is None for _, v in selected)}
                for index, judge in enumerate(("qwen", "gemma", "llama"))
            }
        return result

    return decisions, {"groups": {"|".join(map(str, key)): stats(rows) for key, rows in sorted(grouped.items())},
                       "confusion": {"|".join(key): count for key, count in sorted(confusion.items())}}
