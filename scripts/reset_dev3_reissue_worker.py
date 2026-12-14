"""Round-based, resumable targeted generation and independent list votes.

The supplied providers implement VLLMTextProvider.generate. A caller must bind
the actual model bytes and runtime versions in the checkpoint identity and must
enforce GPU authorization. This module never chooses a mock provider.
"""

from __future__ import annotations

from dataclasses import asdict

from scripts.reset_dev3_reissue import candidate_jobs, candidate_verdict, generation_prompt, historical_context
from scripts.reset_dev3_versions import validate_reissued
from seahaze.reset.private_checkpoints import digest

MAX_ATTEMPTS = 10
FAMILIES = ("qwen", "gemma")
RETRY_POLICY = {"version": "per-item-seed-v1", "first_temperature": 0, "retry_temperature": 0.7}
SUPPLEMENT_POLICY = {"version": "masked-old-value-v2", "reuse": "accepted-only"}
ROW_KINDS = ("generation", "qwen_list", "qwen_replacement", "gemma_list", "gemma_replacement")


def case_prompt(case):
    """Return the frozen generation prompt chosen for this case."""
    prompt = case.get("generation_prompt")
    if prompt is None:
        return generation_prompt(case["event"], case["context"])
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("invalid stored generation prompt")
    return prompt


def supplement_cases(cases, prompts, builder):
    """Keep each accepted case on its verified prior prompt; rebuild the rest."""
    ids = {case["item"]["item_id"] for case in cases}
    if (not isinstance(prompts, dict) or not set(prompts).issubset(ids)
            or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts.values())
            or not callable(builder)):
        raise ValueError("invalid reused prompt map")
    updated = []
    for case in cases:
        item_id = case["item"]["item_id"]
        prompt = prompts[item_id] if item_id in prompts else builder(case["event"], case["context"])
        updated.append({**case, "generation_prompt": prompt})
    return updated


def find_accepted(cases, rows, identities, *, prompts=None):
    """Return item ID to accepted attempt; fail on unknown or ambiguous history.

    ``prompts`` maps item IDs to known prompt strings keyed by their digest, so a
    previous run that used a different generation prompt can still be verified.
    """
    accepted = {}
    for case in cases:
        item_id = case["item"]["item_id"]
        for attempt in range(MAX_ATTEMPTS):
            generation = rows.get(row_key(item_id, attempt, "generation"))
            if generation is None:
                continue
            prompt = case_prompt(case)
            if prompts is not None:
                prompt = prompts[item_id].get(generation.get("prompt_sha256"))
                if prompt is None:
                    raise ValueError("unknown generation prompt provenance")
            result = decision({**case, "generation_prompt": prompt}, rows, attempt, identities)
            if result["status"].startswith("pending"):
                break
            if result["status"] == "accepted":
                if item_id in accepted:
                    raise ValueError("duplicate accepted attempt")
                accepted[item_id] = attempt
                break
    return accepted


def make_cases(items, records):
    if (not items or len({item["item_id"] for item in items}) != len(items)
            or set(records) != {item["item_id"] for item in items}):
        raise ValueError("historical record coverage mismatch")
    result = []
    for item in items:
        event, context = historical_context(item, records[item["item_id"]])
        if item["operation"] not in {"revoke", "revise"}:
            raise ValueError("reissue only supports changed focus items")
        result.append({"item": item, "event": event, "context": context})
    return result


def input_digest(cases, identities, seed):
    return digest({"cases": [{**case, "event": asdict(case["event"])} for case in cases],
                   "judge_identities": identities, "seed": seed, "max_attempts": MAX_ATTEMPTS,
                   "generation_policy": RETRY_POLICY})


def row_key(item_id, attempt, kind):
    return digest([item_id, attempt, kind])


def keys(cases):
    ids = [case["item"]["item_id"] for case in cases]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("reissue cases must have distinct IDs")
    return [row_key(item_id, attempt, kind) for item_id in ids for attempt in range(MAX_ATTEMPTS)
            for kind in ("generation", "qwen_list", "qwen_replacement", "gemma_list", "gemma_replacement")]


def attempt_seed(seed, item_id, attempt):
    return int(digest([RETRY_POLICY["version"], seed, item_id, attempt])[:8], 16) % 2**31


def _answers(provider, prompts, *, seed, max_tokens, family, identity, item_seeds=None, temperature=0):
    jobs = [{"messages": prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]}
            for prompt in prompts]
    if item_seeds is not None:
        if len(item_seeds) != len(jobs):
            raise ValueError("generation seeds must cover all jobs")
        for job, item_seed in zip(jobs, item_seeds, strict=True):
            job["sampling_seed"] = item_seed
    output = provider.generate(jobs, max_new_tokens=max_tokens, seed=seed, temperature=temperature)
    if len(output) != len(prompts):
        raise RuntimeError("provider output coverage mismatch")
    rows = []
    for prompt, value in zip(prompts, output, strict=True):
        if (not isinstance(value.text, str) or not isinstance(value.provider_status, str)
                or type(value.output_tokens) is not int or not 0 <= value.output_tokens <= max_tokens
                or type(value.input_tokens) is not int or value.input_tokens < 0):
            raise RuntimeError("malformed provider output")
        rows.append({"family": family, "identity": identity, "prompt_sha256": digest(prompt),
                     "provider_status": value.provider_status, "input_tokens": value.input_tokens,
                     "output_tokens": value.output_tokens, "text": value.text})
    return rows


def _valid_row(row, family, identity, prompt, max_tokens):
    if (not isinstance(row, dict) or set(row) != {"family", "identity", "prompt_sha256", "provider_status",
                                                  "input_tokens", "output_tokens", "text"}
            or row["family"] != family or row["identity"] != identity or row["prompt_sha256"] != digest(prompt)
            or not isinstance(row["provider_status"], str) or type(row["input_tokens"]) is not int
            or row["input_tokens"] < 0 or type(row["output_tokens"]) is not int
            or not 0 <= row["output_tokens"] <= max_tokens or not isinstance(row["text"], str)):
        raise ValueError("reissue checkpoint provenance or content mismatch")
    return row["provider_status"] == "stop" and row["output_tokens"] > 0


def decision(case, rows, attempt, identities):
    item, event, context = case["item"], case["event"], case["context"]
    item_id = item["item_id"]
    generation = rows.get(row_key(item_id, attempt, "generation"))
    if generation is None:
        return {"status": "pending_generation"}
    if not _valid_row(generation, "qwen", identities["qwen"], case_prompt(case), 64):
        return {"status": "rejected", "reason": "generation_status"}
    try:
        blind, replacement = candidate_jobs(event, context, generation["text"])
    except ValueError:
        return {"status": "rejected", "reason": "lexical"}
    votes = {}
    for family in FAMILIES:
        votes[family] = {}
        for label, prompt in (("list", blind), ("replacement", replacement)):
            if prompt is None:
                continue
            row = rows.get(row_key(item_id, attempt, f"{family}_{label}"))
            if row is None:
                return {"status": "pending_votes"}
            if not _valid_row(row, family, identities[family], prompt, 8):
                return {"status": "rejected", "reason": f"{family}_{label}_status"}
            votes[family][label] = row
    candidate, verdict = candidate_verdict(item, event, context, generation, votes,
                                           judge_identities=identities, prompt=case_prompt(case))
    return {"status": "accepted" if verdict["accepted"] else "rejected", "verdict": verdict,
            **({"candidate": candidate} if verdict["accepted"] else {})}


def _pending(cases, rows, attempt, identities):
    result = []
    for case in cases:
        for number in range(attempt):
            previous = decision(case, rows, number, identities)
            if previous["status"].startswith("pending"):
                raise ValueError("previous reissue attempt is incomplete")
            if previous["status"] == "accepted":
                break
        else:
            result.append(case)
    return result


def run_family_round(cases, store, provider_factory, *, family, attempt, identities, seed):
    """Qwen generates and votes; Gemma independently votes in a later pass."""
    if (family not in FAMILIES or type(attempt) is not int or not 0 <= attempt < MAX_ATTEMPTS
            or type(seed) is not int or set(identities) != set(FAMILIES)
            or not all(isinstance(value, str) and value for value in identities.values())
            or identities["qwen"] == identities["gemma"]):
        raise ValueError("invalid reissue round identity")
    if (store.keys != keys(cases) or not isinstance(store.identity, dict)
            or store.identity.get("input_sha256") != input_digest(cases, identities, seed)):
        raise ValueError("reissue checkpoint identity or coverage mismatch")
    rows = store.load()
    pending = _pending(cases, rows, attempt, identities)
    provider = None

    def obtain(jobs, max_tokens, *, generation=False):
        nonlocal provider
        missing = []
        for item_id, kind, prompt in jobs:
            key = row_key(item_id, attempt, kind)
            if key in rows:
                _valid_row(rows[key], family, identities[family], prompt, max_tokens)
            else:
                missing.append((key, prompt, item_id))
        if missing:
            if provider is None:
                provider = provider_factory()
            stochastic = generation and attempt > 0
            answers = _answers(provider, [prompt for _, prompt, _ in missing], seed=seed + attempt,
                               max_tokens=max_tokens, family=family, identity=identities[family],
                               item_seeds=([attempt_seed(seed, item_id, attempt) for _, _, item_id in missing]
                                           if stochastic else None),
                               temperature=RETRY_POLICY["retry_temperature"] if stochastic else 0)
            for (key, _, _), row in zip(missing, answers, strict=True):
                store.save(key, row)
                rows[key] = row

    if family == "qwen":
        obtain([(case["item"]["item_id"], "generation", case_prompt(case))
                for case in pending], 64, generation=True)

    votes = []
    for case in pending:
        item_id, event, context = case["item"]["item_id"], case["event"], case["context"]
        generation = rows.get(row_key(item_id, attempt, "generation"))
        prompt = case_prompt(case)
        if generation is None:
            raise ValueError("Qwen generation must precede Gemma voting")
        if not _valid_row(generation, "qwen", identities["qwen"], prompt, 64):
            continue
        try:
            blind, replacement = candidate_jobs(event, context, generation["text"])
        except ValueError:
            continue
        if family == "gemma":
            for label, judge_prompt in (("list", blind), ("replacement", replacement)):
                if judge_prompt is not None:
                    row = rows.get(row_key(item_id, attempt, f"qwen_{label}"))
                    if row is None:
                        raise ValueError("Qwen vote must precede Gemma voting")
                    _valid_row(row, "qwen", identities["qwen"], judge_prompt, 8)
        votes.append((item_id, f"{family}_list", blind))
        if replacement is not None:
            votes.append((item_id, f"{family}_replacement", replacement))
    obtain(votes, 8)
    return [decision(case, rows, attempt, identities)["status"] for case in pending]


def assemble_release(original, failed, cases, store, identities, *, check_templates):
    """Build a new version only from 44 accepted attempts and checked templates."""
    if {case["item"]["item_id"] for case in cases} != failed:
        raise ValueError("reissue cases differ from historical 44")
    rows = store.load()
    accepted = {}
    mapping = []
    for case in cases:
        item_id = case["item"]["item_id"]
        for attempt in range(MAX_ATTEMPTS):
            result = decision(case, rows, attempt, identities)
            if result["status"] == "accepted":
                accepted[item_id] = result["candidate"]
                mapping.append({"item_id": item_id, "attempt": attempt,
                                "verdict": result["verdict"]})
                break
            if result["status"].startswith("pending"):
                break
    if set(accepted) != failed:
        raise ValueError(f"reissue incomplete: {len(accepted)}/{len(failed)}")
    reissued = [accepted.get(item["item_id"], item) for item in original]
    differences = validate_reissued(original, reissued, failed)
    check_templates(reissued)
    return {"version": "dev3-reissued-v1", "items": reissued,
            "mapping": mapping, "differences": differences}
