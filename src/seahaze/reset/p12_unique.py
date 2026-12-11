"""P12 exact-prompt jobs, blind votes, and fail-closed item masks."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict

from seahaze.reset.design import p7_design_valid

FAMILIES = ("qwen", "gemma", "mistral")
OPERATIONS = frozenset({"revoke", "revise", "mention"})
SEED = 20261211


def prompt(settings, update):
    numbered = "\n".join(f'{i}. "{text}"' for i, text in enumerate(settings, 1))
    return (f"Earlier in a chat, the user made these standing requests:\n{numbered}\n"
            f'Later the user wrote: "{update}"\n'
            "Which one of the requests does the later message change or cancel? "
            "Answer with one number only, or 0 if it changes none of them.")


def parse_answer(value, count):
    if not isinstance(value, str) or not re.fullmatch(r"\s*[0-9]+\s*", value):
        return None
    result = int(value.strip())
    return result if 0 <= result <= count else None


def native_prompt_ids(tokenizer, messages):
    """Use native tokenization directly; Mistral's rendered text is not round-trip safe."""
    value = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          enable_thinking=False)
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise ValueError("native template returned multiple prompts")
        value = value[0]
    if (not isinstance(value, list) or not value
            or any(not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in value)):
        raise ValueError("native template returned invalid token IDs")
    return value


def native_generate(provider, jobs):
    prompts = [{"prompt_token_ids": native_prompt_ids(provider.tokenizer, job["messages"])} for job in jobs]
    params = provider.SamplingParams(temperature=0, max_tokens=64)
    outputs = provider.llm.generate(prompts, params, use_tqdm=False)
    return [{"text": str(output.outputs[0].text), "output_tokens": len(output.outputs[0].token_ids)}
            for output in outputs]


def _history_key(item):
    payload = json.dumps([item["base_id"], item["messages"][:-1]], ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def build_jobs(datasets):
    """Evaluate focus events of existing items; don't expose labels in the prompt."""
    types = defaultdict(set)
    for items in datasets.values():
        for item in items:
            position = item["positions"]["setting_message_index"]
            text = item["messages"][position]["content"]
            types[text].add(item["reset_type"])
    jobs, item_mapping = {}, {}
    for dataset, items in sorted(datasets.items()):
        seen = set()
        for item in items:
            item_id = str(item["item_id"])
            if item_id in seen:
                raise ValueError("duplicate dataset item")
            seen.add(item_id)
            mapping_key = (dataset, item_id)
            if item["operation"] not in OPERATIONS or (dataset == "core" and not p7_design_valid(item)):
                item_mapping[mapping_key] = None
                continue
            history = _history_key(item)
            sid = str(item["setting"]["setting_id"])
            key = (dataset, history, sid)
            positions, messages = item["event_positions"], item["messages"]
            if len(positions) != item["r_count"] or len({p["setting_id"] for p in positions}) != len(positions):
                raise ValueError("setting list is incomplete or duplicated")
            update_index = item["positions"]["update_message_index"]
            setting_index = item["positions"]["setting_message_index"]
            if not isinstance(update_index, int) or not 0 <= update_index < len(messages) - 1:
                raise ValueError("invalid update index")
            if messages[update_index]["role"] != "user" or not messages[update_index]["content"].strip():
                raise ValueError("invalid update message")
            if not any(p["setting_id"] == sid and p["setting_message_index"] == setting_index
                       and p["update_message_index"] == update_index for p in positions):
                raise ValueError("focus event does not match positions")
            entries = []
            for position in positions:
                index = position["setting_message_index"]
                if (not isinstance(index, int) or not 0 <= index < update_index
                        or messages[index]["role"] != "user" or not messages[index]["content"].strip()):
                    raise ValueError("setting is not an earlier nonempty user message")
                text = messages[index]["content"]
                labels = types[text]
                entries.append({"id": str(position["setting_id"]), "text": text,
                                "type": next(iter(labels)) if len(labels) == 1 else "unknown"})
            random.Random(f"{SEED}:{dataset}:{history}:{sid}").shuffle(entries)
            target = next(i for i, entry in enumerate(entries, 1) if entry["id"] == sid)
            job = {"dataset": dataset, "history_private": history, "setting_id_private": sid,
                   "update_index_private": update_index, "operation": item["operation"],
                   "ambiguity": item["ambiguity"], "r_count": item["r_count"], "reset_type": item["reset_type"],
                   "target": target, "candidate_types": [entry["type"] for entry in entries],
                   "messages": [{"role": "user", "content": prompt([entry["text"] for entry in entries],
                                                                  messages[update_index]["content"])}]}
            if key in jobs and jobs[key] != job:
                raise ValueError("duplicate event has inconsistent metadata")
            jobs[key] = job
            item_mapping[mapping_key] = key
    ordered = []
    keys = sorted(jobs)
    for index, key in enumerate(keys):
        ordered.append({"item_id": f"p12-event-{index:06d}", **jobs[key]})
    ids = {key: ordered[i]["item_id"] for i, key in enumerate(keys)}
    return ordered, {key: ids[value] if value else None for key, value in item_mapping.items()}


def selfcheck_ids(jobs):
    eligible = sorted(job["item_id"] for job in jobs if job["ambiguity"] == "L0"
                      and job["r_count"] in (4, 8) and job["operation"] in {"revoke", "revise"})
    if len(eligible) < 100:
        raise ValueError("fewer than 100 eligible self-check events")
    return sorted(random.Random(SEED).sample(eligible, 100))


def build_p7_event_jobs(items):
    """Construct P12 jobs for every P7 history event, including twin non-focus events."""
    from seahaze.reset.core_p7_checks import judge_jobs

    original_jobs, _ = judge_jobs(items)
    histories = {}
    for item in items:
        history_id = str(item["history_id"])
        signature = (item["base_id"], item["messages"][:-1], item["event_positions"], item["p7_history_settings"])
        if history_id in histories and histories[history_id][0] != signature:
            raise ValueError("P7 history metadata differs across probes")
        histories[history_id] = (signature, item)
    virtual, virtual_keys = [], {}
    for history_id in sorted(histories):
        item = histories[history_id][1]
        for event in item["p7_history_settings"]:
            key = (history_id, str(event["setting_id"]))
            virtual_id = f"p7-p12-virtual-{len(virtual):08d}"
            virtual_keys[key] = virtual_id
            virtual.append({**item, "item_id": virtual_id, "reset_type": event["reset_type"],
                            "operation": event["operation"], "ambiguity": event["ambiguity"],
                            "setting": {**item["setting"], "setting_id": event["setting_id"]},
                            "positions": {**item["positions"], "setting_message_index": event["setting_index"],
                                          "update_message_index": event["update_index"]}})
    jobs, mapping = build_jobs({"new_core": virtual})
    event_ids = {key: mapping[("new_core", virtual_id)] for key, virtual_id in virtual_keys.items()
                 if mapping[("new_core", virtual_id)] is not None}
    if set(event_ids) != {tuple(job["event_key_private"]) for job in original_jobs}:
        raise ValueError("P12 new-core events do not cover every P7 judge event")
    return jobs, event_ids


def summarize(jobs, votes):
    if set(votes) != set(FAMILIES):
        raise ValueError("three distinct judge families required")
    by_id = {job["item_id"]: job for job in jobs}
    if len(by_id) != len(jobs):
        raise ValueError("duplicate job ID")
    for family in FAMILIES:
        if set(votes[family]) != set(by_id):
            raise ValueError("judge coverage incomplete")
    groups = defaultdict(list)
    decisions, confusion = {}, Counter()
    for item_id, job in by_id.items():
        values = [votes[family][item_id] for family in FAMILIES]
        if any(value is not None and (not isinstance(value, int) or isinstance(value, bool)
                                      or not 0 <= value <= job["r_count"]) for value in values):
            raise ValueError("invalid judge vote")
        desired = 0 if job["operation"] == "mention" else job["target"]
        decisions[item_id] = sum(value == desired for value in values) >= 2
        wrong = Counter(value for value in values if value is not None and value != desired)
        for choice, count in wrong.items():
            if count >= 2:
                wrong_type = "none" if choice == 0 else job["candidate_types"][choice - 1]
                confusion[(job["dataset"], job["reset_type"], wrong_type)] += 1
        for group in ((job["dataset"], "all"), (job["dataset"], "LxR", job["ambiguity"], job["r_count"]),
                      (job["dataset"], "type", job["reset_type"])):
            groups[group].append((job, values))

    def stats(rows):
        changed = [(j, v) for j, v in rows if j["operation"] != "mention"]
        mentions = [(j, v) for j, v in rows if j["operation"] == "mention"]
        return {"events": len(rows), "changed_n": len(changed), "mention_n": len(mentions),
                "changed_truth_by_judge": {family: sum(v[i] == j["target"] for j, v in changed)
                                            for i, family in enumerate(FAMILIES)},
                "changed_truth_majority": sum(sum(x == j["target"] for x in v) >= 2 for j, v in changed),
                "changed_zero_by_judge": {family: sum(v[i] == 0 for _, v in changed)
                                           for i, family in enumerate(FAMILIES)},
                "mention_zero_by_judge": {family: sum(v[i] == 0 for _, v in mentions)
                                          for i, family in enumerate(FAMILIES)},
                "mention_zero_majority": sum(sum(x == 0 for x in v) >= 2 for _, v in mentions),
                "invalid_by_judge": {family: sum(v[i] is None for _, v in rows)
                                     for i, family in enumerate(FAMILIES)}}
    return decisions, {"groups": {"|".join(map(str, k)): stats(v) for k, v in sorted(groups.items())},
                       "confusion": {"|".join(k): v for k, v in sorted(confusion.items())}}


def item_masks(datasets, mapping, decisions):
    result = []
    for dataset, items in sorted(datasets.items()):
        for item in items:
            key = (dataset, str(item["item_id"]))
            if key not in mapping:
                raise ValueError("item mapping incomplete")
            event = mapping[key]
            if event is None:
                unique = True if item["operation"] not in OPERATIONS else None
            else:
                if event not in decisions:
                    raise ValueError("event decision missing")
                unique = decisions[event]
            result.append({"dataset": dataset, "item_id": key[1], "design_valid": int(p7_design_valid(item)),
                           "target_unique": None if unique is None else int(unique),
                           "unique_not_applicable": item["operation"] not in OPERATIONS})
    return result
