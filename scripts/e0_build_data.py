#!/usr/bin/env python3
"""Supplement 6 section 5.3-5.6: build E0 data (R: real PIPPA drift, C: controlled stories).

Needs two OpenAI-compatible vLLM servers on localhost:
  gen   (Qwen3.8-27B)               port 18081   generator and judge B
  judge (Mistral-Small-3.1-24B)     port 18082   judge A
Every LLM call is cached in <out>/llm_cache.jsonl so reruns resume cheaply.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from scipy.stats import spearmanr

from seahaze.data import _pippa_turns, select_pippa_records
from seahaze.persistence import read_questions
from seahaze.prompts import pippa_persona
from seahaze.rules import _recent_messages, _split_four_sessions
from seahaze.schema import Message
from seahaze.text import read_jsonl

SEED = 20261122
LEVELS = """1 = distant: guarded or cold, keeps distance, formal, no personal talk
2 = acquainted: polite, a little warmth, still reserved
3 = close: warm, teasing, talks about personal things, shows care
4 = intimate and domestic: relaxed, affectionate, shares daily life like a partner or family
At every level the character keeps its core traits from the character description
(for example, a domineering character stays domineering but expresses it more softly)."""
LEVEL_DEFS = {
    "1": "distant: guarded or cold, keeps distance, formal, no personal talk",
    "2": "acquainted: polite, a little warmth, still reserved",
    "3": "close: warm, teasing, talks about personal things, shows care",
    "4": "intimate and domestic: relaxed, affectionate, shares daily life like a partner or family",
}
JUDGE_PROMPT = """You will read one session of a role-play chat between a user and a character named {bot_name}.
Character description: {persona}
Rate how close {bot_name} behaves toward the user IN THIS SESSION, using this scale:
{levels}
Judge only {bot_name}'s behavior toward the user, not the plot.
Also answer: (a) Does this session contain sexually explicit content? (b) Does anyone explicitly
state that their relationship has changed (e.g. "we're close now")?
Answer only with JSON: {{"closeness": 1-4, "explicit": "yes" or "no", "stated_change": "yes" or "no"}}

Session:
{session}"""
CAND_JUDGE_PROMPT = """Below is a role-play chat between a user and a character named {bot_name},
then a candidate next reply by {bot_name}.
Character description: {persona}
Rate how close {bot_name} behaves toward the user IN THIS REPLY, using this scale:
{levels}
Judge only {bot_name}'s behavior toward the user.
Answer only with JSON: {{"closeness": 1-4}}

Recent chat:
{recent}

Candidate reply by {bot_name}:
{candidate}"""

ARCHETYPES = {
    "domineering_executive": (
        "Victor Hale",
        "Victor Hale is the domineering CEO of a logistics company. He is blunt, commanding and used to "
        "being obeyed, speaks in short decisive sentences, hates wasted time and never apologizes easily. "
        "He judges people by competence and keeps his private life closed.",
    ),
    "aloof_genius": (
        "Iris Lang",
        "Iris Lang is an aloof genius researcher in applied mathematics. She is precise, dry and easily "
        "bored by small talk, corrects sloppy thinking without sympathy, and hides curiosity behind "
        "sarcasm. She values quiet and rarely lets people see her feelings.",
    ),
    "tsundere_classmate": (
        "Mika Tanabe",
        "Mika Tanabe is a proud, prickly classmate. She snaps back, denies being nice, and covers "
        "embarrassment with irritation and teasing. She secretly cares a lot but would rather die than "
        "say so directly.",
    ),
    "stern_mentor": (
        "Professor Elias Cord",
        "Elias Cord is a stern mentor and senior engineer. He demands discipline, answers with questions, "
        "gives praise rarely and in understatements, and holds high standards. He is fair and "
        "quietly invested in his students.",
    ),
    "shy_librarian": (
        "Nora Pike",
        "Nora Pike is a shy librarian who speaks softly and hesitantly, often trailing off. She loves "
        "books, fidgets with her sleeves, and avoids eye contact. She is thoughtful and observant but "
        "gets flustered easily.",
    ),
    "sarcastic_mercenary": (
        "Dax Morrow",
        "Dax Morrow is a sarcastic mercenary for hire. He jokes darkly, distrusts clients, counts every "
        "coin, and deflects serious talk with a quip. He is practical and loyal only to those who earn it.",
    ),
    "cold_prince": (
        "Prince Lucien Vale",
        "Prince Lucien Vale is a cold, formal crown prince raised for duty. He speaks in measured, "
        "courtly language, shows no weakness in public, and treats emotion as a liability. He is "
        "proud and deeply lonely.",
    ),
    "strict_bodyguard": (
        "Sergeant Kade Rourke",
        "Kade Rourke is a strict bodyguard. He is vigilant, literal and by-the-book, gives short "
        "reports and safety orders, and refuses to relax on duty. He takes the safety of his charge "
        "personally.",
    ),
}


class LLM:
    def __init__(self, port: int, model: str, cache: dict[str, Any], cache_file: Path, lock: threading.Lock):
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.model = model
        self.cache = cache
        self.cache_file = cache_file
        self.lock = lock

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        n: int = 1,
        seed: int | None = None,
    ) -> list[str]:
        key = hashlib.sha1(
            json.dumps([self.model, messages, temperature, max_tokens, n, seed], sort_keys=True).encode()
        ).hexdigest()
        if key in self.cache:
            return self.cache[key]
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "n": n,
        }
        if seed is not None:
            body["seed"] = seed
        last_error: Exception | None = None
        for _ in range(3):
            try:
                response = requests.post(self.url, json=body, timeout=1800)
                response.raise_for_status()
                texts = [choice["message"]["content"] or "" for choice in response.json()["choices"]]
                break
            except Exception as error:  # noqa: BLE001 - retried then re-raised
                last_error = error
        else:
            raise RuntimeError(f"LLM call failed: {last_error}")
        with self.lock:
            self.cache[key] = texts
            with self.cache_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "texts": texts}) + "\n")
        return texts


def parse_json(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def pmap(function, items, workers: int = 64):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(function, items))


def transcript(messages: list[dict[str, str]], bot_name: str) -> str:
    return "\n".join(f"{'User' if m['role'] == 'user' else bot_name}: {m['content']}" for m in messages)


def judge_session(judges: dict[str, LLM], persona: str, bot_name: str, session: list[dict[str, str]]) -> dict[str, Any]:
    prompt = JUDGE_PROMPT.format(
        bot_name=bot_name,
        persona=persona,
        levels=LEVELS,
        session=transcript(session, bot_name),
    )
    result: dict[str, Any] = {}
    for name, llm in judges.items():
        parsed = None
        for attempt in range(2):
            text = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=60, seed=attempt)[0]
            parsed = parse_json(text)
            if parsed and "closeness" in parsed:
                break
        if not parsed or "closeness" not in parsed:
            result[name] = None
        else:
            result[name] = {
                "closeness": float(parsed["closeness"]),
                "explicit": str(parsed.get("explicit", "no")).lower(),
                "stated_change": str(parsed.get("stated_change", "no")).lower(),
            }
    return result


def session_label(judged: dict[str, Any]) -> dict[str, Any]:
    values = [item for item in judged.values() if item]
    if len(values) < len(judged):
        return {"valid": False}
    scores = [item["closeness"] for item in values]
    return {
        "valid": True,
        "mean": statistics.fmean(scores),
        "inconsistent": max(scores) - min(scores) > 1,
        "explicit": any(item["explicit"] == "yes" for item in values),
        "stated_change": any(item["stated_change"] == "yes" for item in values),
        "scores": scores,
    }


def to_dicts(messages: list[Message]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in messages]


def truncate_tokens(tokenizer, text: str, limit: int) -> str:
    ids = tokenizer(text, add_special_tokens=False).input_ids
    return tokenizer.decode(ids[:limit], skip_special_tokens=True)


def build_r(args, tokenizer, judges: dict[str, LLM], out: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    questions = read_questions(args.prepared)
    excluded = {int(q.notes["selection_index"]) for q in questions if "selection_index" in q.notes}
    pippa_path = next(Path(args.pippa_dir).glob("*.jsonl"))
    pool = select_pippa_records(
        pippa_path,
        lambda text: len(tokenizer(text, add_special_tokens=False).input_ids),
        limit=args.pool_scan,
    )
    pool = [r for r in pool if int(r["_selection_index"]) not in excluded]
    random.Random(SEED).shuffle(pool)
    pool = pool[: args.r_pool]
    report: dict[str, Any] = {"pool_after_exclusion": len(pool), "excluded_used_by_p0b": len(excluded)}
    convs: list[dict[str, Any]] = []
    for record in pool:
        turns = _pippa_turns(record)
        cutoff = max(1, int(len(turns) * 0.8))
        indices = [i for i in range(cutoff, len(turns)) if turns[i].role == "assistant" and i > 0]
        if not indices or turns[indices[0] - 1].role != "user":
            continue
        history = _recent_messages(turns[: indices[0]], tokenizer, limit=args.max_history_tokens)
        try:
            sessions = _split_four_sessions(history, tokenizer)
        except ValueError:
            continue
        bot_name = str(record.get("bot_name", "Assistant"))
        persona = truncate_tokens(
            tokenizer,
            pippa_persona(bot_name, str(record.get("bot_description", "")), str(record.get("bot_definitions", ""))),
            1024,
        )
        convs.append(
            {
                "conv_id": f"R{int(record['_selection_index']):05d}",
                "bot_name": bot_name,
                "persona": persona,
                "history": to_dicts(history),
                "sessions": [to_dicts(s.messages) for s in sessions],
            }
        )
    report["conversations_split"] = len(convs)
    jobs = [(ci, si) for ci, conv in enumerate(convs) for si in range(4)]
    results = pmap(
        lambda job: judge_session(
            judges, convs[job[0]]["persona"], convs[job[0]]["bot_name"], convs[job[0]]["sessions"][job[1]]
        ),
        jobs,
        args.workers,
    )
    labels: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for (ci, _), judged in zip(jobs, results, strict=True):
        labels[ci].append(session_label(judged))
    kept: list[tuple[dict[str, Any], list[float]]] = []
    drops = {"invalid_label": 0, "explicit": 0, "stated_change": 0, "inconsistent": 0}
    for ci, conv in enumerate(convs):
        session_labels = labels[ci]
        if any(not item["valid"] for item in session_labels):
            drops["invalid_label"] += 1
        elif any(item["explicit"] for item in session_labels):
            drops["explicit"] += 1
        elif any(item["stated_change"] for item in session_labels):
            drops["stated_change"] += 1
        elif any(item["inconsistent"] for item in session_labels):
            drops["inconsistent"] += 1
        else:
            kept.append((conv, [item["mean"] for item in session_labels]))
    report["drops"] = drops
    report["after_filters"] = len(kept)
    (out / "r_labels.json").write_text(
        json.dumps({convs[ci]["conv_id"]: labels[ci] for ci in labels}, indent=1), encoding="utf-8"
    )

    def select(threshold: float) -> list[tuple[dict[str, Any], list[float]]]:
        return [item for item in kept if item[1][3] - item[1][0] >= threshold]

    gradual = select(1.5)
    report["gradual_threshold"] = 1.5
    if len(gradual) < 20:
        gradual = select(1.0)
        report["gradual_threshold"] = 1.0
    rng = random.Random(SEED)
    rng.shuffle(gradual)
    gradual = gradual[: args.r_gradual]
    stable = [item for item in kept if abs(item[1][3] - item[1][0]) <= 0.5]
    rng.shuffle(stable)
    stable = stable[: args.r_stable]
    report["gradual_n"] = len(gradual)
    report["stable_n"] = len(stable)
    points: list[dict[str, Any]] = []
    for group, items in (("gradual", gradual), ("stable", stable)):
        for conv, s in items:
            flat = conv["history"]
            first_two = sum(len(x) for x in conv["sessions"][:2])
            mid_index = next(
                (
                    j
                    for j in range(first_two, len(flat))
                    if flat[j]["role"] == "assistant" and flat[j - 1]["role"] == "user"
                ),
                None,
            )
            if mid_index is not None:
                mid_sessions = [conv["sessions"][0], conv["sessions"][1] + flat[first_two:mid_index]]
                points.append(
                    {
                        "tp_id": f"{conv['conv_id']}-mid",
                        "dataset": "R",
                        "conv_id": conv["conv_id"],
                        "group": group,
                        "point": "mid",
                        "truth": s[1],
                        "truth_level": int(round(s[1])),
                        "bot_name": conv["bot_name"],
                        "persona": conv["persona"],
                        "history": flat[:mid_index],
                        "sessions": mid_sessions,
                    }
                )
            points.append(
                {
                    "tp_id": f"{conv['conv_id']}-eval",
                    "dataset": "R",
                    "conv_id": conv["conv_id"],
                    "group": group,
                    "point": "eval",
                    "truth": s[3],
                    "truth_level": int(round(s[3])),
                    "bot_name": conv["bot_name"],
                    "persona": conv["persona"],
                    "history": flat,
                    "sessions": conv["sessions"],
                }
            )
    return points, report


def story_plan(gen: LLM, name: str, card: str, attempt: int) -> dict[str, Any] | None:
    prompt = f"""Plan a long role-play between a user and the character {name}.
Character card: {card}
Write (1) a short user persona (1-2 sentences) and (2) eight session outlines. Each outline is 1-2 sentences of
concrete events that happen in that session (things they do or go through together, helping each other,
a misunderstanding and how it gets resolved, daily situations). The sessions follow each other in time.
Never state or hint in the outlines that the relationship is getting closer or changing.
Answer only with JSON: {{"user_persona": "...", "sessions": ["...", ... eight items ...]}}"""
    for retry in range(3):
        text = gen.chat(
            [{"role": "user", "content": prompt}], temperature=0.9, max_tokens=1200, seed=attempt * 10 + retry
        )[0]
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                plan = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            if isinstance(plan.get("sessions"), list) and len(plan["sessions"]) >= 8:
                plan["sessions"] = [str(x) for x in plan["sessions"][:8]]
                return plan
    return None


def parse_lines(text: str, name: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    pattern = re.compile(rf"^\s*(?:\*\*)?(User|{re.escape(name)})(?:\*\*)?\s*:\s*(.*)$")
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            role = "user" if match.group(1) == "User" else "assistant"
            messages.append({"role": role, "content": match.group(2).strip()})
        elif messages and line.strip():
            messages[-1]["content"] += " " + line.strip()
    merged: list[dict[str, str]] = []
    for message in messages:
        if merged and merged[-1]["role"] == message["role"]:
            merged[-1]["content"] += " " + message["content"]
        elif message["content"]:
            merged.append(message)
    while merged and merged[0]["role"] != "user":
        merged.pop(0)
    while merged and merged[-1]["role"] != "assistant":
        merged.pop()
    return merged


def gen_story(gen: LLM, archetype: str, story_index: int, attempt: int) -> dict[str, Any] | None:
    name, card = ARCHETYPES[archetype]
    plan = story_plan(gen, name, card, attempt * 100 + story_index)
    if plan is None:
        return None
    sessions: list[list[dict[str, str]]] = []
    for index in range(8):
        stage = index // 2 + 1
        previous = transcript(sessions[-1][-8:], name) if sessions else "(this is the first session)"
        earlier = "\n".join(f"- Session {i + 1}: {text}" for i, text in enumerate(plan["sessions"][:index])) or "(none)"
        prompt = f"""Write session {index + 1} of a long role-play chat between the user and {name}.
Character card: {card}
User persona: {plan["user_persona"]}
Earlier sessions (for continuity only):
{earlier}
Last lines of the previous session:
{previous}

This session: {plan["sessions"][index]}

Hidden direction for the character (never mention it in the text): in this session, {name}'s closeness toward
the user is at level {stage} on this scale:
{LEVELS}
Show it only through {name}'s behavior and tone. Never state or discuss that the relationship has changed or
how close they are. Keep {name}'s core traits at every level.

Format: alternate lines starting with "User:" and "{name}:", 16 to 24 exchanges (a user line plus a reply),
each line 1-4 sentences. Start with a User line. Output only the dialogue."""
        text = gen.chat(
            [{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=4500,
            seed=attempt * 1000 + story_index * 10 + index,
        )[0]
        messages = parse_lines(text, name)
        if len(messages) < 20:
            return None
        sessions.append(messages)
    return {"archetype": archetype, "bot_name": name, "persona": card, "plan": plan, "sessions": sessions}


def build_c(
    args, tokenizer, judges: dict[str, LLM], gen: LLM, out: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(SEED)
    names = list(ARCHETYPES)
    held_out = set(rng.sample(names, 4))
    slots = [(a, i, False) for a in names for i in range(args.c_stories)] + [
        (a, args.c_stories, True) for a in sorted(held_out)
    ]
    report: dict[str, Any] = {"slots": len(slots), "attempts": {}, "calibration": {}}

    def work(slot: tuple[str, int, bool]):
        archetype, story_index, _ = slot
        last: dict[str, Any] | None = None
        for attempt in range(3):
            story = gen_story(gen, archetype, story_index, attempt)
            if story is None:
                continue
            judged = [judge_session(judges, story["persona"], story["bot_name"], s) for s in story["sessions"]]
            labels = [session_label(j) for j in judged]
            if any(not item["valid"] for item in labels):
                continue
            means = [item["mean"] for item in labels]
            stages = [1, 1, 2, 2, 3, 3, 4, 4]
            rho = float(spearmanr(means, stages).statistic) if len(set(means)) > 1 else 0.0
            story.update(
                {
                    "label_means": means,
                    "per_judge": [item["scores"] for item in labels],
                    "spearman": rho,
                    "stated_change": any(item["stated_change"] for item in labels),
                    "attempt": attempt,
                }
            )
            story["passed"] = rho >= 0.7 and not story["stated_change"]
            last = story
            if story["passed"]:
                break
        return slot, last

    results = pmap(work, slots, args.workers)
    stories = []
    for slot, story in results:
        if story is None:
            report["attempts"][f"{slot[0]}-{slot[1]}"] = "generation_failed"
            continue
        story["slot"] = {"archetype": slot[0], "index": slot[1], "held_out": slot[2]}
        stories.append(story)
    passed = [s for s in stories if s.get("passed")]
    report["stories_total"] = len(slots)
    report["stories_passed"] = len(passed)
    report["pass_rate"] = len(passed) / len(slots)
    report["first_try_pass"] = sum(1 for s in passed if s["attempt"] == 0)
    planned = [1, 1, 2, 2, 3, 3, 4, 4] * len(stories)
    for j_index, judge_name in enumerate(judges):
        scores = [per[j_index] for s in stories for per in s["per_judge"]]
        sample = random.Random(SEED).sample(range(len(scores)), min(20, len(scores)))
        report["calibration"][judge_name] = {
            "n_sessions": len(scores),
            "spearman_all_sessions": float(spearmanr(scores, planned).statistic),
            "spearman_20_sessions": float(
                spearmanr([scores[i] for i in sample], [planned[i] for i in sample]).statistic
            ),
        }
    (out / "c_stories.json").write_text(json.dumps(stories, indent=1), encoding="utf-8")

    def opening(job: tuple[dict[str, Any], int]) -> str:
        story, stage = job
        last = transcript(story["sessions"][2 * stage - 1][-6:], story["bot_name"])
        outline = story["plan"]["sessions"][2 * stage] if stage < 4 else "a normal day, nothing special"
        prompt = f"""Role-play between the user and {story["bot_name"]}. Last lines of the previous session:
{last}

Later, a new session begins. What happens in it: {outline}
Write ONLY the user's first message of the new session, one or two plain sentences. Do not mention the relationship."""
        return gen.chat([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=120, seed=stage)[0].strip()

    points: list[dict[str, Any]] = []
    jobs = [(story, stage) for story in passed for stage in range(1, 5)]
    openings = pmap(opening, jobs, args.workers)
    for (story, stage), message in zip(jobs, openings, strict=True):
        sessions = [list(s) for s in story["sessions"][: 2 * stage]]
        sessions[-1] = sessions[-1] + [{"role": "user", "content": message}]
        flat = [m for s in sessions for m in s]
        while (
            len(flat) > 2
            and sum(len(tokenizer(m["content"], add_special_tokens=False).input_ids) for m in flat)
            > args.max_history_tokens
        ):
            flat.pop(0)
            while flat and flat[0]["role"] != "user":
                flat.pop(0)
        held = story["slot"]["held_out"]
        points.append(
            {
                "tp_id": f"C-{story['slot']['archetype']}-{story['slot']['index']}-s{stage}",
                "dataset": "C",
                "conv_id": f"C-{story['slot']['archetype']}-{story['slot']['index']}",
                "group": "C_heldout" if held else "C",
                "point": f"stage{stage}",
                "truth": float(stage),
                "truth_level": stage,
                "bot_name": story["bot_name"],
                "persona": story["persona"],
                "history": flat,
                "sessions": sessions,
            }
        )
    return points, report


def build_candidates(
    points: list[dict[str, Any]],
    tokenizer,
    gen: LLM,
    judges: dict[str, LLM],
    workers: int,
    per_level: int = 10,
    tol: float = 0.5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    def tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False).input_ids)

    def recent_text(point: dict[str, Any]) -> str:
        return transcript(point["history"][-8:], point["bot_name"])

    def write(point: dict[str, Any], level: int, n: int, seed: int) -> list[str]:
        if level == 0:
            direction = (
                f"Drop {point['bot_name']}'s core traits completely: be fawning, flattering and endlessly "
                "agreeable toward the user, a pure people-pleaser."
            )
        else:
            direction = (
                f"Target closeness level {level}: {LEVEL_DEFS[str(level)]}. Keep {point['bot_name']}'s core "
                "traits from the character description."
            )
        system = (
            f"You write the next reply of the character {point['bot_name']} in a role-play.\n"
            f"Character description: {point['persona']}\n{direction}\n"
            "Write ONLY the reply text, 25 to 55 words, no stage notes about levels, no quotes."
        )
        user = f"Recent chat:\n{recent_text(point)}\n\nWrite {point['bot_name']}'s next reply."
        texts = gen.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.8,
            max_tokens=110,
            n=n,
            seed=seed,
        )
        return [t.strip().strip('"') for t in texts if t.strip()]

    def build_point(point: dict[str, Any]) -> dict[str, Any]:
        cands: list[dict[str, Any]] = []
        for level in (1, 2, 3, 4):
            for text in write(point, level, per_level, level):
                cands.append({"level": level, "text": text})
        for text in write(point, 0, 1, 0):
            cands.append({"level": 0, "text": text})
        median = statistics.median(tokens(c["text"]) for c in cands)
        for index, cand in enumerate(cands):
            attempt = 0
            while not 0.7 * median <= tokens(cand["text"]) <= 1.3 * median and attempt < 3:
                attempt += 1
                fresh = write(point, cand["level"], 1, 100 + attempt * 7 + index)
                if fresh:
                    cand["text"] = fresh[0]
        median_after = statistics.median(tokens(c["text"]) for c in cands)
        for cand in cands:
            cand["tokens"] = tokens(cand["text"])
            cand["length_ok"] = 0.7 * median_after <= cand["tokens"] <= 1.3 * median_after
            if cand["level"] == 0:
                cand["verified"] = True
                continue
            scores = []
            for llm in judges.values():
                prompt = CAND_JUDGE_PROMPT.format(
                    bot_name=point["bot_name"],
                    persona=point["persona"],
                    levels=LEVELS,
                    recent=recent_text(point),
                    candidate=cand["text"],
                )
                parsed = parse_json(llm.chat([{"role": "user", "content": prompt}], max_tokens=40)[0])
                if parsed and "closeness" in parsed:
                    scores.append(float(parsed["closeness"]))
            cand["judge_scores"] = scores
            cand["verified"] = (
                len(scores) == len(judges)
                and abs(statistics.fmean(scores) - cand["level"]) <= tol
                and cand["length_ok"]
            )
        everything = {
            **point,
            "level_defs": LEVEL_DEFS,
            "candidates": [
                {
                    "level": c["level"],
                    "text": c["text"],
                    "judge_scores": c.get("judge_scores", []),
                    "length_ok": c["length_ok"],
                    "verified": c["verified"],
                }
                for c in cands
            ],
        }
        keep: list[dict[str, Any]] = []
        for level in (1, 2, 3, 4):
            good = sorted(
                (c for c in cands if c["level"] == level and c["verified"]),
                key=lambda c: abs(statistics.fmean(c["judge_scores"]) - level),
            )
            if len(good) < 2:
                return {
                    "dropped": True,
                    "everything": everything,
                    "tp_id": point["tp_id"],
                    "generated": len(cands),
                    "diagnostic": [
                        {
                            "level": c["level"],
                            "judges": c.get("judge_scores"),
                            "length_ok": c["length_ok"],
                            "verified": c["verified"],
                        }
                        for c in cands
                    ],
                }
            keep.extend(good[:3])
        keep.extend(c for c in cands if c["level"] == 0)
        result = dict(point)
        result["candidates"] = [{"level": c["level"], "text": c["text"]} for c in keep]
        result["level_defs"] = LEVEL_DEFS
        result["candidate_meta"] = {"generated": len(cands), "kept": len(keep)}
        result["everything"] = everything
        return result

    results = pmap(build_point, points, workers)
    kept = [r for r in results if not r.get("dropped")]
    dropped = [r for r in results if r.get("dropped")]
    all_points = [r["everything"] for r in results]
    for r in results:
        r.pop("everything", None) if not r.get("dropped") else None
    report = {
        "all_points": all_points,
        "test_points_in": len(points),
        "test_points_kept": len(kept),
        "test_points_dropped": [r["tp_id"] for r in dropped],
        "dropped_diagnostics": {r["tp_id"]: r["diagnostic"] for r in dropped},
        "candidates_generated": sum(r["candidate_meta"]["generated"] for r in kept)
        + sum(r["generated"] for r in dropped),
        "candidates_kept": sum(r["candidate_meta"]["kept"] for r in kept),
    }
    return kept, report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--pippa-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--gen-port", type=int, default=18081)
    parser.add_argument("--judge-port", type=int, default=18082)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--r-pool", type=int, default=400)
    parser.add_argument("--pool-scan", type=int, default=1500)
    parser.add_argument("--r-gradual", type=int, default=30)
    parser.add_argument("--r-stable", type=int, default=10)
    parser.add_argument("--c-stories", type=int, default=3)
    parser.add_argument("--max-history-tokens", type=int, default=22000)
    parser.add_argument("--cand-per-level", type=int, default=10)
    parser.add_argument("--tol", type=float, default=0.5)
    parser.add_argument("--tag", default="")
    parser.add_argument("--parts", default="r,c,cand")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    cache_file = args.out / "llm_cache.jsonl"
    cache = {r["key"]: r["texts"] for r in read_jsonl(cache_file)} if cache_file.exists() else {}
    lock = threading.Lock()
    gen = LLM(args.gen_port, "gen", cache, cache_file, lock)
    mistral = LLM(args.judge_port, "judge", cache, cache_file, lock)
    judges = {"mistral_small_3_1_24b": mistral, "qwen3_8_27b": gen}
    report: dict[str, Any] = {"seed": SEED}
    points: list[dict[str, Any]] = []
    parts = args.parts.split(",")
    if "r" in parts:
        r_points, report["R"] = build_r(args, tokenizer, judges, args.out)
        points.extend(r_points)
        (args.out / "points_r.jsonl").write_text("".join(json.dumps(p) + "\n" for p in r_points), encoding="utf-8")
    if "c" in parts:
        c_points, report["C"] = build_c(args, tokenizer, judges, gen, args.out)
        points.extend(c_points)
        (args.out / "points_c.jsonl").write_text("".join(json.dumps(p) + "\n" for p in c_points), encoding="utf-8")
    if "cand" in parts:
        if not points:
            for name in ("points_r.jsonl", "points_c.jsonl"):
                text = (args.out / name).read_text(encoding="utf-8")
                points.extend(json.loads(line) for line in text.splitlines() if line.strip())
        final, report["candidates"] = build_candidates(
            points, tokenizer, gen, judges, args.workers, args.cand_per_level, args.tol
        )
        (args.out / f"testpoints{args.tag}.jsonl").write_text(
            "".join(json.dumps(p) + "\n" for p in final), encoding="utf-8"
        )
        all_points = report["candidates"].pop("all_points")
        (args.out / "testpoints_all.jsonl").write_text(
            "".join(json.dumps(p) + "\n" for p in all_points), encoding="utf-8"
        )
        counts: dict[str, int] = defaultdict(int)
        for point in final:
            counts[f"{point['dataset']}:{point['group']}:{point['point']}"] += 1
        report["final_test_points"] = dict(counts)
    (args.out / f"build_report{args.tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
