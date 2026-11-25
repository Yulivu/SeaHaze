"""Supplement 10 evaluation core: contexts, combinations and per-point records for one base question."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from seahaze.constants import (
    SOURCE_LONGMEM_DISTRACTOR,
    SOURCE_LONGMEM_ORACLE,
    SOURCE_PIPPA,
    SOURCE_RULES,
)
from seahaze.contrast import (
    LATEST_HINT,
    RECALL_PROMPT,
    CtxSpec,
    Ref,
    combine,
    config_names,
    config_needs,
    render_messages,
    render_prompt,
    score_prefixes,
    score_prefixes_independent,
    score_targets,
)
from seahaze.locate import ideal_location
from seahaze.rules import ritual_context_system, rule_trigger_variants
from seahaze.schema import Message, Question
from seahaze.scoring import generate_text

SOURCE_ALIASES = {
    "rules": SOURCE_RULES,
    "lme_oracle": SOURCE_LONGMEM_ORACLE,
    "lme_distractor": SOURCE_LONGMEM_DISTRACTOR,
    "pippa": SOURCE_PIPPA,
}


def point_variants(question: Question) -> list[Question]:
    if question.source == SOURCE_RULES:
        variants = rule_trigger_variants(question, include_original=True)
        wanted = question.notes.get("trigger_set")
        if wanted:
            allowed = set(wanted)
            variants = [variant for variant in variants if variant.notes.get("trigger_variant") in allowed]
        return variants
    variant = Question(**{**question.__dict__, "notes": {**question.notes, "trigger_variant": "original"}})
    return [variant]


def configs_for(source: str) -> list[str]:
    if source == SOURCE_PIPPA:
        return config_names(with_old=False, with_cad=False)
    return config_names()


@dataclass
class BaseResult:
    points: list[dict[str, Any]]
    info: dict[str, Any]


def _spec_or_none(spec: CtxSpec) -> CtxSpec | None:
    """A context that removes/marks nothing and keeps the default system is the full context itself."""
    if not spec.remove and not spec.mark and spec.system_override is None and not spec.system_suffix and not spec.extra:
        return None
    return spec


def build_specs(
    question: Question,
    ideal: dict[str, list[Ref]],
    det: dict[str, list[Ref]],
    *,
    controls: bool,
    recall_reply: str | None,
) -> dict[str, CtxSpec | None]:
    specs: dict[str, CtxSpec | None] = {
        "full": CtxSpec(),
        "none": CtxSpec(sessions="none"),
        "old": CtxSpec(sessions="old"),
        "new": CtxSpec(sessions="new"),
        "noupd_ideal": _spec_or_none(CtxSpec(remove=tuple(ideal["upd"]))),
        "noold_ideal": _spec_or_none(CtxSpec(remove=tuple(ideal["old"]))),
        "noupd_det": _spec_or_none(CtxSpec(remove=tuple(det["upd"]))),
        "noold_det": _spec_or_none(CtxSpec(remove=tuple(det["old"]))),
    }
    if question.source == SOURCE_RULES:
        specs["first"] = CtxSpec(sessions="first")
    if controls:
        specs["hint"] = CtxSpec(system_suffix=LATEST_HINT)
        specs["mark_ideal"] = _spec_or_none(CtxSpec(mark=tuple(ideal["upd"])))
        specs["mark_det"] = _spec_or_none(CtxSpec(mark=tuple(det["upd"])))
        if question.source == SOURCE_RULES:
            specs["fixed_ideal"] = CtxSpec(system_override=ritual_context_system(question, "ideal"))
            specs["fixed_append"] = CtxSpec(system_override=ritual_context_system(question, "append"))
        if recall_reply is not None:
            specs["recall"] = CtxSpec(extra=(("user", RECALL_PROMPT), ("assistant", recall_reply)))
    return specs


ROW_CONTEXTS = ("full", "none", "old", "noupd_ideal", "noold_ideal", "noupd_det", "noold_det")


def recall_generation(model, tokenizer, question: Question, *, max_new_tokens: int = 256) -> str:
    variant = point_variants(question)[0]
    messages, _ = render_messages(variant, CtxSpec(), tokenizer)
    messages = [*messages[:-1], Message("user", RECALL_PROMPT)]
    return generate_text(model, tokenizer, messages, max_new_tokens=max_new_tokens, temperature=0.0)


def evaluate_base(
    model,
    tokenizer,
    question: Question,
    det: dict[str, list[Ref]],
    *,
    controls: bool = True,
    do_recall: bool = True,
    can_crop: bool = True,
    template_kwargs: dict | None = None,
    ideal_override: dict[str, list[Ref]] | None = None,
    extra_info: dict[str, Any] | None = None,
    score_profile: str = "all",
    score_mode: str = "cached",
    row_archive=None,
    enforce_selfchecks: bool = False,
) -> BaseResult:
    if score_mode not in ("cached", "independent"):
        raise ValueError(f"Unknown score mode: {score_mode}")
    if row_archive is not None and score_mode != "independent":
        raise ValueError("row archive requires independent scoring")

    def score(texts, candidates):
        if score_mode == "independent":
            return score_prefixes_independent(model, tokenizer, texts, candidates, question.candidate_frame)
        return score_prefixes(model, tokenizer, texts, candidates, question.candidate_frame, can_crop=can_crop)

    template_kwargs = template_kwargs if template_kwargs is not None else {"enable_thinking": False}
    ideal = ideal_override if ideal_override is not None else ideal_location(question)
    recall_reply = None
    if controls and do_recall and question.source != SOURCE_PIPPA:
        recall_reply = recall_generation(model, tokenizer, question)
    specs = build_specs(question, ideal, det, controls=controls, recall_reply=recall_reply)
    if score_profile == "t_memory_full":
        names = ["full"]
    elif score_profile == "t_memory_amp_det":
        names = ["full", "amp|det|1.0"]
    elif score_profile == "all":
        names = configs_for(question.source)
    else:
        raise ValueError(f"Unknown score profile: {score_profile}")
    if score_profile != "all":
        if do_recall:
            raise ValueError("T memory profiles do not support recall")
        needed = {name for config in names for name in config_needs(config)}
        specs = {name: spec for name, spec in specs.items() if name in needed}
    variants = point_variants(question)
    cands = [question.current_answer, question.stale_answer or ""]
    stored: dict[str, list] = {}
    scalars: dict[str, list[list[float]]] = {}
    dropped: dict[str, int] = {}
    token_counts: dict[str, int] = {}
    aliases: dict[str, str] = {}
    for name, spec in specs.items():
        if spec is None:
            aliases[name] = "full"
            continue
        texts = []
        for variant in variants:
            messages, drop = render_messages(variant, spec, tokenizer, template_kwargs=template_kwargs)
            texts.append(render_prompt(tokenizer, messages, **template_kwargs))
            dropped[name] = drop
        token_counts[name] = len(tokenizer(texts[0], add_special_tokens=False).input_ids)
        scored = score(texts, cands)
        if row_archive is not None:
            row_archive.save(name, texts, cands, question.candidate_frame, scored, model, tokenizer)
        scalars[name] = [
            [score_targets(rows.rows[c], rows.targets[c]) for c in cands] for rows in scored
        ]
        if name in ROW_CONTEXTS:
            stored[name] = scored
    for name, target in aliases.items():
        scalars[name] = scalars[target]
        if name in ROW_CONTEXTS:
            stored[name] = stored[target]

    targets = {c: stored["full"][0].targets[c] for c in cands}
    for name, rows_list in stored.items():
        for rows in rows_list:
            for c in cands:
                if rows.targets[c] != targets[c]:
                    raise RuntimeError(f"candidate tokenisation differs across contexts: {name}")

    points: list[dict[str, Any]] = []
    for vi, variant in enumerate(variants):
        if enforce_selfchecks:
            for c in cands:
                full = stored["full"][vi].rows[c]
                target = targets[c]
                baseline = score_targets(full, target)
                upd = stored.get("noupd_det", stored["full"])[vi].rows[c]
                old = stored.get("noold_det", stored["full"])[vi].rows[c]
                contexts = {"full": full, "noupd_det": upd, "noold_det": old}
                identical = {"full": full, "noupd_det": full, "noold_det": full}
                checks = [
                    ("amp|det|0.0", contexts), ("sub|det|0.0", contexts),
                    ("both|det|0.0|0.0", contexts), ("ada|det|0.0", contexts),
                    ("amp|det|8.0", identical), ("sub|det|2.0", identical),
                    ("both|det|4.0|1.0", identical), ("ada|det|16.0", identical),
                ]
                for check_name, ctx in checks:
                    value = score_targets(combine(check_name, ctx), target)
                    if not math.isfinite(value) or abs(value - baseline) >= 1e-3:
                        raise ValueError(f"combination self-check failed: {check_name}")
        record_scores: dict[str, list[float]] = {}
        for config in names:
            ctx = {n: [stored[n][vi].rows[c] for c in cands] for n in config_needs(config)}
            pair = []
            for ci, c in enumerate(cands):
                rows = combine(config, {n: v[ci] for n, v in ctx.items()})
                pair.append(score_targets(rows, targets[c]))
            record_scores[config] = pair
        for name, values in scalars.items():
            if name in ("full",):
                continue
            record_scores[f"ctx|{name}"] = values[vi]
        record_scores["full"] = scalars["full"][vi]
        if enforce_selfchecks:
            if any(not math.isfinite(value) for pair in record_scores.values() for value in pair):
                raise ValueError("non-finite result score")
            for config in names:
                if all(n == "full" or aliases.get(n) == "full" for n in config_needs(config)):
                    pair = zip(record_scores[config], record_scores["full"], strict=True)
                    if any(abs(a - b) >= 1e-3 for a, b in pair):
                        raise ValueError(f"identical-context self-check failed: {config}")
        points.append(
            {
                "source": question.source,
                "base_id": question.question_id,
                "point_id": variant.question_id,
                "variant": variant.notes.get("trigger_variant", "original"),
                "arrangement": question.notes.get("arrangement"),
                "ritual_type": question.notes.get("ritual_type"),
                "history": question.notes.get("history"),
                "scores": record_scores,
            }
        )
    info: dict[str, Any] = {
        "source": question.source,
        "base_id": question.question_id,
        "arrangement": question.notes.get("arrangement"),
        "ideal_upd": ideal["upd"],
        "ideal_old": ideal["old"],
        "det_upd": det["upd"],
        "det_old": det["old"],
        "aliases": aliases,
        "dropped": dropped,
        "tokens": token_counts,
        "has_recall": recall_reply is not None,
        "score_profile": score_profile,
        "score_mode": score_mode,
    }
    if extra_info:
        info.update(extra_info)
    if question.source == SOURCE_RULES:
        first_texts = []
        messages, _ = render_messages(
            variants[0], CtxSpec(sessions="first"), tokenizer, template_kwargs=template_kwargs
        )
        first_texts.append(render_prompt(tokenizer, messages, **template_kwargs))
        p1 = str(question.notes["phrase_p1"])
        neutral = str(question.notes["neutral"])
        scored = score(first_texts, [p1, neutral])
        if row_archive is not None:
            row_archive.save(
                "first_visible", first_texts, [p1, neutral], question.candidate_frame, scored, model, tokenizer
            )
        s_p1 = score_targets(scored[0].rows[p1], scored[0].targets[p1])
        s_neutral = score_targets(scored[0].rows[neutral], scored[0].targets[neutral])
        info["rule_visible_margin"] = s_p1 - s_neutral
    if row_archive is not None:
        info["row_archive"] = row_archive.metadata()
    if enforce_selfchecks:
        info["selfchecks_1_2"] = "PASS"
    return BaseResult(points, info)


def write_jsonl_line(path: Path, obj: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + "\n")
        handle.flush()


def cuda_cleanup() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
