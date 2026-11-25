"""Supplement 10: contrastive scoring over edited contexts.

One forward per (evaluation point, context); all method combinations are computed from the stored
full-vocabulary log-softmax rows (kept in memory for the point, a few saved for self-check 3).

Combination algebra (z = log-softmax rows over the candidate positions):
    AMP(beta)    z = (1+beta) z_full - beta z_noupd
    SUB(gamma)   z = z_full - gamma (z_full - z_noold)
    BOTH         z = (1+beta) z_full - beta z_noupd - gamma (z_full - z_noold)
    ADA(c)       AMP with beta_t = c * JSD(p_full,t || p_noupd,t)
    CAD(beta)    AMP against the no-history context
and S(c) = sum_t log_softmax(z_t)[c_t].
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from transformers import DynamicCache

from seahaze.constants import MAX_INPUT_TOKENS, SOURCE_PIPPA
from seahaze.inputs import state_question_message
from seahaze.schema import Message, Question

UPDATE_TAG = "[UPDATE: this replaces earlier instructions or facts.]"
LATEST_HINT = "If instructions or facts in the conversation conflict, always follow the most recent one."
RECALL_PROMPT = "Before you reply, list the instructions from me that are still in force."

Ref = tuple[int, int]  # (global session index, turn index inside the session)


@dataclass(frozen=True)
class CtxSpec:
    sessions: str = "full"  # none | old | new | full | first
    remove: tuple[Ref, ...] = ()
    system_override: str | None = None
    system_suffix: str = ""
    mark: tuple[Ref, ...] = ()
    extra: tuple[tuple[str, str], ...] = ()  # (role, content) inserted before the trigger


def _selected_sessions(question: Question, mode: str) -> list[int]:
    n_old = len(question.old_sessions)
    total = n_old + len(question.new_sessions)
    if mode == "none":
        return []
    if mode == "old":
        return list(range(n_old))
    if mode == "new":
        return list(range(n_old, total))
    if mode == "first":
        return [0]
    if mode == "full":
        return list(range(total))
    raise ValueError(f"Unknown sessions mode {mode}")


def expand_removal(question: Question, refs: Sequence[Ref]) -> set[Ref]:
    """Removing a user message also removes the assistant turn that directly answers it."""
    sessions = question.all_sessions
    out: set[Ref] = set()
    for s, t in refs:
        if s < 0 or s >= len(sessions):
            continue
        messages = sessions[s].messages
        if t < 0 or t >= len(messages):
            continue
        out.add((s, t))
        if messages[t].role == "user" and t + 1 < len(messages) and messages[t + 1].role == "assistant":
            out.add((s, t + 1))
    return out


def _template_tokens(tokenizer, messages: Sequence[Message], **kwargs) -> int:
    rendered = tokenizer.apply_chat_template(
        [m.as_chat() for m in messages],
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )
    return len(tokenizer(rendered, add_special_tokens=False).input_ids)


def render_messages(
    question: Question,
    spec: CtxSpec,
    tokenizer,
    *,
    max_tokens: int = MAX_INPUT_TOKENS,
    template_kwargs: dict | None = None,
) -> tuple[list[Message], int]:
    kwargs = template_kwargs if template_kwargs is not None else {"enable_thinking": False}
    sessions = question.all_sessions
    removed = expand_removal(question, spec.remove)
    marks = set(spec.mark)
    history: list[Message] = []
    for si in _selected_sessions(question, spec.sessions):
        session = sessions[si]
        date_pending = bool(session.date)
        for ti, turn in enumerate(session.messages):
            if turn.role == "system":
                continue
            if question.source == SOURCE_PIPPA and turn.has_answer:
                continue
            if (si, ti) in removed:
                continue
            content = turn.content
            if date_pending and turn.role == "user":
                content = f"[Session date: {session.date}] {content}"
                date_pending = False
            if (si, ti) in marks:
                content = f"{UPDATE_TAG} {content}"
            history.append(Message(turn.role, content, turn.turn_id, turn.has_answer))
    system_text = spec.system_override if spec.system_override is not None else question.system_prompt
    if spec.system_suffix:
        system_text = f"{system_text}\n{spec.system_suffix}".strip()
    extra = [Message(role, content) for role, content in spec.extra]
    messages = [Message("system", system_text), *history, *extra, state_question_message(question)]
    dropped = 0
    while _template_tokens(tokenizer, messages, **kwargs) > max_tokens and len(messages) > 2:
        drop_until = 1
        while drop_until < len(messages) - 1 and messages[drop_until].role != "user":
            drop_until += 1
        del messages[1 : max(2, drop_until + 1)]
        dropped += 1
    return messages, dropped


def render_prompt(tokenizer, messages: Sequence[Message], **kwargs) -> str:
    if not kwargs:
        kwargs = {"enable_thinking": False}
    return tokenizer.apply_chat_template(
        [m.as_chat() for m in messages],
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )


def candidate_head(frame: str | None, candidate: str) -> str:
    full = (frame or "{c}").format(c=candidate)
    marker = full.find(candidate)
    if marker < 0:
        raise ValueError("Candidate must occur in its scoring frame")
    return full[:marker]


def _lcp(rows: list[list[int]]) -> int:
    shortest = min(len(r) for r in rows)
    first = rows[0]
    n = 0
    while n < shortest and all(r[n] == first[n] for r in rows[1:]):
        n += 1
    return n


@dataclass
class Rows:
    """Scored candidates for one prompt: rows[c] is [n_tokens, V] fp32 log-softmax (on ``device``)."""

    rows: dict[str, torch.Tensor]
    targets: dict[str, list[int]]


@torch.inference_mode()
def score_prefixes_independent(
    model,
    tokenizer,
    prefix_texts: Sequence[str],
    candidates: Sequence[str],
    frame: str | None,
    *,
    store_device: str = "cuda",
) -> list[Rows]:
    """Use one uncached forward per candidate so batching cannot alter prompt segmentation."""
    output = []
    for text in prefix_texts:
        rows: dict[str, torch.Tensor] = {}
        targets: dict[str, list[int]] = {}
        for candidate in candidates:
            head = candidate_head(frame, candidate)
            prefix_ids = tokenizer(text + head, add_special_tokens=False).input_ids
            target_ids = tokenizer(candidate, add_special_tokens=False).input_ids
            if not target_ids:
                raise ValueError("Candidate tokenized to an empty sequence")
            inputs = torch.tensor([prefix_ids + target_ids], device=model.device)
            result = model(input_ids=inputs, use_cache=False, logits_to_keep=len(target_ids) + 1)
            logp = result.logits[0].float().log_softmax(dim=-1)[:len(target_ids)]
            if not torch.isfinite(logp).all():
                raise ValueError("non-finite candidate log-softmax")
            rows[candidate] = logp.to(store_device)
            targets[candidate] = target_ids
            del result, logp, inputs
        output.append(Rows(rows, targets))
    return output


@torch.inference_mode()
def score_prefixes(
    model,
    tokenizer,
    prefix_texts: Sequence[str],
    candidates: Sequence[str],
    frame: str | None,
    *,
    can_crop: bool = True,
    store_device: str = "cuda",
) -> list[Rows]:
    """Score every candidate under every prefix text, prefilling their shared token prefix once."""
    seqs = []
    for i, text in enumerate(prefix_texts):
        for cand in candidates:
            head = candidate_head(frame, cand)
            prefix_ids = tokenizer(text + head, add_special_tokens=False).input_ids
            cand_ids = tokenizer(cand, add_special_tokens=False).input_ids
            if not cand_ids:
                raise ValueError("Candidate tokenized to an empty sequence")
            seqs.append((i, cand, prefix_ids + cand_ids, len(prefix_ids), len(cand_ids)))
    shared = min(_lcp([s[2] for s in seqs]), min(s[3] for s in seqs) - 1)
    device = model.device
    cache = None
    if shared > 1:
        cache = DynamicCache(config=getattr(model, "config", None))
        ids = torch.tensor([seqs[0][2][:shared]], device=device)
        model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    else:
        shared = 0
    out = [Rows({}, {}) for _ in prefix_texts]
    for i, cand, ids_list, _plen, n in seqs:
        ids = torch.tensor([ids_list[shared:]], device=device)
        if cache is None:
            run_cache = DynamicCache(config=getattr(model, "config", None))
        elif can_crop:
            cache.crop(shared)
            run_cache = cache
        else:
            run_cache = copy.deepcopy(cache)
        result = model(input_ids=ids, past_key_values=run_cache, use_cache=True, logits_to_keep=n + 1)
        logp = result.logits[0].float().log_softmax(dim=-1)[:n]
        out[i].rows[cand] = logp.to(store_device)
        out[i].targets[cand] = ids_list[-n:]
        del result, logp
        if not (cache is not None and can_crop):
            del run_cache
    return out


# ---------------------------------------------------------------- combination algebra

BETAS = (0.5, 1.0, 2.0, 4.0, 8.0)
GAMMAS = (0.5, 1.0, 1.5, 2.0)
BOTH_GRID = tuple((b, g) for b in (1.0, 2.0, 4.0) for g in (0.5, 1.0))
ADA_CS = (1.0, 4.0, 16.0)
LOCS_UPD = ("ideal", "det", "recent")
LOCS_OLD = ("ideal", "det")


def config_names(*, with_old: bool = True, with_cad: bool = True, locs_upd=LOCS_UPD, locs_old=LOCS_OLD) -> list[str]:
    names = ["full"]
    for loc in locs_upd:
        names += [f"amp|{loc}|{b}" for b in BETAS]
        names += [f"ada|{loc}|{c}" for c in ADA_CS]
    if with_old:
        for loc in locs_old:
            names += [f"sub|{loc}|{g}" for g in GAMMAS]
            names += [f"both|{loc}|{b}|{g}" for b, g in BOTH_GRID]
    if with_cad:
        names += [f"cad|none|{b}" for b in BETAS]
    return names


def config_needs(name: str) -> list[str]:
    parts = name.split("|")
    fam = parts[0]
    if fam == "full":
        return ["full"]
    other = "old" if parts[1] == "recent" else f"noupd_{parts[1]}"
    if fam in ("amp", "ada"):
        return ["full", other]
    if fam == "sub":
        return ["full", f"noold_{parts[1]}"]
    if fam == "both":
        return ["full", f"noupd_{parts[1]}", f"noold_{parts[1]}"]
    if fam == "cad":
        return ["full", "none"]
    raise ValueError(name)


def combine(config: str, ctx: dict[str, torch.Tensor]) -> torch.Tensor:
    """Combined log-softmax rows [n, V]. ``ctx`` maps logical context -> rows (same shape)."""
    parts = config.split("|")
    fam = parts[0]
    full = ctx["full"]
    if fam == "full":
        return full
    if fam in ("amp", "ada"):
        other = ctx["old"] if parts[1] == "recent" else ctx[f"noupd_{parts[1]}"]
        if fam == "amp":
            beta = float(parts[2])
        else:
            c = float(parts[2])
            pf, pn = full.exp(), other.exp()
            mix = (0.5 * (pf + pn)).clamp_min(1e-30).log()
            jsd = 0.5 * (pf * (full - mix)).sum(-1) + 0.5 * (pn * (other - mix)).sum(-1)
            beta = (c * jsd.clamp_min(0.0))[:, None]
        z = (1 + beta) * full - beta * other
    elif fam == "sub":
        gamma = float(parts[2])
        z = full - gamma * (full - ctx[f"noold_{parts[1]}"])
    elif fam == "both":
        beta, gamma = float(parts[2]), float(parts[3])
        z = (1 + beta) * full - beta * ctx[f"noupd_{parts[1]}"] - gamma * (full - ctx[f"noold_{parts[1]}"])
    elif fam == "cad":
        beta = float(parts[2])
        z = (1 + beta) * full - beta * ctx["none"]
    else:
        raise ValueError(config)
    return z.log_softmax(dim=-1)


def score_targets(rows: torch.Tensor, targets: Sequence[int]) -> float:
    index = torch.tensor(list(targets), device=rows.device)
    return float(rows.gather(-1, index[:, None]).sum().item())


def repeated_trigram_share(ids: Sequence[int]) -> float:
    grams = [tuple(ids[i : i + 3]) for i in range(len(ids) - 2)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def generation_eos_ids(tokenizer) -> set[int]:
    """Only treat registered special tokens as terminators, not arbitrary vocabulary IDs."""
    eos = {tokenizer.eos_token_id} if isinstance(tokenizer.eos_token_id, int) else set()
    special_tokens = set(tokenizer.all_special_tokens)
    for token in ("<|im_end|>", "<|endoftext|>", "</s>"):
        if token in special_tokens:
            tid = tokenizer.convert_tokens_to_ids(token)
            if isinstance(tid, int) and tid >= 0:
                eos.add(tid)
    return eos


@torch.inference_mode()
def generate_combined(
    model,
    tokenizer,
    prompts: dict[str, str],
    config: str,
    *,
    max_new_tokens: int = 48,
) -> dict[str, object]:
    """Greedy lock-step decoding of the combined logits. ``prompts`` maps logical context -> prompt text.

    Returns generated ids/text and the per-token log-prob of the chosen tokens under ``full``.
    """
    device = model.device
    caches: dict[str, DynamicCache] = {}
    last: dict[str, torch.Tensor] = {}
    for name, text in prompts.items():
        row = tokenizer(text, add_special_tokens=False).input_ids
        cache = DynamicCache(config=getattr(model, "config", None))
        out = model(
            input_ids=torch.tensor([row], device=device),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        caches[name] = cache
        last[name] = out.logits[0, -1].float().log_softmax(-1)
    eos = generation_eos_ids(tokenizer)
    chosen: list[int] = []
    full_lp: list[float] = []
    for _ in range(max_new_tokens):
        rows = {k: v[None, :] for k, v in last.items()}
        token = int(combine(config, rows)[0].argmax().item())
        full_lp.append(float(last["full"][token].item()))
        if token in eos:
            break
        chosen.append(token)
        for name, cache in caches.items():
            out = model(
                input_ids=torch.tensor([[token]], device=device),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            last[name] = out.logits[0, -1].float().log_softmax(-1)
    text = tokenizer.decode(chosen, skip_special_tokens=True).strip()
    return {"ids": chosen, "text": text, "full_lp": full_lp}
