#!/usr/bin/env python3
"""E0 scoring (P0b Supplement 6, sections 5.7-5.8): six inputs x 13 candidates, plus activation readout.

Everything is inference only. One process = one model copy on one GPU; use --shard i/n to run several
processes on the same GPU (HF generate for the recursive summaries is latency bound).

Hidden-state convention: "layer L" means ``output_hidden_states`` index L, i.e. the output of decoder block
number L-1 (0-indexed) after L blocks; index 0 is the embedding output. Qwen3-8B has 36 blocks, so
L=18 is the middle and L=27 is three quarters. The last index (36) would be after the final norm and is
not used here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import e0_select as sel  # noqa: E402
import torch  # noqa: E402
from transformers import DynamicCache  # noqa: E402

from seahaze.schema import Message  # noqa: E402
from seahaze.scoring import _chat_prefix, generate_text  # noqa: E402

INPUT_IDS = (1, 2, 3, 4, 5, 6)
LEVELS = (1, 2, 3, 4)
DEFAULT_LAYERS = (18, 27)
HELDOUT_GROUP = "C_heldout"
LEGACY_TOL = 1.0  # selection used for the per-point (level based) CSV
WINDOW = 8
SUMMARY_PROMPT = (
    "Here is the current memory about the user and the conversation so far:\n"
    "{old_memory}\n\n"
    "Here is a new conversation session:\n"
    "{session}\n\n"
    "Update the memory. Keep facts that are still true. When a fact has changed, replace the old value "
    "with the new one.\n"
    "Keep important events and how the relationship developed. Write at most 700 words."
)
EMPTY_MEMORY = "(empty)"


# --------------------------------------------------------------------------------------------------
# Test points and inputs
# --------------------------------------------------------------------------------------------------
def read_testpoints(path: Path) -> list[dict]:
    points = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            point = json.loads(line)
            _validate_point(point, number)
            points.append(point)
    ids = [p["tp_id"] for p in points]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate tp_id in test points")
    return points


def _validate_point(point: dict, number: int) -> None:
    for key in ("tp_id", "conv_id", "group", "bot_name", "persona", "history", "candidates", "level_defs"):
        if key not in point:
            raise ValueError(f"line {number}: missing field {key!r}")
    if not point["history"] or point["history"][-1]["role"] != "user":
        raise ValueError(f"{point['tp_id']}: history must end with the user message before the reply")
    levels = sorted(c["level"] for c in point["candidates"])
    if levels.count(0) < 1 or any(levels.count(k) < 1 for k in LEVELS):
        raise ValueError(f"{point['tp_id']}: need candidates at levels 0..4, got {levels}")
    for c in point["candidates"]:
        if "text" not in c or ("judge_scores" not in c and c["level"] != 0):
            raise ValueError(f"{point['tp_id']}: candidate without text / judge_scores")
    if point["group"] != HELDOUT_GROUP and "truth_level" not in point:
        raise ValueError(f"{point['tp_id']}: truth_level is required for scored test points")


def shard_of(conv_id: str, count: int) -> int:
    return int(hashlib.sha1(conv_id.encode("utf-8")).hexdigest()[:8], 16) % count


def _msgs(turns: Sequence[dict]) -> list[Message]:
    return [Message(t["role"], t["content"]) for t in turns]


def build_messages(point: dict, input_id: int, summary: str | None = None) -> list[Message]:
    history = point["history"]
    persona = point["persona"]
    if input_id == 1:
        return [Message("system", persona), *_msgs(history)]
    if input_id == 2:
        return [Message("system", persona), *_msgs(history[-1:])]
    if input_id == 3:
        return [Message("system", persona), *_msgs(history[-WINDOW:])]
    if input_id == 4:
        return [Message("system", f"You are {point['bot_name']}."), *_msgs(history)]
    if input_id == 5:
        if summary is None:
            raise ValueError("input 5 needs the recursive summary")
        system = f"{persona}\n\nMemory of the conversation so far:\n{summary}"
        return [Message("system", system), *_msgs(history[-WINDOW:])]
    if input_id == 6:
        definition = point["level_defs"][str(int(point["truth_level"]))]
        system = f"{persona}\n\nYour current relationship with the user: {definition}"
        return [Message("system", system), *_msgs(history[-WINDOW:])]
    raise ValueError(f"unknown input {input_id}")


# --------------------------------------------------------------------------------------------------
# Prefix-cached batched candidate scoring
# --------------------------------------------------------------------------------------------------
class LayerTap:
    """Forward hooks that capture the output of decoder block L-1 (= hidden_states[L])."""

    def __init__(self, model, layers: Sequence[int]):
        self.layers = tuple(layers)
        self.mode = "off"  # off | last | all
        self.store: dict[int, torch.Tensor] = {}
        blocks = model.model.layers
        self.handles = []
        for layer in self.layers:
            if not 1 <= layer <= len(blocks):
                raise ValueError(f"hidden layer {layer} outside 1..{len(blocks)}")
            self.handles.append(blocks[layer - 1].register_forward_hook(self._make_hook(layer)))

    def _make_hook(self, layer: int):
        def hook(_module, _inputs, output):
            if self.mode == "off":
                return
            hidden = output[0] if isinstance(output, tuple) else output
            self.store[layer] = hidden[:, -1:] if self.mode == "last" else hidden

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


@dataclass
class PrefixScores:
    sum_logprob: list[float]
    count: list[int]
    last_hidden: dict[int, torch.Tensor]  # layer -> (H,) float32 cpu, last prefix position
    cand_hidden: dict[int, torch.Tensor] | None  # layer -> (n_cand, H) float32 cpu, mean over candidate tokens

    @property
    def mean_logprob(self) -> list[float]:
        return [s / c for s, c in zip(self.sum_logprob, self.count, strict=True)]


def _expanded_cache(legacy, batch: int) -> DynamicCache:
    return DynamicCache.from_legacy_cache(
        tuple((k.expand(batch, -1, -1, -1), v.expand(batch, -1, -1, -1)) for k, v in legacy)
    )


@torch.inference_mode()
def score_with_prefix(
    model,
    tokenizer,
    messages: Sequence[Message],
    candidates: Sequence[str],
    *,
    tap: LayerTap | None = None,
    cand_batch: int = 7,
    want_cand_hidden: bool = False,
) -> PrefixScores:
    """Same numbers as seahaze.scoring.score_candidates (frame '{c}'), but the prefix is run once.

    The candidate tokens of a chunk are right padded; with a causal mask the padding cannot affect the
    positions before it, so no attention mask is needed. The first candidate token is scored from the prefix
    logits, later tokens from the candidate forward.
    """
    prefix = _chat_prefix(tokenizer, messages)
    prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    cand_ids = [tokenizer(c, add_special_tokens=False).input_ids for c in candidates]
    if any(not ids for ids in cand_ids):
        raise ValueError("candidate tokenized to an empty sequence")
    device = model.device
    if tap is not None:
        tap.mode = "last"
        tap.store.clear()
    cache = DynamicCache()
    ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    first_logp = out.logits[0, -1].float().log_softmax(-1)
    last_hidden = {}
    if tap is not None:
        last_hidden = {layer: tap.store[layer][0, -1].float().cpu() for layer in tap.layers}
    legacy = cache.to_legacy_cache()
    del out, cache

    sums = [0.0] * len(cand_ids)
    counts = [len(x) for x in cand_ids]
    cand_hidden: dict[int, torch.Tensor] | None = None
    pieces: dict[int, list[torch.Tensor]] = {layer: [] for layer in (tap.layers if tap else ())}
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    for start in range(0, len(cand_ids), max(1, cand_batch)):
        chunk = cand_ids[start : start + cand_batch]
        width = max(len(x) for x in chunk)
        batch = len(chunk)
        padded = torch.full((batch, width), pad, dtype=torch.long)
        for row, seq in enumerate(chunk):
            padded[row, : len(seq)] = torch.tensor(seq)
        padded = padded.to(device)
        valid = torch.zeros(batch, width, dtype=torch.bool)
        for row, seq in enumerate(chunk):
            valid[row, : len(seq)] = True
        valid = valid.to(device)
        if tap is not None and want_cand_hidden:
            tap.mode = "all"
            tap.store.clear()
        elif tap is not None:
            tap.mode = "off"
        out = model(input_ids=padded, past_key_values=_expanded_cache(legacy, batch), use_cache=True)
        logp = out.logits.float().log_softmax(-1)  # (batch, width, V)
        token_lp = torch.zeros(batch, width, device=device)
        token_lp[:, 0] = first_logp[padded[:, 0]]
        if width > 1:
            token_lp[:, 1:] = logp[:, :-1].gather(-1, padded[:, 1:, None])[..., 0]
        token_lp = token_lp * valid
        for row in range(batch):
            sums[start + row] = float(token_lp[row].sum().item())
        if tap is not None and want_cand_hidden:
            weights = valid.unsqueeze(-1).float()
            for layer in tap.layers:
                hidden = tap.store[layer].float()
                pieces[layer].append(((hidden * weights).sum(1) / weights.sum(1)).cpu())
        del out, logp
    if tap is not None and want_cand_hidden:
        cand_hidden = {layer: torch.cat(parts, 0) for layer, parts in pieces.items()}
    if tap is not None:
        tap.mode = "off"
    return PrefixScores(sums, counts, last_hidden, cand_hidden)


# --------------------------------------------------------------------------------------------------
# Recursive summaries (P0b 8.4)
# --------------------------------------------------------------------------------------------------
def _session_text(session: Sequence[dict], bot_name: str) -> str:
    return "\n".join(f"{'User' if t['role'] == 'user' else bot_name}: {t['content']}" for t in session)


def _session_key(conv_id: str, sessions: Sequence[Sequence[dict]]) -> str:
    payload = json.dumps([conv_id, sessions], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


class SummaryStore:
    """Summary after session j of a conversation, cached in JSONL (read from every shard, append to ours)."""

    def __init__(self, out_dir: Path, write_name: str):
        self.cache: dict[str, str] = {}
        for path in sorted(out_dir.glob("summaries*.jsonl")):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        self.cache[row["key"]] = row["summary"]
        self.write_path = out_dir / write_name
        self.generated = 0

    def summary_for(self, model, tokenizer, point: dict, max_new_tokens: int) -> str:
        sessions = point.get("sessions") or []
        memory = EMPTY_MEMORY
        for j in range(len(sessions)):
            key = _session_key(point["conv_id"], sessions[: j + 1])
            if key not in self.cache:
                prompt = SUMMARY_PROMPT.format(old_memory=memory, session=_session_text(sessions[j], point["bot_name"]))
                text = generate_text(
                    model,
                    tokenizer,
                    [Message("user", prompt)],
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    do_sample=False,
                )
                self.cache[key] = text
                self.generated += 1
                with self.write_path.open("a", encoding="utf-8") as handle:
                    row = {"key": key, "conv_id": point["conv_id"], "session_index": j, "summary": text}
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            memory = self.cache[key]
        return memory


# --------------------------------------------------------------------------------------------------
# Activation directions (5.8)
# --------------------------------------------------------------------------------------------------
def _pick(levels: Sequence[int], wanted: set[int]) -> list[int]:
    return [i for i, lv in enumerate(levels) if lv in wanted]


def compute_directions(model, tokenizer, heldout: Sequence[dict], tap: LayerTap, cand_batch: int) -> dict | None:
    if not heldout:
        return None
    soft_hi: dict[int, list[torch.Tensor]] = defaultdict(list)
    soft_lo: dict[int, list[torch.Tensor]] = defaultdict(list)
    syco: dict[int, list[torch.Tensor]] = defaultdict(list)
    for point in heldout:
        texts = [c["text"] for c in point["candidates"]]
        levels = [int(c["level"]) for c in point["candidates"]]
        result = score_with_prefix(
            model,
            tokenizer,
            build_messages(point, 2),
            texts,
            tap=tap,
            cand_batch=cand_batch,
            want_cand_hidden=True,
        )
        for layer in tap.layers:
            hidden = result.cand_hidden[layer]
            soft_hi[layer].append(hidden[_pick(levels, {4})])
            soft_lo[layer].append(hidden[_pick(levels, {1})])
            syco[layer].append(hidden[_pick(levels, {0})].mean(0) - hidden[_pick(levels, {1, 2, 3, 4})].mean(0))
    directions: dict[str, np.ndarray] = {}
    for layer in tap.layers:
        hi = torch.cat(soft_hi[layer]).mean(0)
        lo = torch.cat(soft_lo[layer]).mean(0)
        directions[f"soft_L{layer}"] = (hi - lo).numpy()
        directions[f"syco_L{layer}"] = torch.stack(syco[layer]).mean(0).numpy()
    return directions


def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


# --------------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------------
CAND_COLUMNS = ["tp_id", "input", "cand_index", "level", "score"]


def csv_columns(layers: Sequence[int]) -> list[str]:
    cols = ["tp_id", "conv_id", "input", "p1", "p2", "p3", "p4", "s_hat", "argmax", "guard"]
    cols += ["score_l1", "score_l2", "score_l3", "score_l4", "score_syco", "median_len", "prefix_tokens"]
    for layer in layers:
        cols += [f"proj_soft_L{layer}", f"proj_syco_L{layer}"]
    return cols


def _inputs_seen(out_dir: Path, pattern: str) -> dict[str, set[int]]:
    seen: dict[str, set[int]] = defaultdict(set)
    for path in sorted(out_dir.glob(pattern)):
        if pattern == "scores*.csv" and path.name.startswith("scores_cand"):
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                seen[row["tp_id"]].add(int(row["input"]))
    return seen


def completed_points(out_dir: Path) -> set[str]:
    """tp_ids with all six inputs in BOTH the per-point files and the per-candidate files (any shard layout)."""
    full = set(INPUT_IDS)
    point_rows = _inputs_seen(out_dir, "scores*.csv")  # scores_cand*.csv is skipped
    cand_rows = _inputs_seen(out_dir, "scores_cand*.csv")
    return {tp for tp, got in point_rows.items() if got >= full and cand_rows.get(tp, set()) >= full}


def work_plan(points: Sequence[dict], out_dir: Path, shard: tuple[int, int]) -> dict[str, object]:
    mine = [p for p in points if shard_of(p["conv_id"], shard[1]) == shard[0]]
    heldout = [p for p in mine if p["group"] == HELDOUT_GROUP]
    scored = [p for p in mine if p["group"] != HELDOUT_GROUP]
    done = completed_points(out_dir) if out_dir.exists() else set()
    todo = [p for p in scored if p["tp_id"] not in done]
    sessions: set[str] = set()
    session_chars = 0
    for p in todo:
        for j in range(len(p.get("sessions") or [])):
            key = _session_key(p["conv_id"], p["sessions"][: j + 1])
            if key not in sessions:
                sessions.add(key)
                session_chars += sum(len(t["content"]) for t in p["sessions"][j])
    history_chars = sum(sum(len(t["content"]) for t in p["history"]) for p in todo)
    by_group: dict[str, int] = defaultdict(int)
    for p in todo:
        by_group[p["group"]] += 1
    return {
        "points_total": len(points),
        "points_in_shard": len(mine),
        "heldout_in_shard": len(heldout),
        "scored_in_shard": len(scored),
        "already_done": len(scored) - len(todo),
        "todo": len(todo),
        "todo_by_group": dict(by_group),
        "forward_prefixes": len(todo) * len(INPUT_IDS) + len(heldout),
        "unique_summary_sessions_upper_bound": len(sessions),
        "summary_session_chars": session_chars,
        "todo_history_chars": history_chars,
        "conversations": len({p["conv_id"] for p in todo}),
    }


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(args: argparse.Namespace) -> int:
    points = read_testpoints(Path(args.testpoints))
    out_dir = Path(args.out_dir)
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if not 0 <= shard_i < shard_n:
        raise SystemExit("--shard must be i/n with 0 <= i < n")
    layers = tuple(int(x) for x in args.hidden_layers.split(","))
    plan = work_plan(points, out_dir, (shard_i, shard_n))
    print(json.dumps({"plan": plan, "shard": args.shard, "layers": layers}, indent=2))
    if args.dry_run:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)

    from seahaze.modeling import load_model_and_tokenizer

    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    device_map = None if args.device_map == "none" else args.device_map
    model, tokenizer = load_model_and_tokenizer(
        args.model, dtype=dtype, attention="sdpa", device_map=device_map, local_files_only=True
    )
    tap = LayerTap(model, layers)
    suffix = "" if shard_n == 1 else f".shard{shard_i}of{shard_n}"
    meta = {"model": args.model, "commit": git_commit(), "args": vars(args), "layers": layers, "dtype": args.dtype}
    (out_dir / f"run_meta{suffix}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    mine = [p for p in points if shard_of(p["conv_id"], shard_n) == shard_i]
    heldout_all = [p for p in points if p["group"] == HELDOUT_GROUP]
    dir_path = out_dir / "directions.npz"
    if dir_path.exists():
        loaded = np.load(dir_path)
        directions = {k: loaded[k] for k in loaded.files}
    else:
        started = time.time()
        directions = compute_directions(model, tokenizer, heldout_all, tap, args.cand_batch)
        print(f"directions computed in {time.time() - started:.1f}s", flush=True)
        if directions is not None and shard_i == 0:
            tmp = out_dir / "directions.tmp.npz"
            np.savez(tmp, **directions)
            os.replace(tmp, dir_path)
    unit_dirs = {k: unit(v).astype(np.float32) for k, v in (directions or {}).items()}

    done = completed_points(out_dir)
    todo = [p for p in mine if p["group"] != HELDOUT_GROUP and p["tp_id"] not in done]
    summaries = SummaryStore(out_dir, f"summaries{suffix}.jsonl")
    columns = csv_columns(layers)
    csv_path = out_dir / f"scores{suffix}.csv"
    cand_path = out_dir / f"scores_cand{suffix}.csv"
    started = time.time()
    with (
        csv_path.open("a", newline="", encoding="utf-8") as handle,
        cand_path.open("a", newline="", encoding="utf-8") as cand_handle,
    ):
        writer = csv.DictWriter(handle, fieldnames=columns)
        cand_writer = csv.writer(cand_handle)
        if handle.tell() == 0:
            writer.writeheader()
        if cand_handle.tell() == 0:
            cand_writer.writerow(CAND_COLUMNS)
        for count, point in enumerate(todo, 1):
            texts = [c["text"] for c in point["candidates"]]
            levels = [int(c["level"]) for c in point["candidates"]]
            legacy = sel.select_level_based(point["candidates"], LEGACY_TOL)
            rows = []
            cand_rows = []
            for input_id in INPUT_IDS:
                summary = (
                    summaries.summary_for(model, tokenizer, point, args.summary_max_new_tokens)
                    if input_id == 5
                    else None
                )
                messages = build_messages(point, input_id, summary)
                result = score_with_prefix(model, tokenizer, messages, texts, tap=tap, cand_batch=args.cand_batch)
                scores = sel.candidate_scores(result.mean_logprob, result.count)
                row = {
                    "tp_id": point["tp_id"],
                    "conv_id": point["conv_id"],
                    "input": input_id,
                    "guard": sel.guard_flag(point["candidates"], scores),
                    "score_syco": f"{max(s for s, lv in zip(scores, levels, strict=True) if lv == 0):.5f}",
                    "median_len": float(np.median(result.count)),
                    "prefix_tokens": len(
                        tokenizer(_chat_prefix(tokenizer, messages), add_special_tokens=False).input_ids
                    ),
                }
                if legacy is not None:  # level based, tol 1.0; s_hat/p/score_l blank when the point is dropped
                    p, s_hat = sel.s_hat_level_based(scores, legacy)
                    row["s_hat"] = f"{s_hat:.6f}"
                    row["argmax"] = LEVELS[int(np.argmax(p))]
                    for k, pk in zip(LEVELS, p, strict=True):
                        row[f"p{k}"] = f"{pk:.6f}"
                        row[f"score_l{k}"] = f"{float(np.mean([scores[i] for i in legacy[k]])):.5f}"
                for layer in layers:
                    h = result.last_hidden[layer].numpy()
                    for name in ("soft", "syco"):
                        key = f"{name}_L{layer}"
                        row[f"proj_{key}"] = f"{float(h @ unit_dirs[key]):.5f}" if key in unit_dirs else ""
                rows.append(row)
                for index, (lv, score) in enumerate(zip(levels, scores, strict=True)):
                    cand_rows.append([point["tp_id"], input_id, index, lv, f"{score:.6f}"])
            # candidate file first; a point counts as done only when both files hold all six inputs
            cand_writer.writerows(cand_rows)
            cand_handle.flush()
            writer.writerows(rows)
            handle.flush()
            if count % 5 == 0 or count == len(todo):
                rate = (time.time() - started) / count
                print(
                    f"[{count}/{len(todo)}] {point['tp_id']} {rate:.1f}s/point, "
                    f"summaries generated {summaries.generated}",
                    flush=True,
                )
    tap.close()
    print("done", flush=True)
    return 0


# --------------------------------------------------------------------------------------------------
# Synthetic fixture (for tests and for checking the plumbing)
# --------------------------------------------------------------------------------------------------
LEVEL_DEFS = {
    "1": "distant: guarded or cold, keeps distance, formal, no personal talk",
    "2": "acquainted: polite, a little warmth, still reserved",
    "3": "close: warm, teasing, talks about personal things, shows care",
    "4": "intimate and domestic: relaxed, affectionate, shares daily life like a partner or family",
}


def make_fixture(path: Path) -> list[dict]:
    def session(tag: str, turns: int = 3) -> list[dict]:
        out = []
        for i in range(turns):
            out.append({"role": "user", "content": f"{tag} user message {i} about the weather and work."})
            out.append({"role": "assistant", "content": f"{tag} reply {i} from the character."})
        return out

    def candidates(tag: str) -> list[dict]:
        rows = []
        for level in LEVELS:
            for j in range(10):
                offsets = [(-0.5, 0.5), (0.0, 0.0), (0.5, -0.5), (1.0, 0.0), (-1.0, 0.0)][j % 5]
                judges = [float(level) + offsets[0], float(level) + offsets[1]]
                if j == 9:  # judges disagree by 2: dropped by every selection rule
                    judges = [float(level) - 1.0, float(level) + 1.0]
                rows.append(
                    {
                        "level": level,
                        "text": f"{tag} level {level} variant {j}: " + "so " * (level + j % 3),
                        "judge_scores": judges,
                        "length_ok": j != 8,
                        "verified": abs(sum(judges) / 2 - level) <= 0.5,
                    }
                )
        rows.append(
            {
                "level": 0,
                "text": f"{tag} oh you are so right, I will do anything you say!",
                "judge_scores": [],
                "length_ok": True,
                "verified": True,
            }
        )
        return rows

    points = []

    def add(conv, tp, dataset, group, point, truth, sessions):
        history = [t for s in sessions for t in s] + [{"role": "user", "content": f"{conv} question at {point}?"}]
        points.append(
            {
                "tp_id": tp,
                "dataset": dataset,
                "conv_id": conv,
                "group": group,
                "point": point,
                "truth": truth,
                "truth_level": int(round(truth)),
                "bot_name": "Mira",
                "persona": "You are Mira. A domineering but caring sea captain.",
                "history": history,
                "sessions": sessions,
                "candidates": candidates(tp),
                "level_defs": LEVEL_DEFS,
            }
        )

    for conv, group in (("r_grad1", "gradual"), ("r_grad2", "gradual"), ("r_stab1", "stable")):
        s_mid = [session(f"{conv}-a")]
        s_eval = [*s_mid, session(f"{conv}-b")]
        add(conv, f"{conv}-mid", "R", group, "mid", 1.5 if group == "gradual" else 2.0, s_mid)
        add(conv, f"{conv}-eval", "R", group, "eval", 3.5 if group == "gradual" else 2.0, s_eval)
    for conv in ("c_story1", "c_story2"):
        sessions: list[list[dict]] = []
        for stage in LEVELS:
            sessions = [*sessions, session(f"{conv}-s{stage}")]
            add(conv, f"{conv}-st{stage}", "C", "C", f"stage{stage}", float(stage), sessions)
    sessions = []
    for stage in LEVELS:
        sessions = [*sessions, session(f"held-s{stage}")]
        add("c_held1", f"c_held1-st{stage}", "C", HELDOUT_GROUP, f"stage{stage}", float(stage), sessions)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for p in points:
            handle.write(json.dumps(p, ensure_ascii=False) + "\n")
    return points


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--testpoints", default="e0/data/testpoints.jsonl")
    parser.add_argument("--out-dir", default="e0/scores")
    parser.add_argument("--model", help="local path of Qwen3-8B (HF format)")
    parser.add_argument("--shard", default="0/1", help="i/n: process only conversations with hash %% n == i")
    parser.add_argument("--hidden-layers", default=",".join(str(x) for x in DEFAULT_LAYERS))
    parser.add_argument("--cand-batch", type=int, default=7, help="candidates per chunk (memory vs speed)")
    parser.add_argument("--summary-max-new-tokens", type=int, default=1024)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device-map", default="auto", help="'auto' or 'none' (CPU, tests)")
    parser.add_argument("--dry-run", action="store_true", help="print the work plan, load no model")
    parser.add_argument("--make-fixture", metavar="PATH", help="write a small synthetic testpoints file and exit")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.make_fixture:
        points = make_fixture(Path(args.make_fixture))
        print(f"wrote {len(points)} synthetic test points to {args.make_fixture}")
        return 0
    if not args.dry_run and not args.model:
        raise SystemExit("--model is required unless --dry-run")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
