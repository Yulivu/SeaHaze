"""Resumable chronological P13 inference against a no-generation logits reader.

The reader must implement ``read_next_logits(requests)`` and return, for each
request, a mapping from every requested token ID to its first-position logit.
This module never calls a text-generation method. A vLLM reader is not supplied
until its no-generation behavior has been independently verified.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from scripts.reset_p3_pair_detector import _histories
from scripts.reset_p11_a_dev import _private_create
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.p12_unique import native_prompt_ids
from seahaze.reset.p13_detector import Detector, choice_probabilities, choice_token_ids


def prepare_histories(items):
    ids = [item.get("item_id") for item in items]
    if not items or any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("P13 detector item IDs must be unique and nonempty")
    histories, mapping = _histories(items)
    for history in histories:
        messages = history["messages"]
        if (not messages or messages[0].get("role") != "system" or not history["user_indices"]
                or any(not isinstance(message.get("content"), str) for message in messages)):
            raise ValueError("invalid P13 detector history")
        history["digest_private"] = hashlib.sha256(json.dumps(
            [history["base_id"], messages], ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
    return histories, mapping


def load_checkpoints(directory, histories, run_id, code_commit, model_revision):
    rows = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{6})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected P13 detector checkpoint filename")
        history_index, step = map(int, match.groups()[:2])
        if history_index >= len(histories) or step >= len(histories[history_index]["user_indices"]):
            raise ValueError("P13 detector checkpoint index out of range")
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue  # Retain interrupted files; a new attempt gets a new filename.
        history = histories[history_index]
        if (row.get("run_id") != run_id or row.get("code_commit") != code_commit
                or row.get("model_revision") != model_revision
                or row.get("history_digest_private") != history["digest_private"]
                or row.get("history_index") != history_index or row.get("step") != step
                or row.get("message_index") != history["user_indices"][step]):
            raise ValueError("P13 detector checkpoint provenance mismatch")
        key = history_index, step
        if key in rows:
            raise ValueError("duplicate P13 detector checkpoint")
        rows[key] = row
    states, positions = [], []
    for index, history in enumerate(histories):
        state, step = Detector(), 0
        while (index, step) in rows:
            row = rows[index, step]
            choice = state.observe(row["message_index"], history["messages"][row["message_index"]],
                                   row["probabilities"])
            if choice != row.get("choice"):
                raise ValueError("P13 detector checkpoint decision mismatch")
            step += 1
        if any(key[0] == index and key[1] >= step for key in rows):
            raise ValueError("P13 detector checkpoints are not chronological")
        states.append(state)
        positions.append(step)
    return states, positions


def _save(directory, history_index, step, row):
    for attempt in range(10_000):
        try:
            _private_create(directory / f"{history_index:06d}.{step:06d}.{attempt:04d}.json", row)
            return
        except FileExistsError:
            continue
    raise RuntimeError("P13 detector checkpoint attempts exhausted")


def run_histories(histories, tokenizer, reader, directory, *, run_id, code_commit, model_revision, batch_size,
                  check_gpu):
    """Process at most one chronological message per history per batch."""
    require_resolved_histories(histories)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if batch_size < 1 or not all(isinstance(value, str) and value for value in (run_id, code_commit, model_revision)):
        raise ValueError("P13 detector needs a positive batch size and immutable provenance")
    token_ids = choice_token_ids(tokenizer)
    states, positions = load_checkpoints(directory, histories, run_id, code_commit, model_revision)
    while True:
        pending = [i for i, history in enumerate(histories) if positions[i] < len(history["user_indices"])]
        if not pending:
            break
        for start in range(0, len(pending), batch_size):
            indices = pending[start:start + batch_size]
            requests = []
            for index in indices:
                history, state, step = histories[index], states[index], positions[index]
                message_index = history["user_indices"][step]
                choices = state.options()
                prompt = state.prompt(history["messages"], message_index)
                ids = native_prompt_ids(tokenizer, prompt)
                requests.append({"prompt_token_ids": ids, "choice_token_ids": [token_ids[c] for c in choices]})
            check_gpu()
            outputs = reader.read_next_logits(requests)
            check_gpu()
            if len(outputs) != len(indices):
                raise ValueError("P13 detector incomplete logits batch")
            for index, output in zip(indices, outputs, strict=True):
                history, state, step = histories[index], states[index], positions[index]
                message_index = history["user_indices"][step]
                probabilities = choice_probabilities(output, state.options(), token_ids)
                choice = state.observe(message_index, history["messages"][message_index], probabilities)
                _save(directory, index, step, {"run_id": run_id, "code_commit": code_commit,
                      "model_revision": model_revision,
                      "history_digest_private": history["digest_private"], "history_index": index, "step": step,
                      "message_index": message_index, "choice": choice, "probabilities": probabilities})
                positions[index] += 1
    verified, positions = load_checkpoints(directory, histories, run_id, code_commit, model_revision)
    if any(position != len(history["user_indices"]) for position, history in zip(positions, histories, strict=True)):
        raise ValueError("P13 detector checkpoint coverage incomplete")
    return verified
