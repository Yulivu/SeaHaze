"""Real HF-forward detector and per-list logits worker, without model loading.

The caller supplies a loaded tokenizer/reader and identity-bound checkpoints.
Inputs deliberately omit operations and gold positions.
"""

from __future__ import annotations

from scripts.reset_locator_e2e import crossfit_predictions, history_jobs, map_prediction
from seahaze.reset.list_locator import locate, option_probabilities, option_token_ids
from seahaze.reset.p12_unique import native_prompt_ids
from seahaze.reset.p13_detector import Detector, choice_probabilities, choice_token_ids
from seahaze.reset.private_checkpoints import digest


def history_digest(messages):
    if (not isinstance(messages, list) or len(messages) < 2 or messages[0].get("role") != "system"
            or messages[-1].get("role") != "user"):
        raise ValueError("invalid locator history")
    history = messages[:-1]
    if any(not isinstance(m, dict) or m.get("role") not in {"system", "user", "assistant"}
           or not isinstance(m.get("content"), str) or not m["content"].strip() for m in history):
        raise ValueError("invalid history message")
    return digest(history)


def detector_keys(messages):
    key = history_digest(messages)
    return [f"{key}:user:{i}" for i, message in enumerate(messages[:-1]) if message["role"] == "user"]


def locator_keys(messages):
    keys = detector_keys(messages)
    return [key.replace(":user:", ":locator:") for key in keys[1:]]


def detector_scores(messages, tokenizer, reader, store, *, completed=None):
    """Replay existing chronological votes and forward only missing ones."""
    user_indices = [i for i, message in enumerate(messages[:-1]) if message["role"] == "user"]
    keys = detector_keys(messages)
    if completed is None:
        completed = store.load()
    token_ids = choice_token_ids(tokenizer)
    state, p_y = Detector(), {}
    for index, key in zip(user_indices, keys, strict=True):
        choices = state.options()
        prompt = state.prompt(messages[:-1], index)
        prompt_ids = native_prompt_ids(tokenizer, prompt)
        prompt_sha = digest([prompt_ids, choices])
        row = completed.get(key)
        if row is None:
            request = {"prompt_token_ids": prompt_ids, "choice_token_ids": [token_ids[c] for c in choices]}
            responses = reader.read_next_logits([request])
            if len(responses) != 1:
                raise ValueError("detector forward coverage mismatch")
            probabilities = choice_probabilities(responses[0], choices, token_ids)
            choice = state.observe(index, messages[index], probabilities)
            row = {"prompt_sha256": prompt_sha, "message_index": index, "probabilities": probabilities,
                   "choice": choice}
            store.save(key, row)
            completed[key] = row
        else:
            if (set(row) != {"prompt_sha256", "message_index", "probabilities", "choice"}
                    or row["prompt_sha256"] != prompt_sha or row["message_index"] != index):
                raise ValueError("detector checkpoint prompt mismatch")
            choice = state.observe(index, messages[index], row["probabilities"])
            if row["choice"] != choice:
                raise ValueError("detector checkpoint decision mismatch")
        p_y[index] = row["probabilities"]["Y"]
    return p_y


def _locator_request(tokenizer, job):
    messages = job["messages"]
    native = native_prompt_ids(tokenizer, messages)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    if tokenizer.encode(rendered, add_special_tokens=False) == native:
        tokens = option_token_ids(tokenizer, rendered, len(job["options"]))
    else:
        # Mistral's native chat encoding cannot be recreated from rendered text.
        tokens = []
        for choice in [str(i) for i in range(1, len(job["options"]) + 1)] + ["0"]:
            complete = tokenizer.apply_chat_template(
                [*messages, {"role": "assistant", "content": choice}], tokenize=True,
                add_generation_prompt=False, continue_final_message=True, enable_thinking=False,
            )
            if hasattr(complete, "input_ids"):
                complete = complete.input_ids
            elif isinstance(complete, dict):
                complete = complete["input_ids"]
            if hasattr(complete, "tolist"):
                complete = complete.tolist()
            if complete and isinstance(complete[0], list):
                if len(complete) != 1:
                    raise ValueError("native template returned multiple continuations")
                complete = complete[0]
            suffix = complete[len(native):]
            if (complete[:len(native)] != native or not suffix
                    or any(token not in tokenizer.all_special_ids for token in suffix[1:])
                    or tokenizer.decode([suffix[0]], skip_special_tokens=False).strip() != choice):
                raise ValueError("native template cannot validate a single contextual choice token")
            tokens.append(suffix[0])
        if len(set(tokens)) != len(tokens):
            raise ValueError("native locator choice tokens are not distinct")
    return {"prompt_token_ids": native, "choice_token_ids": tokens}


def predict(messages, tokenizer, reader, detector_store, locator_store, *, detector_rows=None, locator_rows=None):
    """Return a full-history predicted pair, never reading item labels or positions."""
    scores = detector_scores(messages, tokenizer, reader, detector_store, completed=detector_rows)
    jobs, user_indices = history_jobs(messages, scores)
    keys = locator_keys(messages)
    completed = locator_store.load() if locator_rows is None else locator_rows
    all_probabilities = []
    for job, key in zip(jobs, keys, strict=True):
        request = _locator_request(tokenizer, job)
        request_sha = digest(request)
        row = completed.get(key)
        if row is None:
            outputs = reader.read_next_logits([request])
            if len(outputs) != 1:
                raise ValueError("locator forward coverage mismatch")
            probabilities = option_probabilities(outputs[0], request["choice_token_ids"])
            row = {"request_sha256": request_sha, "probabilities": probabilities}
            locator_store.save(key, row)
            completed[key] = row
        else:
            if set(row) != {"request_sha256", "probabilities"} or row["request_sha256"] != request_sha:
                raise ValueError("locator checkpoint request mismatch")
            probabilities = row["probabilities"]
        all_probabilities.append(probabilities)
    return map_prediction(locate(jobs, all_probabilities), user_indices)


def stage_keys(items):
    """Deduplicate identical histories shared by different focus items."""
    detector, locator = set(), set()
    for item in items:
        detector.update(detector_keys(item["messages"]))
        locator.update(locator_keys(item["messages"]))
    return sorted(detector), sorted(locator)


def predict_all(items, tokenizer, reader, detector_store, locator_store):
    """Freeze all predictions, then choose thresholds using the opposite fold."""
    expected_detector, expected_locator = stage_keys(items)
    if (detector_store.keys != expected_detector or locator_store.keys != expected_locator
            or detector_store.identity.get("input_sha256") != digest(items)
            or locator_store.identity.get("input_sha256") != digest(items)):
        raise ValueError("locator checkpoint identity or coverage mismatch")
    old = locator_store.report()
    detector_rows, locator_rows = detector_store.load(), locator_store.load()
    if old is not None and (len(detector_rows) != len(expected_detector)
                            or len(locator_rows) != len(expected_locator)):
        raise ValueError("frozen locator predictions have missing checkpoints")
    predictions, history_cache = [], {}
    for item in items:
        messages = item["messages"]
        history = history_digest(messages)
        if history not in history_cache:
            history_cache[history] = predict(messages, tokenizer, reader, detector_store, locator_store,
                                             detector_rows=detector_rows, locator_rows=locator_rows)
        predictions.append({"item_id": item["item_id"], "base_id": item["base_id"],
                            "operation": item["operation"], "best": history_cache[history]})
    frozen = crossfit_predictions(predictions)
    if old is not None and old != frozen:
        raise ValueError("frozen locator predictions changed")
    if old is None:
        locator_store.save_report(frozen)
    return frozen
