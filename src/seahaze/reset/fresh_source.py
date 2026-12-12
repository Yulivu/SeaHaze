"""Read selected fresh dev3, demo or core3 dialogues from verified PIPPA.

Only the explicitly named authorized identifier file is opened; no sealed or
historical split file is read. PIPPA's standard persona renderer is used, while
conversation turns are kept verbatim and in their original order. Unresolved
source slots are rejected rather than substituted in the conversation.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from seahaze.prompts import pippa_persona
from seahaze.reset.fresh_assembly import _check_source

_SOURCE_ID = re.compile(r"pippa\|([0-9]{6,})\Z")
_USER_NAME = "Alex"
_OTHER_NAME = "Morgan"
_DOUBLE = re.compile(r"\{\{([^{}\n]+)\}\}")
_SINGLE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_. -]*)\}")


def normalize_source_macros(text, bot_name):
    """Replace dataset-native macros with fixed names; never leave braces."""
    if not isinstance(text, str):
        return text

    def double(match):
        name = match.group(1).strip()
        low = name.lower()
        if low == "user":
            return _USER_NAME
        if low == "char":
            return bot_name
        if re.fullmatch(r"random_user_[0-9]+", low):
            return _OTHER_NAME
        return name

    def single(match):
        name = match.group(1).strip()
        low = name.lower()
        if low == "user":
            return _USER_NAME
        if low == "char":
            return bot_name
        return name

    text = _DOUBLE.sub(double, text)
    text = _SINGLE.sub(single, text)
    # Any unmatched brace left by roleplay templates is removed; no braces may
    # reach the model input.
    return text.replace("{", "").replace("}", "")


def _messages(record):
    if not isinstance(record, dict) or not isinstance(record.get("conversation"), list):
        raise ValueError("invalid fresh source record")
    bot_name = str(record.get("bot_name", "Assistant"))
    persona = normalize_source_macros(
        pippa_persona(bot_name, str(record.get("bot_description", "")),
                      str(record.get("bot_definitions", ""))), bot_name)
    messages = [{"role": "system", "content": persona}]
    for turn in record["conversation"]:
        if (not isinstance(turn, dict) or type(turn.get("is_human")) is not bool
                or not isinstance(turn.get("message"), str)):
            raise ValueError("invalid fresh source turn")
        messages.append({"role": "user" if turn["is_human"] else "assistant",
                         "content": normalize_source_macros(turn["message"], str(record.get("bot_name", "Assistant")))})
    _check_source(messages)
    return messages


def load_fresh_dev3_sources(*, source_path, id_path, selected_ids):
    """Read only selected dev3 source records under the frozen ID manifest."""
    return _load_fresh_sources(source_path=source_path, id_path=id_path, selected_ids=selected_ids,
                               split="dev3")


def load_fresh_core3_demo_sources(*, source_path, id_path, selected_ids):
    """Read only explicitly selected demo or core3 records, never sealed IDs."""
    split = Path(id_path).stem
    if split not in {"demo", "core3"}:
        raise ValueError("only demo or core3 source IDs are authorized")
    return _load_fresh_sources(source_path=source_path, id_path=id_path, selected_ids=selected_ids, split=split)


def _load_fresh_sources(*, source_path, id_path, selected_ids, split):
    """Return selected sources after validating the named split and source bytes.

    Rejected source records return only an ID-keyed failure category to the
    caller, which must choose a different source/seed. Digest or split errors
    abort the entire load. All IDs, messages and digests must remain private.
    """
    source_path, id_path = Path(source_path), Path(id_path)
    if source_path.name != "pippa_deduped.jsonl" or id_path.name != f"{split}.jsonl":
        raise ValueError("fresh source or split filename invalid")
    try:
        ready = json.loads((id_path.parent / "READY.json").read_bytes())
        raw_ids = id_path.read_bytes()
        all_ids = [json.loads(line) for line in raw_ids.splitlines()]
        source_digest = ready["provenance"]["source_sha256"]
        source_rows = ready["provenance"]["source_rows"]
        expected_digest = ready["split_digests"][split]
        expected_count = ready["counts"][split]
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError("fresh source manifest invalid") from None
    if (not isinstance(source_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", source_digest)
            or type(source_rows) is not int or source_rows < 1 or type(expected_count) is not int
            or expected_count != len(all_ids) or hashlib.sha256(raw_ids).hexdigest() != expected_digest
            or any(not isinstance(value, str) or not _SOURCE_ID.fullmatch(value) for value in all_ids)
            or len(set(all_ids)) != len(all_ids)):
        raise ValueError("fresh ID manifest mismatch")
    if (not isinstance(selected_ids, (list, tuple)) or not selected_ids
            or any(not isinstance(value, str) for value in selected_ids)
            or len(set(selected_ids)) != len(selected_ids) or not set(selected_ids) <= set(all_ids)):
        raise ValueError("fresh selected IDs invalid")
    by_index = {int(_SOURCE_ID.fullmatch(value).group(1)): value for value in selected_ids}
    if len(by_index) != len(selected_ids):
        raise ValueError("fresh source indices are not unique")
    digest = hashlib.sha256()
    sources, rejected = {}, {}
    row_count = 0
    with source_path.open("rb") as handle:
        for index, line in enumerate(handle):
            digest.update(line)
            row_count += 1
            if not line.strip():
                raise ValueError("fresh PIPPA source contains a blank record")
            if index not in by_index:
                continue
            source_id = by_index[index]
            try:
                record = json.loads(line)
                sources[source_id] = _messages(record)
            except (ValueError, TypeError, KeyError):
                rejected[source_id] = "invalid_or_unresolved_source"
    if digest.hexdigest() != source_digest or row_count != source_rows:
        raise ValueError("fresh PIPPA source digest or row count mismatch")
    if set(sources) | set(rejected) != set(selected_ids):
        raise ValueError("fresh PIPPA selected source missing")
    return sources, rejected
