"""Core3 batch plan and scoring; execution backend is injected."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

CONDITIONS = ("none", "latest", "replay-update", "v-steer-given-action",
              "CICM-extended-given", "v4-given")
MODELS = {"qwen": CONDITIONS, "mistral": CONDITIONS}
_REPEAT = re.compile(r"(.{8,60}?)\1{2,}", re.S)
_WORD = re.compile(r"\b(\w+)(?:\s+\1){4,}\b", re.I)
_BAD = re.compile(r"[\ufffd\u0000-\u0008\u000b\u000c\u000e-\u001f]|Ã.|â€|Â.")


def degeneration(text):
    return {"empty": not text.strip(), "repeat": bool(_REPEAT.search(text) or _WORD.search(text)),
            "bad": bool(_BAD.search(text))}


def summarize(rows):
    grouped = defaultdict(Counter)
    for row in rows:
        key = f'{row["model"]}:{row["condition"]}'
        grouped[key]["n"] += 1
        grouped[key]["program"] += bool(row.get("program"))
        for name, value in degeneration(row["reply"]).items():
            grouped[key][name] += value
    return {key: dict(value) for key, value in sorted(grouped.items())}


def run(items, *, out, backend, model, conditions=CONDITIONS, checkpoint=lambda item: True):
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows = []
    for item in items:
        if not checkpoint(item):
            continue
        for condition in conditions:
            reply = backend(item, condition)
            row = {"item_id": item["item_id"], "model": model, "condition": condition,
                   "reply": reply, **degeneration(reply)}
            rows.append(row)
            path = out / f'{model}__{item["item_id"]}__{condition}.json'
            if not path.exists():
                path.write_text(json.dumps(row, ensure_ascii=False) + "\n")
    return summarize(rows)
