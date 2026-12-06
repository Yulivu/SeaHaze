"""Read model maximum-context metadata without loading weights."""

from __future__ import annotations

import json
from pathlib import Path


def model_context_metadata(path: Path) -> dict[str, int | None]:
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    tokenizer_path = path / "tokenizer_config.json"
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8")) if tokenizer_path.exists() else {}
    return {
        "max_position_embeddings": config.get("max_position_embeddings"),
        "n_positions": config.get("n_positions"),
        "tokenizer_model_max_length": tokenizer.get("model_max_length"),
    }


def effective_context_limit(metadata: dict[str, int | None]) -> int | None:
    values = [
        int(value)
        for value in metadata.values()
        if isinstance(value, int) and value > 0 and value < 10**12
    ]
    return min(values) if values else None
