"""Read model maximum-context metadata without loading weights."""

from __future__ import annotations

import json
from pathlib import Path


def model_context_metadata(path: Path) -> dict[str, int | None]:
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    vision_config = config.get("vision_config", {})
    tokenizer_path = path / "tokenizer_config.json"
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8")) if tokenizer_path.exists() else {}
    return {
        "text_max_position_embeddings": text_config.get("max_position_embeddings"),
        "text_n_positions": text_config.get("n_positions"),
        "vision_max_position_embeddings": vision_config.get("max_position_embeddings"),
        "tokenizer_model_max_length": tokenizer.get("model_max_length"),
    }


def effective_context_limit(metadata: dict[str, int | None]) -> int | None:
    values = [
        int(value)
        for key, value in metadata.items()
        if key != "vision_max_position_embeddings"
        and isinstance(value, int)
        and value > 0
        and value < 10**12
    ]
    return min(values) if values else None
