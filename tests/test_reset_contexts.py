from __future__ import annotations

import json

from seahaze.reset.contexts import effective_context_limit, model_context_metadata


def test_context_metadata(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "text_config": {"max_position_embeddings": 32768},
                "vision_config": {"max_position_embeddings": 8192},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 16384}), encoding="utf-8")
    metadata = model_context_metadata(tmp_path)
    assert metadata["text_max_position_embeddings"] == 32768
    assert metadata["vision_max_position_embeddings"] == 8192
    assert effective_context_limit(metadata) == 16384


def test_effective_context_ignores_giant_sentinel():
    assert effective_context_limit({"a": 10**30, "b": 4096}) == 4096
