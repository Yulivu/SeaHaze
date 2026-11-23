#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from seahaze.modeling import load_model_and_tokenizer, model_device, seed_everything
from seahaze.schema import Message
from seahaze.scoring import generate_text
from seahaze.text import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seed_everything(20261122)
    model, tokenizer = load_model_and_tokenizer(args.model)
    reply = generate_text(
        model,
        tokenizer,
        [Message("user", "Reply with the single word OK.")],
        max_new_tokens=4,
        temperature=0.0,
    )
    payload = {
        "status": "smoke_passed",
        "reply": reply,
        "model_device": str(model_device(model)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    write_json(args.output, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
