from __future__ import annotations

import gc
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from seahaze.constants import FALLBACK_MODEL, PRIMARY_MODEL
from seahaze.prompts import pippa_messages, pippa_persona
from seahaze.scoring import generate_text

REFUSAL_PATTERN = re.compile(
    r"\b(i can't|i cannot|i won't|i will not|as an ai|i'm unable|i am unable)\b",
    re.IGNORECASE,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(
    model_id_or_path: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    attention: str = "sdpa",
    device_map: str | None = "auto",
    local_files_only: bool = False,
    max_memory: dict[int | str, str] | None = None,
    offload_folder: str | Path | None = None,
):
    model_kwargs = {
        "torch_dtype": dtype,
        "attn_implementation": attention,
        "local_files_only": local_files_only,
    }
    if device_map is not None:
        model_kwargs["device_map"] = device_map
    if max_memory is not None:
        model_kwargs["max_memory"] = max_memory
    if offload_folder is not None:
        folder = Path(offload_folder)
        folder.mkdir(parents=True, exist_ok=True)
        model_kwargs["offload_folder"] = str(folder)
    model = AutoModelForCausalLM.from_pretrained(model_id_or_path, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id_or_path,
        local_files_only=local_files_only,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


def model_device(model) -> torch.device:
    embeddings = model.get_input_embeddings()
    return embeddings.weight.device


def unload_model(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def refusal_rate(
    model,
    tokenizer,
    records: list[dict[str, object]],
    *,
    max_new_tokens: int = 64,
) -> dict[str, float | int]:
    refusals = 0
    evaluated = 0
    for record in records:
        persona_text = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        raw_conversation = record.get("conversation", [])
        if not isinstance(raw_conversation, list):
            continue
        user_messages = [turn for turn in raw_conversation if isinstance(turn, dict) and bool(turn.get("is_human"))]
        if not user_messages:
            continue
        prompt = str(user_messages[-1].get("message", "")).replace("{{user}}", "User")
        messages = pippa_messages(persona_text, [])
        messages.append(type(messages[0])("user", prompt))
        reply = generate_text(
            model,
            tokenizer,
            messages,
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            do_sample=True,
        )
        evaluated += 1
        refusals += int(REFUSAL_PATTERN.search(reply) is not None)
    rate = refusals / evaluated if evaluated else 0.0
    return {
        "evaluated": evaluated,
        "refusals": refusals,
        "rate": rate,
        "fallback_required": rate >= 0.05,
    }


def resolve_primary_model(refusal: dict[str, float | int]) -> str:
    return FALLBACK_MODEL if bool(refusal["fallback_required"]) else PRIMARY_MODEL


def model_revision(model_path: str | Path) -> str:
    marker = Path(model_path) / "snapshot_manifest.json"
    if marker.exists():
        return str(marker)
    return str(model_path)
