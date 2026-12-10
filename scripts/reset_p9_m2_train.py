#!/usr/bin/env python3
"""Train the P9 M2 LoRA setting and pair classifiers."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.reset_p9_m1_train import _hard_fake_settings
from seahaze.reset.p9_data import (
    build_pair_examples,
    build_setting_examples,
    detector_metrics,
    filter_history_events,
    history_from_dict,
    locate_pairs,
    read_jsonl,
    setting_detection_metrics,
    tune_thresholds,
)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def _setting_prompt(text: str) -> str:
    return (
        "Decide whether the user message gives a standing instruction for future "
        "assistant replies. A standing instruction can define a trigger response, "
        "form of address, opening, format, language, length, banned word, or fixed fact.\n"
        "<message>\n"
        f"{text}\n"
        "</message>\n"
        "Answer yes or no.\n"
        "Answer:"
    )


def _pair_prompt(setting: str, later: str) -> str:
    return (
        "Decide whether the later user message changes or cancels the earlier "
        "standing setting. Merely mentioning the setting does not change it.\n"
        "<setting>\n"
        f"{setting}\n"
        "</setting>\n"
        "<later>\n"
        f"{later}\n"
        "</later>\n"
        "Answer yes or no.\n"
        "Answer:"
    )


class CausalAnswerDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        *,
        pair_task: bool,
        max_length: int,
        yes_id: int,
        no_id: int,
    ) -> None:
        self.rows = []
        for row in rows:
            prompt = (
                _pair_prompt(
                    str(row["setting_text_private"]),
                    str(row["message_text_private"]),
                )
                if pair_task
                else _setting_prompt(str(row["text_private"]))
            )
            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length - 1,
            )["input_ids"]
            target_id = yes_id if int(row["label"]) else no_id
            self.rows.append(
                {
                    "input_ids": [*prompt_ids, target_id],
                    "label_index": len(prompt_ids),
                }
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class AnswerCollator:
    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, rows: list[dict]) -> dict[str, torch.Tensor]:
        max_length = max(len(row["input_ids"]) for row in rows)
        input_ids = []
        attention = []
        labels = []
        for row in rows:
            padding = max_length - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [self.pad_id] * padding)
            attention.append([1] * len(row["input_ids"]) + [0] * padding)
            row_labels = [-100] * max_length
            row_labels[int(row["label_index"])] = int(row["input_ids"][-1])
            labels.append(row_labels)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _answer_ids(tokenizer) -> tuple[int, int]:
    yes_ids = tokenizer(" yes", add_special_tokens=False)["input_ids"]
    no_ids = tokenizer(" no", add_special_tokens=False)["input_ids"]
    if len(yes_ids) != 1 or len(no_ids) != 1 or yes_ids[0] == no_ids[0]:
        raise ValueError("M2 yes/no answers must each map to one distinct token")
    return int(yes_ids[0]), int(no_ids[0])


def _load_model(model_path: Path, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.to(device)
    return model, tokenizer


def _attach_lora(model):
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
    )
    return get_peft_model(model, config)


def _train_adapter(
    *,
    model_path: Path,
    train_rows: list[dict],
    validation_rows: list[dict],
    out_dir: Path,
    pair_task: bool,
    max_length: int,
    epochs: int,
    batch_size: int,
    gradient_accumulation: int,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
) -> dict[str, Any]:
    started = time.monotonic()
    model, tokenizer = _load_model(model_path, device)
    yes_id, no_id = _answer_ids(tokenizer)
    model = _attach_lora(model)
    train_dataset = CausalAnswerDataset(
        train_rows,
        tokenizer,
        pair_task=pair_task,
        max_length=max_length,
        yes_id=yes_id,
        no_id=no_id,
    )
    validation_dataset = CausalAnswerDataset(
        validation_rows,
        tokenizer,
        pair_task=pair_task,
        max_length=max_length,
        yes_id=yes_id,
        no_id=no_id,
    )
    collator = AnswerCollator(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collator,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=True,
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        seen = 0
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(**batch)
                loss = output.loss / gradient_accumulation
            loss.backward()
            running_loss += float(output.loss.detach())
            seen += 1
            if step % gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    1.0,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 20 == 0:
                print(
                    json.dumps(
                        {
                            "phase": "p9_m2_train",
                            "task": "pair" if pair_task else "setting",
                            "epoch": epoch,
                            "step": step,
                            "steps": len(train_loader),
                            "loss": running_loss / seen,
                        }
                    ),
                    flush=True,
                )
        if len(train_loader) % gradient_accumulation:
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                1.0,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        model.eval()
        validation_loss = 0.0
        validation_seen = 0
        with torch.inference_mode():
            for batch in validation_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = model(**batch).loss
                validation_loss += float(loss) * len(batch["input_ids"])
                validation_seen += len(batch["input_ids"])
        row = {
            "epoch": epoch,
            "train_loss": running_loss / seen if seen else None,
            "validation_loss": validation_loss / validation_seen if validation_seen else None,
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(row)
        print(json.dumps({"phase": "p9_m2_validation", **row}), flush=True)

    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    report = {
        "task": "pair" if pair_task else "setting",
        "source_model_path": str(model_path),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "train_labels": dict(sorted(Counter(int(row["label"]) for row in train_rows).items())),
        "validation_labels": dict(sorted(Counter(int(row["label"]) for row in validation_rows).items())),
        "epochs": epochs,
        "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "max_length": max_length,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "history": history,
        "elapsed_seconds": time.monotonic() - started,
    }
    _write_json(out_dir / "training_report.json", report)
    del model
    torch.cuda.empty_cache()
    return report


def _load_adapter(model_path: Path, adapter_path: Path, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model = PeftModel.from_pretrained(model, str(adapter_path)).to(device).eval()
    return model, tokenizer


@torch.inference_mode()
def _score_prompts(
    model,
    tokenizer,
    prompts: list[str],
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
    task: str,
) -> list[float]:
    yes_id, no_id = _answer_ids(tokenizer)
    scores = []
    for start in range(0, len(prompts), batch_size):
        encoded = tokenizer(
            prompts[start : start + batch_size],
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(**encoded).logits.float()
        positions = encoded["attention_mask"].sum(dim=1) - 1
        last = logits[torch.arange(len(positions), device=device), positions]
        pair_logits = torch.stack([last[:, yes_id], last[:, no_id]], dim=-1)
        scores.extend(torch.softmax(pair_logits, dim=-1)[:, 0].cpu().tolist())
        if start and start % (batch_size * 100) == 0:
            print(
                json.dumps(
                    {
                        "phase": "p9_m2_score",
                        "task": task,
                        "done": start,
                        "total": len(prompts),
                    }
                ),
                flush=True,
            )
    return [float(value) for value in scores]


def _setting_scores(histories, model, tokenizer, *, batch_size, max_length, device):
    rows = [
        {
            "history_id": history.history_id,
            "message_index": index,
            "prompt": _setting_prompt(str(history.messages[index].get("content", ""))),
        }
        for history in histories
        for index in history.user_indices
    ]
    values = _score_prompts(
        model,
        tokenizer,
        [row["prompt"] for row in rows],
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        task="setting",
    )
    output = {history.history_id: {} for history in histories}
    for row, score in zip(rows, values, strict=True):
        output[row["history_id"]][int(row["message_index"])] = score
    return output


def _pair_scores(histories, model, tokenizer, *, batch_size, max_length, device):
    rows = [
        {
            "history_id": history.history_id,
            "setting": setting,
            "update": update,
            "prompt": _pair_prompt(
                str(history.messages[setting].get("content", "")),
                str(history.messages[update].get("content", "")),
            ),
        }
        for history in histories
        for setting in history.user_indices
        for update in history.user_indices
        if update > setting
    ]
    values = _score_prompts(
        model,
        tokenizer,
        [row["prompt"] for row in rows],
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        task="pair",
    )
    output = {history.history_id: {} for history in histories}
    for row, score in zip(rows, values, strict=True):
        output[row["history_id"]][(int(row["setting"]), int(row["update"]))] = score
    return output


def run(args: argparse.Namespace) -> int:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P9 M2 training requires CUDA_VISIBLE_DEVICES=1")
    device = torch.device("cuda:0")
    histories = [history_from_dict(row) for row in read_jsonl(args.histories)]
    split = json.loads((args.data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    train = [history for history in histories if history.base_id in set(split["train"])]
    validation = [history for history in histories if history.base_id in set(split["validation"])]
    excluded_types = tuple(sorted(set(args.exclude_type or [])))
    setting_train = build_setting_examples(train, excluded_types=excluded_types)
    setting_validation = build_setting_examples(validation, excluded_types=excluded_types)
    tuning_validation = [
        filter_history_events(history, excluded_types)
        for history in validation
    ]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)

    setting_report = _train_adapter(
        model_path=args.model,
        train_rows=setting_train,
        validation_rows=setting_validation,
        out_dir=args.out / "setting_adapter",
        pair_task=False,
        max_length=args.setting_max_length,
        epochs=args.setting_epochs,
        batch_size=args.setting_batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=device,
    )
    model, tokenizer = _load_adapter(args.model, args.out / "setting_adapter", device)
    train_setting_scores = _setting_scores(
        train,
        model,
        tokenizer,
        batch_size=args.score_batch_size,
        max_length=args.setting_max_length,
        device=device,
    )
    validation_setting_scores = _setting_scores(
        validation,
        model,
        tokenizer,
        batch_size=args.score_batch_size,
        max_length=args.setting_max_length,
        device=device,
    )
    del model
    torch.cuda.empty_cache()

    train_fake = _hard_fake_settings(
        train,
        train_setting_scores,
        per_history=args.hard_negatives_per_history,
        minimum_score=args.hard_negative_min_score,
    )
    validation_fake = _hard_fake_settings(
        validation,
        validation_setting_scores,
        per_history=args.hard_negatives_per_history,
        minimum_score=args.hard_negative_min_score,
    )
    pair_train, pair_train_report = build_pair_examples(
        train,
        fake_setting_indices=train_fake,
        excluded_types=excluded_types,
        seed=args.seed,
    )
    pair_validation, pair_validation_report = build_pair_examples(
        validation,
        fake_setting_indices=validation_fake,
        excluded_types=excluded_types,
        seed=args.seed,
    )
    _write_jsonl(args.out / "pair_train_private.jsonl", pair_train)
    _write_jsonl(args.out / "pair_validation_private.jsonl", pair_validation)
    pair_report = _train_adapter(
        model_path=args.model,
        train_rows=pair_train,
        validation_rows=pair_validation,
        out_dir=args.out / "pair_adapter",
        pair_task=True,
        max_length=args.pair_max_length,
        epochs=args.pair_epochs,
        batch_size=args.pair_batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=device,
    )
    model, tokenizer = _load_adapter(args.model, args.out / "pair_adapter", device)
    validation_pair_scores = _pair_scores(
        validation,
        model,
        tokenizer,
        batch_size=args.score_batch_size,
        max_length=args.pair_max_length,
        device=device,
    )
    del model
    torch.cuda.empty_cache()
    thresholds, threshold_metrics = tune_thresholds(
        tuning_validation,
        validation_setting_scores,
        validation_pair_scores,
        precision_target=args.validation_precision_target,
        max_setting_thresholds=args.threshold_grid_size,
        max_pair_thresholds=args.threshold_grid_size,
    )
    if not thresholds["precision_target_met"]:
        raise RuntimeError("M2 validation could not reach the pair precision target")
    predictions = {
        history.history_id: locate_pairs(
            history,
            validation_setting_scores[history.history_id],
            validation_pair_scores[history.history_id],
            setting_threshold=float(thresholds["setting"]),
            pair_threshold=float(thresholds["pair"]),
        )
        for history in tuning_validation
    }
    candidate_counts = {
        history.history_id: sum(
            score >= float(thresholds["setting"])
            for score in validation_setting_scores[history.history_id].values()
        )
        for history in tuning_validation
    }
    frozen_metrics = detector_metrics(
        tuning_validation,
        predictions,
        candidate_counts=candidate_counts,
    )
    if frozen_metrics != threshold_metrics:
        raise RuntimeError("M2 threshold metrics disagree with frozen inference")
    setting_metrics = setting_detection_metrics(
        tuning_validation,
        validation_setting_scores,
        float(thresholds["setting"]),
    )
    _write_json(
        args.out / "thresholds.json",
        {
            "setting_threshold": float(thresholds["setting"]),
            "pair_threshold": float(thresholds["pair"]),
            "validation_precision_target": args.validation_precision_target,
            "validation_metrics": frozen_metrics,
            "validation_setting_metrics": setting_metrics,
            "test_sets_seen": 0,
        },
    )
    report = {
        "backend": "m2_lora",
        "source_model_path": str(args.model),
        "excluded_types": excluded_types,
        "train_histories": len(train),
        "validation_histories": len(validation),
        "setting_training": setting_report,
        "pair_training": pair_report,
        "pair_train_data": pair_train_report,
        "pair_validation_data": pair_validation_report,
        "validation_scored_pairs": sum(len(value) for value in validation_pair_scores.values()),
        "thresholds": thresholds,
        "validation_metrics": frozen_metrics,
        "validation_setting_metrics": setting_metrics,
        "test_sets_seen": 0,
    }
    _write_json(args.out / "m2_training_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--histories", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--setting-epochs", type=int, default=1)
    parser.add_argument("--pair-epochs", type=int, default=1)
    parser.add_argument("--setting-batch-size", type=int, default=4)
    parser.add_argument("--pair-batch-size", type=int, default=2)
    parser.add_argument("--score-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--setting-max-length", type=int, default=384)
    parser.add_argument("--pair-max-length", type=int, default=768)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--hard-negatives-per-history", type=int, default=8)
    parser.add_argument("--hard-negative-min-score", type=float, default=0.1)
    parser.add_argument("--validation-precision-target", type=float, default=0.9)
    parser.add_argument("--threshold-grid-size", type=int, default=40)
    parser.add_argument(
        "--exclude-type",
        action="append",
        choices=("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"),
    )
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
