#!/usr/bin/env python3
"""Train P9 M1 setting and pair classifiers and freeze validation thresholds."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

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


class PairTextDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        *,
        max_length: int,
        pair_task: bool,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pair_task = pair_task

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        if self.pair_task:
            encoded = self.tokenizer(
                str(row["setting_text_private"]),
                str(row["message_text_private"]),
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt",
            )
        else:
            encoded = self.tokenizer(
                str(row["text_private"]),
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt",
            )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(row["label"]), dtype=torch.long),
        }


def _class_weights(rows: list[dict], device: torch.device) -> torch.Tensor:
    counts = Counter(int(row["label"]) for row in rows)
    if not counts[0] or not counts[1]:
        return torch.ones(2, device=device)
    total = len(rows)
    return torch.tensor(
        [total / (2 * counts[0]), total / (2 * counts[1])],
        dtype=torch.float32,
        device=device,
    )


def _evaluate_loss(
    model,
    loader: DataLoader,
    criterion,
    device: torch.device,
    *,
    use_bf16: bool,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                logits = model(**batch).logits
                loss = criterion(logits, labels)
            total_loss += float(loss.detach()) * len(labels)
            correct += int((logits.argmax(dim=-1) == labels).sum())
            total += len(labels)
    return {
        "loss": total_loss / total if total else float("nan"),
        "accuracy": correct / total if total else float("nan"),
        "examples": total,
    }


def _train_classifier(
    *,
    model_path: Path,
    train_rows: list[dict],
    validation_rows: list[dict],
    out_dir: Path,
    pair_task: bool,
    max_length: int,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        num_labels=2,
        local_files_only=True,
    )
    model.to(device)
    train_dataset = PairTextDataset(
        train_rows,
        tokenizer,
        max_length=max_length,
        pair_task=pair_task,
    )
    validation_dataset = PairTextDataset(
        validation_rows,
        tokenizer,
        max_length=max_length,
        pair_task=pair_task,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    criterion = nn.CrossEntropyLoss(weight=_class_weights(train_rows, device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    use_bf16 = torch.cuda.is_bf16_supported()
    history = []
    best_loss = float("inf")
    best_state = None
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        correct = 0
        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                logits = model(**batch).logits
                loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.detach()) * len(labels)
            correct += int((logits.detach().argmax(dim=-1) == labels).sum())
            seen += len(labels)
            if step % 100 == 0:
                print(
                    json.dumps(
                        {
                            "phase": "p9_train",
                            "task": "pair" if pair_task else "setting",
                            "epoch": epoch,
                            "step": step,
                            "steps": len(train_loader),
                            "train_loss": running_loss / seen,
                            "train_accuracy": correct / seen,
                        }
                    ),
                    flush=True,
                )
        validation = _evaluate_loss(
            model,
            validation_loader,
            criterion,
            device,
            use_bf16=use_bf16,
        )
        row = {
            "epoch": epoch,
            "train_loss": running_loss / seen if seen else float("nan"),
            "train_accuracy": correct / seen if seen else float("nan"),
            "validation": validation,
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(row)
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        print(json.dumps({"phase": "p9_validation", **row}), flush=True)
    if best_state is None:
        raise RuntimeError("training produced no validation checkpoint")
    model.load_state_dict(best_state)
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
        "eval_batch_size": eval_batch_size,
        "max_length": max_length,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "bf16": use_bf16,
        "history": history,
        "best_validation_loss": best_loss,
        "elapsed_seconds": time.monotonic() - started,
    }
    _write_json(out_dir / "training_report.json", report)
    del model
    torch.cuda.empty_cache()
    return report


def _load_classifier(model_dir: Path, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        local_files_only=True,
    ).to(device)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def _score_rows(
    model,
    tokenizer,
    rows: list[dict],
    *,
    pair_task: bool,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> list[float]:
    use_bf16 = torch.cuda.is_bf16_supported()
    scores = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        if pair_task:
            encoded = tokenizer(
                [str(row["setting_text_private"]) for row in batch_rows],
                [str(row["message_text_private"]) for row in batch_rows],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
        else:
            encoded = tokenizer(
                [str(row["text_private"]) for row in batch_rows],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            logits = model(**encoded).logits.float()
        scores.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        if start and start % (batch_size * 100) == 0:
            print(
                json.dumps(
                    {
                        "phase": "p9_score",
                        "task": "pair" if pair_task else "setting",
                        "done": start,
                        "total": len(rows),
                    }
                ),
                flush=True,
            )
    return scores


def _setting_scores(
    histories,
    model,
    tokenizer,
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> dict[str, dict[int, float]]:
    rows = [
        {
            "history_id": history.history_id,
            "message_index": index,
            "text_private": str(history.messages[index].get("content", "")),
        }
        for history in histories
        for index in history.user_indices
    ]
    values = _score_rows(
        model,
        tokenizer,
        rows,
        pair_task=False,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
    )
    output = {history.history_id: {} for history in histories}
    for row, score in zip(rows, values, strict=True):
        output[row["history_id"]][int(row["message_index"])] = float(score)
    return output


def _hard_fake_settings(
    histories,
    setting_scores: dict[str, dict[int, float]],
    *,
    per_history: int,
    minimum_score: float,
) -> dict[str, list[int]]:
    output = {}
    for history in histories:
        truthful = set(history.setting_indices)
        ranked = sorted(
            (
                (float(score), index)
                for index, score in setting_scores.get(history.history_id, {}).items()
                if index not in truthful and float(score) >= minimum_score
            ),
            key=lambda row: (-row[0], row[1]),
        )
        output[history.history_id] = [
            index
            for _score, index in ranked[:per_history]
            if any(
                later > index
                for later in history.user_indices
                if later not in truthful
            )
        ]
    return output


def _all_pair_score_rows(histories) -> list[dict]:
    return [
        {
            "history_id": history.history_id,
            "setting_message_index": setting,
            "message_index": update,
            "setting_text_private": str(history.messages[setting].get("content", "")),
            "message_text_private": str(history.messages[update].get("content", "")),
        }
        for history in histories
        for setting in history.user_indices
        for update in history.user_indices
        if update > setting
    ]


def _pair_scores(
    histories,
    model,
    tokenizer,
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> dict[str, dict[tuple[int, int], float]]:
    rows = _all_pair_score_rows(histories)
    values = _score_rows(
        model,
        tokenizer,
        rows,
        pair_task=True,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
    )
    output = {history.history_id: {} for history in histories}
    for row, score in zip(rows, values, strict=True):
        output[row["history_id"]][
            (int(row["setting_message_index"]), int(row["message_index"]))
        ] = float(score)
    return output


def _predict_validation(
    histories,
    setting_scores,
    pair_scores,
    thresholds,
) -> dict[str, set[tuple[int, int]]]:
    return {
        history.history_id: locate_pairs(
            history,
            setting_scores[history.history_id],
            pair_scores[history.history_id],
            setting_threshold=float(thresholds["setting"]),
            pair_threshold=float(thresholds["pair"]),
        )
        for history in histories
    }


def run(args: argparse.Namespace) -> int:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P9 training requires CUDA_VISIBLE_DEVICES=1")
    if not torch.cuda.is_available():
        raise RuntimeError("P9 training requires CUDA")
    device = torch.device("cuda:0")
    histories = [
        history_from_dict(row)
        for row in read_jsonl(args.histories)
    ]
    split = json.loads((args.data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    train_bases = set(split["train"])
    validation_bases = set(split["validation"])
    train = [history for history in histories if history.base_id in train_bases]
    validation = [history for history in histories if history.base_id in validation_bases]
    if not train or not validation:
        raise ValueError("both P9 train and validation splits must be non-empty")
    if {history.history_id for history in train} & {history.history_id for history in validation}:
        raise RuntimeError("P9 history overlap between train and validation")

    excluded_types = tuple(sorted(set(args.exclude_type or [])))
    setting_train = build_setting_examples(train, excluded_types=excluded_types)
    setting_validation = build_setting_examples(validation, excluded_types=excluded_types)
    tuning_validation = [
        filter_history_events(history, excluded_types)
        for history in validation
    ]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    setting_report_path = args.out / "setting_classifier" / "training_report.json"
    if args.reuse_setting_classifier and setting_report_path.exists():
        setting_report = json.loads(setting_report_path.read_text(encoding="utf-8"))
        setting_report["reused"] = True
    else:
        setting_report = _train_classifier(
            model_path=args.model,
            train_rows=setting_train,
            validation_rows=setting_validation,
            out_dir=args.out / "setting_classifier",
            pair_task=False,
            max_length=args.setting_max_length,
            epochs=args.setting_epochs,
            batch_size=args.setting_batch_size,
            eval_batch_size=args.eval_batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            seed=args.seed,
            device=device,
        )

    setting_model, setting_tokenizer = _load_classifier(
        args.out / "setting_classifier",
        device,
    )
    train_setting_scores = _setting_scores(
        train,
        setting_model,
        setting_tokenizer,
        batch_size=args.score_batch_size,
        max_length=args.setting_max_length,
        device=device,
    )
    validation_setting_scores = _setting_scores(
        validation,
        setting_model,
        setting_tokenizer,
        batch_size=args.score_batch_size,
        max_length=args.setting_max_length,
        device=device,
    )
    del setting_model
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
    pair_report = _train_classifier(
        model_path=args.model,
        train_rows=pair_train,
        validation_rows=pair_validation,
        out_dir=args.out / "pair_classifier",
        pair_task=True,
        max_length=args.pair_max_length,
        epochs=args.pair_epochs,
        batch_size=args.pair_batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed + 1,
        device=device,
    )

    pair_model, pair_tokenizer = _load_classifier(args.out / "pair_classifier", device)
    validation_pair_scores = _pair_scores(
        validation,
        pair_model,
        pair_tokenizer,
        batch_size=args.score_batch_size,
        max_length=args.pair_max_length,
        device=device,
    )
    del pair_model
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
        raise RuntimeError("validation could not reach the P9 pair precision target")
    predictions = _predict_validation(
        tuning_validation,
        validation_setting_scores,
        validation_pair_scores,
        thresholds,
    )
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
        raise RuntimeError("threshold tuning metrics disagree with frozen inference")
    setting_metrics = setting_detection_metrics(
        tuning_validation,
        validation_setting_scores,
        float(thresholds["setting"]),
    )
    _write_jsonl(
        args.out / "validation_predictions_private.jsonl",
        [
            {
                "history_id": history.history_id,
                "pairs_private": sorted(predictions[history.history_id]),
            }
            for history in tuning_validation
        ],
    )
    _write_jsonl(
        args.out / "validation_setting_scores_private.jsonl",
        [
            {
                "history_id": history.history_id,
                "scores_private": validation_setting_scores[history.history_id],
            }
            for history in validation
        ],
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
        "source_model_path": str(args.model),
        "excluded_types": excluded_types,
        "train_histories": len(train),
        "validation_histories": len(validation),
        "train_base_dialogues": len({history.base_id for history in train}),
        "validation_base_dialogues": len({history.base_id for history in validation}),
        "setting_classifier": setting_report,
        "pair_classifier": pair_report,
        "pair_train_data": pair_train_report,
        "pair_validation_data": pair_validation_report,
        "validation_scored_pairs": sum(
            len(values) for values in validation_pair_scores.values()
        ),
        "thresholds": thresholds,
        "validation_metrics": frozen_metrics,
        "validation_setting_metrics": setting_metrics,
        "test_sets_seen": 0,
    }
    _write_json(args.out / "m1_training_report.json", report)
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
    parser.add_argument("--setting-batch-size", type=int, default=32)
    parser.add_argument("--pair-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--setting-max-length", type=int, default=256)
    parser.add_argument("--pair-max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--hard-negatives-per-history", type=int, default=8)
    parser.add_argument("--hard-negative-min-score", type=float, default=0.1)
    parser.add_argument("--validation-precision-target", type=float, default=0.9)
    parser.add_argument("--threshold-grid-size", type=int, default=40)
    parser.add_argument("--reuse-setting-classifier", action="store_true")
    parser.add_argument(
        "--exclude-type",
        action="append",
        choices=("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"),
    )
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
