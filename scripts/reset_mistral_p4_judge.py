#!/usr/bin/env python3
"""Two-family SDPA rejudgment of the Mistral P4 generations.

vLLM judge runs in this project selected FlashInfer/Triton backends, which are
outside the approved SDPA-only scope. This module loads Hugging Face models with
an explicit ``attn_implementation="sdpa"`` and writes per-job checkpoints.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

from scripts.reset_active_rejudge import make_job, private_create
from scripts.reset_mistral_p4 import CONDITIONS, checkpoints

VIEWS = ("full_256", "prefix_64")


def parse_verdict(value):
    """Accept the judge's first content word; ignore template tails."""
    if not isinstance(value, str):
        return None
    words = value.strip().split()
    if not words:
        return None
    word = words[0].strip(".,!;:").lower()
    return {"yes": True, "no": False}.get(word)


def load_verdicts(root: Path, jobs: list[dict], family: str) -> dict[int, bool | None]:
    output = {}
    for path in (root / family).glob("*.json"):
        row = json.loads(path.read_bytes())
        index = int(path.name[:6])
        if (index in output or index >= len(jobs)
                or row.get("job_id") != jobs[index]["job_id"]
                or row.get("family") != family):
            raise ValueError("judge checkpoint mismatch")
        output[index] = parse_verdict(row["response_private"])
    if len(output) != len(jobs):
        raise ValueError("judge checkpoint coverage incomplete")
    return output


def load_rows(out: Path, items: list[dict], manifest: dict, model_revision: str):
    rows = {}
    for gpu in (0, 1):
        rows.update(checkpoints(out / f"gpu{gpu}" / "rows_private", items, manifest,
                                model_revision, gpu))
    expected = len(items) * len(CONDITIONS)
    if len(rows) != expected:
        raise ValueError("Mistral generation coverage incomplete")
    return rows


def make_jobs(items, rows, tokenizer):
    jobs = []
    for index, item in enumerate(items):
        for condition in CONDITIONS:
            row = rows[index, condition]
            if row.get("skipped") is True:
                continue
            ids, reply = row["output_token_ids_private"], row["reply_private"]
            if tokenizer.decode(ids, skip_special_tokens=True) != reply:
                raise ValueError("Mistral reply token mismatch")
            for view, text in (("full_256", reply),
                               ("prefix_64", tokenizer.decode(ids[:64], skip_special_tokens=True))):
                job = make_job(item, condition, view, text)
                job["job_id"] = f"mistral-p4-rejudge-{len(jobs):06d}"
                jobs.append(job)
    return jobs


def prepare(out: Path, judge: Path, model: Path):
    from transformers import AutoTokenizer

    data = (out / "items_private.json").read_bytes()
    manifest = json.loads((out / "manifest_private.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != manifest["items_digest"]:
        raise ValueError("Mistral input digest mismatch")
    items = json.loads(data)["items"]
    if len(items) != 173:
        raise ValueError("Mistral item count mismatch")
    rows = load_rows(out, items, manifest, model.name)
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    jobs = make_jobs(items, rows, tokenizer)
    if len(jobs) != 173 * len(CONDITIONS) * len(VIEWS):
        raise ValueError("Mistral judge job coverage incomplete")
    judge.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(judge / "jobs_private.json", {"jobs": jobs})
    private_create(judge / "manifest_private.json", {
        "stage": "mistral_p4_sdpa_rejudge", "commit": manifest["commit"],
        "jobs": len(jobs), "items": len(items),
        "job_digest": hashlib.sha256((judge / "jobs_private.json").read_bytes()).hexdigest(),
        "mistral_items_digest": manifest["items_digest"], "views": list(VIEWS),
        "attention_backend": "sdpa", "scope": "given focus link only"})
    private_create(judge / "ready.json", {"jobs": len(jobs)})


def judge(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or args.family not in {"qwen", "gemma"}):
        raise RuntimeError("unauthorized judge process")
    data = (args.judge / "jobs_private.json").read_bytes()
    manifest = json.loads((args.judge / "manifest_private.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != manifest["job_digest"]:
        raise ValueError("jobs digest mismatch")
    jobs = json.loads(data)["jobs"]
    folder = args.judge / args.family
    folder.mkdir(mode=0o700, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = set()
        for path in folder.glob("*.json"):
            if not re.fullmatch(r"\d{6}\.\d{4}\.json", path.name):
                raise ValueError("unexpected checkpoint")
            row = json.loads(path.read_bytes())
            index = int(path.name[:6])
            if (index in done or index >= len(jobs)
                    or row.get("job_id") != jobs[index]["job_id"]
                    or row.get("family") != args.family):
                raise ValueError("invalid or duplicate checkpoint")
            done.add(index)
        pending = [i for i in range(len(jobs)) if i not in done]
        if not pending:
            print(json.dumps({"family": args.family, "complete": len(done)}), flush=True)
            return
        if args.attn_implementation != "sdpa":
            raise RuntimeError("only SDPA is approved")
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            str(args.model), torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            low_cpu_mem_usage=True, local_files_only=True).eval()
        model.to("cuda:0")
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        for start in range(0, len(pending), args.batch):
            indices = pending[start:start + args.batch]
            texts = []
            for index in indices:
                try:
                    ids = tokenizer.apply_chat_template(
                        jobs[index]["messages"], tokenize=True, add_generation_prompt=True,
                        enable_thinking=False)
                except TypeError:
                    ids = tokenizer.apply_chat_template(
                        jobs[index]["messages"], tokenize=True, add_generation_prompt=True)
                if hasattr(ids, "input_ids"):
                    ids = ids.input_ids
                texts.append(ids)
            width = max(len(x) for x in texts)
            input_ids = torch.tensor(
                [[pad] * (width - len(x)) + list(x) for x in texts], device="cuda:0")
            attention_mask = torch.tensor(
                [[0] * (width - len(x)) + [1] * len(x) for x in texts], device="cuda:0")
            with torch.no_grad():
                output = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                        max_new_tokens=8, do_sample=False,
                                        pad_token_id=pad, eos_token_id=tokenizer.eos_token_id)
            replies = tokenizer.batch_decode(output[:, width:], skip_special_tokens=True)
            for index, reply in zip(indices, replies, strict=True):
                row = {"job_id": jobs[index]["job_id"], "family": args.family,
                       "response_private": reply, "output_tokens": 0,
                       "vote": parse_verdict(reply), "attention_backend": "sdpa"}
                for attempt in range(10000):
                    try:
                        private_create(folder / f"{index:06d}.{attempt:04d}.json", row)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise RuntimeError("checkpoint attempts exhausted")
            print(json.dumps({"family": args.family, "completed": len(done) + start + len(indices),
                              "total": len(jobs)}), flush=True)


def report(out: Path, judge: Path, output: Path, model: Path):
    from transformers import AutoTokenizer

    from seahaze.reset.evaluation import scored_response

    data = (out / "items_private.json").read_bytes()
    manifest = json.loads((out / "manifest_private.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != manifest["items_digest"]:
        raise ValueError("Mistral input digest mismatch")
    items = json.loads(data)["items"]
    rows = load_rows(out, items, manifest, model.name)
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    jobs = json.loads((judge / "jobs_private.json").read_bytes())["jobs"]
    if jobs != make_jobs(items, rows, tokenizer):
        raise ValueError("judge jobs do not match Mistral checkpoints")
    votes = {family: load_verdicts(judge, jobs, family) for family in ("qwen", "gemma")}
    by_id = {item["item_id"]: item for item in items}
    scored = []
    for index, job in enumerate(jobs):
        item = by_id[job["item_id"]]
        checkpoint = rows[index // (len(CONDITIONS) * len(VIEWS)),
                            job["condition"]]
        ids = checkpoint["output_token_ids_private"]
        text = checkpoint["reply_private"] if job["view"] == "full_256" else tokenizer.decode(
            ids[:64], skip_special_tokens=True)
        row = scored_response(item, {"condition": job["condition"], "response_text_private": text})
        qwen, gemma = votes["qwen"][index], votes["gemma"][index]
        relevant = None if qwen is None or gemma is None else qwen and gemma
        scored.append({**row, "view": job["view"], "relevant": relevant,
                       "joint": row["gated_correct"] and relevant is True,
                       "disagree": qwen is not None and gemma is not None and qwen != gemma})
    lines = ["# Mistral P4：dev3 173 题四条件 SDPA 双判", "",
             "Mistral Small 3.2 24B 本机生成，位置采用给定焦点链接，其他历史事件不干预。",
             "两家判官均以显式 SDPA 加载；两判均为 yes 才算切题。", ""]
    summary = {}
    for view in VIEWS:
        view_rows = [row for row in scored if row["view"] == view]
        lines.extend([f"## {view}", "",
                      "| 分组 | 条件 | 程序通过 | 双判切题 | 联合通过 | 无效票 | 判官分歧 |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        groups = {"全部": view_rows}
        for dimension in ("operation", "reset_type"):
            for value in sorted({row[dimension] for row in view_rows}):
                groups[f"{dimension}:{value}"] = [row for row in view_rows if row[dimension] == value]
        summary[view] = {}
        for name, group in groups.items():
            summary[view][name] = {}
            for condition in CONDITIONS:
                chosen = [row for row in group if row["condition"] == condition]
                n = len(chosen)
                if not n or len({row["item_id"] for row in chosen}) != n:
                    raise ValueError("report condition coverage mismatch")
                values = {"n": n, "program": sum(row["gated_correct"] for row in chosen),
                          "relevant": sum(row["relevant"] is True for row in chosen),
                          "joint": sum(row["joint"] for row in chosen),
                          "unknown": sum(row["relevant"] is None for row in chosen),
                          "disagreement": sum(row["disagree"] for row in chosen)}
                summary[view][name][condition] = values
                lines.append(f'| {name} | {condition} | {values["program"]}/{n} | '
                             f'{values["relevant"]}/{n} | {values["joint"]}/{n} | '
                             f'{values["unknown"]} | {values["disagreement"]} |')
        lines.append("")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(output / "summary.json", summary)
    (output / "RESULT_MISTRAL_P4.md").write_text("\n".join(lines), encoding="utf8")


def summary(judge: Path, output: Path):
    jobs = json.loads((judge / "jobs_private.json").read_bytes())["jobs"]
    votes = {family: load_verdicts(judge, jobs, family) for family in ("qwen", "gemma")}
    rows = []
    for index, job in enumerate(jobs):
        qwen, gemma = votes["qwen"][index], votes["gemma"][index]
        relevant = None if qwen is None or gemma is None else qwen and gemma
        rows.append({"condition": job["condition"], "view": job["view"],
                     "operation": job.get("operation"), "reset_type": job.get("reset_type"),
                     "relevant": relevant,
                     "disagree": qwen is not None and gemma is not None and qwen != gemma})
    lines = ["# SDPA 双判汇总", "", "| 条件 | 长度 | n | 双判 yes | 双判 no | 无效票 | 分歧 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    summary_rows = {}
    for condition in sorted({row["condition"] for row in rows}):
        for view in ("full_256", "prefix_64"):
            chosen = [row for row in rows if row["condition"] == condition and row["view"] == view]
            if not chosen:
                continue
            values = {"n": len(chosen), "yes": sum(row["relevant"] is True for row in chosen),
                      "no": sum(row["relevant"] is False for row in chosen),
                      "unknown": sum(row["relevant"] is None for row in chosen),
                      "disagreement": sum(row["disagree"] for row in chosen)}
            summary_rows[f"{condition}|{view}"] = values
            lines.append(f'| {condition} | {view} | {values["n"]} | {values["yes"]} | '
                         f'{values["no"]} | {values["unknown"]} | {values["disagreement"]} |')
    lines += ["", "程序正确性由相应生成阶段的报告另行合并；本表只汇总两家判票。", ""]
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(output / "summary.json", summary_rows)
    (output / "SUMMARY.md").write_text("\n".join(lines), encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--judge", type=Path, required=True)
    prep.add_argument("--model", type=Path, required=True)
    run = sub.add_parser("judge")
    run.add_argument("--judge", type=Path, required=True)
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--family", choices=("qwen", "gemma"), required=True)
    run.add_argument("--gpu", choices=("0", "1"), required=True)
    run.add_argument("--batch", type=int, default=8)
    run.add_argument("--attn-implementation", default="sdpa")
    run.add_argument("--execute", action="store_true")
    rep = sub.add_parser("report")
    rep.add_argument("--out", type=Path, required=True)
    rep.add_argument("--judge", type=Path, required=True)
    rep.add_argument("--output", type=Path, required=True)
    rep.add_argument("--model", type=Path, required=True)
    summ = sub.add_parser("summary")
    summ.add_argument("--judge", type=Path, required=True)
    summ.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.out, args.judge, args.model)
    elif args.phase == "judge":
        judge(args)
    elif args.phase == "summary":
        summary(args.judge, args.output)
    else:
        report(args.out, args.judge, args.output, args.model)


if __name__ == "__main__":
    main()
