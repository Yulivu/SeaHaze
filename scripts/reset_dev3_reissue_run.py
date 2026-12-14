"""Run one model pass of the 44-item reissue, or publish completed results."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import subprocess
from pathlib import Path

from scripts import reset_dev3_reissue_worker as worker
from scripts.reset_dev3_versions import historical_partition
from scripts.reset_list_judge_selfcheck import (
    GPU_MEMORY_UTILIZATION,
    REPLAY_SHA256,
    file_hash,
    fixture_jobs,
    model_files,
    summarize,
    summarize_joint,
)
from seahaze.reset.private_checkpoints import Checkpoints, _publish, digest

ROOT = Path(__file__).resolve().parents[1]


def check_templates(items, tokenizers, preparers, *, max_model_len, max_new_tokens):
    for item in items:
        for tokenizer, prepare in zip(tokenizers, preparers, strict=True):
            prepared = prepare(tokenizer, item["messages"], target_index=None, preserve_thinking=False)
            if len(prepared["full_ids"]) + max_new_tokens > max_model_len:
                raise ValueError("reissued prompt exceeds behavior generation context")


def checked_selfchecks(paths, identities, threshold_path, *, fixture=None):
    """Require thresholds that were bound to each run before the first output."""
    thresholds = json.loads(threshold_path.read_bytes())
    if (set(thresholds) != {"nonzero", "zero"} or type(thresholds["nonzero"]) is not int
            or type(thresholds["zero"]) is not int or not 0 <= thresholds["nonzero"] <= 20
            or not 0 <= thresholds["zero"] <= 26):
        raise ValueError("invalid user-approved selfcheck thresholds")
    if fixture is None or file_hash(fixture) != REPLAY_SHA256:
        raise ValueError("selfcheck requires verified pre-update rules")
    rows = fixture_jobs(fixture)
    answers = {}
    for family in ("qwen", "gemma"):
        root = paths[family]
        manifest = json.loads((root / "manifest.json").read_bytes())
        identity = manifest["identity"]
        if (identity.get("stage") != "list_judge_selfcheck"
                or identity.get("family") != family
                or identity.get("revision_claimed") != identities[family]["revision"]
                or identity.get("model_files") != identities[family]["files"]
                or identity.get("fixture_sha256") != REPLAY_SHA256
                or identity.get("jobs_sha256") != digest(rows)
                or identity.get("source_files", {}).get("src/seahaze/reset/update_prompts.py")
                != file_hash(ROOT / "src/seahaze/reset/update_prompts.py")
                or identity.get("threshold_sha256") != file_hash(threshold_path)):
            raise ValueError("selfcheck model, fixture or predeclared thresholds differ")
        with Checkpoints(root, identity, [row["id"] for row in rows]) as store:
            answers[family] = store.load()
            report = summarize(rows, answers[family])
            if (len(answers[family]) != len(rows) or store.report() != report
                    or report["groups"]["nonzero"].get("correct", 0) < thresholds["nonzero"]
                    or report["groups"]["zero"].get("correct", 0) < thresholds["zero"]):
                raise ValueError("selfcheck incomplete or below approved thresholds")
    return summarize_joint(rows, answers["qwen"], answers["gemma"])


def supplement_plan(previous_run, cases, identities, *, original_sha256, events_sha256,
                    threshold_sha256, seed):
    """Verify and reuse every accepted item from a previous run; return the rest for a top-up."""
    from seahaze.reset.update_prompts import build_supplement_prompt

    manifest = json.loads((previous_run / "manifest.json").read_bytes())
    previous = manifest["identity"]
    if (previous.get("models") != identities or previous.get("original_sha256") != original_sha256
            or previous.get("events_sha256") != events_sha256
            or previous.get("threshold_sha256") != threshold_sha256 or previous.get("seed") != seed):
        raise ValueError("supplement source identity differs")
    with Checkpoints(previous_run, previous, worker.keys(cases)) as store:
        rows = store.load()

    def builder_for(masked):
        def builder(event, context):
            trigger = None
            if event.reset_type.value in {"T1", "T8"}:
                match = re.search(r'"([^"]+)"', event.setting_text)
                trigger = match.group(1) if match else None
            extra = {"old_value": event.old_value, "trigger": trigger} if masked else {}
            return build_supplement_prompt(context["rules"], event.operation.value, k=context["k"],
                                           level=event.ambiguity.value, new_value=event.new_value,
                                           changed=context["changed"], **extra)
        return builder

    previous_policy = (previous.get("supplement") or {}).get("policy", {}).get("version")
    previous_builder = builder_for(previous_policy == "masked-old-value-v2")
    prompts = {}
    for case in cases:
        original = worker.case_prompt(case)
        known = {digest(original): original}
        if previous_policy in {"no-old-value-v1", "masked-old-value-v2"}:
            variant = previous_builder(case["event"], case["context"])
            known[digest(variant)] = variant
        prompts[case["item"]["item_id"]] = known
    accepted = worker.find_accepted(cases, rows, {name: digest(value) for name, value in identities.items()},
                                    prompts=prompts)
    if not accepted:
        raise ValueError("supplement source has no accepted item")

    builder = builder_for(worker.SUPPLEMENT_POLICY["version"] == "masked-old-value-v2")
    accepted_prompts = {}
    for item_id, attempt in accepted.items():
        row = rows[worker.row_key(item_id, attempt, "generation")]
        accepted_prompts[item_id] = prompts[item_id][row["prompt_sha256"]]
    remaining = {case["item"]["item_id"] for case in cases} - set(accepted)
    if not remaining:
        raise ValueError("supplement source is already complete")
    copied = {}
    for item_id, attempt in accepted.items():
        copied[item_id] = {}
        for kind in worker.ROW_KINDS:
            key = worker.row_key(item_id, attempt, kind)
            if key in rows:
                copied[item_id][kind] = rows[key]
    return {"cases": worker.supplement_cases(cases, accepted_prompts, builder), "accepted": accepted,
            "copied": copied, "remaining": sorted(remaining), "previous": previous,
            "previous_digest": digest(previous)}


def main(argv=None, *, provider_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "manifest", "events", "qwen-model", "gemma-model", "qwen-selfcheck",
                 "gemma-selfcheck", "thresholds", "run"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mistral-model", type=Path, help="tokenizer needed for publish")
    parser.add_argument("--qwen-revision", required=True)
    parser.add_argument("--gemma-revision", required=True)
    parser.add_argument("--family", choices=("qwen", "gemma", "publish"), required=True)
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--immutable-model-cache", type=Path)
    parser.add_argument("--selfcheck-fixture", type=Path)
    parser.add_argument("--supplement-from", type=Path,
                        help="previous reissue run whose accepted items are reused unchanged")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if (not re.fullmatch(r"[0-9]+", args.gpu) or not 0 <= args.attempt < worker.MAX_ATTEMPTS
            or any(not re.fullmatch(r"[0-9a-f]{40}", value)
                   for value in (args.qwen_revision, args.gemma_revision))):
        parser.error("invalid GPU, model revision or attempt")
    required = ("original", "manifest", "events", "thresholds")
    missing = [name for name in required if not getattr(args, name).is_file()]
    if not args.execute:
        print(json.dumps({"stage": "reissue44_plan", "family": args.family, "attempt": args.attempt,
                          "missing": missing, "loads_model": False}))
        return
    if missing:
        raise ValueError(f"missing input files: {', '.join(missing)}")
    if (args.family != "publish" and (os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or os.environ.get("HF_HUB_OFFLINE") != "1"
            or os.environ.get("TRANSFORMERS_OFFLINE") != "1" or os.getpid() != os.getpgrp()
            or os.getpid() != os.getsid(0))):
        raise RuntimeError("execute requires an authorized isolated GPU session and offline model loading")
    os.umask(0o077)
    original, failed = historical_partition(args.original.read_bytes(), json.loads(args.manifest.read_bytes()))
    event_records = json.loads(args.events.read_bytes())
    selected = [item for item in original if item["item_id"] in failed]
    cases = worker.make_cases(selected, {item["item_id"]: event_records[item["item_id"]] for item in selected})
    identities = {family: {"revision": getattr(args, f"{family}_revision"),
                           "files": model_files(getattr(args, f"{family}_model"),
                                                immutable_cache=args.immutable_model_cache)}
                  for family in ("qwen", "gemma")}
    supplement = None
    if args.supplement_from is not None:
        supplement = supplement_plan(
            args.supplement_from, cases, identities,
            original_sha256=file_hash(args.original), events_sha256=file_hash(args.events),
            threshold_sha256=file_hash(args.thresholds), seed=args.seed)
        cases = supplement["cases"]
    joint = checked_selfchecks({"qwen": args.qwen_selfcheck, "gemma": args.gemma_selfcheck},
                               identities, args.thresholds, fixture=args.selfcheck_fixture)
    model_ids = {family: digest(value) for family, value in identities.items()}
    sources = [Path(__file__), ROOT / "scripts/reset_dev3_reissue.py", ROOT / "scripts/reset_dev3_reissue_worker.py"]
    sources += sorted((ROOT / "src/seahaze/reset").glob("*.py"))
    identity = {"input_sha256": worker.input_digest(cases, model_ids, args.seed), "models": identities,
                "original_sha256": file_hash(args.original), "events_sha256": file_hash(args.events),
                "threshold_sha256": file_hash(args.thresholds), "selfcheck_fixture_sha256": REPLAY_SHA256,
                "seed": args.seed,
                "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "sources": {str(path.relative_to(ROOT)): file_hash(path) for path in sources},
                "versions": {name: importlib.metadata.version(name)
                             for name in ("vllm", "torch", "transformers", "tokenizers")},
                "gpu_memory_utilization": GPU_MEMORY_UTILIZATION}
    if supplement is not None:
        identity["supplement"] = {
            "schema": 1, "policy": worker.SUPPLEMENT_POLICY,
            "previous_identity_sha256": supplement["previous_digest"],
            "previous_input_sha256": supplement["previous"].get("input_sha256"),
            "reused_items": len(supplement["accepted"]),
            "reused_rows_sha256": digest({item: {kind: digest(row) for kind, row in value.items()}
                                          for item, value in supplement["copied"].items()}),
            "remaining_items": supplement["remaining"],
        }
    with Checkpoints(args.run, identity, worker.keys(cases)) as store:
        if supplement is not None:
            present = store.load()
            for item_id, value in supplement["copied"].items():
                for kind, row in value.items():
                    key = worker.row_key(item_id, 0, kind)
                    if key in present:
                        if present[key] != row:
                            raise ValueError("copied supplement row differs")
                    else:
                        store.save(key, row)
            print(json.dumps({"stage": "reissue_supplement_reuse", "reused": len(supplement["accepted"]),
                              "remaining": supplement["remaining"]}))
        if args.family == "publish":
            if args.mistral_model is None:
                raise ValueError("publish requires the Mistral tokenizer")
            from transformers import AutoTokenizer

            from scripts import s16_attention as s16
            from scripts.reset_mistral_tokenization import prepare_messages as mistral_prepare
            from scripts.reset_p13_backend import MAX_NEW
            from scripts.s17_target_interventions import _prepare_messages as qwen_prepare

            tokenizers = [AutoTokenizer.from_pretrained(str(path), local_files_only=True)
                          for path in (args.qwen_model, args.mistral_model)]

            release = worker.assemble_release(original, failed, cases, store, model_ids,
                                              check_templates=lambda items: check_templates(
                                                  items, tokenizers, (qwen_prepare, mistral_prepare),
                                                  max_model_len=s16.MAX_MODEL_LEN, max_new_tokens=MAX_NEW))
            release["selfcheck"] = joint
            output = args.run / "dev3-reissued-v1.json"
            if output.exists():
                if json.loads(output.read_bytes()) != release:
                    raise ValueError("published release differs from accepted checkpoints")
            else:
                _publish(output, release)
            print(json.dumps({"stage": "reissue44_published", "items": len(release["items"])}))
        else:
            import pynvml

            from scripts.reset_active_rejudge import ExternalUseGuard
            from scripts.reset_fresh_generate_stage import MemoryGuard
            from scripts.reset_p11_a_dev import ensure_gpu_headroom
            from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

            path = getattr(args, f"{args.family}_model")
            guard, sharing = MemoryGuard(args.gpu), ExternalUseGuard(args.gpu, pynvml)
            if not sharing.safe():
                raise RuntimeError("another process is using this GPU")
            guard.thread.start()
            sharing.thread.start()
            try:
                ensure_gpu_headroom(args.gpu)
                statuses = worker.run_family_round(
                    cases, store,
                    provider_factory or (lambda: VLLMTextProvider(LocalRuntimeConfig(
                        model_path=str(path), gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                        chat_template_kwargs={"enable_thinking": False}))),
                    family=args.family, attempt=args.attempt, identities=model_ids, seed=args.seed,
                )
            finally:
                guard.stop.set()
                sharing.done.set()
            print(json.dumps({"stage": "reissue44", "family": args.family, "attempt": args.attempt,
                              "statuses": {status: statuses.count(status) for status in set(statuses)}}))


if __name__ == "__main__":
    main()
