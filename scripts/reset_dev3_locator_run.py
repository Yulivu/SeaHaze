"""Run list localization and selected-link behavior on one local model."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from scripts import reset_dev3_behavior_worker as behavior
from scripts.reset_dev3_noninterference_run import identity, load_inputs, load_release
from scripts.reset_list_judge_selfcheck import file_hash
from scripts.reset_list_locator_worker import predict_all, stage_keys
from seahaze.reset.list_locator import summarize
from seahaze.reset.private_checkpoints import Checkpoints, digest


def locator_summary(items, predictions):
    by_id = {row["item_id"]: row for row in predictions}
    rows = []
    for item in items:
        row = dict(by_id[item["item_id"]])
        row["r_count"] = item["r_count"]
        if item["operation"] in {"revoke", "revise"}:
            row["focus_pair"] = [item["positions"]["setting_message_index"],
                                 item["positions"]["update_message_index"]]
        rows.append(row)
    return summarize(rows)


def shared_noninterference_identity(provenance, items, reference):
    """Match the standalone noninterference manifest when sharing the model."""
    return {**provenance, "stage": "dev3_noninterference",
            "input_sha256": behavior.input_digest(items, "noninterference"),
            "files": {**provenance["files"], "reference": file_hash(reference)}}


def execute(args, items, noninterference_items=None):
    if (os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1"
            or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0)):
        raise RuntimeError("execute requires an authorized isolated GPU session and offline model loading")
    os.umask(0o077)
    paths = {name: getattr(args, name) for name in ("original", "manifest", "release")}
    provenance = identity(items, args.family, args.model, args.revision, args.gpu, paths,
                          immutable_cache=getattr(args, "immutable_model_cache", None))
    provenance.update(stage="dev3_locator", input_sha256=digest(items))
    noninterference_identity = None
    if noninterference_items is not None:
        noninterference_identity = shared_noninterference_identity(provenance, noninterference_items, args.reference)
    detector_keys, locator_keys = stage_keys(items)
    with Checkpoints(args.run / "detector", {**provenance, "part": "detector"}, detector_keys) as detector:
        with Checkpoints(args.run / "locator", {**provenance, "part": "locator"}, locator_keys) as locator:
            frozen = locator.report()
            if frozen is not None and (len(detector.load()) != len(detector_keys)
                                       or len(locator.load()) != len(locator_keys)):
                raise ValueError("frozen locator has missing checkpoints")
            need_locator = frozen is None
            if not need_locator:
                predictions = {row["item_id"]: row for row in frozen}
                behavior_identity = {**provenance, "part": "behavior",
                                     "input_sha256": behavior.input_digest(items, "selected", predictions)}
                with Checkpoints(args.run / "behavior", behavior_identity, behavior.keys(items, "selected")) as store:
                    if len(store.load()) == len(store.keys):
                        report = behavior.run(items, "selected", store, lambda: None, predictions=predictions)
                        if noninterference_items is None:
                            return {"locator": locator_summary(items, frozen), "behavior": report}
                        with Checkpoints(args.noninterference_run, noninterference_identity,
                                         behavior.keys(noninterference_items, "noninterference")) as other:
                            if len(other.load()) == len(other.keys):
                                other_report = behavior.run(noninterference_items, "noninterference", other,
                                                            lambda: None)
                                return {"locator": locator_summary(items, frozen), "behavior": report,
                                        "noninterference": other_report}
            import pynvml
            import torch

            from scripts.reset_active_rejudge import ExternalUseGuard
            from scripts.reset_fresh_generate_stage import MemoryGuard
            from scripts.reset_list_selected_backend import SelectedBackend
            from scripts.reset_noninterference_backend import NoninterferenceBackend
            from scripts.reset_p7_eight_main import memory_fraction
            from scripts.reset_p11_a_dev import ensure_gpu_headroom
            from scripts.reset_p13_hf_logits import HFNextLogits

            guard, sharing = MemoryGuard(args.gpu), ExternalUseGuard(args.gpu, pynvml)
            if not sharing.safe():
                raise RuntimeError("another process is using this GPU")
            torch.cuda.set_per_process_memory_fraction(memory_fraction(args.gpu), 0)
            guard.thread.start()
            sharing.thread.start()
            backend = None
            try:
                ensure_gpu_headroom(args.gpu)
                backend = SelectedBackend(args.model, model_family=args.family)
                if need_locator:
                    reader = HFNextLogits(backend.model, torch)

                    class CheckedReader:
                        def read_next_logits(self, requests):
                            ensure_gpu_headroom(args.gpu)
                            return reader.read_next_logits(requests)

                    frozen = predict_all(items, backend.tokenizer, CheckedReader(), detector, locator)
                predictions = {row["item_id"]: row for row in frozen}
                behavior_identity = {**provenance, "part": "behavior",
                                     "input_sha256": behavior.input_digest(items, "selected", predictions)}
                with Checkpoints(args.run / "behavior", behavior_identity, behavior.keys(items, "selected")) as store:
                    report = behavior.run(items, "selected", store, lambda: backend, predictions=predictions,
                                          check=lambda: ensure_gpu_headroom(args.gpu), close_backend=False)
                result = {"locator": locator_summary(items, frozen), "behavior": report}
                if noninterference_items is not None:
                    given = NoninterferenceBackend.sharing_selected_model(backend)
                    with Checkpoints(args.noninterference_run, noninterference_identity,
                                     behavior.keys(noninterference_items, "noninterference")) as other:
                        result["noninterference"] = behavior.run(
                            noninterference_items, "noninterference", other, lambda: given,
                            check=lambda: ensure_gpu_headroom(args.gpu), close_backend=False,
                        )
                return result
            finally:
                if backend is not None and hasattr(backend, "model"):
                    backend.close()
                guard.stop.set()
                sharing.done.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "manifest", "release", "model", "run"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--family", choices=("qwen", "mistral"), required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--immutable-model-cache", type=Path)
    parser.add_argument("--reference", type=Path, help="also run noninterference with the same loaded model")
    parser.add_argument("--noninterference-run", type=Path, help="checkpoint directory for the shared-model run")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+", args.gpu) or not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("invalid GPU or revision")
    missing = [name for name in ("original", "manifest", "release") if not getattr(args, name).is_file()]
    if missing:
        if args.execute:
            raise ValueError(f"missing input files: {', '.join(missing)}")
        print(json.dumps({"stage": "locator_plan", "missing": missing, "loads_model": False}))
        return
    _, _, items = load_release(args.original, args.manifest, args.release)
    noninterference_items = None
    if args.reference is not None:
        noninterference_items = load_inputs(args.original, args.manifest, args.release, args.reference)
        if args.noninterference_run is None:
            args.noninterference_run = args.run / "noninterference"
    if not args.execute:
        plan = behavior.keys(items, "selected")
        print(json.dumps({"stage": "locator_plan", "items": len(items), "conditions": len(plan),
                          "noninterference_conditions": (len(noninterference_items) * len(behavior.GIVEN)
                                                         if noninterference_items is not None else 0),
                          "loads_model": False}))
        return
    print(json.dumps(execute(args, items, noninterference_items), sort_keys=True))


if __name__ == "__main__":
    main()
