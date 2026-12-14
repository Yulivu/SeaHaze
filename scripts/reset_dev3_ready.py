"""Single entry point for the four local dev3 stages and serial execution."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def command(module, pairs, *, execute):
    args = [sys.executable, "-m", module]
    for name, value in pairs:
        if value is not None:
            args.extend((f"--{name}", str(value)))
    if execute:
        args.append("--execute")
    return args


def invoke(args, *, execute, gpu):
    env = os.environ.copy()
    if execute:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    result = subprocess.run(args, env=env, text=True, capture_output=True, start_new_session=execute)
    if result.returncode:
        raise RuntimeError(f"{args[2]} failed: {result.stderr.strip()}")
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"{args[2]} produced no status")
    return json.loads(lines[-1])


def run(stage, config, root, *, execute, family=None, with_noninterference=False):
    if family is not None and (stage not in {"selfcheck", "locate", "noninterference"}
                               or family not in ({"gemma", "qwen"} if stage == "selfcheck"
                                                 else {"qwen", "mistral"})):
        raise ValueError("family is not supported for this stage")
    if with_noninterference and stage != "locate":
        raise ValueError("with_noninterference is only supported for locate")
    models, gpu = config["models"], str(config["gpu"])
    seed = config.get("seed", 20261212)
    release = root / "reissue" / "dev3-reissued-v1.json"
    fixture = config.get("selfcheck_fixture")

    def original():
        return [("original", config["original"]), ("manifest", config["manifest"])]

    def call(module, pairs):
        if config.get("immutable_model_cache") and module != "scripts.reset_dev3_qwen_first":
            pairs = pairs + [("immutable-model-cache", config["immutable_model_cache"])]
        return invoke(command(module, pairs, execute=execute), execute=execute, gpu=gpu)

    def selfcheck_pairs(family):
        pairs = [("family", family), ("model", models[family]["path"]),
                 ("revision", models[family]["revision"]), ("gpu", gpu),
                 ("run", root / "selfcheck" / family), ("seed", seed), ("selfcheck-fixture", fixture)]
        thresholds = config.get("thresholds")
        if thresholds and (execute or Path(thresholds).is_file()):
            pairs.append(("thresholds-file", thresholds))
        return pairs

    def selfcheck():
        families = (family,) if family else ("gemma", "qwen")
        reports = {name: call("scripts.reset_list_judge_selfcheck", selfcheck_pairs(name)) for name in families}
        if execute and family is None:
            reports["joint"] = joint_selfcheck(root, fixture)
        return reports

    def reissue_common():
        return original() + [("events", config["events"]), ("thresholds", config["thresholds"]),
                           ("selfcheck-fixture", fixture),
                           ("qwen-model", models["qwen"]["path"]),
                           ("gemma-model", models["gemma"]["path"]),
                           ("qwen-revision", models["qwen"]["revision"]),
                           ("gemma-revision", models["gemma"]["revision"]),
                           ("qwen-selfcheck", root / "selfcheck" / "qwen"),
                           ("gemma-selfcheck", root / "selfcheck" / "gemma"),
                           ("run", root / "reissue"), ("seed", seed), ("gpu", gpu)]

    def reissue(*, skip_first_qwen=False):
        common = reissue_common()
        if not execute:
            return call("scripts.reset_dev3_reissue_run", common + [("family", "qwen")])
        rounds = []
        for attempt in range(10):
            for family in ("qwen", "gemma"):
                if attempt == 0 and family == "qwen" and skip_first_qwen:
                    continue
                report = call("scripts.reset_dev3_reissue_run",
                              common + [("family", family), ("attempt", attempt)])
            rounds.append(report)
            if set(report["statuses"]) - {"accepted", "rejected"}:
                raise RuntimeError("reissue round incomplete; inspect its checkpoints before resuming")
            if not report["statuses"].get("rejected", 0):
                published = call("scripts.reset_dev3_reissue_run", common + [
                    ("family", "publish"), ("mistral-model", models["mistral"]["path"]),
                ])
                return {"rounds": rounds, "publish": published}
        raise RuntimeError("reissue attempts exhausted; inspect the saved attempts")

    def locate(*, include_noninterference=False):
        reports = {}
        for name in ((family,) if family else ("qwen", "mistral")):
            pairs = original() + [("release", release), ("family", name), ("model", models[name]["path"]),
                                ("revision", models[name]["revision"]), ("gpu", gpu),
                                ("run", root / "locate" / name)]
            if include_noninterference:
                pairs += [("reference", config["reference"]),
                          ("noninterference-run", root / "noninterference" / name)]
            reports[name] = call("scripts.reset_dev3_locator_run", pairs)
        return reports

    def noninterference():
        reports = {}
        for name in ((family,) if family else ("qwen", "mistral")):
            pairs = original() + [("release", release), ("reference", config["reference"]), ("family", name),
                                ("model", models[name]["path"]), ("revision", models[name]["revision"]),
                                ("gpu", gpu), ("run", root / "noninterference" / name)]
            reports[name] = call("scripts.reset_dev3_noninterference_run", pairs)
        return reports

    if stage == "selfcheck":
        return selfcheck()
    if stage == "reissue44":
        return reissue()
    if stage == "locate":
        return locate(include_noninterference=with_noninterference)
    if stage == "noninterference":
        return noninterference()
    if execute:
        gemma = call("scripts.reset_list_judge_selfcheck", selfcheck_pairs("gemma"))
        cache_pairs = [("immutable-model-cache", config["immutable_model_cache"])] if config.get(
            "immutable_model_cache") else []
        selfcheck_args = command("scripts.reset_list_judge_selfcheck", selfcheck_pairs("qwen") + cache_pairs,
                                 execute=True)[3:]
        reissue_args = command("scripts.reset_dev3_reissue_run", reissue_common() + cache_pairs + [
            ("family", "qwen"), ("attempt", 0),
        ], execute=True)[3:]
        first = call("scripts.reset_dev3_qwen_first", [("selfcheck-args", json.dumps(selfcheck_args)),
                                                        ("reissue-args", json.dumps(reissue_args))])
        return {"gemma_selfcheck": gemma, "qwen_first": first, "joint_selfcheck": joint_selfcheck(root, fixture),
                "reissue44": reissue(skip_first_qwen=True),
                "locate_and_noninterference": locate(include_noninterference=True)}
    return {"selfcheck": selfcheck(), "reissue44": reissue(), "locate_and_noninterference": locate(
        include_noninterference=True)}


def joint_selfcheck(root, fixture):
    from scripts.reset_list_judge_selfcheck import joint_from_checkpoints

    return joint_from_checkpoints({family: root / "selfcheck" / family for family in ("gemma", "qwen")}, Path(fixture))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("selfcheck", "reissue44", "locate", "noninterference", "all"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="resume verified stage checkpoints")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--family", choices=("gemma", "qwen", "mistral"),
                        help="run one model for selfcheck, locate, or noninterference")
    parser.add_argument("--with-noninterference", action="store_true",
                        help="with locate, share each loaded behavior model with noninterference")
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    if args.execute and args.run.exists() and not args.resume:
        parser.error("existing run: inspect its checkpoints, then pass --resume")
    print(json.dumps(run(args.stage, config, args.run, execute=args.execute, family=args.family,
                         with_noninterference=args.with_noninterference), sort_keys=True))


if __name__ == "__main__":
    main()
