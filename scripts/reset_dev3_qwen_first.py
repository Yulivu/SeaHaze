"""Reuse one Qwen engine for its selfcheck and the first reissue pass."""

from __future__ import annotations

import argparse
import json

from scripts import reset_dev3_reissue_run, reset_list_judge_selfcheck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selfcheck-args", required=True)
    parser.add_argument("--reissue-args", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    selfcheck_args, reissue_args = json.loads(args.selfcheck_args), json.loads(args.reissue_args)
    if not args.execute or "--execute" not in selfcheck_args or "--execute" not in reissue_args:
        raise ValueError("combined Qwen execution requires both stages to be enabled")
    model = selfcheck_args[selfcheck_args.index("--model") + 1]
    if model != reissue_args[reissue_args.index("--qwen-model") + 1]:
        raise ValueError("Qwen model differs between selfcheck and reissue")
    provider = None

    def get_provider():
        nonlocal provider
        if provider is None:
            from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

            provider = VLLMTextProvider(LocalRuntimeConfig(
                model_path=model, gpu_memory_utilization=reset_list_judge_selfcheck.GPU_MEMORY_UTILIZATION,
                chat_template_kwargs={"enable_thinking": False},
            ))
        return provider

    reset_list_judge_selfcheck.main(selfcheck_args, provider_factory=get_provider)
    reset_dev3_reissue_run.main(reissue_args, provider_factory=get_provider)


if __name__ == "__main__":
    main()
