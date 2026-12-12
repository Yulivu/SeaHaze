import pytest

from scripts.reset_single_gpu_queue import STAGES, run


def test_order_and_push_after_each_stage():
    seen = []
    order = run(github_push=lambda: True, hf_push=lambda: True,
                runner=lambda stage: seen.append(("run", stage)),
                pusher=lambda stage: seen.append(("push", stage)))
    assert order == list(STAGES)
    assert [x[1] for x in seen] == [s for stage in STAGES for s in (stage, stage)]


def test_preflight_fails_fast():
    with pytest.raises(RuntimeError, match="GitHub"):
        run(github_push=lambda: False, hf_push=lambda: True,
            runner=lambda stage: None, pusher=lambda stage: None)
    with pytest.raises(RuntimeError, match="HF"):
        run(github_push=lambda: True, hf_push=lambda: False,
            runner=lambda stage: None, pusher=lambda stage: None)
