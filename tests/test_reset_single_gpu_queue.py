import pytest

from scripts.reset_single_gpu_queue import STAGES, run


def test_order_and_push_after_each_stage(tmp_path):
    (tmp_path / "APPROVE_CORE3").write_text("ok")
    (tmp_path / "APPROVE_SEALED").write_text("ok")
    seen = []
    order = run(github_push=lambda: True, hf_push=lambda: True,
                runner=lambda stage: seen.append(("run", stage)),
                pusher=lambda stage: seen.append(("push", stage)),
                approval_root=tmp_path, state_root=tmp_path / "state")
    assert order == list(STAGES)
    assert [x[1] for x in seen] == [s for stage in STAGES for s in (stage, stage)]


def test_missing_approval_stops_before_core3(tmp_path):
    with pytest.raises(RuntimeError, match="APPROVE_CORE3"):
        run(github_push=lambda: True, hf_push=lambda: True,
            runner=lambda stage: None, pusher=lambda stage: None,
            approval_root=tmp_path, state_root=tmp_path / "state")


def test_hf_probe_uploads_bytes():
    class API:
        calls = []

        def upload_file(self, **kwargs):
            self.calls.append(kwargs)

    api = API()
    from scripts.reset_single_gpu_queue import hf_upload_probe
    assert hf_upload_probe(api, "org/repo") is True
    assert api.calls and api.calls[0]["path_or_fileobj"] == b"probe\n"


def test_preflight_fails_fast(tmp_path):
    with pytest.raises(RuntimeError, match="GitHub"):
        run(github_push=lambda: False, hf_push=lambda: True,
            runner=lambda stage: None, pusher=lambda stage: None, state_root=tmp_path)
    with pytest.raises(RuntimeError, match="HF"):
        run(github_push=lambda: True, hf_push=lambda: False,
            runner=lambda stage: None, pusher=lambda stage: None, state_root=tmp_path)


def test_resume_after_approval_does_not_repeat_completed_stages(tmp_path):
    seen = []
    args = dict(github_push=lambda: True, hf_push=lambda: True,
                runner=lambda stage: seen.append(("run", stage)),
                pusher=lambda stage: seen.append(("push", stage)),
                approval_root=tmp_path, state_root=tmp_path / "state")
    with pytest.raises(RuntimeError, match="APPROVE_CORE3"):
        run(**args)
    (tmp_path / "APPROVE_CORE3").write_text("ok")
    with pytest.raises(RuntimeError, match="APPROVE_SEALED"):
        run(**args)
    (tmp_path / "APPROVE_SEALED").write_text("ok")
    run(**args)
    run(**args)
    assert [stage for action, stage in seen if action == "run"] == list(STAGES)
    assert [stage for action, stage in seen if action == "push"] == list(STAGES)


def test_failed_push_retries_only_push_and_interrupted_runner_stops(tmp_path):
    seen = []
    def fail(_):
        raise RuntimeError("push failed")
    args = dict(stages=["a"], github_push=lambda: True, hf_push=lambda: True,
                runner=lambda s: seen.append(s), state_root=tmp_path / "one")
    with pytest.raises(RuntimeError, match="push failed"):
        run(**args, pusher=fail)
    run(**args, pusher=lambda s: None)
    assert seen == ["a"]
    args["state_root"] = tmp_path / "two"
    args["runner"] = fail
    with pytest.raises(RuntimeError, match="push failed"):
        run(**args, pusher=lambda s: None)
    with pytest.raises(RuntimeError, match="reconcile"):
        run(**args, pusher=lambda s: None)
