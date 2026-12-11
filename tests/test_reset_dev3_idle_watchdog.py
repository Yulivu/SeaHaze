from scripts.reset_dev3_idle_watchdog import fallback_allowed


def test_fallback_yields_to_pending_gemma_and_all_later_formal_phases(tmp_path):
    requests, votes = tmp_path / "retry" / "requests", tmp_path / "retry" / "votes"
    requests.mkdir(parents=True)
    votes.mkdir()
    assert fallback_allowed(tmp_path, {"stage": "event_retry"}, 1)
    assert not fallback_allowed(tmp_path, {"stage": "event_retry"}, 0)
    (requests / "one.json").touch()
    assert not fallback_allowed(tmp_path, {"stage": "event_retry"}, 1)
    (votes / "one.json").touch()
    assert fallback_allowed(tmp_path, {"stage": "event_retry"}, 1)
    for stage in ("none_latest", "given_eight", "dual_relevance", "hf_detector", "preparing"):
        assert not fallback_allowed(tmp_path, {"stage": stage}, 1)
    assert fallback_allowed(tmp_path, {"stage": "failed"}, 0)
