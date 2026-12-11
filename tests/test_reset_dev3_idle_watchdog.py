import json
from types import SimpleNamespace

from scripts import reset_dev3_idle_watchdog as watchdog


def test_fallback_yields_to_pending_gemma_and_all_later_formal_phases(tmp_path):
    requests, votes = tmp_path / "retry" / "requests", tmp_path / "retry" / "votes"
    requests.mkdir(parents=True)
    votes.mkdir()
    assert watchdog.fallback_allowed(tmp_path, {"stage": "event_retry"}, 1)
    assert watchdog.fallback_allowed(tmp_path, {"stage": "event_retry"}, 0)
    (requests / "one.json").touch()
    assert not watchdog.fallback_allowed(tmp_path, {"stage": "event_retry"}, 1)
    (votes / "one.json").touch()
    assert watchdog.fallback_allowed(tmp_path, {"stage": "event_retry"}, 1)
    for stage in ("none_latest", "given_eight", "dual_relevance", "hf_detector"):
        assert watchdog.fallback_allowed(tmp_path, {"stage": stage}, 1)
    assert not watchdog.fallback_allowed(tmp_path, {"stage": "preparing"}, 1)
    assert watchdog.fallback_allowed(tmp_path, {"stage": "failed"}, 0)


def test_watchdog_waits_three_minutes_and_stops_for_real_work(tmp_path, monkeypatch):
    requests, votes = tmp_path / "retry" / "requests", tmp_path / "retry" / "votes"
    requests.mkdir(parents=True)
    votes.mkdir()
    (tmp_path / "result_status.json").write_text(json.dumps({"stage": "event_retry"}))
    clock = [0]
    launched, stopped = [], []

    class Process:
        pid = 42

        def poll(self):
            return None

    def sleep(seconds):
        clock[0] += seconds
        if clock[0] == 184:
            (requests / "pending.json").touch()

    monkeypatch.setattr(watchdog.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(watchdog.time, "sleep", sleep)
    monkeypatch.setattr(watchdog, "gpu_utilization", lambda: {0: 100, 1: 0})
    monkeypatch.setattr(watchdog, "launch", lambda *a, **k: (launched.append(clock[0]) or Process()))
    monkeypatch.setattr(watchdog, "stop", lambda process: stopped.append(clock[0]) if process else None)
    watchdog.run(SimpleNamespace(root=tmp_path, seconds=188))
    assert launched == [180]
    assert stopped == [184]
