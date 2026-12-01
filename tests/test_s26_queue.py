from __future__ import annotations

from scripts.s26_queue import finished, load_state, save


def test_finished_accepts_done_or_dead(tmp_path):
    item = {"done": str(tmp_path / "done"), "dead": str(tmp_path / "dead")}
    assert not finished(item)
    (tmp_path / "done").touch()
    assert finished(item)


def test_save_and_load_state_are_atomic_and_round_trip(tmp_path):
    path = tmp_path / "state.json"
    save(path, {"job": 2})
    assert load_state(path) == {"job": 2}
    assert not path.with_name("state.json.tmp").exists()
