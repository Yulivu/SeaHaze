from scripts.reset_pair_coordinator import stage


def test_pair_stage_requires_both_shards_and_fails_closed(tmp_path):
    for gpu in (0, 1):
        (tmp_path / f"pair_worker_gpu{gpu}").mkdir()
    assert stage(tmp_path) == "waiting"
    (tmp_path / "pair_worker_gpu0/pair_complete.json").touch()
    assert stage(tmp_path) == "waiting"
    (tmp_path / "pair_worker_gpu1/pair_complete.json").touch()
    assert stage(tmp_path) == "complete"
    (tmp_path / "pair_worker_gpu0/pair_failed.json").touch()
    assert stage(tmp_path) == "failed"
