import pytest

from scripts.reset_core3_pilot_coordinator import selected_entries


def test_only_our_selected_workers_and_fallback_are_retired(tmp_path):
    root = tmp_path / "run"
    def entry(pid, module, args):
        return ({"pid": pid, "start": pid + 100, "module": module}, ["python", "-m", module, *args])
    worker = entry(10, "scripts.reset_pair_selected_worker",
                   ["--root", str(root), "--out", str(root / "pair_selected"), "--gpu", "0"])
    load = entry(11, "scripts.reset_gpu_bounded_load",
                 ["--handoff-file", str(root / "selected_worker_gpu0/later.handoff")])
    other = entry(12, "scripts.reset_gpu_bounded_load", ["--handoff-file", "/other/load"])
    workers, loads = selected_entries([worker, worker, load, other], root)
    assert [x["pid"] for x in workers] == [10] and [x["pid"] for x in loads] == [11]
    formal = entry(13, "scripts.reset_pair_selected_generate", ["--out", str(root / "pair_selected")])
    with pytest.raises(RuntimeError, match="formal"):
        selected_entries([formal], root)
    judge = entry(14, "scripts.reset_active_rejudge", ["--out", str(root / "selected_judge")])
    with pytest.raises(RuntimeError, match="formal"):
        selected_entries([judge], root)
