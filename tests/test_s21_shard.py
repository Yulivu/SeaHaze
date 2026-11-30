from __future__ import annotations

import multiprocessing

from scripts import s21_shard


def _worker(out_dir, worker_id, segments):
    def produce(segment, attempt):
        return [
            {
                "segment": segment,
                "item": item,
                "condition": condition,
                "attempt_id": attempt,
            }
            for condition in ("none", "method")
            for item in range(2)
        ]

    s21_shard.run_worker(
        worker_id=worker_id,
        segments=segments,
        out_dir=out_dir,
        worker_func=produce,
        key_fields=("segment", "item", "condition"),
    )


def _expected(segment):
    return [
        (segment, item, condition)
        for condition in ("none", "method")
        for item in range(2)
    ]


def test_three_processes_claim_segments_without_duplicates(tmp_path):
    segments = [f"seg-{index}" for index in range(12)]
    processes = [
        multiprocessing.Process(target=_worker, args=(tmp_path, index, segments))
        for index in range(3)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
        assert process.exitcode == 0

    result = s21_shard.merge_worker_outputs(
        out_dir=tmp_path,
        segments=segments,
        expected_keys=_expected,
        key_fields=("segment", "item", "condition"),
        destination=tmp_path / "merged.jsonl",
    )

    assert result["complete"]
    assert result["duplicate_rows"] == 0
    assert result["missing_rows"] == 0


def test_dead_claim_is_released_and_segment_can_resume(tmp_path):
    claim_dir = tmp_path / "claims"
    claim_dir.mkdir()
    claim = claim_dir / "seg-1.claim"
    claim.write_text("99999999", encoding="utf-8")
    old = 1
    import os

    os.utime(claim, (old, old))

    assert s21_shard.release_dead_claims(claim_dir, set()) == 1
    assert not claim.exists()

    _worker(tmp_path, 0, ["seg-1"])
    result = s21_shard.merge_worker_outputs(
        out_dir=tmp_path,
        segments=["seg-1"],
        expected_keys=_expected,
        key_fields=("segment", "item", "condition"),
        destination=tmp_path / "merged.jsonl",
    )
    assert result["complete"]


def test_stop_file_prevents_claiming_new_segments(tmp_path):
    (tmp_path / "STOP").write_text("stop\n", encoding="utf-8")

    completed = s21_shard.run_worker(
        worker_id=0,
        segments=["seg-1"],
        out_dir=tmp_path,
        worker_func=lambda segment, attempt: [],
        key_fields=("segment",),
    )

    assert completed == 0
    assert not (tmp_path / "claims" / "seg-1.claim").exists()


def test_each_completed_segment_gets_a_unique_attempt_id(tmp_path):
    attempts = []

    def produce(segment, attempt):
        attempts.append(attempt)
        return [{"segment": segment, "attempt_id": attempt}]

    completed = s21_shard.run_worker(
        worker_id=0,
        segments=["seg-1", "seg-2"],
        out_dir=tmp_path,
        worker_func=produce,
        key_fields=("segment",),
    )

    assert completed == 2
    assert len(attempts) == 2
    assert attempts[0] != attempts[1]
