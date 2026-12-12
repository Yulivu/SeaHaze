from collections import Counter
import hashlib
import json

import pytest

from scripts.reset_core3_pilot_plan import create, make_plan
from seahaze.reset.design import P7_ALLOWED_OPERATIONS


@pytest.mark.parametrize("split,count", [("demo", 32), ("core3", 179)])
def test_plan_is_balanced_reproducible_and_limits_source_histories(split, count):
    pool = [f"pippa|{index:06d}" for index in range(count)]
    rows = make_plan(pool, split=split, seed="test-seed")
    assert rows == make_plan(list(reversed(pool)), split=split, seed="test-seed")
    assert len(rows) == 60 and len({row["event_seed"] for row in rows}) == 60
    assert Counter(row["r_count"] for row in rows) == {1: 36, 4: 15, 8: 9}
    assert max(Counter(row["source_id"] for row in rows).values()) <= 2
    counts = Counter((row["reset_type"], row["operation"]) for row in rows)
    assert set(counts) == {(kind, op) for kind, ops in P7_ALLOWED_OPERATIONS.items() for op in ops}
    assert min(counts.values()) >= 2


def test_rejects_insufficient_and_duplicate_sources_and_unknown_split():
    with pytest.raises(ValueError):
        make_plan(["x"] * 32, split="demo", seed="seed")
    with pytest.raises(ValueError):
        make_plan([str(i) for i in range(29)], split="demo", seed="seed")
    with pytest.raises(ValueError):
        make_plan([str(i) for i in range(30)], split="sealed", seed="seed")


def test_manifest_verified_plan_never_opens_sealed_ids(tmp_path):
    source = tmp_path / "pippa_deduped.jsonl"
    record = {"bot_name": "A", "conversation": [{"is_human": True, "message": "Hi."},
              {"is_human": False, "message": "Hello."}]}
    source.write_text("".join(json.dumps(record) + "\n" for _ in range(61)))
    ids = tmp_path / "ids"
    ids.mkdir()
    ready = {"provenance": {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                            "source_rows": 61}, "counts": {}, "split_digests": {}}
    for name, indices in (("dev3", range(1)), ("demo", range(1, 31)), ("core3", range(31, 61))):
        path = ids / f"{name}.jsonl"
        path.write_text("".join(json.dumps(f"pippa|{i:06d}") + "\n" for i in indices))
        ready["counts"][name] = len(indices)
        ready["split_digests"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (ids / "READY.json").write_text(json.dumps(ready))
    out = tmp_path / "pilot"
    summary = create(source=source, ids=ids, out=out, split="demo", seed="seed", commit="a" * 40)
    plan = json.loads((out / "plan_private.json").read_bytes())
    assert summary["stage"] == "pilot_plan_only" and summary["distinct_sources"] == 30
    assert len(plan["assignments"]) == 60 and not (ids / "sealed.jsonl").exists()
    with pytest.raises(FileExistsError):
        create(source=source, ids=ids, out=out, split="demo", seed="seed", commit="a" * 40)
