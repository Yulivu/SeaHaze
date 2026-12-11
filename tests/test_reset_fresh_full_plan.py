from collections import Counter

import pytest

from scripts.reset_fresh_full_plan import plan
from seahaze.reset.fresh_batch import prepare_fresh_batch


def test_full_plan_balanced_and_explicitly_reuses_sources():
    pool = [f"pippa|{i:06d}" for i in range(169)]
    rows = plan(pool, count=500, seed="test", forbidden_seeds=set())
    assert len(rows) == 500 and len({r["source_id"] for r in rows}) == 169
    assert len({r["event_seed"] for r in rows}) == 500
    assert {r["pilot_index"] for r in rows} == set(range(60, 560))
    cells = Counter((r["reset_type"], r["operation"]) for r in rows)
    assert len(cells) == 27 and set(cells.values()) == {18, 19}
    assert Counter(r["r_count"] for r in rows) == {1: 300, 4: 125, 8: 75}
    with pytest.raises(ValueError, match="collision"):
        plan(pool, count=500, seed="test", forbidden_seeds={rows[0]["event_seed"]})


def test_source_reuse_requires_explicit_opt_in():
    import json
    from pathlib import Path

    table = json.loads((Path(__file__).resolve().parents[1] / "data/reset/phrase_table_draft_v1.json").read_text())
    rows = [{"source_id": "source", "reset_type": "T3", "operation": "keep", "r_count": 1,
             "event_seed": seed, "pilot_index": index} for seed, index in ((1, 60), (2, 61))]
    with pytest.raises(ValueError, match="identity"):
        prepare_fresh_batch(rows, phrase_table=table)
    candidates, rejected = prepare_fresh_batch(rows, phrase_table=table, index_limit=None, allow_source_reuse=True)
    assert len(candidates) + len(rejected) == 2
