import json

from scripts.reset_mistral_p4 import CONDITIONS
from scripts.reset_mistral_p4_judge import load_rows, make_jobs, prepare


class Tokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(token) for token in ids)


def _write_rows(out, items, skipped_v4=False):
    (out / "items_private.json").write_text(json.dumps({"items": items}))
    import hashlib
    digest = hashlib.sha256((out / "items_private.json").read_bytes()).hexdigest()
    (out / "manifest_private.json").write_text(json.dumps({"items_digest": digest, "commit": "a" * 40}))
    for gpu in (0, 1):
        directory = out / f"gpu{gpu}" / "rows_private"
        directory.mkdir(parents=True)
        for index in range(gpu, len(items), 2):
            for number, condition in enumerate(CONDITIONS):
                row = {"item_id": items[index]["item_id"], "condition": condition,
                       "items_digest": digest, "code_commit": "a" * 40,
                       "model_revision": "revision"}
                if skipped_v4 and condition == "v4-given":
                    row.update(skipped=True, reason="hook unsupported")
                else:
                    row.update(output_token_ids_private=[65] * 65, reply_private="A" * 65)
                (directory / f"{index:06d}.{number:02d}.0000.json").write_text(json.dumps(row))
    return digest


def test_jobs_cover_four_conditions_and_two_views(tmp_path):
    items = [{"item_id": str(i), "base_id": "b", "reset_type": "T1", "operation": "revoke",
              "truth_events": [], "messages": [{"role": "user", "content": "q"}]} for i in range(3)]
    digest = _write_rows(tmp_path, items)
    manifest = {"items_digest": digest, "commit": "a" * 40}
    rows = load_rows(tmp_path, items, manifest, "revision")
    jobs = make_jobs(items, rows, Tokenizer())
    assert len(jobs) == 3 * len(CONDITIONS) * 2
    assert [(j["condition"], j["view"]) for j in jobs[:8]] == [
        (c, v) for c in CONDITIONS for v in ("full_256", "prefix_64")]


def test_skipped_v4_is_not_sent_to_judges(tmp_path):
    items = [{"item_id": str(i), "base_id": "b", "reset_type": "T1", "operation": "revise",
              "truth_events": [], "messages": [{"role": "user", "content": "q"}]} for i in range(2)]
    digest = _write_rows(tmp_path, items, skipped_v4=True)
    manifest = {"items_digest": digest, "commit": "a" * 40}
    rows = load_rows(tmp_path, items, manifest, "revision")
    jobs = make_jobs(items, rows, Tokenizer())
    assert len(jobs) == 2 * (len(CONDITIONS) - 1) * 2
    assert all(job["condition"] != "v4-given" for job in jobs)


def test_prepare_requires_173_items(tmp_path, monkeypatch):
    out, judge = tmp_path / "out", tmp_path / "judge"
    out.mkdir()
    items = [{"item_id": str(i)} for i in range(172)]
    _write_rows(out, items)
    import pytest
    with pytest.raises(ValueError, match="item count"):
        prepare(out, judge, tmp_path / "model")
