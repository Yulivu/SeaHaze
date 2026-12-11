import json

from scripts.reset_fresh_pippa_ids import eligible, scan


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return "rendered"

    def __call__(self, text, **kwargs):
        return {"input_ids": range(3000)}


def record():
    return {"bot_name": "Example", "conversation": [
        {"is_human": i % 2 == 0, "message": "A" * (30 if i % 2 == 0 else 100)}
        for i in range(30)
    ]}


def test_static_and_rendered_eligibility():
    a = record()
    assert eligible(a, FakeTokenizer())
    a["categories"] = "nsfw"
    assert not eligible(a, FakeTokenizer())
    assert not eligible({"conversation": []}, FakeTokenizer())


def test_scan_generates_only_source_index_ids(tmp_path):
    path = tmp_path / "pippa_deduped.jsonl"
    path.write_text(json.dumps(record()) + "\n" + json.dumps({}) + "\n", encoding="utf-8")
    ids, count, digest = scan(path, FakeTokenizer())
    assert ids == ["pippa|000000"]
    assert count == 2 and len(digest) == 64
