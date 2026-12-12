from pathlib import Path

from scripts.reset_core3_batch import CONDITIONS, degeneration, run


def test_conditions_and_mistral_span():
    assert "v-steer-given-action" in CONDITIONS and "v-steer-given-whole" not in CONDITIONS


def test_degeneration_flags():
    assert degeneration("")["empty"] is True
    assert degeneration("BzzzzzzzzBzzzzzzzzBzzzzzzzz")["repeat"] is True
    assert degeneration("normal reply")["bad"] is False


def test_run_checkpoints_and_summary(tmp_path):
    items = [{"item_id": "a"}, {"item_id": "b"}]
    seen = []

    def backend(item, condition):
        seen.append((item["item_id"], condition))
        return ""

    summary = run(items, out=tmp_path, backend=backend, model="qwen",
                  conditions=("none",), checkpoint=lambda item: item["item_id"] == "a")
    assert seen == [("a", "none")]
    assert summary["qwen:none"]["empty"] == 1
    assert len(list(Path(tmp_path).glob("*.json"))) == 1
