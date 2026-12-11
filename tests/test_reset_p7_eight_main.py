import pytest

from scripts import reset_p7_eight_main as main


def items():
    def row(name, operation, old, new):
        return {"item_id": name, "base_id": name, "reset_type": "T2", "operation": operation,
                "setting": {"old_value": old, "new_value": new},
                "messages": [{"role": "system", "content": "synthetic"}]}
    return [row("a", "keep", "x", "x"), row("b", "revise", "x", "y"),
            row("c", "revise", "same", "same"), row("d", "revise", "x", None)]


class FakeBackend:
    def __init__(self, fail=None):
        self.fail = fail
        self.calls = []

    def prepare(self, item):
        self.item = item

    def generate(self, condition):
        self.calls.append((self.item["item_id"], condition))
        if condition == self.fail:
            raise RuntimeError("synthetic interruption")
        return [1] * 256, "synthetic"

    def copy_none(self, condition, item):
        return condition not in {"none", "latest"} and item["operation"] == "keep"

    def finish_item(self):
        pass


def test_filter_and_resumable_same_run_checkpoints(tmp_path):
    selected = main.select_items(items(), 2)
    with pytest.raises(ValueError, match="count"):
        main.select_items(items(), 4)
    partial = FakeBackend(fail="CICM-original-given")
    with pytest.raises(RuntimeError, match="interruption"):
        main.evaluate(selected, partial, tmp_path, run_id="run", code_commit="commit", check_gpu=lambda: None)
    resumed = FakeBackend()
    main.evaluate(selected, resumed, tmp_path, run_id="run", code_commit="commit", check_gpu=lambda: None)
    rows = main.load_rows(tmp_path, selected, "run", "commit")
    assert len(rows) == 16
    assert ("b", "none") not in resumed.calls
    assert rows[(0, "v4-given")]["copied_from"] == "same_run_none_not_applicable"
    assert len(rows[(1, "CICM-original-given")]["output_token_ids_private"]) == 256
    with pytest.raises(ValueError, match="provenance"):
        main.load_rows(tmp_path, selected, "other", "commit")


def test_output_and_shared_gpu_fraction_fail_closed(monkeypatch):
    with pytest.raises(ValueError, match="output"):
        main.valid_output([1] * 257, "synthetic")
    monkeypatch.setattr(main.subprocess, "check_output", lambda *a, **kw: "1000, 700")
    assert main.memory_fraction("1") == pytest.approx(0.5)
    monkeypatch.setattr(main.subprocess, "check_output", lambda *a, **kw: "1000, 200")
    with pytest.raises(RuntimeError, match="insufficient"):
        main.memory_fraction("1")


def test_current_position_preflight_fails_closed(monkeypatch):
    from seahaze.reset import p7_action_span

    monkeypatch.setattr(p7_action_span, "action_token_span", lambda item, prepared: (3, 5))
    item = {"operation": "revoke", "positions": {"setting_message_index": 1, "update_message_index": 2},
            "messages": [{"role": "system"}, {"role": "user"}, {"role": "user"}, {"role": "user"}]}
    def prepare(*args, **kwargs):
        return {"message_token_spans": [(0, 1), (1, 5), (5, 8), (8, 9)]}
    assert main.preflight_positions([item], None, prepare) == 1
    item["positions"]["update_message_index"] = 1
    with pytest.raises(ValueError, match="span"):
        main.preflight_positions([item], None, prepare)
