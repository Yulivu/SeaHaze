import pytest

from scripts import reset_p13_changed_main as main
from scripts.reset_p13_backend import CONDITIONS


class Backend:
    def __init__(self, fail=None):
        self.fail = fail
        self.calls = []

    def prepare(self, item):
        self.item = item

    def generate(self, condition):
        self.calls.append((self.item["item_id"], condition))
        if condition == self.fail:
            raise RuntimeError("synthetic interruption")
        return [1] * 65, "synthetic"

    def finish_item(self):
        pass


def test_checkpoint_resume_and_provenance(tmp_path):
    items = [{"item_id": "one", "base_id": "a"}, {"item_id": "two", "base_id": "b"}]
    interrupted = Backend(fail="SA-3")
    with pytest.raises(RuntimeError, match="interruption"):
        main.evaluate(items, interrupted, tmp_path, run_id="run", commit="commit", check_gpu=lambda: None)
    resumed = Backend()
    main.evaluate(items, resumed, tmp_path, run_id="run", commit="commit", check_gpu=lambda: None)
    result = main.checkpoints(tmp_path, items, "run", "commit")
    assert len(result) == 2 * len(CONDITIONS)
    assert ("one", "none") not in resumed.calls and ("one", "SA-3") in resumed.calls
    assert len(result[(1, "replay-both")]["output_token_ids_private"]) == 65
    with pytest.raises(ValueError, match="provenance"):
        main.checkpoints(tmp_path, items, "run", "different")
