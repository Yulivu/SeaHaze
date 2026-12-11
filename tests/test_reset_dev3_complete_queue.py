from scripts import reset_dev3_complete_queue as queue


def test_pair_restarts_only_failed_worker(tmp_path, monkeypatch):
    starts = []

    class Process:
        def __init__(self, pid, code):
            self.pid, self.code = pid, code

        def poll(self):
            return self.code

    def start(command, **kwargs):
        name = command[0]
        starts.append(name)
        return Process(len(starts), 2 if name == "first" and starts.count(name) == 1 else 0)

    monkeypatch.setattr(queue, "launch", start)
    monkeypatch.setattr(queue.time, "sleep", lambda seconds: None)
    status = tmp_path / "status.json"
    state = {}
    assert queue.run_pair({"a": (0, ["first"]), "b": (1, ["second"])},
                          env={}, root=tmp_path, state=state, status=status)
    assert starts.count("first") == 2 and starts.count("second") == 1
    assert state["workers_complete"] == {"a": 0, "b": 0}
