from scripts import reset_dev3_relevance_bridge as bridge


def test_preparation_requires_identical_manifest_and_jobs(monkeypatch):
    data = {"early": ({"jobs": 1}, [{"job_id": "one"}]),
            "main": ({"jobs": 1}, [{"job_id": "one"}])}
    monkeypatch.setattr(bridge, "load_jobs", lambda path: data[path])
    assert bridge.same_preparation("early", "main")
    data["main"] = ({"jobs": 1}, [{"job_id": "other"}])
    assert not bridge.same_preparation("early", "main")
