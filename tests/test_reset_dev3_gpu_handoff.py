import hashlib

import pytest

from scripts import reset_dev3_gpu_handoff as handoff
from scripts import reset_dev3_gpu_handoff_controller as controller


def test_only_matching_source_provenance_is_accepted():
    raw = b"items\n"
    digest = hashlib.sha256(raw).hexdigest()
    conditions = list(handoff.given.CONDITIONS)
    selection = {"eligible_digest_private": digest, "code_commit": "abc", "conditions": conditions,
                 "changed_eligible": 1}
    manifest = {"stage": "p13_section1_changed_generation", "run_id": "dev3-given-eight",
                "code_commit": "abc", "backend": "huggingface", "items_digest_private": digest,
                "items": 1, "conditions": conditions, "seed": 20261212,
                "max_new_tokens": handoff.changed.MAX_NEW, "model_revision": "revision", "physical_gpu": "0",
                "thinking": False, "temperature": 0, "batch_items": 1,
                "relevance_judges_complete": False, "wrong_position_control_complete": False,
                "g1_evaluated": False}
    handoff.validate_manifests(selection, manifest, raw, commit="abc", model_revision="revision", source_gpu="0")
    with pytest.raises(ValueError):
        handoff.validate_manifests(selection, manifest, raw, commit="abc", model_revision="revision", source_gpu="1")
    assert manifest["physical_gpu"] == "0"


def test_sentry_never_identifies_itself_as_gpu_writer(monkeypatch):
    script = "/run/handoff.py"
    evidence = "/run/evidence.json"
    monkeypatch.setattr(controller, "cmdline", lambda pid: [
        b"python", b"controller.py", b"sentry", b"--handoff-script", script.encode(),
        b"--evidence", evidence.encode(),
    ])
    assert not controller.writer_identity(1, script, evidence)
    monkeypatch.setattr(controller, "cmdline", lambda pid: [
        b"python", script.encode(), b"--evidence", evidence.encode(),
    ])
    assert controller.writer_identity(2, script, evidence)
