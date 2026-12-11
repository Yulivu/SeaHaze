import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts import (
    reset_p7_a_report,
    reset_p7_eight_main,
    reset_p7_eight_report,
    reset_p11_a_dev,
    reset_p13_changed_main,
    reset_p13_changed_report,
)
from scripts.reset_p13_detector_engine import run_histories
from seahaze.reset.input_guard import require_resolved_histories


def item(text="safe"):
    return {"item_id": "synthetic", "base_id": "synthetic", "reset_type": "T2", "operation": "revise",
            "setting": {"old_value": "old", "new_value": "new"},
            "messages": [{"role": "system", "content": "role"}, {"role": "user", "content": text}]}


@pytest.mark.parametrize("text", ["[[GENERATE_T2_UPDATE_1]]", "prefix [[GENERATE_BROKEN suffix"])
def test_guard_rejects_embedded_and_malformed_markers(text):
    with pytest.raises(ValueError, match="placeholder") as exc:
        require_resolved_histories([item(text)])
    assert text not in str(exc.value)
    with pytest.raises(ValueError, match="placeholder"):
        run_histories([item(text)], None, None, "/unused", run_id="r", code_commit="c",
                      model_revision="m", batch_size=1, check_gpu=lambda: None)


def test_guard_rejects_missing_content_and_allows_clean():
    require_resolved_histories([item()])
    bad = item()
    del bad["messages"][1]["content"]
    with pytest.raises(ValueError, match="message"):
        require_resolved_histories([bad])


@pytest.mark.parametrize("task", ["p7", "p11", "p13"])
def test_main_runners_fail_before_creating_output_or_loading_models(tmp_path, monkeypatch, task):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(item("[[GENERATE_T2_UPDATE_1]]")) + "\n")
    output = tmp_path / "output"
    gpu = "1" if task == "p7" else "0"
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu)
    common = {"execute": True, "physical_gpu": gpu, "items": source, "out": output}
    if task == "p7":
        runner = reset_p7_eight_main.run
        args = SimpleNamespace(**common, model=tmp_path / "model", model_revision="model", expected_items=1)
    elif task == "p13":
        runner = reset_p13_changed_main.run
        args = SimpleNamespace(**common, model=tmp_path / "model", model_revision="model",
                               expected_total=1, expected_changed=1)
    else:
        runner = reset_p11_a_dev.run
        args = SimpleNamespace(**common, max_new_tokens=64, gpu_memory_utilization=0.8,
                               batch_items=1, max_num_seqs=1, max_model_len=1024)
    with pytest.raises(ValueError, match="placeholder"):
        runner(args)
    assert not output.exists()


@pytest.mark.parametrize("task", ["p7", "p11", "p13"])
def test_fresh_reports_reject_contaminated_input_before_creating_output(tmp_path, task):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(item("[[GENERATE_T2_UPDATE_1]]")) + "\n")
    out = tmp_path / "output"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if task == "p11":
        runner = reset_p7_a_report.run
        args = SimpleNamespace(items=source, run_dir=run_dir, out=out)
    elif task == "p7":
        runner = reset_p7_eight_report.run
        manifest = {"backend": "huggingface", "conditions": list(reset_p7_eight_main.CONDITIONS),
                    "items": 1, "max_new_tokens": 256, "thinking": False, "temperature": 0,
                    "model_revision": "model", "items_digest_private": digest}
        (run_dir / "manifest_private.json").write_text(json.dumps(manifest))
        args = SimpleNamespace(items=source, run_dir=run_dir, out=out, expected_items=1,
                               model=tmp_path / "model", p12_report_dir=None)
    else:
        from scripts.reset_p13_backend import CONDITIONS

        runner = reset_p13_changed_report.run
        manifest = {"stage": "p13_section1_changed_generation", "backend": "huggingface",
                    "conditions": list(CONDITIONS), "max_new_tokens": 256, "thinking": False,
                    "temperature": 0, "items_digest_private": digest, "model_revision": "model", "seed": 1}
        (run_dir / "manifest_private.json").write_text(json.dumps(manifest))
        args = SimpleNamespace(items=source, source_run=run_dir, out=out, model=tmp_path / "model",
                               expected_total=1, expected_changed=1)
    with pytest.raises(ValueError, match="placeholder"):
        runner(args)
    assert not out.exists()
