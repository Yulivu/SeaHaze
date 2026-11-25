import json
import subprocess
import sys

import pytest
import torch

from scripts.s11_smoke_gate import EXPECTED, validate


def prepare(tmp_path):
    smoke, verify = tmp_path / "smoke", tmp_path / "verify"
    archive = smoke / "full_vocab_rows" / "id"
    archive.mkdir(parents=True)
    verify.mkdir()
    checks = [{"pass": True, "multi_vs_single_max": 0, "single_vs_prior_saved_uncached_max": 0}] * 5
    (verify / "summary.json").write_text(json.dumps({"all_pass": True, "results": checks}))
    for name in EXPECTED:
        pair = [{"log_softmax": torch.zeros(1, 3), "targets": [0]}] * 2
        torch.save({"context": name, "variants": [pair] * (1 if name == "first_visible" else 4)},
                   archive / f"{name}.pt")
    points = [{"variant": v, "scores": {"full": [0.0, 1.0]}}
              for v in ("original", "paraphrase-1", "paraphrase-2", "paraphrase-3")]
    info = {"score_mode": "independent", "selfchecks_1_2": "PASS", "aliases": {},
            "row_archive": {"selfcheck3": "PASS", "selfcheck3_max_abs": 0,
                            "directory": "id", "contexts": sorted(EXPECTED)}}
    (smoke / "rules.jsonl").write_text(json.dumps({"info": info, "points": points}) + "\n")
    return smoke, verify


def test_smoke_gate_accepts_complete_and_rejects_incomplete(tmp_path):
    smoke, verify = prepare(tmp_path)
    assert validate(smoke, verify)["smoke_variants"] == 4
    (smoke / "rules.jsonl").write_text((smoke / "rules.jsonl").read_text().rstrip())
    with pytest.raises(ValueError, match="incomplete smoke JSONL"):
        validate(smoke, verify)


def test_smoke_gate_rejects_a_failed_diagnostic(tmp_path):
    smoke, verify = prepare(tmp_path)
    (verify / "summary.json").write_text(json.dumps({"all_pass": False, "results": []}))
    with pytest.raises(ValueError, match="diagnostic incomplete"):
        validate(smoke, verify)


def test_smoke_gate_cli_runs():
    result = subprocess.run([sys.executable, "-m", "scripts.s11_smoke_gate", "--help"],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "--smoke-dir" in result.stdout
