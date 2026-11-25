import json
import subprocess
import sys

import pytest
import torch

from scripts.s11_rules_gate import CONTEXTS, VARIANTS, validate
from seahaze.constants import SOURCE_RULES
from seahaze.contrast import config_names


def prepare(tmp_path):
    run = tmp_path / "run"
    root = run / "full_vocab_rows"
    root.mkdir(parents=True)
    bases = ["one", "two", "three"]
    rows = []
    for index, (base, arrangement) in enumerate(zip(bases, ("hold", "modify", "withdraw"), strict=True)):
        directory = f"{index:064x}"
        folder = root / directory
        folder.mkdir(mode=0o700)
        for name in CONTEXTS:
            pair = [{"log_softmax": torch.tensor([[-1.0, -2.0, -3.0]]), "targets": [target]}
                    for target in (0, 1)]
            path = folder / f"{name}.pt"
            torch.save({"context": name, "variants": [pair] * (1 if name == "first_visible" else 4)}, path)
            path.chmod(0o600)
        scores = {name: [-1.0, -2.0] for name in config_names()}
        scores.update({f"ctx|{name}": [-1.0, -2.0] for name in CONTEXTS - {"full", "first_visible"}})
        points = [{"variant": variant, "base_id": base, "source": SOURCE_RULES,
                   "arrangement": arrangement, "scores": scores} for variant in VARIANTS]
        rows.append({"points": points, "info": {"base_id": base, "arrangement": arrangement,
                     "score_mode": "independent", "score_profile": "all", "has_recall": True,
                     "selfchecks_1_2": "PASS", "aliases": {}, "rule_visible_margin": 1.0,
                     "row_archive": {"directory": directory, "contexts": sorted(CONTEXTS),
                                     "selfcheck3": "PASS" if index == 0 else "NOT_SELECTED",
                                     "selfcheck3_max_abs": 0.0 if index == 0 else None}}})
    (run / "rules.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return run, bases, rows


def test_complete_rules_gate_accepts_all_archives(tmp_path):
    run, bases, _ = prepare(tmp_path)
    result = validate(run, bases, set(bases), fresh_count=1)
    assert result["status"] == "PASS"
    assert result["archive_contexts"] == 3 * len(CONTEXTS)
    assert result["sign_check_by_arrangement"] == {"hold": 1, "modify": 1, "withdraw": 1}


def test_rules_gate_rejects_missing_or_incomplete_output(tmp_path):
    run, bases, _ = prepare(tmp_path)
    path = run / "rules.jsonl"
    path.write_text(path.read_text().rstrip())
    with pytest.raises(ValueError, match="incomplete final line"):
        validate(run, bases, set(bases), fresh_count=1)


def test_rules_gate_rejects_wrong_scalar_and_missing_fresh_check(tmp_path):
    run, bases, rows = prepare(tmp_path)
    rows[0]["points"][0]["scores"]["full"][0] = 20.0
    path = run / "rules.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="differs from archived rows"):
        validate(run, bases, set(bases), fresh_count=1)
    rows[0]["points"][0]["scores"]["full"][0] = -1.0
    rows[0]["info"]["row_archive"]["selfcheck3"] = "NOT_SELECTED"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="self-check 3"):
        validate(run, bases, set(bases), fresh_count=1)


def test_rules_gate_rejects_nonfinite_and_missing_context(tmp_path):
    run, bases, rows = prepare(tmp_path)
    rows[0]["points"][0]["scores"]["full"][0] = float("nan")
    path = run / "rules.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="non-finite"):
        validate(run, bases, set(bases), fresh_count=1)
    rows[0]["points"][0]["scores"]["full"][0] = -1.0
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (run / "full_vocab_rows" / rows[0]["info"]["row_archive"]["directory"] / "full.pt").unlink()
    with pytest.raises(ValueError, match="archive files"):
        validate(run, bases, set(bases), fresh_count=1)


def test_rules_gate_cli_help():
    result = subprocess.run([sys.executable, "-m", "scripts.s11_rules_gate", "--help"],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "--stage-a-summary" in result.stdout
