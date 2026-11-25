import json

import pytest
import torch

from scripts.s11_knowledge_gate import CONTEXTS, HISTORIES, validate
from seahaze.contrast import config_names
from seahaze.s10 import SOURCE_ALIASES


def prepare(tmp_path, source="lme_oracle"):
    run = tmp_path / "run"
    folder = run / "full_vocab_rows" / ("0" * 64)
    folder.mkdir(parents=True, mode=0o700)
    scores = {name: [-1.0, -2.0] for name in config_names()}
    for name in CONTEXTS:
        pair = [{"log_softmax": torch.tensor([[-1.0, -2.0, -3.0]]), "targets": [target]}
                for target in (0, 1)]
        path = folder / f"{name}.pt"
        torch.save({"context": name, "variants": [pair]}, path)
        path.chmod(0o600)
        if name != "full":
            scores[f"ctx|{name}"] = [-1.0, -2.0]
    point = {"base_id": "one", "source": SOURCE_ALIASES[source], "variant": "original",
             "history": HISTORIES[source], "scores": scores}
    info = {"base_id": "one", "source": SOURCE_ALIASES[source], "score_mode": "independent",
            "score_profile": "all", "selfchecks_1_2": "PASS", "has_recall": True, "aliases": {},
            "row_archive": {"directory": "0" * 64, "contexts": sorted(CONTEXTS),
                            "selfcheck3": "PASS", "selfcheck3_max_abs": 0.0}}
    row = {"info": info, "points": [point]}
    path = run / f"{source}.jsonl"
    path.write_text(json.dumps(row) + "\n")
    return run, row, path


@pytest.mark.parametrize("source", sorted(HISTORIES))
def test_complete_knowledge_archive_passes(tmp_path, source):
    run, _, _ = prepare(tmp_path, source)
    result = validate(run, source, ["one"], fresh_count=1)
    assert result["status"] == "PASS"
    assert result["archive_contexts"] == len(CONTEXTS)


@pytest.mark.parametrize("failure", ["recall", "context", "fresh", "score", "history", "nonfinite"])
def test_knowledge_gate_fails_closed(tmp_path, failure):
    run, row, path = prepare(tmp_path)
    if failure == "recall":
        row["info"]["has_recall"] = False
    elif failure == "context":
        row["info"]["row_archive"]["contexts"].remove("mark_det")
    elif failure == "fresh":
        row["info"]["row_archive"]["selfcheck3"] = "NOT_SELECTED"
    elif failure == "score":
        row["points"][0]["scores"]["full"][0] = 9.0
    elif failure == "history":
        row["points"][0]["history"] = "wrong"
    else:
        row["points"][0]["scores"]["full"][0] = float("nan")
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        validate(run, "lme_oracle", ["one"], fresh_count=1)


def test_knowledge_gate_rejects_incomplete_and_unexpected_ids(tmp_path):
    run, _, path = prepare(tmp_path)
    with pytest.raises(ValueError, match="IDs"):
        validate(run, "lme_oracle", ["other"], fresh_count=1)
    path.write_text(path.read_text().rstrip())
    with pytest.raises(ValueError, match="incomplete"):
        validate(run, "lme_oracle", ["one"], fresh_count=1)
