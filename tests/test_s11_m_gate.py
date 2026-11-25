import hashlib
import json

import pytest
import torch

import scripts.s11_m_gate as m_gate
from scripts.s11_m_gate import CONTEXTS, reduced_design, validate
from seahaze.constants import SOURCE_RULES
from seahaze.contrast import config_names


def write_archive(root, base, names, variants=1, mutate=None):
    folder = root / "full_vocab_rows" / hashlib.sha256(base.encode()).hexdigest()
    folder.mkdir(parents=True, mode=0o700)
    for name in names:
        pair = [{"log_softmax": torch.tensor([[-1.0, -2.0, -3.0]]), "targets": [target]}
                for target in (0, 1)]
        if mutate and name == "full":
            pair[0]["log_softmax"][0, 2] = -3.1
        path = folder / f"{name}.pt"
        torch.save({"context": name, "variants": [pair] * (1 if name == "first_visible" else variants)}, path)
        path.chmod(0o600)
    return folder.name


def prepare(tmp_path):
    run, urun = tmp_path / "m", tmp_path / "u"
    ids = [f"base{i}-m-k0-p2" for i in range(2)]
    m_rows, u_rows = [], []
    for i, identifier in enumerate(ids):
        base = f"base{i}"
        folder = write_archive(run, identifier, CONTEXTS)
        ufolder = write_archive(urun, base, {"full"}, variants=4)
        scores = {name: [-1.0, -2.0] for name in config_names()}
        scores.update({f"ctx|{name}": [-1.0, -2.0] for name in CONTEXTS - {"full", "first_visible"}})
        point = {"base_id": identifier, "source": SOURCE_RULES, "variant": "paraphrase-1",
                 "arrangement": "modify", "scores": scores}
        info = {"base_id": identifier, "source": SOURCE_RULES, "arrangement": "modify",
                "score_mode": "independent", "score_profile": "all", "selfchecks_1_2": "PASS",
                "has_recall": False, "ideal_upd": [[2, 0]], "rule_visible_margin": 1.0, "aliases": {},
                "row_archive": {"directory": folder, "contexts": sorted(CONTEXTS),
                                "selfcheck3": "PASS" if i == 0 else "NOT_SELECTED",
                                "selfcheck3_max_abs": 0.0 if i == 0 else None}}
        m_rows.append({"info": info, "points": [point]})
        u_points = [{"variant": name, "scores": {"full": [-1.0, -2.0]}}
                    for name in ("original", "paraphrase-1", "paraphrase-2", "paraphrase-3")]
        u_rows.append({"info": {"base_id": base, "row_archive": {"directory": ufolder}}, "points": u_points})
    (run / "rules.jsonl").write_text("".join(json.dumps(row) + "\n" for row in m_rows))
    (urun / "rules.jsonl").write_text("".join(json.dumps(row) + "\n" for row in u_rows))
    return run, urun, ids, m_rows


def test_m_gate_accepts_complete_matched_archives(tmp_path):
    run, urun, ids, _ = prepare(tmp_path)
    result = validate(run, urun, ids, {"base0", "base1"}, fresh_count=1)
    assert result["status"] == "PASS"
    assert result["m_u_matches"] == result["sign_checks"] == 2
    assert result["m_u_max_row_abs"] == 0.0


def test_m_gate_rejects_wrong_full_vocabulary_even_if_margin_unchanged(tmp_path):
    run, urun, ids, _ = prepare(tmp_path)
    folder = run / "full_vocab_rows" / hashlib.sha256(ids[0].encode()).hexdigest()
    path = folder / "full.pt"
    content = torch.load(path, weights_only=True)
    content["variants"][0][0]["log_softmax"][0, 2] -= 0.1
    torch.save(content, path)
    with pytest.raises(ValueError, match="self-check 5"):
        validate(run, urun, ids, {"base0", "base1"}, fresh_count=1)


def test_m_gate_rejects_missing_archive_and_failed_sign(tmp_path):
    run, urun, ids, rows = prepare(tmp_path)
    folder = run / "full_vocab_rows" / hashlib.sha256(ids[0].encode()).hexdigest()
    (folder / "first.pt").unlink()
    with pytest.raises(ValueError, match="archive files"):
        validate(run, urun, ids, {"base0", "base1"}, fresh_count=1)
    write_archive_path = folder / "first.pt"
    pair = [{"log_softmax": torch.tensor([[-1.0, -2.0, -3.0]]), "targets": [target]}
            for target in (0, 1)]
    torch.save({"context": "first", "variants": [pair]}, write_archive_path)
    write_archive_path.chmod(0o600)
    rows[0]["info"]["rule_visible_margin"] = -1.0
    (run / "rules.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="first-visible score mismatch"):
        validate(run, urun, ids, {"base0", "base1"}, fresh_count=1)


def test_m_gate_rejects_missing_matched_u_base(tmp_path):
    run, urun, ids, _ = prepare(tmp_path)
    path = urun / "rules.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="missing M/U comparison"):
        validate(run, urun, ids, {"base0", "base1"}, fresh_count=1)


def test_reduced_design_requires_all_cells_for_same_40_bases(monkeypatch):
    monkeypatch.setattr(m_gate, "validate_questions", lambda questions: None)
    questions = [
        {"question_id": f"base{i}-m-k{k}-p{position}", "source": SOURCE_RULES,
         "notes": {"m_k": k, "m_position": position, "arrangement": "modify" if i < 20 else "withdraw"}}
        for i in range(40) for k in (0, 2, 6) for position in (1, 2, 3)
    ]
    assert len(reduced_design(questions)) == 240
    broken = next(q for q in questions if q["question_id"] == "base0-m-k0-p1")
    broken["question_id"] = "newbase-m-k0-p1"
    with pytest.raises(ValueError, match="incomplete reduced M"):
        reduced_design(questions)
