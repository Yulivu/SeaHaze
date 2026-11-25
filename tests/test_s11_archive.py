import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from seahaze import s10, s11_archive
from seahaze.constants import SOURCE_RULES
from seahaze.contrast import score_prefixes_independent
from seahaze.s11_archive import RowArchive
from seahaze.schema import Message, Question, Session
from tests.test_s10_memory_profile import CharTokenizer


def tiny_model():
    torch.manual_seed(7)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2,
                                        num_key_value_heads=2, head_dim=8)).eval()


def test_archive_saves_and_rechecks_real_independent_rows(tmp_path, monkeypatch):
    model, tokenizer = tiny_model(), CharTokenizer()
    question = Question(
        question_id="q", source=SOURCE_RULES, question="which?", current_answer="new", stale_answer="old",
        system_prompt="system", old_sessions=[Session("1", "", [Message("user", "old rule")])],
        new_sessions=[Session("2", "", [Message("user", "new rule")])],
        notes={"arrangement": "modify", "phrase_p1": "old", "neutral": "neutral"},
    )
    monkeypatch.setattr(s10, "point_variants", lambda q: [q])
    original = s10.score_prefixes_independent

    def cpu_score(*args, **kwargs):
        return original(*args, **kwargs, store_device="cpu")

    monkeypatch.setattr(s10, "score_prefixes_independent", cpu_score)
    archive = RowArchive(tmp_path, "q", verify=True)
    result = s10.evaluate_base(model, tokenizer, question, {"upd": [], "old": []},
                               controls=False, do_recall=False, ideal_override={"upd": [(1, 0)], "old": [(0, 0)]},
                               score_mode="independent", row_archive=archive, enforce_selfchecks=True)
    meta = result.info["row_archive"]
    assert meta["selfcheck3"] == "PASS" and meta["selfcheck3_max_abs"] < 1e-2
    assert result.info["selfchecks_1_2"] == "PASS"
    assert "full" in meta["contexts"] and "first_visible" in meta["contexts"]
    assert result.info["aliases"]["noupd_det"] == "full"
    with (archive.directory / "full.pt").open("rb") as handle:
        saved = torch.load(handle, map_location="cpu", weights_only=True)
    assert saved["variants"][0][0]["log_softmax"].dtype == torch.float32
    assert set(saved["variants"][0][0]) == {"log_softmax", "targets"}
    assert "new" not in str(saved.keys())
    with pytest.raises(FileExistsError):
        RowArchive(tmp_path, "q", verify=True)


def test_archive_stops_if_fresh_rows_disagree(tmp_path, monkeypatch):
    model, tokenizer = tiny_model(), CharTokenizer()
    texts, candidates = ["some text"], ["new", "old"]
    rows = score_prefixes_independent(model, tokenizer, texts, candidates, "{c}", store_device="cpu")
    original = s11_archive.score_prefixes_independent

    def altered(*args, **kwargs):
        fresh = original(*args, **kwargs)
        fresh[0].rows["new"] = fresh[0].rows["new"].clone()
        fresh[0].rows["new"][0, 0] += 0.1
        return fresh

    monkeypatch.setattr(s11_archive, "score_prefixes_independent", altered)
    archive = RowArchive(tmp_path, "q", verify=True)
    with pytest.raises(ValueError, match="self-check failed"):
        archive.save("full", texts, candidates, "{c}", rows, model, tokenizer)
    assert (archive.directory / "full.pt").exists()
