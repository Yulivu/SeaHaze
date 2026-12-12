import json
from pathlib import Path

from scripts.reset_core3_supply_dryrun import run


def test_every_cell_uses_one_recorded_attempt_per_source():
    table = json.loads(Path("data/reset/phrase_table_draft_v1.json").read_text())
    sources = {"a": [{"role": "system", "content": "Persona."},
                     {"role": "user", "content": "Hi."},
                     {"role": "assistant", "content": "Hello."}],
               "b": [{"role": "system", "content": "Persona."},
                     {"role": "user", "content": "Hi."},
                     {"role": "user", "content": "Again."},
                     {"role": "assistant", "content": "Hello."}]}
    result = run(sources, table, seed=42)
    assert len(result["cells"]) == 27
    for cell in result["cells"].values():
        assert cell["attempts"] == 2
        assert cell["passed"] + sum(cell["reasons"].values()) == 2
        assert sum(sum(counts.values()) for counts in cell["by_r"].values()) == 2
        assert cell["reasons"].get("fresh source does not alternate complete turns", 0) <= 1
