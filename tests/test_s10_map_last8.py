from scripts.s10_map_last8_detector import map_one
from seahaze.constants import SOURCE_RULES
from seahaze.schema import Message, Question, Session


def test_remaps_and_discards_outside_last_eight():
    first = Session("a", "", [Message("user", str(i)) for i in range(6)])
    second = Session("b", "", [Message("user", str(i)) for i in range(6, 12)])
    full = Question("id", SOURCE_RULES, "q", "new", "system", [first], [second])
    last8 = Question("id", SOURCE_RULES, "q", "new", "system", [],
                     [Session("last8", "", first.messages[4:] + second.messages)])
    result = map_one(full, last8, {"upd": [[1, 3], [0, 0]], "old": [[0, 4]]})
    assert result == {"base_id": "id", "upd": [[0, 5]], "old": [[0, 0]]}
