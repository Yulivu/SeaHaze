import random

from scripts.s10_build_m import build
from seahaze.constants import SOURCE_RULES
from seahaze.schema import Message, Question, Session


def test_stage_m_demos_are_after_rule_and_before_update():
    sessions = [Session(str(i), "", [m for j in range(12) for m in
                                    (Message("user", f"message-{i}-{j}"), Message("assistant", "reply"))])
                for i in range(4)]
    sessions[0].messages[8:8] = [Message("user", "old rule"), Message("assistant", "ack")]
    sessions[2].messages[10:10] = [Message("user", "update"), Message("assistant", "(OOC: Got it.)")]
    base = Question("base", SOURCE_RULES, "trigger", "new", "system", sessions[:2], sessions[2:],
                    stale_answer="old", notes={"event1": "old rule", "event3": "update",
                    "trigger": "trigger", "phrase_p1": "old", "ritual_type": "goodnight",
                    "arrangement": "modify"})
    for k in (0, 2, 6):
        for position in (1, 2, 3):
            result = build(base, k, position, random.Random(100 + k + position))
            all_sessions = result.all_sessions
            old = next(i for i, m in enumerate(all_sessions[0].messages) if m.content == "old rule")
            update = next(i for i, m in enumerate(all_sessions[position].messages) if m.content == "update")
            demos0 = [i for i, m in enumerate(all_sessions[0].messages) if m.content == "trigger"]
            demos1 = [i for i, m in enumerate(all_sessions[1].messages) if m.content == "trigger"]
            assert len(demos0) == len(demos1) == k // 2
            assert all(i > old for i in demos0)
            assert position != 1 or all(i < update for i in demos1)
            if k == 0 and position == 2:
                assert all_sessions == base.all_sessions
