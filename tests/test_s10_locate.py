from seahaze.constants import SOURCE_RULES
from seahaze.locate import ideal_location
from seahaze.schema import Message, Question, Session


def test_stage_m_ideal_finds_updates_in_each_allowed_session():
    for position in (1, 2, 3):
        sessions = [Session(str(i), "", []) for i in range(4)]
        sessions[0].messages.append(Message("user", "old rule"))
        sessions[position].messages.append(Message("user", "update"))
        question = Question(
            question_id="m",
            source=SOURCE_RULES,
            question="trigger",
            current_answer="new",
            system_prompt="",
            old_sessions=sessions[:2],
            new_sessions=sessions[2:],
            notes={"arrangement": "modify", "event1": "old rule", "event3": "update", "m_stage": True},
        )
        assert ideal_location(question) == {"upd": [(position, 0)], "old": [(0, 0)]}
