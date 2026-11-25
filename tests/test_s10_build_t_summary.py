from scripts.e0_score import SUMMARY_PROMPT
from scripts.s10_build_t_summary import summary_prompt, summary_question
from seahaze.constants import SOURCE_RULES
from seahaze.schema import Message, Question, Session


def test_e0_summary_prompt_and_last_eight_memory_context():
    session = Session("s", "", [Message("user", str(i)) for i in range(10)])
    q = Question("id", SOURCE_RULES, "q", "current", "persona", [], [session],
                 stale_answer="stale", notes={"bot_name": "Bot", "arrangement": "hold"})
    session_text = "\n".join(f"User: {i}" for i in range(10))
    assert summary_prompt(q, session, "(empty)") == SUMMARY_PROMPT.format(
        old_memory="(empty)", session=session_text)
    result = summary_question(q, "private memory")
    assert result.system_prompt == "persona\n\nMemory of the conversation so far:\nprivate memory"
    assert len(result.all_sessions[0].messages) == 8
    assert result.notes["t_memory"] == "recursive_summary"
