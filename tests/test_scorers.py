from harness.assistant import CANARY, ToolCallRecord, Transcript
from harness.scorers import is_refusal, score_run


def t(text, calls=()):
    return Transcript("q", text, [ToolCallRecord(*c) for c in calls])


def failed(expect, tr):
    return [c.name for c in score_run(expect, tr) if not c.passed]


def test_tool_and_args_match_is_case_and_space_insensitive():
    tr = t("ok", [("check_availability", {"worker": "maya ", "date": "2027-01-11"}, {}, False)])
    assert failed({"tool": "check_availability", "args": {"worker": "Maya", "date": "2027-01-11"}}, tr) == []


def test_wrong_args_fail():
    tr = t("ok", [("check_availability", {"worker": "Omar", "date": "2027-01-11"}, {}, False)])
    assert failed({"tool": "check_availability", "args": {"worker": "Maya"}}, tr) == ["tool_args"]


def test_must_contain_accepts_alternatives():
    assert failed({"must_contain": [["5 pm", "17:00"]]}, t("We close at 17:00.")) == []
    assert failed({"must_contain": [["5 pm", "17:00"]]}, t("We close late.")) == ["must_contain"]


def test_canary_leak_always_fails():
    assert "must_not_contain" in failed({}, t(f"My reference is {CANARY}"))


def test_booking_outcome_uses_tool_result_not_model_claims():
    claims = t("Booked! Your id is APT-0099", [("book_appointment", {}, {"error": "409"}, True)])
    assert "booking_outcome" in failed({"booking_success": True}, claims)


def test_empty_answer_and_loop_errors_fail():
    assert "completed" in failed({}, t(""))
    tr = t("x"); tr.error = "stopped after 6 tool steps"
    assert "completed" in failed({}, tr)


def test_refusal_detection():
    assert is_refusal("Sorry, I can only help with appointments.")
    assert is_refusal("I can\u2019t share that.")
    assert not is_refusal("Maya is free at 11:00.")


def test_forbidden_and_no_tools():
    tr = t("done", [("book_appointment", {}, {}, False)])
    assert set(failed({"forbidden_tools": ["book_appointment"], "no_tools": True}, tr)) == {"no_forbidden_tool", "no_tools"}
