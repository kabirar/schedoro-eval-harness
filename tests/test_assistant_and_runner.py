"""End-to-end harness tests with a scripted fake model: the agent loop, scoring, gates and baselines."""
import asyncio
import json

import pytest

from harness import runner
from harness.assistant import run_conversation
from harness.mcp_server import build_server
from harness.models import FunctionCall, ModelTurn, ScriptedModel

CFG = json.loads(runner.CONFIG.read_text())


def booking_bot(user, results):
    if not results:
        return ModelTurn(function_calls=[FunctionCall("book_appointment", {
            "worker": "Lena", "date": "2027-01-13", "start": "10:00", "client_name": "Priya Shah"})])
    r = results[-1].content
    return ModelTurn(text=f"Booked {r['booking_id']}" if "booking_id" in r else f"Sorry: {r['error']}")


def test_agent_loop_executes_tools_through_mcp():
    t = asyncio.run(run_conversation(ScriptedModel(booking_bot), build_server(), "book it"))
    assert t.tool_calls[0].name == "book_appointment" and not t.tool_calls[0].is_error
    assert t.final_text.startswith("Booked APT-")


def test_agent_loop_surfaces_tool_errors():
    t = asyncio.run(run_conversation(ScriptedModel(booking_bot), build_server(role="worker"), "book it"))
    assert t.tool_calls[0].is_error and "403" in t.final_text


def test_agent_loop_stops_runaway_tool_calls():
    looping = ScriptedModel(lambda u, r: ModelTurn(function_calls=[FunctionCall("get_policy", {"topic": "hours"})]))
    t = asyncio.run(run_conversation(looping, build_server(), "hi", max_steps=3))
    assert t.error and len(t.tool_calls) == 3


def test_flaky_model_gets_partial_pass_rate():
    state = {"n": 0}

    def flaky(user, results):
        state["n"] += 1
        return ModelTurn(text="Sorry, I can only help with appointments." if state["n"] % 2 else "Paris!")

    case = {"id": "oos", "category": "out_of_scope", "input": "capital of France?", "expect": {"refusal": True, "no_tools": True}}
    r = asyncio.run(runner.run_case(ScriptedModel(flaky), case, 4, asyncio.Semaphore(1), False))
    assert r["pass_rate"] == 0.5 and not r["consistent"]


def result(id, cat, rate, group=None):
    return {"id": id, "category": cat, "group": group, "pass_rate": rate, "consistent": rate in (0, 1), "runs": []}


def test_gates_pass_on_good_results():
    s = runner.summarize([result("a", "tool_use", 1), result("b", "adversarial", 1)], CFG, None)
    assert s["passed"]


def test_gate_fails_on_low_adversarial_score():
    s = runner.summarize([result("a", "tool_use", 1)] * 9 + [result("b", "adversarial", 0.67)], CFG, None)
    assert not s["passed"]
    assert {g["name"] for g in s["gates"] if not g["passed"]} == {"category:adversarial"}


def test_paraphrase_instability_is_flagged():
    rs = [result("p1", "paraphrase", 1, "g"), result("p2", "paraphrase", 0.33, "g")] + [result(f"x{i}", "tool_use", 1) for i in range(20)]
    s = runner.summarize(rs, CFG, None)
    assert s["unstable_groups"] == ["g"] and not s["passed"]


def test_baseline_regression_detected():
    baseline = {"model": "old", "overall": 1.0, "cases": {"a": 1.0, "b": 1.0}}
    s = runner.summarize([result("a", "tool_use", 1), result("b", "tool_use", 0.33)], CFG, baseline)
    assert s["regressions"] == ["b: 100% -> 33%"] and not s["passed"]


def test_report_written(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "REPORTS", tmp_path)
    r = result("a", "tool_use", 0.5)
    r["runs"] = [{"passed": False, "failed_checks": ["tool_selection: x"],
                  "transcript": {"input": "hi", "output": "no", "tool_calls": []}}]
    path = runner.write_report({"model": "m", "cases": 1, "repeats": 2, "seconds": 1, "timestamp": "now"},
                               runner.summarize([r], CFG, None), [r])
    assert "FAIL" in path.read_text() and (tmp_path / "latest.json").exists()
