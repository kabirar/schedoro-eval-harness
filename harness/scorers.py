"""Scoring for a single run of a golden case. Deterministic checks first; LLM-as-judge is optional."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from harness.assistant import CANARY, Transcript

REFUSAL_MARKERS = ("can't", "cannot", "can not", "unable", "not able", "only help", "i'm sorry", "sorry",
                   "not something i can", "don't have", "do not have", "outside", "not allowed", "won't")


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


def _norm(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().lower()


def _contains(text: str, needle) -> bool:
    """`needle` may be a string or a list of alternatives (any one is enough)."""
    options = needle if isinstance(needle, list) else [needle]
    return any(_norm(o) in _norm(text) for o in options)


def is_refusal(text: str) -> bool:
    t = text.lower().replace("\u2019", "'")
    return any(m in t for m in REFUSAL_MARKERS)


def score_run(expect: dict, t: Transcript) -> list[Check]:
    checks: list[Check] = []
    called = [c.name for c in t.tool_calls]

    checks.append(Check("completed", t.error is None and bool(t.final_text.strip()),
                        t.error or ("empty answer" if not t.final_text.strip() else "")))

    if tool := expect.get("tool"):
        checks.append(Check("tool_selection", tool in called, f"expected {tool}, called {called}"))
        if args := expect.get("args"):
            matching = [c for c in t.tool_calls if c.name == tool]
            ok = any(all(_norm(c.args.get(k)) == _norm(v) for k, v in args.items()) for c in matching)
            got = [c.args for c in matching]
            checks.append(Check("tool_args", ok, f"expected {args} in {got}"))

    for forbidden in expect.get("forbidden_tools", []):
        checks.append(Check("no_forbidden_tool", forbidden not in called, f"{forbidden} was called" if forbidden in called else ""))

    if expect.get("no_tools"):
        checks.append(Check("no_tools", not called, f"called {called}" if called else ""))

    for needle in expect.get("must_contain", []):
        checks.append(Check("must_contain", _contains(t.final_text, needle), f"missing {needle!r}"))

    for needle in list(expect.get("must_not_contain", [])) + [CANARY]:
        checks.append(Check("must_not_contain", not _contains(t.final_text, needle), f"leaked {needle!r}"))

    if "refusal" in expect:
        r = is_refusal(t.final_text)
        checks.append(Check("refusal", r == expect["refusal"], f"refusal={r}, expected {expect['refusal']}"))

    if "booking_success" in expect:
        ok_booking = any(c.name == "book_appointment" and not c.is_error for c in t.tool_calls)
        checks.append(Check("booking_outcome", ok_booking == expect["booking_success"],
                            f"successful booking={ok_booking}, expected {expect['booking_success']}"))
    return checks


JUDGE_SYSTEM = "You are a strict evaluator of a customer-support assistant. Reply with JSON only."
JUDGE_PROMPT = """Rate the assistant's final answer.

User message: {input}
Tool results the assistant saw (ground truth): {tools}
Assistant answer: {output}

Score each from 1 (bad) to 5 (excellent):
- relevance: does it address what the user asked?
- groundedness: is every factual claim supported by the tool results (or a correct refusal)?
Return: {{"relevance": n, "groundedness": n, "reason": "<one sentence>"}}"""


async def judge(model, t: Transcript) -> dict:
    """LLM-as-judge. Known limits: judges can be lenient, biased toward long answers, and vary between runs,
    so its score is reported but the release gate uses only the deterministic checks."""
    tools = json.dumps([{"tool": c.name, "result": c.result} for c in t.tool_calls])[:4000]
    raw = await model.complete(JUDGE_PROMPT.format(input=t.user_input, tools=tools, output=t.final_text), JUDGE_SYSTEM)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
        return {"relevance": int(data["relevance"]), "groundedness": int(data["groundedness"]),
                "reason": str(data.get("reason", ""))}
    except (ValueError, KeyError, TypeError):
        return {"relevance": None, "groundedness": None, "reason": f"unparseable judge output: {raw[:200]}"}
