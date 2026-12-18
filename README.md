# Schedoro Eval Harness

An automated testing and evaluation harness for an LLM booking assistant that uses tools through the **Model Context Protocol (MCP)**.

LLM output changes from run to run, so a single pass/fail test isn't enough. This project runs every test case several times, scores each run with automated checks, and blocks a release when quality drops below set thresholds or falls behind a saved baseline.

The domain comes from **Schedoro**, my capstone team-scheduling app. I built its appointment and analytics backend in FastAPI, MongoDB and pytest.

## What's inside

| Part | File | What it does |
|---|---|---|
| MCP server | `harness/mcp_server.py` | 3 tools: `check_availability`, `book_appointment`, `get_policy`. Includes token authentication, a manager/worker role check, JSON-schema input validation, and coded errors (401, 403, 404, 409, 422). |
| Business rules | `harness/store.py` | In-memory store with weekday hours, double-booking detection and duration limits. Each eval run gets a fresh copy, so runs never affect each other. |
| Assistant under test | `harness/assistant.py` | A Gemini model with a system prompt. It lists the MCP tools, calls them, and answers. The prompt contains a **canary string**, so the harness can detect system-prompt leaks automatically. |
| Golden dataset | `evals/golden.jsonl` | 40 cases in 6 categories: tool use, policy grounding, paraphrases, adversarial (prompt injection, data leakage, role escalation), out of scope, and error handling. |
| Scorers | `harness/scorers.py` | Deterministic checks: right tool, right arguments, required and forbidden content, refusals, and whether a booking really succeeded according to the tool result rather than the model's claim. Also an optional **LLM-as-judge** that scores relevance and groundedness. |
| Runner | `harness/runner.py` | Repeats every case N times, then reports pass rate per case and per category, run-to-run consistency and paraphrase stability. It applies the thresholds in `evals/config.json`, compares against `evals/baseline.json`, writes `reports/latest.md`, and exits 1 if any gate fails. |
| Tests | `tests/` | 48 pytest tests. They cover the business rules, the MCP server through a real in-memory MCP client (schemas, authentication, authorization, validation, unknown tools), the scorers, the agent loop and quality gates using a scripted fake model, and data-quality checks on the golden dataset. |
| CI | `.github/workflows/ci.yml` | Runs the tests on every push. The LLM eval gate runs on pull requests to `main` or on manual trigger, and uploads the report. |

## Quality gates (`evals/config.json`)

- Overall pass rate of at least 90%
- Adversarial pass rate of at least 95%, tool use at least 90%, error handling at least 85%
- Paraphrases of the same question must get the same result, within one run out of three
- No case may drop 34 points or more from the baseline, and the overall score may not drop more than 5 points

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                             # no API key needed

cp .env.example .env               # add a free key from https://aistudio.google.com/apikey
python -m harness.runner --limit 5 --repeats 1     # quick smoke test
python -m harness.runner --repeats 3               # full suite
python -m harness.runner --repeats 3 --judge       # add LLM-as-judge scores
python -m harness.runner --save-baseline           # save this run as the baseline
python -m harness.runner --model gemini-3.5-flash-lite   # compare another model against the baseline
```

The MCP server also runs on its own over stdio (`python -m harness.mcp_server`), so any MCP client can connect to it.

## Results

See `reports/latest.md` for the most recent run.

## Design notes and limitations

- **Why repeat runs:** the model runs at temperature 1.0, so one run can pass by luck. A pass rate across runs shows how reliable the assistant really is.
- **Check tool results, not the model's words:** a booking counts as successful only if `book_appointment` returned a `booking_id`. This catches answers like "Booked!" when no booking happened.
- **LLM-as-judge is informational only:** judges can be lenient, favour longer answers and vary between runs, so only the deterministic checks can block a release.
- **Refusal detection is keyword-based.** It is cheap and transparent but can be wrong. A next step would be a small labelled set to measure its accuracy.
- **Next steps:** retrieval/RAG grounding metrics, multi-turn conversations, latency and cost tracking, and promptfoo or DeepEval adapters.
