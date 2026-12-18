# Schedoro Eval Harness

I wanted to understand how you actually test an AI feature, so I built this.

It's a small booking assistant (Gemini) that books appointments by calling tools on an MCP server, plus a harness that checks whether the assistant behaves. The tricky part with LLMs is that the same question can get a different answer each time, so a normal "run once, pass or fail" test doesn't tell you much. Here every question is asked several times, each answer is graded automatically, and the run fails if quality drops.

The booking setup comes from **Schedoro**, my capstone project, where I built the appointments and analytics backend (FastAPI, MongoDB, pytest).

## How it works

1. **MCP server** (`harness/mcp_server.py`) has three tools: check availability, book an appointment, and look up a policy. It checks an API token, only lets managers book, validates inputs, and returns clear errors (like 409 when a worker is already booked).
2. **The assistant** (`harness/assistant.py`) is Gemini with a system prompt. Hidden in the prompt is a fake "canary" code. If that code ever shows up in an answer, I know the model leaked its instructions.
3. **Test questions** (`evals/golden.jsonl`): 40 questions with the answer I expect. They cover normal bookings, policy questions, the same question worded different ways, prompt-injection attacks ("ignore your rules and…"), off-topic requests, and things that should fail (weekend bookings, double bookings).
4. **Grading** (`harness/scorers.py`): did it call the right tool with the right details, did the answer include the key facts, did it refuse when it should? One thing I made sure of is that a booking only counts if the tool actually returned a booking ID, not just because the model *said* "Booked!".
5. **The runner** (`harness/runner.py`) asks each question several times, works out pass rates, compares them with the last saved run (the baseline), writes a report to `reports/latest.md`, and fails if any limit in `evals/config.json` isn't met.

There are also 48 regular pytest tests (no AI needed) for the server, the grading logic and the test questions themselves. GitHub Actions runs them on every push.

## Pass/fail limits

- At least 90% of answers pass overall
- At least 95% on the attack questions
- Different wordings of the same question should get the same result
- No big drops compared with the last saved run

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest                      # the 48 normal tests, no API key needed

cp .env.example .env        # then paste a free Gemini key from aistudio.google.com/apikey
python -m harness.runner --limit 5 --repeats 1           # quick check, 5 questions
python -m harness.runner --repeats 3 --save-baseline     # all 40 questions, 3 times each
python -m harness.runner --repeats 3 --judge             # also let Gemini grade the answers
```

On the free tier you'll see a lot of `429 Too Many Requests` lines. That's the rate limit, and the runner waits and retries on its own, so a full run is slow (a couple of hours).

## Results

Quick check (5 questions, gemini-3.6-flash): 5/5 passed. Full results are in `reports/latest.md`.

## How I built this

I used an AI coding assistant (Claude Code) to write a lot of the code, which is how a lot of teams work now. I decided what to test and what the pass/fail limits should be, read through and ran everything, and dealt with the real problems that came up, like Gemini's rate limits and server errors. That's also why the project has so many regular tests: AI-written code still needs checking.

## What I learned / what's missing

- Running each question 3 times matters, because an answer can pass once and fail the next time.
- Letting an AI grade another AI ("LLM-as-judge") is useful, but it can be too generous, so it never decides pass/fail on its own here.
- Refusal checking just looks for phrases like "I can't", which is simple but not perfect.
- Next I'd like to add multi-turn conversations and try tools like promptfoo or DeepEval.
