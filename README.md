# Multi-Step Reasoning Agent with Self-Checking

**Author:** Sethuraman V

A small agent that solves math, time and logic word problems in three phases (plan, execute, verify), checks its own work, retries with feedback when a check fails, and returns only the final answer and a short explanation to the user.

## How to run

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export OPENROUTER_API_KEY=sk-or-...        # any OpenRouter key; free models work

uvicorn app:app --reload                    # main interface: POST /solve, docs at localhost:8000/docs
curl -X POST localhost:8000/solve -H 'Content-Type: application/json' \
     -d '{"question": "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?"}'

python agent.py                             # CLI alternative: type questions
python agent.py "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?"

python tests/run_eval.py                    # full test suite against the real LLM
python -m unittest discover tests           # offline tests, no key needed
```

**Other providers.** The client speaks the OpenAI-compatible API, so swapping is configuration only:

| Provider | Settings |
|---|---|
| OpenRouter (default) | `OPENROUTER_API_KEY`, optional `LLM_MODEL` (default `z-ai/glm-5.3:free`) |
| Local LM Studio | `lms server start`, then `LLM_BASE_URL=http://localhost:1234/v1`, `LLM_MODEL=<model id from lms ls>` (no key) |
| Local MLX (Inkling 2 Mini, 3-bit, 14.7 GB) | `python -m mlx_lm.server --model barozp/Inkling-2-Mini-MLX-3bit --prefill-step-size 512` (mlx-lm PR #2086 branch), then `LLM_BASE_URL=http://localhost:8080/v1`, `LLM_MODEL=barozp/Inkling-2-Mini-MLX-3bit`, `LLM_REASONING_EFFORT=low` |
| Local Ollama | `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5:7b` (no key) |
| OpenAI | `LLM_BASE_URL=https://api.openai.com/v1`, `LLM_API_KEY=sk-...`, `LLM_MODEL=gpt-4o-mini` |

## Output

```json
{
  "answer": "3 hours 35 minutes",
  "status": "success",
  "reasoning_visible_to_user": "From 14:30 to 18:05 is 215 minutes, which is 3 hours 35 minutes.",
  "metadata": {
    "plan": "Extract times -> Convert to minutes -> Subtract -> Convert to hours and minutes -> Check positive",
    "checks": [
      {"check_name": "answer_present", "passed": true, "details": "answer is non-empty"},
      {"check_name": "arithmetic_recheck", "passed": true, "details": "3 calculation(s) recomputed and match"},
      {"check_name": "llm_verifier", "passed": true, "details": "independent answer: 3 hours 35 minutes; issues: none"}
    ],
    "retries": 0
  }
}
```

The executor's full working notes (the long reasoning) are written to `logs/agent.log`, never to the user-facing fields.

## How it works

```
POST /solve {question}
   │
   ▼
Planner (LLM) ── numbered plan, no solving
   │
   ▼
Executor (LLM) ── follows the plan; every number as an arithmetic expression + result
   │
   ▼
Verifier
   ├─ answer_present      (code)   non-empty answer
   ├─ arithmetic_recheck  (Python) recompute every expression with a safe evaluator
   └─ llm_verifier        (LLM)    re-solve independently, compare, check constraints
   │
   ├─ all pass → status "success"
   └─ any fail → feedback from failed checks goes into the next plan + execute (max 2 retries)
                 still failing → status "failed" with the reason
```

| File | What it does |
|---|---|
| `reasoner/prompts.py` | **All prompts**: planner, executor, verifier, each with an output format and examples |
| `reasoner/agent.py` | The loop: `solve(question) -> dict` |
| `reasoner/checks.py` | The three checks |
| `reasoner/tools.py` | `safe_eval`: arithmetic only, built on `ast`, never `eval()` |
| `reasoner/llm.py` | One OpenAI-compatible client, JSON parsing, rate-limit retries |
| `app.py` | FastAPI: `POST /solve {"question": ...}` returns the JSON; `GET /health` |
| `agent.py` | CLI |
| `tests/test_cases.py` | 8 easy + 5 tricky questions with expected answers |
| `tests/run_eval.py` | Runs them (`--easy N --tricky N` for a sample), writes `logs/eval_run.jsonl` and `logs/eval_run.md` |
| `tests/test_offline.py` | Unit tests with a scripted fake LLM (success, retry, give-up, schema) |

## Prompt design

- **Separate jobs, separate prompts.** The planner is told not to solve, so it can't anchor the executor on a wrong number. The verifier never sees the executor's working, only the question and the proposed answer, so its re-solve is independent rather than a rubber stamp.
- **Numbers as expressions.** LLMs are weak at arithmetic but good at setting it up. The executor must write every computation as a plain expression (`(18*60+5) - (14*60+30)`), and Python recomputes it. Times are written as minutes, which removes the 60-vs-100 mistakes.
- **JSON with examples.** Every prompt fixes its output as one JSON object and gives 2–3 worked examples. The verifier's examples are deliberately failures (a negative duration across midnight, 12.5 days that should round up), which teaches it what to look for.
- **Feedback on retry.** The details of the failed checks are passed to both the planner and the executor on the next attempt, so a retry is a correction, not a re-roll.
- **Cheap checks first.** If the Python recheck already failed, the verifier LLM call is skipped, since we will retry anyway. This matters on free-tier rate limits.

**What didn't work well / what I ran into**
- The first free model I picked (`llama-3.3-70b-instruct:free`) had been removed from OpenRouter, and Gemma 4's free provider returned 429 rate-limit errors. Model ids are configuration (`LLM_MODEL`), so switching to `z-ai/glm-5.3:free` needed no code change.
- Reasoning models put their thinking around the JSON (`<think>…</think>` in Qwen-style models, `<|content_thinking|>…<|content_text|>` in Inkling 2 Mini served raw by mlx-lm). The thinking itself can contain braces, so "take the first {…}" broke; `parse_json` now drops the thinking block first. Each format has an offline test.
- Reasoning models can loop; every call is capped with `LLM_MAX_TOKENS` and `reasoning_effort=low` is passed where the chat template supports it.
- A single prompt that plans and solves together tends to write the plan after the fact to justify its answer. Splitting the phases avoids that.
- Free-text answers are hard to compare exactly ("3h 35m" vs "215 minutes"), so the verifier compares meaning, and the test suite uses a list of accepted forms.

**With more time**
- Typed outputs (JSON schema / function calling) instead of parsing text.
- A deterministic time and date tool (durations across midnight, weekday arithmetic) the executor can call.
- Majority voting: run the executor 2–3 times and verify the most common answer.
- A larger test set with exact expected values and per-category accuracy.

## Assumptions

- Questions are short, self-contained math, time or logic problems in English.
- Times are 24-hour; a time earlier than the start is treated as the next day.
- Free OpenRouter models have daily request limits; one question costs about 3 LLM calls (more on retries).

## Example run logs

`logs/eval_run.md` is the summary table, `logs/eval_run.jsonl` has the full JSON per question (question, final output, verifier passed, retried).

Latest run: **Inkling 2 Mini, 3-bit MLX, running locally** on a MacBook Pro M5 Pro: **13/13 correct, 0 retries**, about 34 s per question (3 LLM calls each). The same agent also ran on OpenRouter (`z-ai/glm-5.3:free`) for spot checks.

**Debugging:** every LLM call is traced to `logs/llm_trace.jsonl` (exact request, raw response including thinking, parsed JSON, token usage, latency, errors); `logs/agent.log` has one line per attempt (plan, working notes, checks). Both are git-ignored except the eval logs.
