# Multi-Step Reasoning Agent with Self-Checking

**Author:** Sethuraman V

Solves small math / time / logic word problems in three steps: plan, execute, verify. If the verify step fails it retries (max 2) with the failure reasons as feedback. The user only gets the answer and a short explanation; the full working goes to the logs.

The planner also sorts the input first: easy one-step questions skip the planning and the LLM verifier, several independent questions in one message are split and solved separately, systems of equations get their answer substituted back in, and anything that isn't a problem gets a short reply without running the loop.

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

Any OpenAI-compatible endpoint works, it's just env vars:

| Provider | Settings |
|---|---|
| OpenRouter (default) | `OPENROUTER_API_KEY`, optional `LLM_MODEL` (default `z-ai/glm-5.3:free`) |
| Local MLX (Inkling 2 Mini, 3-bit, 14.7 GB) | `python -m mlx_lm.server --model barozp/Inkling-2-Mini-MLX-3bit --prefill-step-size 512` (mlx-lm PR #2086 branch), then `LLM_BASE_URL=http://localhost:8080/v1`, `LLM_MODEL=barozp/Inkling-2-Mini-MLX-3bit`, `LLM_REASONING_EFFORT=low` |
| Local Ollama | `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5:7b` (no key) |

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

The executor's working notes only go to `logs/agent.log`.

`metadata` also has `route` (`simple`, `full`, `multi` or `not_a_problem`) and `parts` (one entry per sub-question with its own plan, checks and retries). For two questions the answer looks like `"1) 3 hours 35 minutes; 2) 42.5"`; if one part fails the status is `failed` but the other part's answer is still there.

## How it works

```
POST /solve {question}
   │
   ▼
Planner (LLM) ── is it a problem? split independent questions, pick simple/full per part, plan the full parts
   │
   ├─ not a problem → short reply, done (1 call)
   │
   ▼  for each part
Executor (LLM) ── follows the plan; every number as an arithmetic expression + result
   │
   ▼
Checks
   ├─ answer_present      (code)   non-empty answer
   ├─ arithmetic_recheck  (Python) recompute every expression with a safe evaluator
   ├─ substitution_check  (Python) equations only: put the solution back into each equation
   └─ llm_verifier        (LLM)    full parts only: re-solve independently, compare, check constraints
   │
   ├─ all pass → part done
   └─ any fail → retry with the failed checks as feedback (full parts get a new plan), max 2
                 still failing → that part is "failed" with the reason
```

LLM calls per part: full = 3 (planner, executor, verifier), simple = 2 (planner, executor), not a problem = 1. For several questions the planner call is shared.

| File | What it does |
|---|---|
| `reasoner/prompts.py` | All three prompts (planner, executor, verifier) with output format and examples. The planner prompt also does the routing and splitting |
| `reasoner/agent.py` | `solve(question) -> dict`: plan/route, then `solve_part()` per part, then merge |
| `reasoner/checks.py` | The checks |
| `reasoner/tools.py` | `safe_eval`: arithmetic only, built on `ast`, never `eval()` |
| `reasoner/llm.py` | One OpenAI-compatible client, JSON parsing, rate-limit retries |
| `app.py` | FastAPI: `POST /solve {"question": ...}` returns the JSON; `GET /health` |
| `agent.py` | CLI |
| `tests/test_cases.py` | 8 easy + 5 tricky questions, plus multi-part, equation and not-a-problem cases |
| `tests/run_eval.py` | Runs them (`--easy N --tricky N --multi N` for a sample), writes `logs/eval_run.jsonl` and `logs/eval_run.md` |
| `tests/test_offline.py` | Unit tests with a scripted fake LLM: success, retry, give-up, schema, call counts per path, multi-part, equations, not-a-problem |

## Prompt design

- Planner only plans, it's told not to solve. Otherwise it tends to fix on a number early and the executor just copies it.
- Verifier only sees the question and the proposed answer, not the executor's working, so it actually re-solves instead of agreeing with it.
- LLMs are bad at arithmetic but fine at writing it down, so the executor has to give every calculation as a plain expression (e.g. `(18*60+5) - (14*60+30)`) and Python recomputes it. Times are converted to minutes for the same reason.
- Every prompt asks for one JSON object and has 2-3 examples. The verifier examples are mostly wrong answers (negative duration across midnight, 12.5 days instead of 13) so it knows what to look for.
- On retry, the failed check details go to both planner and executor, so the retry fixes the specific problem.
- If the Python recheck already failed, the verifier LLM call is skipped. Saves calls on free-tier limits.
- Routing lives in the planner prompt instead of its own call. A separate router made every full question 4 calls instead of 3. The prompt says "if unsure, use full", because the risky mistake is sending something like the bat-and-ball question down the simple path.
- Splitting only happens for independent questions. "How many green, and how many in total?" stays one part because the second answer needs the first.

**What didn't work / issues I hit**
- The first free model I picked (`llama-3.3-70b-instruct:free`) had been removed from OpenRouter, and Gemma 4's free provider returned 429 rate-limit errors. Model ids are configuration (`LLM_MODEL`), so switching to `z-ai/glm-5.3:free` needed no code change.
- Reasoning models put their thinking around the JSON (`<think>…</think>` in Qwen-style models, `<|content_thinking|>…<|content_text|>` in Inkling 2 Mini served raw by mlx-lm). The thinking itself can contain braces, so "take the first {…}" broke; `parse_json` now drops the thinking block first. Each format has an offline test.
- Reasoning models can loop; every call is capped with `LLM_MAX_TOKENS` and `reasoning_effort=low` is passed where the chat template supports it.
- Doing plan + solve in one prompt gave plans that were written after the answer, to justify it. That's why they're split.
- Free-text answers are hard to compare exactly ("3h 35m" vs "215 minutes"), so the verifier compares meaning and the eval accepts a few forms of each answer.

## Assumptions

- Questions are short, self-contained math, time or logic problems in English.
- Times are 24-hour; a time earlier than the start is treated as the next day.
- Free OpenRouter models have daily request limits; one question costs about 3 LLM calls (more on retries).

## Example run logs

`logs/eval_run.md` is the summary table, `logs/eval_run.jsonl` has the full JSON per question (question, final output, verifier passed, retried).

Last full run (13 questions, before routing was added) was on Inkling 2 Mini (3-bit MLX) locally on my MacBook (M5 Pro): 13/13 correct, no retries, ~34s per question. After adding routing I ran a 7-question sample on the same model (single, two questions, equations, dependent asks, not-a-problem): 7/7, no retries. `logs/eval_run.*` has that latest run. I also spot-checked on OpenRouter with `z-ai/glm-5.3:free`.

For debugging, every LLM call (request, raw response with thinking, tokens, latency, errors) is written to `logs/llm_trace.jsonl`, and `logs/agent.log` has one line per attempt. These two aren't committed.

## Improvements

Things I'd add next, roughly in order:

- **Structured outputs.** Use JSON schema / function calling where the provider supports it, instead of parsing JSON out of free text.
- **A real calculator tool.** Give the executor a `calculate` tool (and a small time/date helper for midnight crossings and weekdays) instead of only rechecking after the fact. Keep the Python recheck as a safety net.
- **Majority voting.** Run the executor 2-3 times and verify the most common answer. Costs more calls but catches one-off slips.
- **Smarter retries.** A failed full part re-plans from scratch. If only the arithmetic failed, re-running just the executor would be cheaper.
- **Parallel parts.** Multi-part questions are solved one after another; they're independent, so they could run at the same time.
- **Bigger eval.** More questions per category (time, percentages, constraints, trick questions), exact expected values, and accuracy per category, run on a couple of models to compare.
- **Async + streaming.** Make the FastAPI endpoint async and stream which phase it's in, since one question takes 20-40s.
- **Caching.** Cache answers for repeated questions, and add basic rate limiting on `/solve`.
- **Observability.** Move the JSONL traces to something like Langfuse so runs can be searched and compared.
