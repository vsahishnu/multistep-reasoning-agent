"""Run every test question through the real agent and log the results.

    python tests/run_eval.py                    # all questions
    python tests/run_eval.py --easy 3 --tricky 2  # a quick sample

Writes logs/eval_run.jsonl (full JSON per question) and logs/eval_run.md (summary table).
Free OpenRouter models allow a limited number of requests per day; this uses about 3 per question.
"""
import argparse
import json
import logging
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from reasoner import solve  # noqa: E402
from tests.test_cases import EASY, MULTI, NOT_A_PROBLEM, TRICKY, all_correct, is_correct  # noqa: E402

LOGS = pathlib.Path("logs")
LOGS.mkdir(exist_ok=True)
logging.basicConfig(filename=LOGS / "agent.log", level=logging.INFO, format="%(asctime)s %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--easy", type=int, default=len(EASY), help="how many easy questions to run")
    parser.add_argument("--tricky", type=int, default=len(TRICKY), help="how many tricky questions to run")
    parser.add_argument("--multi", type=int, default=len(MULTI) + len(NOT_A_PROBLEM),
                        help="how many multi-part / not-a-problem cases to run")
    args = parser.parse_args()
    other = (MULTI + NOT_A_PROBLEM)[: args.multi]
    rows = []
    with open(LOGS / "eval_run.jsonl", "w") as out:
        for group, cases in (("easy", EASY[: args.easy]), ("tricky", TRICKY[: args.tricky]), ("multi", other)):
            for case in cases:
                started = time.time()
                result = solve(case["q"])
                verifiers = [c for c in result["metadata"]["checks"] if c["check_name"].endswith("llm_verifier")]
                route = result["metadata"].get("route", "")
                if "expect_all" in case:
                    correct = all_correct(result["answer"], case["expect_all"])
                elif "expect" in case:
                    correct = is_correct(result["answer"], case["expect"])
                else:
                    correct = route == "not_a_problem"
                row = {
                    "group": group,
                    "question": case["q"],
                    "result": result,
                    "route": route,
                    "verifier_passed": all(v["passed"] for v in verifiers) if verifiers else "n/a (no LLM verifier on this path)",
                    "retried": result["metadata"]["retries"] > 0,
                    "correct": correct,
                    "seconds": round(time.time() - started, 1),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                print(f"[{group}] {row['correct'] and 'OK ' or 'BAD'} route={route} retries={result['metadata']['retries']} {case['q'][:60]} -> {result['answer']}")

    lines = ["| # | Group | Question | Route | Answer | Status | Verifier passed | Retried | Correct |", "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        lines.append(f"| {i} | {r['group']} | {r['question']} | {r['route']} | {r['result']['answer'] or r['result']['reasoning_visible_to_user']} | {r['result']['status']} | "
                     f"{'n/a' if isinstance(r['verifier_passed'], str) else r['verifier_passed']} | {r['retried']} | {r['correct']} |")
    correct = sum(r["correct"] for r in rows)
    model = os.environ.get("LLM_MODEL", "default")
    lines.insert(0, f"Model: `{model}`, {len(rows)} questions, total {round(sum(r['seconds'] for r in rows))} s\n")
    lines.append(f"\n**{correct}/{len(rows)} correct**, {sum(r['retried'] for r in rows)} retried.")
    (LOGS / "eval_run.md").write_text("\n".join(lines) + "\n")
    print(f"\n{correct}/{len(rows)} correct. Logs in logs/eval_run.jsonl and logs/eval_run.md")


if __name__ == "__main__":
    main()
