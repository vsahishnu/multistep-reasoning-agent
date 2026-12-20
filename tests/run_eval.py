"""Run every test question through the real agent and log the results.

    python tests/run_eval.py

Writes logs/eval_run.jsonl (full JSON per question) and logs/eval_run.md (summary table).
Free OpenRouter models allow a limited number of requests per day; this uses about 3 per question.
"""
import json
import logging
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from reasoner import solve  # noqa: E402
from tests.test_cases import EASY, TRICKY, is_correct  # noqa: E402

LOGS = pathlib.Path("logs")
LOGS.mkdir(exist_ok=True)
logging.basicConfig(filename=LOGS / "agent.log", level=logging.INFO, format="%(asctime)s %(message)s")


def main() -> None:
    rows = []
    with open(LOGS / "eval_run.jsonl", "w") as out:
        for group, cases in (("easy", EASY), ("tricky", TRICKY)):
            for case in cases:
                started = time.time()
                result = solve(case["q"])
                verifier = next((c for c in result["metadata"]["checks"] if c["check_name"] == "llm_verifier"), None)
                row = {
                    "group": group,
                    "question": case["q"],
                    "result": result,
                    "verifier_passed": bool(verifier and verifier["passed"]),
                    "retried": result["metadata"]["retries"] > 0,
                    "correct": is_correct(result["answer"], case["expect"]),
                    "seconds": round(time.time() - started, 1),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                print(f"[{group}] {row['correct'] and 'OK ' or 'BAD'} retries={result['metadata']['retries']} {case['q'][:60]} -> {result['answer']}")

    lines = ["| # | Group | Question | Answer | Status | Verifier passed | Retried | Correct |", "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        lines.append(f"| {i} | {r['group']} | {r['question']} | {r['result']['answer']} | {r['result']['status']} | "
                     f"{r['verifier_passed']} | {r['retried']} | {r['correct']} |")
    correct = sum(r["correct"] for r in rows)
    lines.append(f"\n**{correct}/{len(rows)} correct**, {sum(r['retried'] for r in rows)} retried.")
    (LOGS / "eval_run.md").write_text("\n".join(lines) + "\n")
    print(f"\n{correct}/{len(rows)} correct. Logs in logs/eval_run.jsonl and logs/eval_run.md")


if __name__ == "__main__":
    main()
