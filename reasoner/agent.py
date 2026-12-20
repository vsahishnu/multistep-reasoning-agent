"""The agent loop: plan -> execute -> verify, retrying with feedback.

solve(question) returns exactly the JSON schema from the brief. The executor's
working notes (the long reasoning) go to the log, never to the user.
"""
import logging

from . import checks, prompts
from .llm import LLMClient, LLMError

log = logging.getLogger("reasoner")


def plan(llm, question: str, feedback: str | None) -> list[str]:
    out = llm.chat_json(prompts.PLANNER, prompts.planner_input(question, feedback))
    steps = out.get("plan") or []
    return [str(s) for s in steps] if isinstance(steps, list) else [str(steps)]


def execute(llm, question: str, steps: list[str], feedback: str | None) -> dict:
    return llm.chat_json(prompts.EXECUTOR, prompts.executor_input(question, steps, feedback))


def solve(question: str, llm=None, max_retries: int = 2) -> dict:
    llm = llm or LLMClient()
    feedback = None
    steps: list[str] = []
    results: list[dict] = []
    for attempt in range(max_retries + 1):
        try:
            steps = plan(llm, question, feedback)
            result = execute(llm, question, steps, feedback)
            results = checks.run_all(llm, question, result)
        except LLMError as e:
            log.warning("attempt %d: LLM error: %s", attempt, e)
            results = [checks.check("llm_call", False, str(e))]
            result = {}
        log.info("attempt %d | plan=%s | working=%s | checks=%s", attempt, steps, result.get("working"), results)

        if all(c["passed"] for c in results):
            return _output("success", result["answer"], result.get("explanation", ""), steps, results, attempt)
        feedback = "\n".join(f"- {c['check_name']}: {c['details']}" for c in results if not c["passed"])

    reason = "Could not produce a verified answer. Failed checks: " + feedback.replace("\n", " ")
    return _output("failed", "", reason, steps, results, max_retries)


def _output(status, answer, reasoning, steps, results, retries) -> dict:
    return {
        "answer": answer,
        "status": status,
        "reasoning_visible_to_user": reasoning,
        "metadata": {"plan": " -> ".join(steps), "checks": results, "retries": retries},
    }
