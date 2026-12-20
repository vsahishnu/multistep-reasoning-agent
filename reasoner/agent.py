"""The agent loop.

plan (also sorts and splits the input) -> for each part: execute -> verify,
retrying with feedback (full parts re-plan on retry). solve(question) returns the JSON schema from the brief; the
executor's working notes go to the log, never to the user.
"""
import logging

from . import checks, prompts
from .llm import LLMClient, LLMError

log = logging.getLogger("reasoner")


def plan(llm, question: str, feedback: str | None = None) -> dict:
    """One planner call: decides if this is a problem at all, splits independent questions,
    picks a path for each part, and writes the plan for full parts.
    Falls back to one 'full' part with no plan if the call fails; the retry re-plans."""
    try:
        out = llm.chat_json(prompts.PLANNER, prompts.planner_input(question, feedback))
    except LLMError as e:
        log.warning("planner failed: %s", e)
        return {"kind": "problem", "parts": [{"question": question, "route": "full", "plan": []}]}
    if out.get("kind") == "not_a_problem":
        return out
    parts = [p for p in out.get("parts") or [] if isinstance(p, dict) and str(p.get("question", "")).strip()]
    if not parts:
        return {"kind": "problem", "parts": [{"question": question, "route": "full", "plan": []}]}
    for p in parts:
        p["route"] = "simple" if p.get("route") == "simple" else "full"
        steps = p.get("plan") or []
        p["plan"] = [str(s) for s in steps] if isinstance(steps, list) else [str(steps)]
    return {"kind": "problem", "parts": parts}


def replan(llm, question: str, feedback: str) -> list[str]:
    """Plan again for one part after a failed attempt."""
    parts = plan(llm, question, feedback).get("parts") or [{}]
    return parts[0].get("plan") or []


def execute(llm, question: str, steps: list[str], feedback: str | None) -> dict:
    return llm.chat_json(prompts.EXECUTOR, prompts.executor_input(question, steps, feedback))


def solve_part(llm, part: dict, max_retries: int) -> dict:
    """One question through its path, starting from the planner's first plan.
    Simple = executor + Python checks. Full = executor + Python checks + LLM verifier;
    a full retry plans again with the failed checks as feedback."""
    question, path = part["question"], part["route"]
    full = path == "full"
    steps = part.get("plan") or []
    feedback = None
    results: list[dict] = []
    for attempt in range(max_retries + 1):
        try:
            if full and feedback:
                steps = replan(llm, question, feedback)
            result = execute(llm, question, steps, feedback)
            results = checks.run_all(llm, question, result, use_llm_verifier=full)
        except LLMError as e:
            log.warning("attempt %d: LLM error: %s", attempt, e)
            results = [checks.check("llm_call", False, str(e))]
            result = {}
        log.info("path=%s attempt %d | plan=%s | working=%s | checks=%s", path, attempt, steps, result.get("working"), results)

        if all(c["passed"] for c in results):
            return _part(question, path, "success", result["answer"], result.get("explanation", ""), steps, results, attempt)
        feedback = "\n".join(f"- {c['check_name']}: {c['details']}" for c in results if not c["passed"])

    reason = "Could not produce a verified answer. Failed checks: " + feedback.replace("\n", " ")
    return _part(question, path, "failed", "", reason, steps, results, max_retries)


def solve(question: str, llm=None, max_retries: int = 2) -> dict:
    llm = llm or LLMClient()
    routed = plan(llm, question)
    if routed["kind"] == "not_a_problem":
        message = routed.get("message") or "I can only solve math, time and logic word problems."
        return {"answer": "", "status": "failed", "reasoning_visible_to_user": message,
                "metadata": {"plan": "", "checks": [], "retries": 0, "route": "not_a_problem", "parts": []}}

    parts = [solve_part(llm, p, max_retries) for p in routed["parts"]]
    if len(parts) == 1:
        p = parts[0]
        return {"answer": p["answer"], "status": p["status"], "reasoning_visible_to_user": p["reasoning"],
                "metadata": {"plan": p["plan"], "checks": p["checks"], "retries": p["retries"],
                             "route": p["route"], "parts": parts}}

    numbered = lambda key: "; ".join(f"{i}) {p[key] or '(no verified answer)'}" for i, p in enumerate(parts, 1))
    failed = [str(i) for i, p in enumerate(parts, 1) if p["status"] != "success"]
    reasoning = numbered("reasoning")
    if failed:
        reasoning = f"Part(s) {', '.join(failed)} could not be verified. " + reasoning
    return {
        "answer": numbered("answer"),
        "status": "failed" if failed else "success",
        "reasoning_visible_to_user": reasoning,
        "metadata": {
            "plan": " | ".join(f"{i}) {p['plan']}" for i, p in enumerate(parts, 1)),
            "checks": [dict(c, check_name=f"part{i}.{c['check_name']}") for i, p in enumerate(parts, 1) for c in p["checks"]],
            "retries": sum(p["retries"] for p in parts),
            "route": "multi",
            "parts": parts,
        },
    }


def _part(question, path, status, answer, reasoning, steps, results, retries) -> dict:
    return {"question": question, "route": path, "status": status, "answer": answer, "reasoning": reasoning,
            "plan": " -> ".join(steps), "checks": results, "retries": retries}
