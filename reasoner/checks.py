"""Verification. Three independent checks; an attempt passes only if all pass.
Each returns the dict shape the output schema asks for."""
from . import prompts
from .tools import numbers_match, safe_eval


def check(name: str, passed: bool, details: str) -> dict:
    return {"check_name": name, "passed": passed, "details": details}


def answer_present(result: dict) -> dict:
    answer = str(result.get("answer", "")).strip()
    return check("answer_present", bool(answer), "answer is non-empty" if answer else "executor returned no answer")


def arithmetic_recheck(result: dict) -> dict:
    """Recompute every calculation the executor listed, in Python."""
    calculations = result.get("calculations") or []
    if not calculations:
        return check("arithmetic_recheck", True, "no calculations to recheck")
    problems = []
    for calc in calculations:
        expression = str(calc.get("expression", ""))
        try:
            actual = safe_eval(expression)
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as e:
            problems.append(f"cannot evaluate {expression!r}: {e}")
            continue
        if not numbers_match(actual, calc.get("result")):
            problems.append(f"{expression} = {actual}, not {calc.get('result')}")
    if problems:
        return check("arithmetic_recheck", False, "; ".join(problems))
    return check("arithmetic_recheck", True, f"{len(calculations)} calculation(s) recomputed and match")


def substitution_check(result: dict) -> dict | None:
    """For systems of equations: put the solution back into each equation and confirm both sides match."""
    equations, solution = result.get("equations"), result.get("solution")
    if not equations or not isinstance(solution, dict):
        return None
    problems = []
    for eq in equations:
        if str(eq).count("=") != 1:
            problems.append(f"not one equation: {eq!r}")
            continue
        left, right = str(eq).split("=")
        try:
            lhs, rhs = safe_eval(left, solution), safe_eval(right, solution)
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as e:
            problems.append(f"cannot check {eq!r}: {e}")
            continue
        if not numbers_match(lhs, rhs):
            problems.append(f"{eq}: {lhs} != {rhs} with {solution}")
    if problems:
        return check("substitution_check", False, "; ".join(problems))
    return check("substitution_check", True, f"solution {solution} satisfies all {len(equations)} equation(s)")


def llm_verifier(llm, question: str, result: dict) -> dict:
    """Second LLM call that re-solves independently and compares."""
    review = llm.chat_json(
        prompts.VERIFIER,
        prompts.verifier_input(question, str(result.get("answer", "")), str(result.get("explanation", ""))),
    )
    passed = review.get("verdict") == "pass" and bool(review.get("matches"))
    issues = "; ".join(review.get("issues") or []) or "none"
    details = f"independent answer: {review.get('independent_answer')}; issues: {issues}"
    return check("llm_verifier", passed, details)


def run_all(llm, question: str, result: dict, use_llm_verifier: bool = True) -> list[dict]:
    checks = [answer_present(result), arithmetic_recheck(result)]
    substitution = substitution_check(result)
    if substitution:
        checks.append(substitution)
    # Skip the paid LLM call when a cheap check already failed: we will retry anyway.
    if use_llm_verifier and all(c["passed"] for c in checks):
        checks.append(llm_verifier(llm, question, result))
    return checks
