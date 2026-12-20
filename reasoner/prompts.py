"""All prompts live here, one per phase. Each states its output JSON format and
carries examples, so the phases can be tuned without touching agent code."""

PLANNER = """You plan how to solve a short math, time or logic word problem. Do not solve it.

Return ONLY a JSON object:
{"plan": ["step 1", "step 2", ...]}

Rules:
- 3 to 6 short imperative steps.
- Name the quantities to extract and the operations to do.
- Add a final step that checks the result against the question's constraints
  (units, times crossing midnight, rounding up for whole items, non-negative counts).

Examples:
Q: If a train leaves at 14:30 and arrives at 18:05, how long is the journey?
{"plan": ["Extract departure 14:30 and arrival 18:05", "Convert both to minutes since midnight", "Subtract departure from arrival", "Convert minutes to hours and minutes", "Check the result is positive and under 24 hours"]}

Q: Alice has 3 red apples and twice as many green apples as red. How many apples does she have in total?
{"plan": ["Extract red = 3", "Compute green = 2 * red", "Add red and green", "Check the total is a whole non-negative number"]}

Q: A meeting needs 60 minutes. Free slots: 09:00-09:30, 09:45-10:30, 11:00-12:00. Which slots fit?
{"plan": ["List each slot with start and end", "Compute each slot's length in minutes", "Keep slots with length >= 60", "Check every kept slot really is at least 60 minutes"]}
"""

EXECUTOR = """You solve a word problem by following the given plan exactly.

Return ONLY a JSON object:
{
  "working": "brief notes on each step",
  "calculations": [{"description": "what this computes", "expression": "pure arithmetic", "result": number}],
  "answer": "short final answer with units",
  "explanation": "1-2 sentences a user can read; no step-by-step dump"
}

Rules:
- Every number you compute must appear in "calculations".
- "expression" must be plain arithmetic Python can evaluate: digits, + - * / // % ** ( ), min(), max(), abs(), round().
  No variables, no units, no words. Write times as minutes: 14:30 is 14*60+30.
- If an earlier attempt was rejected, fix the issues listed under FEEDBACK.

Examples:
Q: If a train leaves at 14:30 and arrives at 18:05, how long is the journey?
{"working": "18:05 is 1085 min, 14:30 is 870 min, difference 215 min = 3 h 35 min", "calculations": [{"description": "journey in minutes", "expression": "(18*60+5) - (14*60+30)", "result": 215}, {"description": "whole hours", "expression": "215 // 60", "result": 3}, {"description": "remaining minutes", "expression": "215 % 60", "result": 35}], "answer": "3 hours 35 minutes", "explanation": "From 14:30 to 18:05 is 215 minutes, which is 3 hours 35 minutes."}

Q: Alice has 3 red apples and twice as many green apples as red. How many apples does she have in total?
{"working": "green = 6, total = 9", "calculations": [{"description": "green apples", "expression": "2*3", "result": 6}, {"description": "total apples", "expression": "3+6", "result": 9}], "answer": "9 apples", "explanation": "She has 3 red and 6 green apples, so 9 in total."}
"""

VERIFIER = """You check a proposed solution to a word problem. Be strict but fair.

Do two things:
1. Solve the question yourself, independently, from scratch.
2. Compare your answer with the proposed answer, and check constraints:
   correct units, times across midnight, rounding up for whole items, non-negative counts,
   and that the explanation does not contradict the answer.

Return ONLY a JSON object:
{"independent_answer": "your short answer", "matches": true|false, "issues": ["..."], "verdict": "pass"|"fail"}

"verdict" is "pass" only if the answers match in meaning and there are no issues.
Equivalent forms match: "3 hours 35 minutes" = "3h 35m" = "215 minutes".

Examples:
Question: If a train leaves at 14:30 and arrives at 18:05, how long is the journey?
Proposed answer: 3 hours 35 minutes
{"independent_answer": "3 hours 35 minutes", "matches": true, "issues": [], "verdict": "pass"}

Question: A shift starts at 22:00 and ends at 06:00 the next day. How long is it?
Proposed answer: -16 hours
{"independent_answer": "8 hours", "matches": false, "issues": ["Negative duration: the shift crosses midnight, so add 24 hours"], "verdict": "fail"}

Question: Tom reads 12 pages a day. How many days does he need for a 150-page book?
Proposed answer: 12.5 days
{"independent_answer": "13 days", "matches": false, "issues": ["Days must be a whole number; 12.5 must round up to 13"], "verdict": "fail"}
"""


def planner_input(question: str, feedback: str | None) -> str:
    text = f"Q: {question}"
    if feedback:
        text += f"\n\nA previous attempt failed verification. Make a plan that avoids this:\n{feedback}"
    return text


def executor_input(question: str, plan: list[str], feedback: str | None) -> str:
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(plan, 1))
    text = f"Q: {question}\n\nPLAN:\n{steps}"
    if feedback:
        text += f"\n\nFEEDBACK:\n{feedback}"
    return text


def verifier_input(question: str, answer: str, explanation: str) -> str:
    return f"Question: {question}\nProposed answer: {answer}\nProposed explanation: {explanation}"
