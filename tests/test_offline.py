"""Offline unit tests: no API key needed. A scripted fake LLM drives the agent so the
retry path and the checks can be tested deterministically.

    python -m unittest discover tests
"""
import unittest

from reasoner import solve
from reasoner.llm import parse_json
from reasoner.tools import safe_eval


class FakeLLM:
    """Returns canned JSON in order, one per chat_json call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat_json(self, system, user):
        self.calls += 1
        return self.replies.pop(0)


STEPS = ["extract", "compute", "check"]
GOOD_EXEC = {"working": "x", "calculations": [{"description": "total", "expression": "3+2*3", "result": 9}],
             "answer": "9 apples", "explanation": "3 red + 6 green."}
BAD_MATH = {"working": "x", "calculations": [{"description": "total", "expression": "3+2*3", "result": 12}],
            "answer": "12 apples", "explanation": "wrong"}
PASS = {"independent_answer": "9", "matches": True, "issues": [], "verdict": "pass"}
FAIL = {"independent_answer": "9", "matches": False, "issues": ["answer is wrong"], "verdict": "fail"}
Q = "Alice has 3 red apples and twice as many green. Total?"
FULL = {"kind": "problem", "parts": [{"question": Q, "route": "full", "plan": STEPS}]}
SIMPLE = {"kind": "problem", "parts": [{"question": "What is 3+2*3?", "route": "simple", "plan": []}]}
PLAN = FULL  # what the planner returns on a re-plan


class ToolsTest(unittest.TestCase):
    def test_safe_eval_arithmetic_and_times(self):
        self.assertEqual(safe_eval("(18*60+5) - (14*60+30)"), 215)
        self.assertEqual(safe_eval("max(0, 10-3) % 7"), 0)

    def test_safe_eval_refuses_code(self):
        with self.assertRaises(ValueError):
            safe_eval("__import__('os').system('ls')")

    def test_parse_json_drops_think_block(self):
        self.assertEqual(parse_json('<think>maybe {x}?</think>{"a": 2}'), {"a": 2})

    def test_parse_json_reads_inkling_answer_block(self):
        raw = '<|message_model|><|content_thinking|>try {x}<|end_message|><|message_model|><|content_text|>{"a": 3}<|end_message|>'
        self.assertEqual(parse_json(raw), {"a": 3})

    def test_parse_json_strips_fences(self):
        self.assertEqual(parse_json('Sure:\n```json\n{"a": 1}\n```'), {"a": 1})


class AgentFlowTest(unittest.TestCase):
    def test_success_first_try(self):
        out = solve(Q, llm=FakeLLM([FULL, GOOD_EXEC, PASS]))
        self.assertEqual(out["status"], "success")
        self.assertEqual(out["answer"], "9 apples")
        self.assertEqual(out["metadata"]["retries"], 0)

    def test_python_catches_bad_math_then_retry_succeeds(self):
        # plan+bad math (verifier skipped: 2 calls), then re-plan + execute + verify (3 calls)
        llm = FakeLLM([FULL, BAD_MATH, PLAN, GOOD_EXEC, PASS])
        out = solve(Q, llm=llm)
        self.assertEqual(out["status"], "success")
        self.assertEqual(out["metadata"]["retries"], 1)
        self.assertEqual(llm.calls, 5)

    def test_gives_up_after_max_retries(self):
        out = solve(Q, llm=FakeLLM([FULL, GOOD_EXEC, FAIL] + [PLAN, GOOD_EXEC, FAIL] * 2), max_retries=2)
        self.assertEqual(out["status"], "failed")
        self.assertEqual(out["answer"], "")
        self.assertIn("llm_verifier", out["reasoning_visible_to_user"])

    def test_output_matches_schema(self):
        out = solve(Q, llm=FakeLLM([FULL, GOOD_EXEC, PASS]))
        self.assertEqual(set(out), {"answer", "status", "reasoning_visible_to_user", "metadata"})
        self.assertTrue({"plan", "checks", "retries"} <= set(out["metadata"]))
        for c in out["metadata"]["checks"]:
            self.assertEqual(set(c), {"check_name", "passed", "details"})


    def test_simple_route_uses_one_call(self):
        llm = FakeLLM([SIMPLE, GOOD_EXEC])
        out = solve("What is 3+2*3?", llm=llm)
        self.assertEqual(out["status"], "success")
        self.assertEqual(out["metadata"]["route"], "simple")
        self.assertEqual(llm.calls, 2)  # planner + executor, no LLM verifier

    def test_not_a_problem_stops_early(self):
        llm = FakeLLM([{"kind": "not_a_problem", "message": "I solve math problems."}])
        out = solve("write me a poem", llm=llm)
        self.assertEqual(out["status"], "failed")
        self.assertEqual(out["reasoning_visible_to_user"], "I solve math problems.")
        self.assertEqual(llm.calls, 1)

    def test_two_independent_questions(self):
        route = {"kind": "problem", "parts": [{"question": "a", "route": "simple"}, {"question": "b", "route": "simple"}]}
        second = {"calculations": [{"expression": "17*250/100", "result": 42.5}], "answer": "42.5", "explanation": "17% of 250."}
        out = solve("a? and b?", llm=FakeLLM([route, GOOD_EXEC, second]))
        self.assertEqual(out["status"], "success")
        self.assertEqual(out["answer"], "1) 9 apples; 2) 42.5")
        self.assertEqual(out["metadata"]["route"], "multi")
        self.assertEqual(len(out["metadata"]["parts"]), 2)

    def test_one_failed_part_fails_the_whole_but_keeps_the_other(self):
        route = {"kind": "problem", "parts": [{"question": "a", "route": "simple"}, {"question": "b", "route": "simple"}]}
        out = solve("a? and b?", llm=FakeLLM([route, GOOD_EXEC, BAD_MATH, BAD_MATH, BAD_MATH]))
        self.assertEqual(out["status"], "failed")
        self.assertIn("1) 9 apples", out["answer"])
        self.assertIn("Part(s) 2", out["reasoning_visible_to_user"])

    def test_equation_solution_is_substituted_back(self):
        good = {"calculations": [], "answer": "x = 6, y = 4", "explanation": "-",
                "equations": ["x + y = 10", "x - y = 2"], "solution": {"x": 6, "y": 4}}
        bad = dict(good, answer="x = 7, y = 3", solution={"x": 7, "y": 3})
        route = {"kind": "problem", "parts": [{"question": "x+y=10, x-y=2", "route": "full", "plan": STEPS}]}
        out = solve("x+y=10, x-y=2", llm=FakeLLM([route, bad, PLAN, good, PASS]))
        self.assertEqual(out["status"], "success")
        self.assertEqual(out["answer"], "x = 6, y = 4")
        self.assertEqual(out["metadata"]["retries"], 1)

    def test_full_path_is_three_calls(self):
        llm = FakeLLM([FULL, GOOD_EXEC, PASS])
        solve(Q, llm=llm)
        self.assertEqual(llm.calls, 3)  # planner (also routes) + executor + verifier

    def test_planner_failure_falls_back_to_full(self):
        class Flaky(FakeLLM):
            def chat_json(self, system, user):
                if self.calls == 0:
                    self.calls += 1
                    from reasoner.llm import LLMError
                    raise LLMError("down")
                return super().chat_json(system, user)
        out = solve(Q, llm=Flaky([GOOD_EXEC, PASS]))
        self.assertEqual(out["status"], "success")
        self.assertEqual(out["metadata"]["route"], "full")


if __name__ == "__main__":
    unittest.main()
