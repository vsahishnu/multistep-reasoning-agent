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


PLAN = {"plan": ["extract", "compute", "check"]}
GOOD_EXEC = {"working": "x", "calculations": [{"description": "total", "expression": "3+2*3", "result": 9}],
             "answer": "9 apples", "explanation": "3 red + 6 green."}
BAD_MATH = {"working": "x", "calculations": [{"description": "total", "expression": "3+2*3", "result": 12}],
            "answer": "12 apples", "explanation": "wrong"}
PASS = {"independent_answer": "9", "matches": True, "issues": [], "verdict": "pass"}
FAIL = {"independent_answer": "9", "matches": False, "issues": ["answer is wrong"], "verdict": "fail"}
Q = "Alice has 3 red apples and twice as many green. Total?"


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
        out = solve(Q, llm=FakeLLM([PLAN, GOOD_EXEC, PASS]))
        self.assertEqual(out["status"], "success")
        self.assertEqual(out["answer"], "9 apples")
        self.assertEqual(out["metadata"]["retries"], 0)

    def test_python_catches_bad_math_then_retry_succeeds(self):
        # bad math fails the arithmetic check, so the verifier LLM is skipped (2 calls), then a clean attempt (3 calls)
        llm = FakeLLM([PLAN, BAD_MATH, PLAN, GOOD_EXEC, PASS])
        out = solve(Q, llm=llm)
        self.assertEqual(out["status"], "success")
        self.assertEqual(out["metadata"]["retries"], 1)
        self.assertEqual(llm.calls, 5)

    def test_gives_up_after_max_retries(self):
        out = solve(Q, llm=FakeLLM([PLAN, GOOD_EXEC, FAIL] * 3), max_retries=2)
        self.assertEqual(out["status"], "failed")
        self.assertEqual(out["answer"], "")
        self.assertIn("llm_verifier", out["reasoning_visible_to_user"])

    def test_output_matches_schema(self):
        out = solve(Q, llm=FakeLLM([PLAN, GOOD_EXEC, PASS]))
        self.assertEqual(set(out), {"answer", "status", "reasoning_visible_to_user", "metadata"})
        self.assertEqual(set(out["metadata"]), {"plan", "checks", "retries"})
        for c in out["metadata"]["checks"]:
            self.assertEqual(set(c), {"check_name", "passed", "details"})


if __name__ == "__main__":
    unittest.main()
