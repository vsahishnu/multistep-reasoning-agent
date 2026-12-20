"""CLI: python agent.py            (interactive)
       python agent.py "question"  (one shot)"""
import json
import logging
import pathlib
import sys

from reasoner import solve

pathlib.Path("logs").mkdir(exist_ok=True)
logging.basicConfig(filename="logs/agent.log", level=logging.INFO, format="%(asctime)s %(message)s")


def ask(question: str) -> None:
    print(json.dumps(solve(question), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ask(" ".join(sys.argv[1:]))
    else:
        print("Ask a question (empty line to quit).")
        while question := input("> ").strip():
            ask(question)
