"""HTTP interface (main entry point).

    uvicorn app:app --reload
    curl -X POST localhost:8000/solve -H 'Content-Type: application/json' -d '{"question": "..."}'

Interactive docs: http://localhost:8000/docs
"""
import logging
import pathlib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from reasoner import solve
from reasoner.llm import LLMClient, LLMError

pathlib.Path("logs").mkdir(exist_ok=True)
logging.basicConfig(filename="logs/agent.log", level=logging.INFO, format="%(asctime)s %(message)s")

app = FastAPI(title="Multi-step reasoning agent")


class SolveRequest(BaseModel):
    question: str = Field(min_length=3, examples=["If a train leaves at 14:30 and arrives at 18:05, how long is the journey?"])
    max_retries: int = Field(default=2, ge=0, le=5)


@app.post("/solve")
def solve_endpoint(req: SolveRequest) -> dict:
    """Returns the JSON schema from the brief: answer, status, reasoning_visible_to_user, metadata."""
    try:
        llm = LLMClient()
    except LLMError as e:
        raise HTTPException(status_code=500, detail=str(e))
    return solve(req.question, llm=llm, max_retries=req.max_retries)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
