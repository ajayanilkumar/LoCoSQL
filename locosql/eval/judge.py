"""Holistic LLM-judge of summary quality (G-Eval style), the baseline that SCR is compared against."""

from __future__ import annotations

from pydantic import BaseModel

from ..llm import LLM
from .strategies import Turn, render_turns

JUDGE_PROMPT = """You are evaluating the running memory (summary) that an AI assistant keeps of a \
data-analysis conversation. Rate how good the memory is as a summary of the conversation so far: is it \
faithful (no wrong facts), complete (nothing important lost), and useful for continuing the analysis?

Conversation so far:
{history}

Memory:
{memory}

Score from 1 (useless or wrong) to 5 (faithful, complete and useful)."""


class JudgeOut(BaseModel):
    rationale: str
    score: int


def judge_summary(llm: LLM, history: list[Turn], memory: str) -> int | None:
    if not history:
        return None
    r = llm.generate(JUDGE_PROMPT.format(history=render_turns(list(enumerate(history))), memory=memory or "(empty)"),
                     schema=JudgeOut, temperature=0, max_tokens=2000)
    return max(1, min(5, int(r.parsed.score)))
