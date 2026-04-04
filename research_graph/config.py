from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _bootstrap_dotenv() -> None:
    """先加载 exe/项目根目录旁的 .env，再 cwd；若 RESEARCH_GRAPH_USE_TEST_ENV=1 则叠加 .env.test（覆盖流量参数等）。"""
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent
    else:
        base = Path(__file__).resolve().parent.parent
    load_dotenv(base / ".env")
    load_dotenv()
    flag = os.getenv("RESEARCH_GRAPH_USE_TEST_ENV", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        load_dotenv(base / ".env.test", override=True)


_bootstrap_dotenv()


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    max_depth: int
    max_total_questions: int
    max_subquestions_per_call: int
    answer_concurrency: int
    temperature_decompose: float
    temperature_validate: float
    temperature_answer: float
    temperature_summary: float
    max_tokens_decompose: int
    max_tokens_validate: int
    max_tokens_answer: int
    max_tokens_summary: int

    @classmethod
    def from_env(
        cls,
        max_depth: int | None = None,
        max_total_questions: int | None = None,
        answer_concurrency: int | None = None,
    ) -> Settings:
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise RuntimeError("请设置环境变量 DEEPSEEK_API_KEY（可复制 .env.example 为 .env）")
        return cls(
            api_key=key,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            max_depth=max_depth if max_depth is not None else int(os.getenv("MAX_DEPTH", "6")),
            max_total_questions=max_total_questions
            if max_total_questions is not None
            else int(os.getenv("MAX_TOTAL_QUESTIONS", "220")),
            max_subquestions_per_call=int(os.getenv("MAX_SUBQUESTIONS_PER_CALL", "24")),
            answer_concurrency=answer_concurrency
            if answer_concurrency is not None
            else int(os.getenv("ANSWER_CONCURRENCY", "8")),
            temperature_decompose=float(os.getenv("TEMP_DECOMPOSE", "0.35")),
            temperature_validate=float(os.getenv("TEMP_VALIDATE", "0.1")),
            temperature_answer=float(os.getenv("TEMP_ANSWER", "0.4")),
            temperature_summary=float(os.getenv("TEMP_SUMMARY", "0.35")),
            max_tokens_decompose=int(os.getenv("MAX_TOKENS_DECOMPOSE", "16384")),
            max_tokens_validate=int(os.getenv("MAX_TOKENS_VALIDATE", "8192")),
            max_tokens_answer=int(os.getenv("MAX_TOKENS_ANSWER", "16384")),
            max_tokens_summary=int(os.getenv("MAX_TOKENS_SUMMARY", "16384")),
        )
