from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from research_graph.config import Settings

T = TypeVar("T", bound=BaseModel)


def _strip_json_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def parse_json_model(text: str, model: type[T]) -> T:
    raw = _strip_json_fence(text)
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            raise
        data = json.loads(m.group(0))
    return model.model_validate(data)


class DeepSeekClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int = 16384,
    ) -> str:
        resp = self._client.chat.completions.create(
            model=self._settings.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = resp.choices[0].message.content
        if not choice:
            return ""
        return choice

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        model: type[T],
        max_tokens: int = 8192,
    ) -> T:
        text = self.complete(
            system=system + "\n\n你必须只输出合法 JSON，无其他文字。",
            user=user,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        try:
            return parse_json_model(text, model)
        except (json.JSONDecodeError, ValidationError):
            # 一次温和重试：部分模型偶发截断或夹杂解释
            fix = self.complete(
                system="你是 JSON 修复器。只输出修复后的合法 JSON，键名与原输入一致。",
                user=f"修复为合法 JSON：\n{text}",
                temperature=0,
                max_tokens=max_tokens,
            )
            return parse_json_model(fix, model)
