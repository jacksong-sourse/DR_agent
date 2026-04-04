from __future__ import annotations

from pydantic import BaseModel, Field


class DecomposeItem(BaseModel):
    text: str = Field(..., description="子问题文本，独立可研究")
    one_line_rationale: str = Field(default="", description="为何与兄弟问题独立、可落到已知知识")


class DecomposeOutput(BaseModel):
    items: list[DecomposeItem] = Field(default_factory=list)


class ValidateOutput(BaseModel):
    model_config = {"populate_by_name": True}

    pass_: bool = Field(
        validation_alias="pass",
        serialization_alias="pass",
        description="是否为已知框架内可界定、可查的问题",
    )
    category_hint: str = Field(default="", description="学科或问题类型提示")
    reason: str = Field(default="", description="通过/不通过理由")
    suggested_rewrite: str | None = Field(
        default=None,
        description="若不通过，可给出改写后的已知化表述；否则 null",
    )


class AnsweredLeaf(BaseModel):
    question_id: str
    question: str
    answer: str
    category_hint: str = ""
