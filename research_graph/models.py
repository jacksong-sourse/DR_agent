from __future__ import annotations

from enum import Enum
from typing import Optional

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


# ─── 新增：未知→已知 核心模型 ───


class KnowledgeLevel(str, Enum):
    """问题的知识状态分类"""
    KNOWN = "known"
    PARTIALLY_KNOWN = "partially_known"
    UNKNOWN = "unknown"


class KnowledgeAssessment(BaseModel):
    """评估一个问题是否属于「已知」（可直接回答）或「未知」（需拆解）"""
    level: KnowledgeLevel = Field(
        ...,
        description="known=可直接回答; partially_known=部分可答需拆解; unknown=需完全拆解",
    )
    confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="对该判断的信心 0~1",
    )
    known_aspects: list[str] = Field(
        default_factory=list,
        description="已知的方面（可直接回答的部分）",
    )
    unknown_aspects: list[str] = Field(
        default_factory=list,
        description="未知的方面（需要进一步拆解的部分）",
    )
    reasoning: str = Field(
        default="",
        description="判断理由",
    )
    direct_answer_possible: bool = Field(
        default=False,
        description="是否能直接给出高质量回答而无需拆解",
    )


class TreeNodeState(str, Enum):
    """树节点的处理状态"""
    PENDING = "pending"
    ASSESSING = "assessing"
    DECOMPOSING = "decomposing"
    ANSWERING = "answering"
    SYNTHESIZING = "synthesizing"
    COMPLETED = "completed"
    FAILED = "failed"


class TreeNode(BaseModel):
    """递归拆解树的节点"""
    node_id: str = Field(..., description="节点唯一 ID")
    question: str = Field(..., description="本节点对应的问题")
    depth: int = Field(default=0, description="在树中的深度")
    parent_id: Optional[str] = Field(default=None, description="父节点 ID")
    children_ids: list[str] = Field(default_factory=list, description="子节点 ID 列表")

    state: TreeNodeState = Field(default=TreeNodeState.PENDING)
    knowledge_level: Optional[KnowledgeLevel] = Field(default=None)
    category_hint: str = Field(default="")

    direct_answer: str = Field(default="", description="若为已知问题，直接回答")
    synthesized_answer: str = Field(default="", description="若有子节点，综合子节点答案后的回答")
    context_from_siblings: str = Field(default="", description="来自兄弟节点的上下文")

    @property
    def final_answer(self) -> str:
        """获取最终答案：优先综合答案，其次直接答案"""
        return self.synthesized_answer or self.direct_answer

    @property
    def is_leaf(self) -> bool:
        return len(self.children_ids) == 0

    @property
    def is_known(self) -> bool:
        return self.knowledge_level == KnowledgeLevel.KNOWN


class SynthesisInput(BaseModel):
    """传给综合步骤的子问题+答案对"""
    question: str
    answer: str
    category_hint: str = ""


class BenchmarkQuestion(BaseModel):
    """跑分用的测试题"""
    question_id: str
    question: str
    reference_answer: str = Field(default="", description="参考答案（如有）")
    category: str = Field(default="general", description="题目类别")
    difficulty: str = Field(default="medium", description="难度：easy/medium/hard")


class BenchmarkResult(BaseModel):
    """单题跑分结果"""
    question_id: str
    question: str
    category: str = ""
    difficulty: str = ""
    base_answer: str = ""
    base_score: float = Field(default=0.0, description="基座模型得分 0~10")
    base_reasoning: str = ""
    pipeline_answer: str = ""
    pipeline_score: float = Field(default=0.0, description="应用流水线得分 0~10")
    pipeline_reasoning: str = ""
    decompose_depth: int = 0
    leaf_count: int = 0
    total_nodes: int = 0
    improvement: float = Field(default=0.0, description="流水线相对基座的提升分数")
