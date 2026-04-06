from __future__ import annotations

import json
import logging
import re
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from research_graph.client import DeepSeekClient
from research_graph.config import Settings
from research_graph.models import (
    AnsweredLeaf,
    DecomposeOutput,
    KnowledgeAssessment,
    KnowledgeLevel,
    TreeNode,
    TreeNodeState,
    ValidateOutput,
)
from research_graph import prompts

logger = logging.getLogger(__name__)


def _normalize_key(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t[:2000]


# 总编辑输出中需整段丢弃的附录（从该标题行起截断）
_SUMMARY_APPENDIX_HEADINGS = (
    "参考知识",
    "文档与脚注对照",
    "脚注对照",
    "参考文献",
    "脚注",
    "引用与脚注",
)


def _markdown_heading_title(line: str) -> str:
    s = line.strip()
    if not s.startswith("#"):
        return ""
    return re.sub(r"^#+\s*", "", s).strip()


def _is_appendix_heading_line(line: str) -> bool:
    title = _markdown_heading_title(line)
    if not title:
        return False
    for kw in _SUMMARY_APPENDIX_HEADINGS:
        if title == kw:
            return True
        if title.startswith(kw + " ") or title.startswith(kw + "：") or title.startswith(kw + ":"):
            return True
        if title.startswith(kw + "（"):
            return True
    return False


def _strip_leading_body_heading(lines: list[str]) -> list[str]:
    """去掉模型自行添加的「正文」标题行，只保留实质内容。"""
    out = list(lines)
    while out:
        b0 = out[0].strip()
        if re.fullmatch(r"(\*\*)?正文(\*\*)?", b0):
            out.pop(0)
            while out and not out[0].strip():
                out.pop(0)
            continue
        if re.fullmatch(r"#{1,6}\s*正文\s*", b0):
            out.pop(0)
            while out and not out[0].strip():
                out.pop(0)
            continue
        break
    return out


def sanitize_summary_output(text: str) -> str:
    """
    删除模型常见的「脚注角标」与附录块，只保留正文：
    - 从「参考知识」「文档与脚注对照」等 Markdown 标题起截断后续全文；
    - 去掉 **[n]**、 [n] 式编号引用；
    - 去掉开头的「正文」装饰标题行。
    """
    text = (text or "").strip()
    if not text:
        return text
    lines = text.splitlines()
    cutoff = len(lines)
    for i, line in enumerate(lines):
        if _is_appendix_heading_line(line):
            cutoff = i
            break
    lines = lines[:cutoff]
    lines = _strip_leading_body_heading(lines)
    body = "\n".join(lines)
    body = re.sub(r"\*\*\[(\d+)\]\*\*", "", body)
    body = re.sub(r"\[(\d+)\]", "", body)
    cleaned: list[str] = []
    for ln in body.splitlines():
        ln = re.sub(r" {2,}", " ", ln).rstrip()
        cleaned.append(ln)
    return "\n".join(cleaned).strip()


@dataclass
class RunManifest:
    root_question: str
    started_at: str
    settings_snapshot: dict
    decompose_log: list[dict] = field(default_factory=list)
    validate_log: list[dict] = field(default_factory=list)
    leaves: list[dict] = field(default_factory=list)
    answers: list[dict] = field(default_factory=list)
    summary: str = ""
    finished_at: str = ""

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.__dict__, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


class ResearchPipeline:
    """原始流水线（BFS 拆解 → 验证 → 并行回答 → 总结），保留用于兼容。"""

    def __init__(self, settings: Settings, client: DeepSeekClient | None = None) -> None:
        self.settings = settings
        self.client = client or DeepSeekClient(settings)
        self.manifest = RunManifest(
            root_question="",
            started_at="",
            settings_snapshot={},
        )

    def _decompose(self, parent: str, depth: int) -> DecomposeOutput:
        user = prompts.user_decompose(
            parent,
            depth=depth,
            max_siblings_hint=self.settings.max_subquestions_per_call,
        )
        out = self.client.complete_json(
            system=prompts.SYSTEM_DECOMPOSE,
            user=user,
            temperature=self.settings.temperature_decompose,
            model=DecomposeOutput,
            max_tokens=self.settings.max_tokens_decompose,
        )
        self.manifest.decompose_log.append(
            {"parent": parent, "depth": depth, "items": [i.model_dump() for i in out.items]}
        )
        return out

    def _validate(self, question: str) -> ValidateOutput:
        out = self.client.complete_json(
            system=prompts.SYSTEM_VALIDATE,
            user=prompts.user_validate(question),
            temperature=self.settings.temperature_validate,
            model=ValidateOutput,
            max_tokens=self.settings.max_tokens_validate,
        )
        self.manifest.validate_log.append(
            {
                "question": question,
                "pass": out.pass_,
                "category_hint": out.category_hint,
                "reason": out.reason,
                "suggested_rewrite": out.suggested_rewrite,
            }
        )
        return out

    def _validate_to_pending(self, q: str, pending: list[tuple[str, str, str]]) -> None:
        """验证通过（或改写后通过）则加入 pending。"""
        v = self._validate(q)
        if v.pass_:
            pending.append((str(uuid.uuid4()), q, v.category_hint))
            return
        if v.suggested_rewrite and v.suggested_rewrite.strip():
            w = v.suggested_rewrite.strip()
            v2 = self._validate(w)
            if v2.pass_:
                pending.append((str(uuid.uuid4()), w, v2.category_hint))

    def _answer_one(self, qid: str, question: str, category_hint: str) -> AnsweredLeaf:
        text = self.client.complete(
            system=prompts.SYSTEM_ANSWER,
            user=prompts.user_answer(question, category_hint),
            temperature=self.settings.temperature_answer,
            max_tokens=self.settings.max_tokens_answer,
        )
        return AnsweredLeaf(question_id=qid, question=question, answer=text.strip(), category_hint=category_hint)

    def expand_and_collect_leaves(self, root: str) -> list[AnsweredLeaf]:
        """BFS 直至队列为空。子问题入队数达上限时不再向下拆，改为对当前节点做叶子验证，避免整段队列被丢弃导致 0 叶子。"""
        settings = self.settings
        seen: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(root, 0)])
        pending: list[tuple[str, str, str]] = []  # (id, question, category_hint)
        child_enqueued = 0

        while queue:
            q, depth = queue.popleft()
            key = _normalize_key(q)
            if key in seen:
                continue
            seen.add(key)

            if depth >= settings.max_depth:
                self._validate_to_pending(q, pending)
                continue

            if child_enqueued >= settings.max_total_questions:
                self._validate_to_pending(q, pending)
                continue

            dec = self._decompose(q, depth)
            children = [it.text.strip() for it in dec.items if it.text.strip()]
            children = children[: settings.max_subquestions_per_call]

            if not children:
                self._validate_to_pending(q, pending)
                continue

            for c in children:
                if child_enqueued >= settings.max_total_questions:
                    break
                queue.append((c, depth + 1))
                child_enqueued += 1

        if not pending:
            self._validate_to_pending(root, pending)
        if not pending:
            pending.append(
                (
                    str(uuid.uuid4()),
                    root,
                    "兜底：验证未通过仍作答（请显式列出前提与不确定处）",
                )
            )

        for qid, qtext, cat in pending:
            self.manifest.leaves.append(
                {"id": qid, "question": qtext, "category_hint": cat}
            )

        # 转为 AnsweredLeaf 占位（答案稍后填充）
        return [
            AnsweredLeaf(question_id=x[0], question=x[1], answer="", category_hint=x[2])
            for x in pending
        ]

    def answer_parallel(
        self,
        leaves: list[AnsweredLeaf],
        on_progress: Callable[[int, int], None] | None = None,
    ) -> list[AnsweredLeaf]:
        if not leaves:
            return []
        n = len(leaves)
        results: dict[str, AnsweredLeaf] = {}
        with ThreadPoolExecutor(max_workers=self.settings.answer_concurrency) as ex:
            futs = {
                ex.submit(self._answer_one, leaf.question_id, leaf.question, leaf.category_hint): leaf.question_id
                for leaf in leaves
            }
            done = 0
            for fut in as_completed(futs):
                qid = futs[fut]
                results[qid] = fut.result()
                done += 1
                if on_progress:
                    on_progress(done, n)
        ordered = [results[leaf.question_id] for leaf in leaves]
        self.manifest.answers = [a.model_dump() for a in ordered]
        return ordered

    def summarize(self, root: str, answered: list[AnsweredLeaf]) -> str:
        blocks: list[str] = []
        n = 0
        for a in answered:
            ans = (a.answer or "").strip()
            if not ans:
                continue
            n += 1
            blocks.append(
                f"—— 材料块 {n} ——\n"
                f"问题：{a.question}\n类型提示：{a.category_hint}\n回答：{ans}\n"
            )
        if not blocks:
            qa = (
                "（当前没有任何非空回答。请写一段正文说明：流水线未产生子问题答案、可能原因与重试建议；"
                "不要使用脚注或附录结构。）"
            )
        else:
            qa = "\n".join(blocks)
        raw = self.client.complete(
            system=prompts.SYSTEM_SUMMARY,
            user=prompts.user_summary(root, qa),
            temperature=self.settings.temperature_summary,
            max_tokens=self.settings.max_tokens_summary,
        )
        summary = sanitize_summary_output(raw)
        self.manifest.summary = summary
        return summary

    def run(
        self,
        root_question: str,
        out_dir: Path | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[list[AnsweredLeaf], str]:
        self.manifest = RunManifest(
            root_question=root_question,
            started_at=datetime.now(timezone.utc).isoformat(),
            settings_snapshot={
                "model": self.settings.model,
                "max_depth": self.settings.max_depth,
                "max_total_questions": self.settings.max_total_questions,
                "max_subquestions_per_call": self.settings.max_subquestions_per_call,
                "answer_concurrency": self.settings.answer_concurrency,
                "max_tokens_decompose": self.settings.max_tokens_decompose,
                "max_tokens_validate": self.settings.max_tokens_validate,
                "max_tokens_answer": self.settings.max_tokens_answer,
                "max_tokens_summary": self.settings.max_tokens_summary,
            },
        )
        leaves = self.expand_and_collect_leaves(root_question)
        answered = self.answer_parallel(leaves, on_progress=on_progress)
        summary = self.summarize(root_question, answered)
        self.manifest.finished_at = datetime.now(timezone.utc).isoformat()
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            self.manifest.save(out_dir / f"run_{stamp}.json")
            (out_dir / f"summary_{stamp}.md").write_text(summary, encoding="utf-8")
        return answered, summary


# ─────────────────────────────────────────────────────────────────────
# 新增：完整的「未知→已知」递归拆解流水线
# ─────────────────────────────────────────────────────────────────────


class TreeResearchPipeline:
    """
    完整实现用户的核心方法论：
    将 AI 无法完成的复杂任务（未知）→ 在可拆解的范围内逐步拆解为小目标 →
    每个小目标分解成现有知识（已知）→ 自底向上综合 → 最终大问题解决。

    核心流程：
    1. 知识评估（assess）：判断问题是已知/部分已知/未知
    2. 已知 → 直接回答
    3. 未知/部分已知 → 拆解为子问题 → 对每个子问题递归执行步骤 1
    4. 所有子问题解决后 → 自底向上综合（synthesize）得到父问题答案
    5. 递归回溯到根节点 → 最终总结
    """

    def __init__(self, settings: Settings, client: DeepSeekClient | None = None) -> None:
        self.settings = settings
        self.client = client or DeepSeekClient(settings)
        self.nodes: dict[str, TreeNode] = {}
        self.manifest = RunManifest(
            root_question="",
            started_at="",
            settings_snapshot={},
        )
        self._total_nodes = 0
        self._max_total_nodes = settings.max_total_questions

    # ── 核心步骤 1：知识评估 ──

    def _assess(self, question: str, context: str = "") -> KnowledgeAssessment:
        """评估问题是已知/部分已知/未知"""
        out = self.client.complete_json(
            system=prompts.SYSTEM_ASSESS,
            user=prompts.user_assess(question, context),
            temperature=self.settings.temperature_validate,
            model=KnowledgeAssessment,
            max_tokens=self.settings.max_tokens_validate,
        )
        logger.info("assess [%s]: level=%s conf=%.2f", question[:60], out.level, out.confidence)
        return out

    # ── 核心步骤 2：拆解 ──

    def _decompose(self, parent: str, depth: int) -> DecomposeOutput:
        """将未知问题拆解为子问题"""
        user = prompts.user_decompose(
            parent,
            depth=depth,
            max_siblings_hint=self.settings.max_subquestions_per_call,
        )
        out = self.client.complete_json(
            system=prompts.SYSTEM_DECOMPOSE,
            user=user,
            temperature=self.settings.temperature_decompose,
            model=DecomposeOutput,
            max_tokens=self.settings.max_tokens_decompose,
        )
        self.manifest.decompose_log.append(
            {"parent": parent, "depth": depth, "items": [i.model_dump() for i in out.items]}
        )
        return out

    # ── 核心步骤 3：验证 ──

    def _validate(self, question: str) -> ValidateOutput:
        out = self.client.complete_json(
            system=prompts.SYSTEM_VALIDATE,
            user=prompts.user_validate(question),
            temperature=self.settings.temperature_validate,
            model=ValidateOutput,
            max_tokens=self.settings.max_tokens_validate,
        )
        self.manifest.validate_log.append(
            {
                "question": question,
                "pass": out.pass_,
                "category_hint": out.category_hint,
                "reason": out.reason,
                "suggested_rewrite": out.suggested_rewrite,
            }
        )
        return out

    # ── 核心步骤 4：直接回答已知问题 ──

    def _answer_known(self, question: str, category_hint: str, context: str = "") -> str:
        """直接回答一个已知问题，可附带上下文"""
        ctx_suffix = ""
        if context:
            ctx_suffix = f"\n\n已有相关上下文：\n{context}"
        text = self.client.complete(
            system=prompts.SYSTEM_ANSWER,
            user=prompts.user_answer(question, category_hint) + ctx_suffix,
            temperature=self.settings.temperature_answer,
            max_tokens=self.settings.max_tokens_answer,
        )
        return text.strip()

    # ── 核心步骤 5：自底向上综合 ──

    def _synthesize(self, parent_question: str, child_answers: list[tuple[str, str]], context: str = "") -> str:
        """将子问题的答案综合为对父问题的回答"""
        raw = self.client.complete(
            system=prompts.SYSTEM_SYNTHESIZE,
            user=prompts.user_synthesize(parent_question, child_answers, context),
            temperature=self.settings.temperature_summary,
            max_tokens=self.settings.max_tokens_summary,
        )
        return sanitize_summary_output(raw)

    # ── 递归求解核心 ──

    def _create_node(self, question: str, depth: int, parent_id: str | None = None) -> TreeNode:
        """创建树节点"""
        node_id = str(uuid.uuid4())
        node = TreeNode(
            node_id=node_id,
            question=question,
            depth=depth,
            parent_id=parent_id,
        )
        self.nodes[node_id] = node
        self._total_nodes += 1
        return node

    def _build_sibling_context(self, node: TreeNode) -> str:
        """收集已完成的兄弟节点答案作为渐进式上下文"""
        if node.parent_id is None:
            return ""
        parent = self.nodes.get(node.parent_id)
        if parent is None:
            return ""
        parts: list[str] = []
        for sib_id in parent.children_ids:
            if sib_id == node.node_id:
                continue
            sib = self.nodes.get(sib_id)
            if sib is None or sib.state != TreeNodeState.COMPLETED:
                continue
            answer = sib.final_answer
            if answer:
                parts.append(f"[已解决] {sib.question}：{answer[:500]}")
        return "\n".join(parts) if parts else ""

    def _solve_node(self, node: TreeNode) -> None:
        """
        递归求解一个节点：
        1. 评估知识状态
        2. 已知 → 直接回答
        3. 未知/部分已知 → 拆解 → 递归子节点 → 综合
        """
        # 安全限制
        if self._total_nodes > self._max_total_nodes:
            logger.warning("节点总数已达上限 %d，强制作为叶子回答", self._max_total_nodes)
            node.state = TreeNodeState.ANSWERING
            node.knowledge_level = KnowledgeLevel.KNOWN
            context = self._build_sibling_context(node)
            node.direct_answer = self._answer_known(node.question, node.category_hint, context)
            node.state = TreeNodeState.COMPLETED
            return

        if node.depth >= self.settings.max_depth:
            logger.info("达到最大深度 %d，强制回答: %s", self.settings.max_depth, node.question[:60])
            node.state = TreeNodeState.ANSWERING
            node.knowledge_level = KnowledgeLevel.KNOWN
            context = self._build_sibling_context(node)
            node.direct_answer = self._answer_known(node.question, node.category_hint, context)
            node.state = TreeNodeState.COMPLETED
            return

        # 步骤 1：知识评估（如果父节点已预评估过则复用结果，避免重复 API 调用）
        if getattr(node, '_pre_assessed', False):
            assessment = node._assessment_result  # type: ignore[attr-defined]
            context = self._build_sibling_context(node)
        else:
            node.state = TreeNodeState.ASSESSING
            context = self._build_sibling_context(node)
            assessment = self._assess(node.question, context)
            node.knowledge_level = assessment.level

        # 步骤 2：已知 → 直接回答
        if assessment.level == KnowledgeLevel.KNOWN or assessment.direct_answer_possible:
            logger.info("已知问题，直接回答: %s", node.question[:60])
            node.state = TreeNodeState.ANSWERING
            # 验证一下
            v = self._validate(node.question)
            node.category_hint = v.category_hint
            question_to_answer = node.question
            if not v.pass_ and v.suggested_rewrite:
                question_to_answer = v.suggested_rewrite.strip()
            node.direct_answer = self._answer_known(question_to_answer, node.category_hint, context)
            node.state = TreeNodeState.COMPLETED
            self.manifest.leaves.append({
                "id": node.node_id,
                "question": node.question,
                "category_hint": node.category_hint,
                "knowledge_level": assessment.level.value,
            })
            return

        # 步骤 3：未知/部分已知 → 拆解
        logger.info("未知问题，开始拆解: %s", node.question[:60])
        node.state = TreeNodeState.DECOMPOSING
        dec = self._decompose(node.question, node.depth)
        children_texts = [it.text.strip() for it in dec.items if it.text.strip()]
        children_texts = children_texts[: self.settings.max_subquestions_per_call]

        if not children_texts:
            # 无法拆解，强制作为已知回答
            logger.info("无法拆解，强制回答: %s", node.question[:60])
            node.state = TreeNodeState.ANSWERING
            v = self._validate(node.question)
            node.category_hint = v.category_hint
            node.direct_answer = self._answer_known(node.question, node.category_hint, context)
            node.state = TreeNodeState.COMPLETED
            self.manifest.leaves.append({
                "id": node.node_id,
                "question": node.question,
                "category_hint": node.category_hint,
                "knowledge_level": "forced_known",
            })
            return

        # 创建子节点
        child_nodes: list[TreeNode] = []
        for ct in children_texts:
            if self._total_nodes >= self._max_total_nodes:
                break
            child = self._create_node(ct, node.depth + 1, parent_id=node.node_id)
            node.children_ids.append(child.node_id)
            child_nodes.append(child)

        # 步骤 4：递归求解子节点（带渐进式上下文）
        # 对同深度的子节点可以并行回答已知问题
        known_children: list[TreeNode] = []
        unknown_children: list[TreeNode] = []

        # 先快速评估所有子节点，分为已知和未知
        for child in child_nodes:
            child.state = TreeNodeState.ASSESSING
            child_ctx = self._build_sibling_context(child)
            try:
                child_assessment = self._assess(child.question, child_ctx)
                child.knowledge_level = child_assessment.level
                # 标记是否可直接回答，避免 _solve_node 中重复评估
                child._pre_assessed = True  # type: ignore[attr-defined]
                child._assessment_result = child_assessment  # type: ignore[attr-defined]
                if child_assessment.level == KnowledgeLevel.KNOWN or child_assessment.direct_answer_possible:
                    known_children.append(child)
                else:
                    unknown_children.append(child)
            except Exception:
                logger.exception("评估子节点失败: %s", child.question[:60])
                unknown_children.append(child)

        # 并行回答已知子问题
        if known_children:
            self._answer_known_children_parallel(known_children)

        # 串行递归求解未知子问题（每解决一个，其兄弟可获得上下文）
        for child in unknown_children:
            try:
                self._solve_node(child)
            except Exception:
                logger.exception("求解子节点失败: %s", child.question[:60])
                child.state = TreeNodeState.FAILED
                child.direct_answer = f"（求解失败：{child.question}）"

        # 步骤 5：自底向上综合
        node.state = TreeNodeState.SYNTHESIZING
        child_answers: list[tuple[str, str]] = []
        for child in child_nodes:
            answer = child.final_answer
            if answer:
                child_answers.append((child.question, answer))

        if child_answers:
            node.synthesized_answer = self._synthesize(node.question, child_answers, context)
        else:
            # 所有子节点都失败了，兜底直接回答
            node.direct_answer = self._answer_known(node.question, node.category_hint, context)

        node.state = TreeNodeState.COMPLETED

    def _answer_known_children_parallel(self, children: list[TreeNode]) -> None:
        """并行回答多个已知子问题"""
        def _answer_child(child: TreeNode) -> None:
            child.state = TreeNodeState.ANSWERING
            v = self._validate(child.question)
            child.category_hint = v.category_hint
            question_to_answer = child.question
            if not v.pass_ and v.suggested_rewrite:
                question_to_answer = v.suggested_rewrite.strip()
            ctx = self._build_sibling_context(child)
            child.direct_answer = self._answer_known(question_to_answer, child.category_hint, ctx)
            child.state = TreeNodeState.COMPLETED
            self.manifest.leaves.append({
                "id": child.node_id,
                "question": child.question,
                "category_hint": child.category_hint,
                "knowledge_level": "known",
            })

        with ThreadPoolExecutor(max_workers=self.settings.answer_concurrency) as ex:
            futs = {ex.submit(_answer_child, c): c for c in children}
            for fut in as_completed(futs):
                child = futs[fut]
                try:
                    fut.result()
                except Exception:
                    logger.exception("并行回答失败: %s", child.question[:60])
                    child.direct_answer = f"（回答失败：{child.question}）"
                    child.state = TreeNodeState.FAILED

    # ── 收集统计 ──

    def collect_tree_stats(self) -> dict:
        """收集树的统计信息（公开接口，供 benchmark 等外部模块使用）"""
        max_depth = 0
        leaf_count = 0
        known_count = 0
        unknown_count = 0

        for node in self.nodes.values():
            max_depth = max(max_depth, node.depth)
            if node.is_leaf:
                leaf_count += 1
            if node.knowledge_level == KnowledgeLevel.KNOWN:
                known_count += 1
            elif node.knowledge_level in (KnowledgeLevel.UNKNOWN, KnowledgeLevel.PARTIALLY_KNOWN):
                unknown_count += 1

        return {
            "total_nodes": len(self.nodes),
            "max_depth_reached": max_depth,
            "leaf_count": leaf_count,
            "known_count": known_count,
            "unknown_decomposed_count": unknown_count,
        }

    def _tree_to_dict(self, node_id: str) -> dict:
        """将树结构序列化为字典（用于日志）"""
        node = self.nodes[node_id]
        result: dict = {
            "node_id": node.node_id,
            "question": node.question,
            "depth": node.depth,
            "knowledge_level": node.knowledge_level.value if node.knowledge_level else None,
            "state": node.state.value,
            "has_answer": bool(node.final_answer),
        }
        if node.children_ids:
            result["children"] = [self._tree_to_dict(cid) for cid in node.children_ids if cid in self.nodes]
        return result

    # ── 公开接口 ──

    def run(
        self,
        root_question: str,
        out_dir: Path | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[list[AnsweredLeaf], str]:
        """
        运行完整的「未知→已知」递归拆解流水线。

        返回值与 ResearchPipeline.run 兼容：(answered_leaves, summary)
        """
        self.nodes.clear()
        self._total_nodes = 0
        self.manifest = RunManifest(
            root_question=root_question,
            started_at=datetime.now(timezone.utc).isoformat(),
            settings_snapshot={
                "model": self.settings.model,
                "max_depth": self.settings.max_depth,
                "max_total_questions": self.settings.max_total_questions,
                "max_subquestions_per_call": self.settings.max_subquestions_per_call,
                "answer_concurrency": self.settings.answer_concurrency,
                "pipeline_type": "tree_recursive_unknown_to_known",
            },
        )

        # 创建根节点并递归求解
        root_node = self._create_node(root_question, depth=0)
        self._solve_node(root_node)

        # 收集所有叶子节点的回答（兼容旧接口）
        answered: list[AnsweredLeaf] = []
        for node in self.nodes.values():
            if node.is_leaf and node.state == TreeNodeState.COMPLETED:
                answered.append(AnsweredLeaf(
                    question_id=node.node_id,
                    question=node.question,
                    answer=node.final_answer,
                    category_hint=node.category_hint,
                ))
        self.manifest.answers = [a.model_dump() for a in answered]

        # 最终总结 = 根节点的综合答案
        summary = sanitize_summary_output(root_node.final_answer)
        self.manifest.summary = summary

        # 保存树统计
        tree_stats = self.collect_tree_stats()
        self.manifest.settings_snapshot["tree_stats"] = tree_stats

        self.manifest.finished_at = datetime.now(timezone.utc).isoformat()

        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            self.manifest.save(out_dir / f"run_{stamp}.json")
            (out_dir / f"summary_{stamp}.md").write_text(summary, encoding="utf-8")
            # 保存树结构
            tree_data = self._tree_to_dict(root_node.node_id)
            tree_path = out_dir / f"tree_{stamp}.json"
            tree_path.write_text(
                json.dumps(tree_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        return answered, summary
