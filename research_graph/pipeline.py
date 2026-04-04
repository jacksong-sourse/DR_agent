from __future__ import annotations

import json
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
from research_graph.models import AnsweredLeaf, DecomposeOutput, ValidateOutput
from research_graph import prompts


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
