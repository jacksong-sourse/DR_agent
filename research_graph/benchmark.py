# -*- coding: utf-8 -*-
"""
应用级跑分框架：对比基座模型（单次直接回答）vs 流水线增强回答。

用法：
    python -m research_graph.benchmark [--questions N] [--out-dir DIR]
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research_graph.client import DeepSeekClient, parse_json_model
from research_graph.config import Settings
from research_graph.models import BenchmarkQuestion, BenchmarkResult
from research_graph.pipeline import TreeResearchPipeline
from research_graph import prompts

logger = logging.getLogger(__name__)


# ─── 跑分题库 ───
# 覆盖多种需要拆解才能回答好的复杂问题类型

BENCHMARK_QUESTIONS: list[BenchmarkQuestion] = [
    # ── 多步推理 ──
    BenchmarkQuestion(
        question_id="multi_step_1",
        question="一个水池有两个进水管和一个出水管。进水管A每小时注入3立方米水，进水管B每小时注入5立方米水，出水管每小时排出2立方米水。如果水池容量为120立方米，从空池开始，同时打开三个管子，需要多少小时才能注满水池？注满后如果关闭进水管A，水位每小时会下降多少？此时需要多久水池会完全排空？",
        reference_answer="净进水速率=3+5-2=6立方米/时，注满需120/6=20小时。关闭A后净速率=5-2=3立方米/时，水位不会下降反而继续维持/上升。若关闭B则净速率=3-2=1，不排空。若只开出水管则2立方米/时排空需60小时。",
        category="math_reasoning",
        difficulty="medium",
    ),
    BenchmarkQuestion(
        question_id="multi_step_2",
        question="小明从家出发去学校，先向北走了500米到达书店，再向东走了300米到达公园，然后向南走了200米到达学校。请问：(1)学校在小明家的什么方向？(2)小明家到学校的直线距离是多少米？(3)如果小明原路返回，总共走了多少米？",
        reference_answer="(1)学校在家的东北方向（北偏东）。(2)北方位移500-200=300米，东方位移300米，直线距离=sqrt(300²+300²)=300√2≈424.3米。(3)原路返回总距离=(500+300+200)×2=2000米。",
        category="math_reasoning",
        difficulty="medium",
    ),

    # ── 跨学科综合 ──
    BenchmarkQuestion(
        question_id="interdisciplinary_1",
        question="从物理学、化学、生物学和工程学的角度，分析为什么钢铁桥梁在寒冷地区需要特殊设计？包括热胀冷缩机制、金属疲劳、腐蚀化学、生物侵蚀以及工程解决方案。",
        reference_answer="需涵盖：热膨胀系数与伸缩缝设计、低温脆性转变（韧脆转变温度）、盐雾腐蚀电化学、冻融循环、除冰盐影响、生物膜腐蚀、具体工程措施如耐候钢/防腐涂层/预应力等。",
        category="interdisciplinary",
        difficulty="hard",
    ),

    # ── 因果链分析 ──
    BenchmarkQuestion(
        question_id="causal_chain_1",
        question="请详细分析「全球变暖→北极冰盖融化→海平面上升→沿海城市被淹→经济损失→国际冲突」这条因果链中每一步的具体机制、量化数据和不确定性因素。",
        reference_answer="需分步说明：温室效应机制与温升数据、冰盖融化速率（格陵兰/南极）、热膨胀与冰融化对海平面的贡献比、具体城市风险评估、经济损失估算方法（GDP/基础设施/人口迁移）、资源争夺与气候难民引发的地缘政治风险。每步标注不确定性。",
        category="causal_analysis",
        difficulty="hard",
    ),

    # ── 比较分析 ──
    BenchmarkQuestion(
        question_id="comparison_1",
        question="从技术架构、训练方法、推理能力、安全性、商业模式五个维度，对比分析GPT-4、Claude和开源大模型（如LLaMA系列）的优劣势。",
        reference_answer="需涵盖：Transformer架构差异（MoE vs Dense）、RLHF/DPO/Constitutional AI等训练方法对比、各模型在推理benchmark上的表现、安全对齐策略差异、API定价vs开源部署成本分析。",
        category="comparison",
        difficulty="hard",
    ),

    # ── 历史条件分析 ──
    BenchmarkQuestion(
        question_id="historical_1",
        question="如果郑和下西洋的规模和持续性与欧洲大航海时代相当（持续100年以上、建立海外殖民地），世界历史的走向会有哪些关键不同？请从经济、军事、文化、科技四个维度分析。",
        reference_answer="反事实推理，需基于当时中国的技术水平（造船/航海/火器）、经济结构（朝贡贸易vs商业资本主义）、政治体制（皇权集中vs分权竞争）、文化价值观（华夷秩序vs殖民扩张）等因素进行合理推演。",
        category="historical_analysis",
        difficulty="hard",
    ),

    # ── 系统设计 ──
    BenchmarkQuestion(
        question_id="system_design_1",
        question="设计一个城市级别的智能交通系统，要求：(1)实时交通流量监控与预测；(2)自适应信号灯控制；(3)应急车辆优先通行；(4)与自动驾驶车辆协同。请详细说明系统架构、关键算法、数据流、硬件部署方案和容错机制。",
        reference_answer="需涵盖：传感器层（摄像头/雷达/地磁）、边缘计算节点、中心平台架构、实时流处理（Kafka/Flink）、交通流预测（LSTM/GNN）、信号优化算法（强化学习/SCOOT/SCATS）、V2X通信协议、高可用设计等。",
        category="system_design",
        difficulty="hard",
    ),

    # ── 逻辑推理 ──
    BenchmarkQuestion(
        question_id="logic_1",
        question="有5个人（A、B、C、D、E）参加比赛，已知：(1)A的成绩比B好；(2)C的成绩不是最好也不是最差；(3)D的成绩比E好；(4)B的成绩比D好；(5)E的成绩不是最差的。请确定他们的排名顺序，并详细说明推理过程。",
        reference_answer="由(1)A>B，(4)B>D，(3)D>E得：A>B>D>E。C不是最好不是最差。E不是最差。所以C是最差，排序为A>B>D>E>C。验证：C最差(不是最好✓也需检查「不是最差」条件矛盾)——需仔细检查逻辑。",
        category="logic",
        difficulty="medium",
    ),
]


@dataclass
class JudgeScore:
    """评审官打分结果"""
    accuracy: float = 0.0
    completeness: float = 0.0
    depth: float = 0.0
    structure: float = 0.0
    usefulness: float = 0.0
    overall: float = 0.0
    reasoning: str = ""


def _parse_judge_score(text: str) -> JudgeScore:
    """解析评审官的 JSON 打分"""
    import re as _re

    text = text.strip()
    if text.startswith("```"):
        text = _re.sub(r"^```(?:json)?\s*", "", text, flags=_re.IGNORECASE)
        text = _re.sub(r"\s*```\s*$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = _re.search(r"\{[\s\S]*\}", text)
        if not m:
            return JudgeScore(reasoning="JSON 解析失败")
        data = json.loads(m.group(0))
    return JudgeScore(
        accuracy=float(data.get("accuracy", 0)),
        completeness=float(data.get("completeness", 0)),
        depth=float(data.get("depth", 0)),
        structure=float(data.get("structure", 0)),
        usefulness=float(data.get("usefulness", 0)),
        overall=float(data.get("overall", 0)),
        reasoning=data.get("reasoning", ""),
    )


class ApplicationBenchmark:
    """
    应用级跑分：对比基座模型直接回答 vs 「未知→已知」流水线增强回答。

    核心思路：
    - 基座模型：单次 API 调用，直接回答复杂问题
    - 应用流水线：通过递归拆解、知识评估、自底向上综合来回答
    - 用 LLM-as-Judge 评分对比
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = DeepSeekClient(settings)
        self.results: list[BenchmarkResult] = []

    def _base_model_answer(self, question: str) -> str:
        """基座模型直接回答（无拆解，单次调用）"""
        return self.client.complete(
            system="你是一个知识渊博的助手。请直接、全面地回答用户的问题。使用中文回答。",
            user=question,
            temperature=0.3,
            max_tokens=self.settings.max_tokens_answer,
        ).strip()

    def _pipeline_answer(self, question: str) -> tuple[str, dict]:
        """流水线增强回答"""
        pipe = TreeResearchPipeline(self.settings, client=self.client)
        answered, summary = pipe.run(question)
        stats = pipe._collect_tree_stats()
        return summary, stats

    def _judge_answer(self, question: str, answer: str, reference: str = "") -> JudgeScore:
        """用 LLM-as-Judge 评分"""
        raw = self.client.complete(
            system=prompts.SYSTEM_JUDGE,
            user=prompts.user_judge(question, answer, reference),
            temperature=0.1,
            max_tokens=4096,
        )
        return _parse_judge_score(raw)

    def run_single(self, bq: BenchmarkQuestion) -> BenchmarkResult:
        """对单道题跑分"""
        logger.info("=== 跑分开始: %s (%s) ===", bq.question_id, bq.category)
        result = BenchmarkResult(
            question_id=bq.question_id,
            question=bq.question,
            category=bq.category,
            difficulty=bq.difficulty,
        )

        # 1. 基座模型直接回答
        logger.info("[基座] 开始直接回答...")
        t0 = time.time()
        result.base_answer = self._base_model_answer(bq.question)
        base_time = time.time() - t0
        logger.info("[基座] 完成，耗时 %.1fs", base_time)

        # 2. 流水线增强回答
        logger.info("[流水线] 开始递归拆解回答...")
        t0 = time.time()
        result.pipeline_answer, stats = self._pipeline_answer(bq.question)
        pipe_time = time.time() - t0
        result.decompose_depth = stats.get("max_depth_reached", 0)
        result.leaf_count = stats.get("leaf_count", 0)
        result.total_nodes = stats.get("total_nodes", 0)
        logger.info("[流水线] 完成，耗时 %.1fs，节点数=%d", pipe_time, result.total_nodes)

        # 3. 评分
        logger.info("[评分] 评估基座模型回答...")
        base_score = self._judge_answer(bq.question, result.base_answer, bq.reference_answer)
        result.base_score = base_score.overall
        result.base_reasoning = base_score.reasoning

        logger.info("[评分] 评估流水线回答...")
        pipe_score = self._judge_answer(bq.question, result.pipeline_answer, bq.reference_answer)
        result.pipeline_score = pipe_score.overall
        result.pipeline_reasoning = pipe_score.reasoning

        result.improvement = result.pipeline_score - result.base_score
        logger.info(
            "=== 跑分完成: %s | 基座=%.1f 流水线=%.1f 提升=%+.1f ===",
            bq.question_id, result.base_score, result.pipeline_score, result.improvement,
        )
        return result

    def run_all(
        self,
        questions: list[BenchmarkQuestion] | None = None,
        max_questions: int | None = None,
    ) -> list[BenchmarkResult]:
        """跑所有题"""
        qs = questions or BENCHMARK_QUESTIONS
        if max_questions:
            qs = qs[:max_questions]

        self.results = []
        for bq in qs:
            try:
                result = self.run_single(bq)
                self.results.append(result)
            except Exception:
                logger.exception("跑分失败: %s", bq.question_id)
        return self.results

    def generate_report(self, out_dir: Path | None = None) -> str:
        """生成跑分报告"""
        if not self.results:
            return "没有跑分结果。"

        lines: list[str] = []
        lines.append("# 应用级跑分报告")
        lines.append("")
        lines.append(f"**模型**: {self.settings.model}")
        lines.append(f"**时间**: {datetime.now(timezone.utc).isoformat()}")
        lines.append(f"**题目数**: {len(self.results)}")
        lines.append("")

        # 总体统计
        base_avg = sum(r.base_score for r in self.results) / len(self.results)
        pipe_avg = sum(r.pipeline_score for r in self.results) / len(self.results)
        imp_avg = sum(r.improvement for r in self.results) / len(self.results)
        win_count = sum(1 for r in self.results if r.improvement > 0)
        tie_count = sum(1 for r in self.results if r.improvement == 0)
        lose_count = sum(1 for r in self.results if r.improvement < 0)

        lines.append("## 总体结果")
        lines.append("")
        lines.append(f"| 指标 | 基座模型 | 流水线增强 | 提升 |")
        lines.append(f"|------|---------|-----------|------|")
        lines.append(f"| 平均得分 | {base_avg:.2f} | {pipe_avg:.2f} | {imp_avg:+.2f} |")
        lines.append(f"| 胜/平/负 | - | {win_count}胜/{tie_count}平/{lose_count}负 | - |")
        lines.append("")

        # 按类别统计
        categories: dict[str, list[BenchmarkResult]] = {}
        for r in self.results:
            categories.setdefault(r.category, []).append(r)

        lines.append("## 按类别统计")
        lines.append("")
        lines.append("| 类别 | 题数 | 基座平均 | 流水线平均 | 平均提升 |")
        lines.append("|------|------|---------|-----------|---------|")
        for cat, cat_results in categories.items():
            n = len(cat_results)
            b = sum(r.base_score for r in cat_results) / n
            p = sum(r.pipeline_score for r in cat_results) / n
            imp = sum(r.improvement for r in cat_results) / n
            lines.append(f"| {cat} | {n} | {b:.2f} | {p:.2f} | {imp:+.2f} |")
        lines.append("")

        # 详细结果
        lines.append("## 详细结果")
        lines.append("")
        for r in self.results:
            lines.append(f"### {r.question_id} ({r.category}, {r.difficulty})")
            lines.append("")
            lines.append(f"**问题**: {r.question[:100]}...")
            lines.append(f"**基座得分**: {r.base_score:.1f} | **流水线得分**: {r.pipeline_score:.1f} | **提升**: {r.improvement:+.1f}")
            lines.append(f"**树深度**: {r.decompose_depth} | **叶子数**: {r.leaf_count} | **总节点数**: {r.total_nodes}")
            lines.append("")
            lines.append(f"**基座评价**: {r.base_reasoning}")
            lines.append(f"**流水线评价**: {r.pipeline_reasoning}")
            lines.append("")
            lines.append("---")
            lines.append("")

        report = "\n".join(lines)

        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            report_path = out_dir / f"benchmark_report_{stamp}.md"
            report_path.write_text(report, encoding="utf-8")
            # 保存原始数据
            data_path = out_dir / f"benchmark_data_{stamp}.json"
            data_path.write_text(
                json.dumps(
                    [r.model_dump() for r in self.results],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            logger.info("报告已保存: %s", report_path)

        return report


def run_benchmark_cli() -> None:
    """CLI 入口"""
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="DR_agent 应用级跑分")
    parser.add_argument("--questions", type=int, default=None, help="跑分题目数量（默认全部）")
    parser.add_argument("--out-dir", type=str, default="benchmark_output", help="输出目录")
    args = parser.parse_args()

    try:
        settings = Settings.from_env()
    except RuntimeError as e:
        print(f"配置错误: {e}", file=sys.stderr)
        sys.exit(2)

    bench = ApplicationBenchmark(settings)
    bench.run_all(max_questions=args.questions)
    report = bench.generate_report(out_dir=Path(args.out_dir))
    print(report)


if __name__ == "__main__":
    run_benchmark_cli()
