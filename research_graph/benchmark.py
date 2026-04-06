# -*- coding: utf-8 -*-
"""
Standard benchmark framework using GSM8K, MMLU, MATH datasets.
Compare base model direct answer vs Unknown->Known pipeline-enhanced answer.

Usage:
    python -m research_graph.benchmark --bench gsm8k --samples 50
    python -m research_graph.benchmark --bench mmlu --samples 50
    python -m research_graph.benchmark --bench all --samples 20
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from research_graph.client import DeepSeekClient
from research_graph.config import Settings
from research_graph.pipeline import TreeResearchPipeline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Standard benchmark dataset loaders
# ---------------------------------------------------------------------------


def _load_gsm8k(n: int) -> list[dict]:
    """Load GSM8K test set (math reasoning)."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    samples: list[dict] = []
    for i, item in enumerate(ds):
        if i >= n:
            break
        answer_text: str = item["answer"]
        final = answer_text.split("####")[-1].strip() if "####" in answer_text else answer_text
        samples.append(
            {
                "id": f"gsm8k_{i}",
                "question": item["question"],
                "reference_answer": final,
                "full_solution": answer_text,
                "benchmark": "GSM8K",
                "category": "math_reasoning",
            }
        )
    return samples


def _load_mmlu(n: int) -> list[dict]:
    """Load MMLU test set (multi-subject knowledge)."""
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    samples: list[dict] = []
    choice_map = {0: "A", 1: "B", 2: "C", 3: "D"}
    for i, item in enumerate(ds):
        if i >= n:
            break
        choices = item["choices"]
        correct_idx = item["answer"]
        correct_letter = choice_map.get(correct_idx, str(correct_idx))
        question_text = item["question"] + "\n"
        for j, c in enumerate(choices):
            question_text += f"{choice_map[j]}. {c}\n"
        samples.append(
            {
                "id": f"mmlu_{i}",
                "question": question_text.strip(),
                "reference_answer": correct_letter,
                "subject": item.get("subject", "unknown"),
                "benchmark": "MMLU",
                "category": "knowledge",
            }
        )
    return samples


def _load_math(n: int) -> list[dict]:
    """Load MATH test set (competition math)."""
    from datasets import load_dataset

    ds = load_dataset("lighteval/MATH", "all", split="test", trust_remote_code=True)
    samples: list[dict] = []
    for i, item in enumerate(ds):
        if i >= n:
            break
        solution = item.get("solution", "")
        boxed_match = re.search(r"\\boxed\{(.+?)\}", solution)
        final = boxed_match.group(1) if boxed_match else solution
        samples.append(
            {
                "id": f"math_{i}",
                "question": item["problem"],
                "reference_answer": final,
                "full_solution": solution,
                "level": item.get("level", ""),
                "type": item.get("type", ""),
                "benchmark": "MATH",
                "category": "competition_math",
            }
        )
    return samples


# ---------------------------------------------------------------------------
# Answer extraction helpers
# ---------------------------------------------------------------------------


def _extract_number(text: str) -> str | None:
    """Extract the final numeric answer from model output."""
    # Pattern: #### <number>
    m = re.search(r"####\s*([\-\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    # Pattern: "answer is/:" or Chinese equivalent
    m = re.search(
        r"(?:answer[\s]*(?:is|:)[\s]*|\u7b54\u6848[\s\u662f\u4e3a\uff1a:]\s*)([\-\d,\.]+)",
        text,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).replace(",", "").strip()
    # Fallback: last standalone number in the text
    nums = re.findall(r"(?<![a-zA-Z])(-?\d[\d,]*\.?\d*)(?![a-zA-Z])", text)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


def _extract_choice(text: str) -> str | None:
    """Extract a multiple-choice letter (A/B/C/D) from model output."""
    # "Answer is/: X" pattern
    m = re.search(r"[Aa]nswer[\s]*(?:is|:)[\s]*\(?([A-Da-d])\)?", text)
    if m:
        return m.group(1).upper()
    # Chinese pattern
    m = re.search(r"\u7b54\u6848[\s\u662f\u4e3a\uff1a:]\s*\(?([A-Da-d])\)?", text)
    if m:
        return m.group(1).upper()
    # Last standalone letter at end of text
    m = re.search(r"\b([A-D])\b\s*[\u3002\.\n]?\s*$", text.strip())
    if m:
        return m.group(1)
    # Fallback: last capital A-D in text
    choices_found = re.findall(r"\b([A-D])\b", text)
    if choices_found:
        return choices_found[-1]
    return None


def _normalize_number(s: str) -> float | None:
    """Try to convert *s* to a float."""
    s = s.strip().replace(",", "").replace(" ", "")
    m = re.match(r"^(-?\d+)/(\d+)$", s)
    if m:
        denom = int(m.group(2))
        if denom == 0:
            return None
        return int(m.group(1)) / denom
    try:
        return float(s)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Answer-correctness checkers
# ---------------------------------------------------------------------------


def _check_gsm8k_answer(model_output: str, reference: str) -> bool:
    """Check GSM8K answer correctness (numeric comparison)."""
    extracted = _extract_number(model_output)
    if extracted is None:
        return False
    ref_num = _normalize_number(reference)
    ext_num = _normalize_number(extracted)
    if ref_num is None or ext_num is None:
        return extracted.strip() == reference.strip()
    return abs(ref_num - ext_num) < 1e-3


def _check_mmlu_answer(model_output: str, reference: str) -> bool:
    """Check MMLU answer correctness (letter comparison)."""
    extracted = _extract_choice(model_output)
    if extracted is None:
        return False
    return extracted.upper() == reference.upper()


def _check_math_answer(model_output: str, reference: str) -> bool:
    """Check MATH answer correctness (lenient matching)."""
    boxed = re.search(r"\\boxed\{(.+?)\}", model_output)
    if boxed:
        if boxed.group(1).strip() == reference.strip():
            return True
    extracted = _extract_number(model_output)
    if extracted is not None:
        ref_num = _normalize_number(reference)
        ext_num = _normalize_number(extracted)
        if ref_num is not None and ext_num is not None:
            return abs(ref_num - ext_num) < 1e-3
    return reference.strip().lower() in model_output.lower()


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkSampleResult:
    """Result for a single benchmark sample."""

    sample_id: str = ""
    benchmark: str = ""
    category: str = ""
    question: str = ""
    reference_answer: str = ""
    base_answer: str = ""
    base_correct: bool = False
    base_time: float = 0.0
    pipeline_answer: str = ""
    pipeline_correct: bool = False
    pipeline_time: float = 0.0
    pipeline_nodes: int = 0
    pipeline_depth: int = 0
    pipeline_leaves: int = 0


@dataclass
class BenchmarkSuiteResult:
    """Aggregated result for one benchmark suite."""

    benchmark_name: str = ""
    total_samples: int = 0
    base_correct: int = 0
    base_accuracy: float = 0.0
    pipeline_correct: int = 0
    pipeline_accuracy: float = 0.0
    improvement: float = 0.0
    avg_base_time: float = 0.0
    avg_pipeline_time: float = 0.0
    details: list[BenchmarkSampleResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# StandardBenchmark runner
# ---------------------------------------------------------------------------


class StandardBenchmark:
    """Run authoritative benchmarks (GSM8K / MMLU / MATH) and compare
    base-model direct answers against the Unknown->Known pipeline."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = DeepSeekClient(settings)

    # -- answer generators --------------------------------------------------

    def _base_answer(self, question: str, benchmark: str) -> str:
        """Get a direct answer from the base model (single API call)."""
        if benchmark == "MMLU":
            system = (
                "You are a knowledgeable assistant. Answer the multiple-choice "
                "question. Think step by step, then provide your final answer "
                "as a single letter (A, B, C, or D) on the last line in the "
                "format: Answer: X"
            )
        elif benchmark == "GSM8K":
            system = (
                "You are a math expert. Solve the problem step by step. "
                "At the end, provide the final numerical answer after ####. "
                "Format: #### [number]"
            )
        else:
            system = (
                "You are a competition math expert. Solve the problem step by "
                "step. Provide the final answer in \\boxed{} format."
            )
        return self.client.complete(
            system=system, user=question, temperature=0.1, max_tokens=4096
        ).strip()

    def _pipeline_answer(self, question: str, benchmark: str) -> tuple[str, dict]:
        """Get an answer using the Unknown->Known decomposition pipeline."""
        if benchmark == "MMLU":
            suffix = (
                "\n\nPlease reason step by step, then give final answer as: "
                "Answer: X (A/B/C/D)"
            )
        elif benchmark == "GSM8K":
            suffix = "\n\nSolve step by step. Give final answer as: #### [number]"
        else:
            suffix = "\n\nSolve step by step. Give final answer in \\boxed{} format."
        pipe = TreeResearchPipeline(self.settings, client=self.client)
        _answered, summary = pipe.run(question + suffix)
        stats = pipe.collect_tree_stats()
        return summary, stats

    def _check_answer(
        self, model_output: str, reference: str, benchmark: str
    ) -> bool:
        """Route to the correct checker."""
        if benchmark == "GSM8K":
            return _check_gsm8k_answer(model_output, reference)
        if benchmark == "MMLU":
            return _check_mmlu_answer(model_output, reference)
        if benchmark == "MATH":
            return _check_math_answer(model_output, reference)
        return False

    # -- benchmark execution ------------------------------------------------

    def run_benchmark(
        self, benchmark_name: str, n_samples: int = 50
    ) -> BenchmarkSuiteResult:
        """Run a single standard benchmark suite."""
        logger.info(
            "=== Loading %s dataset (%d samples) ===", benchmark_name, n_samples
        )
        if benchmark_name == "GSM8K":
            samples = _load_gsm8k(n_samples)
        elif benchmark_name == "MMLU":
            samples = _load_mmlu(n_samples)
        elif benchmark_name == "MATH":
            samples = _load_math(n_samples)
        else:
            raise ValueError(f"Unsupported benchmark: {benchmark_name}")

        logger.info("Loaded %d samples", len(samples))
        result = BenchmarkSuiteResult(
            benchmark_name=benchmark_name, total_samples=len(samples)
        )

        for i, sample in enumerate(samples):
            sid = sample["id"]
            logger.info(
                "[%d/%d] %s - %s", i + 1, len(samples), benchmark_name, sid
            )
            sr = BenchmarkSampleResult(
                sample_id=sid,
                benchmark=benchmark_name,
                category=sample.get("category", ""),
                question=sample["question"],
                reference_answer=sample["reference_answer"],
            )

            # 1) base model direct answer
            try:
                t0 = time.time()
                sr.base_answer = self._base_answer(
                    sample["question"], benchmark_name
                )
                sr.base_time = time.time() - t0
                sr.base_correct = self._check_answer(
                    sr.base_answer, sample["reference_answer"], benchmark_name
                )
                logger.info(
                    "  [Base] %s (%.1fs)",
                    "correct" if sr.base_correct else "wrong",
                    sr.base_time,
                )
            except Exception:
                logger.exception("  [Base] failed")

            # 2) pipeline-enhanced answer
            try:
                t0 = time.time()
                sr.pipeline_answer, stats = self._pipeline_answer(
                    sample["question"], benchmark_name
                )
                sr.pipeline_time = time.time() - t0
                sr.pipeline_correct = self._check_answer(
                    sr.pipeline_answer,
                    sample["reference_answer"],
                    benchmark_name,
                )
                sr.pipeline_nodes = stats.get("total_nodes", 0)
                sr.pipeline_depth = stats.get("max_depth_reached", 0)
                sr.pipeline_leaves = stats.get("leaf_count", 0)
                logger.info(
                    "  [Pipeline] %s (%.1fs, %d nodes)",
                    "correct" if sr.pipeline_correct else "wrong",
                    sr.pipeline_time,
                    sr.pipeline_nodes,
                )
            except Exception:
                logger.exception("  [Pipeline] failed")

            result.details.append(sr)

            done = i + 1
            base_c = sum(1 for d in result.details if d.base_correct)
            pipe_c = sum(1 for d in result.details if d.pipeline_correct)
            logger.info(
                "  [Progress] %d/%d | Base %d/%d (%.1f%%) "
                "| Pipeline %d/%d (%.1f%%)",
                done,
                len(samples),
                base_c,
                done,
                100 * base_c / done,
                pipe_c,
                done,
                100 * pipe_c / done,
            )

        # aggregate
        result.base_correct = sum(1 for d in result.details if d.base_correct)
        result.pipeline_correct = sum(
            1 for d in result.details if d.pipeline_correct
        )
        n = result.total_samples
        result.base_accuracy = result.base_correct / n if n else 0
        result.pipeline_accuracy = result.pipeline_correct / n if n else 0
        result.improvement = result.pipeline_accuracy - result.base_accuracy
        bt = [d.base_time for d in result.details if d.base_time > 0]
        pt = [d.pipeline_time for d in result.details if d.pipeline_time > 0]
        result.avg_base_time = sum(bt) / len(bt) if bt else 0
        result.avg_pipeline_time = sum(pt) / len(pt) if pt else 0
        return result

    def run_all(
        self,
        benchmarks: list[str] | None = None,
        n_samples: int = 50,
    ) -> list[BenchmarkSuiteResult]:
        """Run multiple standard benchmarks."""
        benchmarks = benchmarks or ["GSM8K", "MMLU", "MATH"]
        results: list[BenchmarkSuiteResult] = []
        for name in benchmarks:
            try:
                results.append(self.run_benchmark(name, n_samples))
            except Exception:
                logger.exception("Benchmark %s failed", name)
        return results

    # -- report generation --------------------------------------------------

    @staticmethod
    def generate_report(
        results: list[BenchmarkSuiteResult],
        settings: Settings,
        out_dir: Path | None = None,
    ) -> str:
        """Generate a markdown report with accuracy metrics."""
        lines: list[str] = [
            "# Standard Benchmark Report",
            "",
            f"**Model**: {settings.model}",
            f"**Time**: {datetime.now(timezone.utc).isoformat()}",
            "**Method**: Base model direct answer vs Unknown->Known "
            "recursive decomposition pipeline",
            "",
            "## Overall Results",
            "",
            "| Benchmark | Samples | Base Accuracy | Pipeline Accuracy "
            "| Improvement | Avg Base Time | Avg Pipeline Time |",
            "|-----------|---------|---------------|-------------------"
            "|-------------|---------------|-------------------|",
        ]
        for r in results:
            lines.append(
                f"| **{r.benchmark_name}** | {r.total_samples} "
                f"| {r.base_accuracy:.1%} ({r.base_correct}/{r.total_samples}) "
                f"| {r.pipeline_accuracy:.1%} "
                f"({r.pipeline_correct}/{r.total_samples}) "
                f"| {r.improvement:+.1%} | {r.avg_base_time:.1f}s "
                f"| {r.avg_pipeline_time:.1f}s |"
            )
        lines.append("")

        if len(results) > 1:
            tot = sum(r.total_samples for r in results)
            bc = sum(r.base_correct for r in results)
            pc = sum(r.pipeline_correct for r in results)
            if tot:
                lines.append(
                    f"**Overall**: Base {bc}/{tot} ({100*bc/tot:.1f}%) -> "
                    f"Pipeline {pc}/{tot} ({100*pc/tot:.1f}%) | "
                    f"Improvement: {100*(pc-bc)/tot:+.1f}%"
                )
                lines.append("")

        for r in results:
            lines += [
                f"## {r.benchmark_name} Details",
                "",
                f"- Total: {r.total_samples}",
                f"- Base correct: {r.base_correct} ({r.base_accuracy:.1%})",
                f"- Pipeline correct: {r.pipeline_correct} "
                f"({r.pipeline_accuracy:.1%})",
                f"- Improvement: {r.improvement:+.1%}",
                "",
            ]
            improved = [
                d
                for d in r.details
                if d.pipeline_correct and not d.base_correct
            ]
            if improved:
                lines.append(
                    f"### Pipeline solved but Base failed "
                    f"({len(improved)} questions)"
                )
                lines.append("")
                for d in improved[:10]:
                    lines.append(
                        f"- **{d.sample_id}**: {d.question[:80]}..."
                    )
                    lines.append(
                        f"  ref={d.reference_answer}  "
                        f"nodes={d.pipeline_nodes} "
                        f"depth={d.pipeline_depth}"
                    )
                lines.append("")
            regressed = [
                d
                for d in r.details
                if d.base_correct and not d.pipeline_correct
            ]
            if regressed:
                lines.append(
                    f"### Base solved but Pipeline failed "
                    f"({len(regressed)} questions)"
                )
                lines.append("")
                for d in regressed[:10]:
                    lines.append(
                        f"- **{d.sample_id}**: {d.question[:80]}..."
                    )
                lines.append("")
            lines += ["---", ""]

        report = "\n".join(lines)

        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            rp = out_dir / f"standard_benchmark_{stamp}.md"
            rp.write_text(report, encoding="utf-8")
            raw: list[dict] = []
            for r in results:
                raw.append(
                    {
                        "benchmark": r.benchmark_name,
                        "total_samples": r.total_samples,
                        "base_correct": r.base_correct,
                        "base_accuracy": r.base_accuracy,
                        "pipeline_correct": r.pipeline_correct,
                        "pipeline_accuracy": r.pipeline_accuracy,
                        "improvement": r.improvement,
                        "details": [
                            {
                                "id": d.sample_id,
                                "question": d.question[:200],
                                "reference": d.reference_answer,
                                "base_correct": d.base_correct,
                                "pipeline_correct": d.pipeline_correct,
                                "pipeline_nodes": d.pipeline_nodes,
                                "pipeline_depth": d.pipeline_depth,
                                "base_time": d.base_time,
                                "pipeline_time": d.pipeline_time,
                            }
                            for d in r.details
                        ],
                    }
                )
            dp = out_dir / f"standard_benchmark_{stamp}.json"
            dp.write_text(
                json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            logger.info("Report saved to %s", rp)
        return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def run_benchmark_cli() -> None:
    """CLI entry point for running standard benchmarks."""
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="DR_agent standard benchmarks")
    parser.add_argument(
        "--bench",
        type=str,
        default="gsm8k",
        choices=["gsm8k", "mmlu", "math", "all"],
        help="Benchmark to run",
    )
    parser.add_argument(
        "--samples", type=int, default=50, help="Samples per benchmark"
    )
    parser.add_argument(
        "--out-dir", type=str, default="benchmark_output", help="Output directory"
    )
    args = parser.parse_args()

    try:
        settings = Settings.from_env()
    except RuntimeError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        sys.exit(2)

    bench = StandardBenchmark(settings)
    if args.bench == "all":
        names = ["GSM8K", "MMLU", "MATH"]
    else:
        names = [args.bench.upper()]
    results = bench.run_all(benchmarks=names, n_samples=args.samples)
    report = StandardBenchmark.generate_report(
        results, settings, out_dir=Path(args.out_dir)
    )
    print(report)


if __name__ == "__main__":
    run_benchmark_cli()
