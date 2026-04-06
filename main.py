# -*- coding: utf-8 -*-
"""
交互式运行（无命令行参数）：
  pip install -r requirements.txt
  配置 DEEPSEEK_API_KEY：项目根目录 .env（或环境变量）；exe 请放在与 .env 同目录

打包 exe：pip install -r requirements-build.txt 后执行 build_exe.ps1
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.rule import Rule
from rich.theme import Theme

from research_graph.config import Settings
from research_graph.pipeline import ResearchPipeline, TreeResearchPipeline


def _app_base_dir() -> Path:
    """开发：项目根；PyInstaller onefile：exe 所在目录（勿用 __file__，会指向临时解压目录）。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


THEME = Theme(
    {
        "info": "dim cyan",
        "ok": "bold green",
        "warn": "bold yellow",
        "title": "bold bright_cyan",
        "accent": "bright_magenta",
    }
)


def _console() -> Console:
    return Console(theme=THEME, highlight=True, soft_wrap=True)


def _read_multiline_question(console: Console) -> str:
    console.print(
        Panel(
            "支持多行输入；结束后请[bold]单独一行[/]输入 [accent]###[/] 并回车。",
            title="[title]研究问题[/]",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "###":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _freeze_pause() -> None:
    if not getattr(sys, "frozen", False):
        return
    try:
        input("\n按 Enter 键退出…")
    except (EOFError, OSError):
        pass


def main() -> int:
    if getattr(sys, "frozen", False):
        try:
            os.chdir(_app_base_dir())
        except OSError:
            pass

    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass

    base_dir = _app_base_dir()
    console = _console()
    default_out = base_dir / "output"

    console.print()
    console.print(
        Panel.fit(
            Group(
                Rule("[title]Research Graph[/]", style="cyan"),
                "[dim]DeepSeek · 拆解 → 验证 → 并行回答 → 总结[/]",
                "[info]总结为纯正文（无脚注），终端内 Markdown 渲染便于阅读[/]",
            ),
            border_style="bright_blue",
            box=box.DOUBLE,
            padding=(1, 2),
        ),
        justify="center",
    )
    console.print()

    try:
        base = Settings.from_env()
    except RuntimeError as e:
        console.print(f"[warn]{e}[/]")
        console.print(
            Panel(
                f"请将 [accent].env[/] 放在本程序同目录：\n[bold]{base_dir}[/]\n"
                "并设置 [accent]DEEPSEEK_API_KEY[/]。也可在系统环境变量中配置。",
                title="配置提示",
                border_style="yellow",
                box=box.ROUNDED,
            )
        )
        return 2

    question = _read_multiline_question(console)
    if not question:
        console.print("[warn]未输入有效问题，已退出。[/]")
        return 1

    console.print(
        Panel(
            Markdown(question),
            title="[title]已录入问题预览（Markdown）[/]",
            border_style="dim",
            box=box.ROUNDED,
        )
    )

    custom = Confirm.ask("\n[bold]是否自定义运行参数？[/]", default=False)
    max_depth = max_questions = concurrency = None
    out_dir = default_out

    if custom:
        max_depth = IntPrompt.ask(
            "BFS 最大深度",
            default=base.max_depth,
            show_default=True,
        )
        max_questions = IntPrompt.ask(
            "子问题入队上限",
            default=base.max_total_questions,
            show_default=True,
        )
        concurrency = IntPrompt.ask(
            "并行回答线程数",
            default=base.answer_concurrency,
            show_default=True,
        )
        p = Prompt.ask(
            "结果输出目录",
            default=str(default_out),
            show_default=True,
        )
        out_dir = Path(p).expanduser()

    try:
        settings = Settings.from_env(
            max_depth=max_depth,
            max_total_questions=max_questions,
            answer_concurrency=concurrency,
        )
    except RuntimeError as e:
        console.print(f"[warn]{e}[/]")
        return 2

    out_dir = Path(out_dir)
    use_tree = Confirm.ask(
        "\n[bold]是否使用完整「未知→已知」递归拆解流水线？[/]（推荐）",
        default=True,
    )

    if use_tree:
        pipe = TreeResearchPipeline(settings)
        console.print()
        console.print(Rule("[bold cyan]运行「未知→已知」递归拆解流水线[/]", style="cyan"))
        with console.status(
            "[bold green]评估 → 拆解未知 → 回答已知 → 自底向上综合…[/]",
            spinner="dots",
        ):
            answered, summary = pipe.run(question, out_dir=out_dir)
    else:
        pipe = ResearchPipeline(settings)
        console.print()
        console.print(Rule("[bold cyan]运行流水线[/]", style="cyan"))
        with console.status("[bold green]拆解 → 验证 → 并行回答 → 总结…[/]", spinner="dots"):
            answered, summary = pipe.run(question, out_dir=out_dir)

    console.print(f"\n[ok]完成 · 叶子问题数：[bold]{len(answered)}[/][/]\n")
    console.print(Rule("[title]总结[/]", style="bright_magenta"))
    console.print()
    console.print(Markdown(summary, code_theme="monokai"))
    console.print()
    console.print(
        Panel(
            f"[ok]运行记录与总结已写入目录[/]\n[bold]{out_dir.resolve()}[/]\n"
            f"[dim]（run_*.json / summary_*.md）[/]",
            title="输出",
            border_style="green",
            box=box.ROUNDED,
        )
    )
    return 0


if __name__ == "__main__":
    exit_code = 0
    try:
        exit_code = main()
    except KeyboardInterrupt:
        exit_code = 130
        print("\n已取消。", file=sys.stderr)
    except Exception:
        exit_code = 1
        log_path = _app_base_dir() / "research_graph_crash.log"
        try:
            log_path.write_text(traceback.format_exc(), encoding="utf-8")
        except OSError:
            log_path = Path("research_graph_crash.log")
            try:
                log_path.write_text(traceback.format_exc(), encoding="utf-8")
            except OSError:
                log_path = None
        print("程序异常退出。", file=sys.stderr)
        if log_path:
            print(f"详细错误已写入：{log_path.resolve()}", file=sys.stderr)
        traceback.print_exc()
    finally:
        _freeze_pause()
    raise SystemExit(exit_code)
