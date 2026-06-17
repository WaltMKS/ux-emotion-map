from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


def seconds_to_mmss(value: float) -> str:
    value = max(0, int(round(value)))
    minutes, seconds = divmod(value, 60)
    return f"{minutes:02d}:{seconds:02d}"


def generate_report(
    experience_csv: str | Path,
    output_dir: str | Path,
    *,
    title: str = "用户体验情绪地图 Skill MVP 报告",
    visual_csv: str | Path | None = None,
    audio_csv: str | Path | None = None,
    anomaly_csv: str | Path | None = None,
    plot_paths: dict[str, str] | None = None,
    note: str | None = None,
) -> str:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(experience_csv)
    anomaly_df = pd.DataFrame()
    if anomaly_csv and Path(anomaly_csv).is_file():
        anomaly_df = pd.read_csv(anomaly_csv)
    plot_paths = plot_paths or {}

    lines: list[str] = [
        f"# {title}",
        "",
        "## 1. MVP 定义",
        "",
        "本原型将“可用性测试（轻声思维法）”重构为一个用户体验情绪地图 Skill。"
        "当前版本不自动判断困惑行为、错误操作或 UI 弹窗，而是将视觉表情情绪、视觉 VA、语音 VA 组织为时间线，"
        "辅助研究者在汇报和复核中定位体验波动阶段。",
        "",
        "## 2. 输入与输出",
        "",
        f"- 视觉情绪 CSV：`{visual_csv or ''}`",
        f"- 语音 VA CSV：`{audio_csv or '未运行或未提供'}`",
        f"- 体验地图 CSV：`{Path(experience_csv).resolve()}`",
        f"- 异常/高关注时刻 CSV：`{Path(anomaly_csv).resolve() if anomaly_csv else '未生成'}`",
        "",
        "## 3. 体验地图摘要",
        "",
        "| 时间段 | 阶段 | 视觉V | 视觉A | 视觉离散情绪 | 语音V | 语音A | 体验语调 | 人工复核说明 |",
        "|---|---|---:|---:|---|---:|---:|---|---|",
    ]
    for _, row in df.iterrows():
        start = seconds_to_mmss(float(row["time_start_s"]))
        end = seconds_to_mmss(float(row["time_end_s"]))
        lines.append(
            "| "
            f"{start}-{end} | {row.get('stage_label', '')} | "
            f"{fmt(row.get('visual_valence_mean', ''))} | {fmt(row.get('visual_arousal_mean', ''))} | "
            f"{row.get('dominant_visual_emotion', '')} | "
            f"{fmt(row.get('audio_valence_mean', ''))} | {fmt(row.get('audio_arousal_mean', ''))} | "
            f"{row.get('experience_tone', '')} | {row.get('review_note', '')} |"
        )

    lines.extend(
        [
            "",
            "## 4. 异常/高关注时刻",
            "",
            "以下片段由规则自动高亮，仅表示“建议人工重点回看”的情绪线索，不等同于困惑行为或可用性问题结论。",
            "规则依据包括低愉悦、高唤醒、视觉/语音情绪突变和负向表情。",
            "",
        ]
    )
    if anomaly_df.empty:
        lines.extend(["当前规则下没有生成异常/高关注时刻。", ""])
    else:
        lines.extend(
            [
                "| 排名 | 时间段 | 阶段 | 模态 | 严重度 | 分数 | 原因 | 人工复核提示 |",
                "|---:|---|---|---|---|---:|---|---|",
            ]
        )
        for _, row in anomaly_df.iterrows():
            start = seconds_to_mmss(float(row["time_start_s"]))
            end = seconds_to_mmss(float(row["time_end_s"]))
            lines.append(
                "| "
                f"{int(row.get('rank', 0))} | {start}-{end} | {row.get('stage_label', '')} | "
                f"{row.get('modality', '')} | {row.get('severity', '')} | "
                f"{fmt(row.get('anomaly_score', ''))} | {row.get('reason', '')} | "
                f"{row.get('review_note', '')} |"
            )
        lines.append("")

    lines.extend(["", "## 5. 图表输出", ""])
    for label, key in [
        ("视觉 VA 曲线", "visual_va_timeline"),
        ("视觉离散情绪时间线", "visual_discrete_emotion"),
        ("语音 VA 曲线", "audio_va_timeline"),
        ("阶段体验地图", "experience_map"),
        ("异常/高关注时刻高亮图", "anomaly_highlights"),
    ]:
        path = plot_paths.get(key)
        if path:
            rel = Path(path).name
            lines.extend([f"### {label}", "", f"![{label}]({rel})", ""])

    lines.extend(
        [
            "## 6. 人机协同节点",
            "",
            "- AI 自动完成：视觉情绪识别、语音 VA 识别、按阶段聚合、图表和报告草稿生成。",
            "- 人工复核：研究者结合任务目标、界面画面、口述内容解释情绪波动，不把模型输出直接等同于可用性问题。",
            "- 中期汇报定位：这是端到端 MVP，用于证明 Skill 可运行、有输出、有方法价值；准确性和交互体验留到后续迭代。",
            "",
        ]
    )
    if note:
        lines.extend(["## 7. 备注", "", note, ""])

    report_path = output_path / "experience_map_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return str(report_path.resolve())


def fmt(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    if text == "nan":
        return ""
    try:
        return f"{float(text):.3f}"
    except ValueError:
        return text


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Markdown report for UX emotion map")
    parser.add_argument("--experience-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--visual-csv", default=None)
    parser.add_argument("--audio-csv", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    print(
        generate_report(
            args.experience_csv,
            args.output_dir,
            visual_csv=args.visual_csv,
            audio_csv=args.audio_csv,
        )
    )


if __name__ == "__main__":
    main()
