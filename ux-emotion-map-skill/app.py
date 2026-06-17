from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

from scripts.analyze_audio_va import analyze_audio_va
from scripts.analyze_video_emotion import analyze_video_emotion
from scripts.build_experience_map import build_experience_map
from scripts.generate_report import generate_report
from scripts.insight_llm import generate_insight_report
from scripts.statistics_report import build_statistical_summary, render_statistics_markdown

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

FINAL_SAMPLE_DIR = PROJECT_ROOT / "sample_data" / "final_demo_dataset"
FINAL_SAMPLE_AUDIO = FINAL_SAMPLE_DIR / "demo_audio.mp3"

LEGACY_SAMPLE_DIR = PROJECT_ROOT / "sample_data" / "课堂示例_5分钟_山见客糯玉米_20260526"
LEGACY_SAMPLE_VIDEO = LEGACY_SAMPLE_DIR / "课堂示例_5分钟_视频.mp4"
LEGACY_SAMPLE_AUDIO = LEGACY_SAMPLE_DIR / "课堂示例_5分钟_音频.mp3"

CUSTOM_CSS = """
.gradio-container { max-width: 1440px !important; }
.app-title h1 { margin-bottom: 0.2rem; }
.compact-note { color: #5f6368; font-size: 0.92rem; }
"""


def file_path(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if hasattr(value, "name"):
        return value.name
    return str(value)


def dataset_status_markdown() -> str:
    return (
        "**演示输入方式**：启动后不预载视频、音频或阶段分段。"
        "请在界面中手动选择视频；音频可手动选择，也可勾选“没有音频时从视频提取”；"
        "阶段分段直接在文本框中填写。"
    )


def _path_name(path: str | Path | None) -> str:
    if not path:
        return ""
    return Path(path).name.lower()


def _same_size(path: str | Path | None, default_path: Path) -> bool:
    if not path or not default_path.is_file():
        return False
    candidate = Path(path)
    try:
        return candidate.is_file() and candidate.stat().st_size == default_path.stat().st_size
    except OSError:
        return False


def _looks_like(path: str | Path | None, default_path: Path) -> bool:
    if not path:
        return False
    return _path_name(path) == default_path.name.lower() or _same_size(path, default_path)


def is_stale_default_audio(video_path: str, audio_path: str | None) -> bool:
    if not audio_path:
        return False
    if _looks_like(audio_path, LEGACY_SAMPLE_AUDIO) and not _looks_like(video_path, LEGACY_SAMPLE_VIDEO):
        return True
    if _looks_like(audio_path, FINAL_SAMPLE_AUDIO) and not _looks_like(video_path, FINAL_SAMPLE_VIDEO):
        return True
    return False


def extract_audio_from_video(video_path: str, output_dir: Path) -> tuple[str | None, str]:
    output_audio = output_dir / "extracted_audio.wav"
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(output_audio),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except FileNotFoundError:
        return None, "[Audio] 未找到 ffmpeg，已降级为视觉-only 分析。"
    except subprocess.TimeoutExpired:
        return None, "[Audio] 从视频抽取音频超时，已降级为视觉-only 分析。"
    if result.returncode != 0 or not output_audio.is_file() or output_audio.stat().st_size == 0:
        detail = (result.stderr or result.stdout or "").strip()
        if detail:
            detail = detail[:240]
        return None, f"[Audio] 无法从视频抽取音频，已降级为视觉-only 分析。{detail}"
    return str(output_audio.resolve()), f"[Audio] extracted={output_audio.resolve()}"


def resolve_audio_source(
    video_path: str,
    audio_file: Any,
    output_dir: Path,
    run_audio: bool,
    extract_audio_if_missing: bool,
) -> tuple[str | None, list[str]]:
    if not run_audio:
        return None, ["[Audio] skipped by user"]

    log_lines: list[str] = []
    audio_path = file_path(audio_file)
    if audio_path and is_stale_default_audio(video_path, audio_path):
        log_lines.append("[Audio] ignored stale default audio because it does not match the selected video")
        audio_path = None

    if audio_path and Path(audio_path).is_file():
        return audio_path, log_lines + [f"[Input] audio={audio_path}"]

    if not extract_audio_if_missing:
        return None, log_lines + ["[Audio] no audio file selected; extraction disabled, visual-only fallback"]

    extracted_audio, message = extract_audio_from_video(video_path, output_dir)
    log_lines.append(message)
    if extracted_audio:
        return extracted_audio, log_lines
    return None, log_lines + ["[Audio] visual-only fallback"]


def ensure_researcher_note_column(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if "researcher_note" not in result.columns:
        result["researcher_note"] = ""
    result["researcher_note"] = result["researcher_note"].fillna("").astype(str)
    if "review_note" in result.columns:
        reviewer_note = result["review_note"].fillna("").astype(str)
        researcher_note = result["researcher_note"]
        default_markers = ("人工复核：", "建议人工回看")
        use_review_note = (
            researcher_note.str.strip().eq("")
            & reviewer_note.str.strip().ne("")
            & ~reviewer_note.str.startswith(default_markers)
        )
        result.loc[use_review_note, "researcher_note"] = reviewer_note[use_review_note]
        result = result.drop(columns=["review_note"])
    return result


def run_pipeline(
    video_file: Any,
    audio_file: Any,
    stage_segments: str,
    run_audio: bool,
    visual_sample_every_s: float,
    audio_window_s: float,
    audio_hop_s: float,
    extract_audio_if_missing: bool,
    map_window_s: float,
    max_visual_frames: int,
    max_audio_segments: int,
) -> tuple[Any, ...]:
    video_path = file_path(video_file)
    if not video_path or not Path(video_path).is_file():
        raise gr.Error("请先在界面中选择可用的视频文件。")

    run_id = time.strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_ROOT / f"run_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    log_lines = [f"[Start] output_dir={output_dir}", f"[Input] video={video_path}"]
    visual_result = analyze_video_emotion(
        video_path,
        output_dir / "visual_emotion.csv",
        sample_every_s=float(visual_sample_every_s),
        max_frames=None if int(max_visual_frames) <= 0 else int(max_visual_frames),
    )
    visual_csv = visual_result["output_csv"]
    log_lines.append(f"[Visual] {visual_csv}")

    audio_csv = None
    audio_path, audio_logs = resolve_audio_source(
        video_path,
        audio_file,
        output_dir,
        bool(run_audio),
        bool(extract_audio_if_missing),
    )
    log_lines.extend(audio_logs)
    if audio_path:
        try:
            audio_result = analyze_audio_va(
                audio_path,
                output_dir / "audio_va.csv",
                window_s=float(audio_window_s),
                hop_s=float(audio_hop_s),
                max_segments=None if int(max_audio_segments) <= 0 else int(max_audio_segments),
            )
            audio_csv = audio_result["output_csv"]
            log_lines.append(f"[Audio] {audio_csv}")
        except Exception as exc:
            log_lines.append(f"[Audio] failed and skipped: {exc}")
            audio_csv = None

    map_result = build_experience_map(
        visual_csv,
        audio_csv,
        output_dir,
        stage_segments_text=stage_segments,
        window_s=float(map_window_s),
    )
    experience_csv = map_result["experience_csv"]
    anomaly_csv = map_result["anomaly_csv"]
    report_path = generate_report(
        experience_csv,
        output_dir,
        visual_csv=visual_csv,
        audio_csv=audio_csv,
        anomaly_csv=anomaly_csv,
        plot_paths=map_result["plot_paths"],
        note=(
            "终期版将模型输出定位为可复核线索；原因解释需要结合统计摘要和研究者人工备注，"
            "不把情绪变化直接等同于可用性问题。"
        ),
    )

    experience_df = ensure_researcher_note_column(pd.read_csv(experience_csv))
    summary = build_statistical_summary(
        experience_csv,
        output_dir,
        anomaly_csv=anomaly_csv,
        visual_csv=visual_csv,
        audio_csv=audio_csv,
        experience_table=experience_df,
    )
    plots = map_result["plot_paths"]
    run_state = {
        "output_dir": str(output_dir.resolve()),
        "experience_csv": experience_csv,
        "anomaly_csv": anomaly_csv,
        "visual_csv": visual_csv,
        "audio_csv": audio_csv,
        "report_path": report_path,
        "statistics_summary_json": summary["files"]["statistics_summary_json"],
        "statistics_summary_md": summary["files"]["statistics_summary_md"],
        "reviewed_experience_csv": summary["files"]["reviewed_experience_csv"],
    }
    log_lines.append(f"[Map] {experience_csv}")
    log_lines.append(f"[Anomaly] {anomaly_csv}")
    log_lines.append(f"[Statistics] {summary['files']['statistics_summary_json']}")
    log_lines.append(f"[Report] {report_path}")

    status_md = "### 运行完成\n\n```text\n" + "\n".join(log_lines) + "\n```"
    return (
        experience_df,
        render_statistics_markdown(summary),
        plots.get("visual_va_timeline"),
        plots.get("visual_discrete_emotion"),
        plots.get("audio_va_timeline"),
        plots.get("experience_map"),
        plots.get("anomaly_highlights"),
        experience_csv,
        anomaly_csv,
        visual_csv,
        audio_csv,
        report_path,
        summary["files"]["statistics_summary_json"],
        summary["files"]["statistics_summary_md"],
        None,
        run_state,
        status_md,
    )


def generate_insight_from_review(experience_table: Any, run_state: dict[str, Any] | None) -> tuple[Any, ...]:
    if not run_state:
        message = "请先运行分析，再填写 `researcher_note` 并生成洞察报告。"
        return message, "", None, None, None, None, None, {}, f"### 未生成\n\n{message}"

    output_dir = Path(run_state["output_dir"])
    summary = build_statistical_summary(
        run_state["experience_csv"],
        output_dir,
        anomaly_csv=run_state.get("anomaly_csv"),
        visual_csv=run_state.get("visual_csv"),
        audio_csv=run_state.get("audio_csv"),
        experience_table=ensure_researcher_note_column(pd.DataFrame(experience_table)),
    )
    insight = generate_insight_report(
        summary,
        output_dir,
        project_root=PROJECT_ROOT,
    )
    updated_state = dict(run_state)
    updated_state.update(
        {
            "statistics_summary_json": summary["files"]["statistics_summary_json"],
            "statistics_summary_md": summary["files"]["statistics_summary_md"],
            "reviewed_experience_csv": summary["files"]["reviewed_experience_csv"],
            "insight_report": insight["report_path"],
        }
    )
    if insight["used_llm"]:
        status = "### 洞察报告已生成\n\nLLM 已根据统计摘要和人工备注生成产品洞察报告。"
    elif insight["status"] == "missing_api_key":
        status = "### 洞察报告未调用 LLM\n\n缺少 `OPENAI_API_KEY`，已生成本地 fallback 报告。"
    else:
        status = "### 洞察报告未调用 LLM\n\nLLM 调用失败，已生成本地 fallback 报告。"
    return (
        insight["report_text"],
        render_statistics_markdown(summary),
        summary["files"]["reviewed_experience_csv"],
        summary["files"]["statistics_summary_json"],
        summary["files"]["statistics_summary_md"],
        insight["report_path"],
        updated_state,
        status,
    )


def build_app() -> gr.Blocks:
    with gr.Blocks(title="用户体验情绪地图 Skill", css=CUSTOM_CSS) as demo:
        run_state = gr.State({})
        gr.Markdown(
            "# 用户体验情绪地图 Skill\n"
            "<span class='compact-note'>终期版：多模态分析 · 人工修正 · 产品洞察报告</span>",
            elem_classes=["app-title"],
        )
        dataset_status = gr.Markdown(dataset_status_markdown())

        with gr.Tabs():
            with gr.Tab("数据与参数"):
                with gr.Row():
                    with gr.Column(scale=1):
                        video = gr.File(
                            label="视频文件 MP4",
                            value=None,
                        )
                        audio = gr.File(
                            label="音频文件 MP3/WAV（可选）",
                            value=None,
                        )
                        stage_segments = gr.Textbox(
                            label="任务/阶段分段（每行：开始,结束,阶段名）",
                            placeholder="例如：\n00:00,00:30,进入任务与初始探索\n00:30,01:20,关键操作与决策\n01:20,02:00,结果确认与反馈",
                            value="",
                            lines=8,
                        )
                    with gr.Column(scale=1):
                        with gr.Accordion("分析参数", open=False):
                            sample_every = gr.Number(label="视觉采样间隔(s)", value=2.0, precision=1)
                            map_window = gr.Number(label="无分段时地图粒度(s)", value=60.0, precision=1)
                            audio_window = gr.Number(label="音频窗口(s)", value=4.0, precision=1)
                            audio_hop = gr.Number(label="音频步长(s)", value=2.0, precision=1)
                            run_audio = gr.Checkbox(label="运行语音 VA", value=True)
                            extract_audio = gr.Checkbox(label="没有音频时从视频提取", value=True)
                            max_visual = gr.Number(label="调试：最多视觉采样帧(0=不限)", value=0, precision=0)
                            max_audio = gr.Number(label="调试：最多音频片段(0=不限)", value=0, precision=0)
                        run = gr.Button("运行分析", variant="primary")
                        status = gr.Markdown()

            with gr.Tab("统计与人工修正"):
                table = gr.Dataframe(
                    label="体验地图（填写 researcher_note 后再生成洞察报告）",
                    wrap=True,
                    interactive=True,
                    type="pandas",
                )
                with gr.Row():
                    insight_button = gr.Button("生成洞察报告", variant="primary")
                insight_status = gr.Markdown()
                with gr.Row():
                    stats_preview = gr.Markdown(label="统计摘要")
                    insight_report = gr.Markdown(label="产品洞察报告")

            with gr.Tab("图表"):
                with gr.Row():
                    visual_va = gr.Image(label="视觉 VA 曲线")
                    visual_emotion = gr.Image(label="视觉离散情绪")
                with gr.Row():
                    audio_va = gr.Image(label="语音 VA 曲线")
                    experience_map = gr.Image(label="阶段体验地图")
                anomaly_highlights = gr.Image(label="异常/高关注时刻高亮图")

            with gr.Tab("下载"):
                with gr.Row():
                    experience_csv = gr.File(label="experience_map.csv")
                    reviewed_csv = gr.File(label="experience_map_reviewed.csv")
                    anomaly_csv = gr.File(label="anomaly_highlights.csv")
                with gr.Row():
                    visual_csv = gr.File(label="visual_emotion.csv")
                    audio_csv = gr.File(label="audio_va.csv")
                    report_file = gr.File(label="experience_map_report.md")
                with gr.Row():
                    statistics_json = gr.File(label="statistics_summary.json")
                    statistics_md = gr.File(label="statistics_summary.md")
                    insight_file = gr.File(label="insight_report.md")

        run.click(
            fn=run_pipeline,
            inputs=[
                video,
                audio,
                stage_segments,
                run_audio,
                sample_every,
                audio_window,
                audio_hop,
                extract_audio,
                map_window,
                max_visual,
                max_audio,
            ],
            outputs=[
                table,
                stats_preview,
                visual_va,
                visual_emotion,
                audio_va,
                experience_map,
                anomaly_highlights,
                experience_csv,
                anomaly_csv,
                visual_csv,
                audio_csv,
                report_file,
                statistics_json,
                statistics_md,
                insight_file,
                run_state,
                status,
            ],
        )
        insight_button.click(
            fn=generate_insight_from_review,
            inputs=[table, run_state],
            outputs=[
                insight_report,
                stats_preview,
                reviewed_csv,
                statistics_json,
                statistics_md,
                insight_file,
                run_state,
                insight_status,
            ],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-port", type=int, default=7860)
    args = parser.parse_args()
    port = int(os.environ.get("UX_EMOTION_MAP_PORT", args.server_port))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    FINAL_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    build_app().launch(server_name="127.0.0.1", server_port=port)


if __name__ == "__main__":
    main()
