from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def seconds_to_mmss(value: float) -> str:
    value = max(0, int(round(float(value))))
    minutes, seconds = divmod(value, 60)
    return f"{minutes:02d}:{seconds:02d}"


def _read_optional_csv(path: str | Path | None) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    csv_path = Path(path)
    if not csv_path.is_file():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def _normalize_table(value: Any) -> pd.DataFrame:
    if value is None:
        return pd.DataFrame()
    if isinstance(value, pd.DataFrame):
        df = value.copy()
    else:
        df = pd.DataFrame(value)
    if "researcher_note" not in df.columns:
        df["researcher_note"] = ""
    df["researcher_note"] = df["researcher_note"].fillna("").astype(str)
    if "review_note" in df.columns:
        review_note = df["review_note"].fillna("").astype(str)
        researcher_note = df["researcher_note"]
        default_markers = ("人工复核：", "建议人工回看")
        use_review_note = (
            researcher_note.str.strip().eq("")
            & review_note.str.strip().ne("")
            & ~review_note.str.startswith(default_markers)
        )
        df.loc[use_review_note, "researcher_note"] = review_note[use_review_note]
        df = df.drop(columns=["review_note"])
    return df


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _fmt(value: Any, digits: int = 3) -> str:
    number = _to_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def _mean(values: list[float | None]) -> float | None:
    clean = [value for value in values if value is not None and np.isfinite(value)]
    if not clean:
        return None
    return float(np.mean(clean))


def _normalized_valence(visual_valence: Any, audio_valence: Any) -> float | None:
    visual = _to_float(visual_valence)
    audio = _to_float(audio_valence)
    # Audio VA is 0..1 in wav2small; visual VA is centered around -1..1.
    audio_centered = (audio * 2 - 1) if audio is not None else None
    return _mean([visual, audio_centered])


def _normalized_arousal(visual_arousal: Any, audio_arousal: Any) -> float | None:
    visual = _to_float(visual_arousal)
    audio = _to_float(audio_arousal)
    visual_centered = ((visual + 1) / 2) if visual is not None else None
    return _mean([visual_centered, audio])


def _stage_anomalies(anomaly_df: pd.DataFrame, start_s: float, end_s: float) -> pd.DataFrame:
    if anomaly_df.empty or "time_mid_s" not in anomaly_df.columns:
        return pd.DataFrame()
    mids = pd.to_numeric(anomaly_df["time_mid_s"], errors="coerce")
    return anomaly_df[(mids >= start_s) & (mids < end_s)].copy()


def build_statistical_summary(
    experience_csv: str | Path,
    output_dir: str | Path,
    *,
    anomaly_csv: str | Path | None = None,
    visual_csv: str | Path | None = None,
    audio_csv: str | Path | None = None,
    experience_table: Any | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    experience_df = _normalize_table(experience_table)
    if experience_df.empty:
        experience_df = _normalize_table(pd.read_csv(experience_csv))

    anomaly_df = _read_optional_csv(anomaly_csv)
    visual_df = _read_optional_csv(visual_csv)
    audio_df = _read_optional_csv(audio_csv)

    stage_rows: list[dict[str, Any]] = []
    previous_valence: float | None = None
    previous_arousal: float | None = None

    for index, row in experience_df.iterrows():
        start_s = _to_float(row.get("time_start_s")) or 0.0
        end_s = _to_float(row.get("time_end_s")) or start_s
        stage_anomaly_df = _stage_anomalies(anomaly_df, start_s, end_s)
        top_anomaly = {}
        if not stage_anomaly_df.empty and "anomaly_score" in stage_anomaly_df.columns:
            scores = pd.to_numeric(stage_anomaly_df["anomaly_score"], errors="coerce")
            top_index = scores.idxmax()
            if top_index in stage_anomaly_df.index:
                top_anomaly = stage_anomaly_df.loc[top_index].to_dict()

        valence_signal = _normalized_valence(
            row.get("visual_valence_mean"),
            row.get("audio_valence_mean"),
        )
        arousal_signal = _normalized_arousal(
            row.get("visual_arousal_mean"),
            row.get("audio_arousal_mean"),
        )
        valence_delta = (
            valence_signal - previous_valence
            if valence_signal is not None and previous_valence is not None
            else None
        )
        arousal_delta = (
            arousal_signal - previous_arousal
            if arousal_signal is not None and previous_arousal is not None
            else None
        )
        if valence_signal is not None:
            previous_valence = valence_signal
        if arousal_signal is not None:
            previous_arousal = arousal_signal

        stage_rows.append(
            {
                "stage_index": int(index) + 1,
                "time_range": f"{seconds_to_mmss(start_s)}-{seconds_to_mmss(end_s)}",
                "time_start_s": round(start_s, 3),
                "time_end_s": round(end_s, 3),
                "stage_label": str(row.get("stage_label", "")),
                "experience_tone": str(row.get("experience_tone", "")),
                "dominant_visual_emotion": str(row.get("dominant_visual_emotion", "")),
                "visual_valence_mean": _to_float(row.get("visual_valence_mean")),
                "visual_arousal_mean": _to_float(row.get("visual_arousal_mean")),
                "audio_valence_mean": _to_float(row.get("audio_valence_mean")),
                "audio_arousal_mean": _to_float(row.get("audio_arousal_mean")),
                "normalized_valence_signal": valence_signal,
                "normalized_arousal_signal": arousal_signal,
                "valence_delta_from_previous": valence_delta,
                "arousal_delta_from_previous": arousal_delta,
                "anomaly_count": int(len(stage_anomaly_df)),
                "top_anomaly_reason": str(top_anomaly.get("reason", "")),
                "top_anomaly_time": seconds_to_mmss(top_anomaly.get("time_mid_s", 0))
                if top_anomaly
                else "",
                "researcher_note": str(row.get("researcher_note", "")),
            }
        )

    overall = _build_overall_summary(stage_rows, anomaly_df, visual_df, audio_df)
    summary = {
        "schema_version": "ux-emotion-summary-v1",
        "overall": overall,
        "visualization_meaning": _visualization_meaning(),
        "stage_summaries": stage_rows,
        "review_moments": _top_review_moments(anomaly_df),
        "evidence_boundary": (
            "本摘要只基于情绪模型输出、阶段统计和研究者备注；"
            "它提供解释线索，不直接等同于可用性问题结论。"
        ),
    }

    reviewed_csv = output_path / "experience_map_reviewed.csv"
    experience_df.to_csv(reviewed_csv, index=False, encoding="utf-8-sig")
    summary_json = output_path / "statistics_summary.json"
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_md = output_path / "statistics_summary.md"
    summary_md.write_text(render_statistics_markdown(summary), encoding="utf-8")

    summary["files"] = {
        "reviewed_experience_csv": str(reviewed_csv.resolve()),
        "statistics_summary_json": str(summary_json.resolve()),
        "statistics_summary_md": str(summary_md.resolve()),
    }
    return summary


def _build_overall_summary(
    stage_rows: list[dict[str, Any]],
    anomaly_df: pd.DataFrame,
    visual_df: pd.DataFrame,
    audio_df: pd.DataFrame,
) -> dict[str, Any]:
    duration_s = 0.0
    if stage_rows:
        duration_s = max(float(row["time_end_s"]) for row in stage_rows)
    valence_values = [row["normalized_valence_signal"] for row in stage_rows if row["normalized_valence_signal"] is not None]
    arousal_values = [row["normalized_arousal_signal"] for row in stage_rows if row["normalized_arousal_signal"] is not None]
    trend = "整体较平稳"
    if len(valence_values) >= 2:
        delta = valence_values[-1] - valence_values[0]
        if delta >= 0.15:
            trend = "后段更积极"
        elif delta <= -0.15:
            trend = "后段更低愉悦"

    lowest_stage = _pick_stage(stage_rows, "normalized_valence_signal", reverse=False)
    highest_arousal_stage = _pick_stage(stage_rows, "normalized_arousal_signal", reverse=True)
    strongest_change_stage = _pick_strongest_change(stage_rows)

    modality_counts: dict[str, int] = {}
    if not anomaly_df.empty and "modality" in anomaly_df.columns:
        modality_counts = {
            str(key): int(value)
            for key, value in anomaly_df["modality"].fillna("").value_counts().items()
        }

    return {
        "stage_count": len(stage_rows),
        "duration_s": round(duration_s, 3),
        "duration_text": seconds_to_mmss(duration_s),
        "trend": trend,
        "mean_valence_signal": _mean(valence_values),
        "mean_arousal_signal": _mean(arousal_values),
        "lowest_valence_stage": lowest_stage,
        "highest_arousal_stage": highest_arousal_stage,
        "strongest_change_stage": strongest_change_stage,
        "anomaly_count": int(len(anomaly_df)),
        "anomaly_count_by_modality": modality_counts,
        "visual_rows": int(len(visual_df)),
        "audio_rows": int(len(audio_df)),
    }


def _pick_stage(stage_rows: list[dict[str, Any]], field: str, *, reverse: bool) -> dict[str, Any] | None:
    candidates = [row for row in stage_rows if row.get(field) is not None]
    if not candidates:
        return None
    selected = sorted(candidates, key=lambda item: float(item[field]), reverse=reverse)[0]
    return {
        "stage_label": selected["stage_label"],
        "time_range": selected["time_range"],
        "value": selected[field],
    }


def _pick_strongest_change(stage_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = []
    for row in stage_rows:
        delta_values = [
            abs(float(row[field]))
            for field in ["valence_delta_from_previous", "arousal_delta_from_previous"]
            if row.get(field) is not None
        ]
        if delta_values:
            candidates.append((max(delta_values), row))
    if not candidates:
        return None
    score, selected = sorted(candidates, key=lambda item: item[0], reverse=True)[0]
    return {
        "stage_label": selected["stage_label"],
        "time_range": selected["time_range"],
        "change_score": score,
    }


def _top_review_moments(anomaly_df: pd.DataFrame, *, limit: int = 5) -> list[dict[str, Any]]:
    if anomaly_df.empty:
        return []
    df = anomaly_df.copy()
    if "anomaly_score" in df.columns:
        df["_score"] = pd.to_numeric(df["anomaly_score"], errors="coerce").fillna(0)
        df = df.sort_values("_score", ascending=False)
    rows = []
    for _, row in df.head(limit).iterrows():
        start_s = _to_float(row.get("time_start_s")) or 0.0
        end_s = _to_float(row.get("time_end_s")) or start_s
        rows.append(
            {
                "time_range": f"{seconds_to_mmss(start_s)}-{seconds_to_mmss(end_s)}",
                "stage_label": str(row.get("stage_label", "")),
                "modality": str(row.get("modality", "")),
                "severity": str(row.get("severity", "")),
                "score": _to_float(row.get("anomaly_score")),
                "reason": str(row.get("reason", "")),
            }
        )
    return rows


def _visualization_meaning() -> dict[str, str]:
    return {
        "visual_va_timeline": "视觉 VA 曲线显示表情线索中的愉悦度和唤醒度变化，适合定位表情波动。",
        "visual_discrete_emotion": "视觉离散情绪图显示每个采样帧的主导表情类别，适合观察阶段内主导表情是否切换。",
        "audio_va_timeline": "语音 VA 曲线显示语音情绪的愉悦度、唤醒度和支配度，适合观察语气变化。",
        "experience_map": "阶段体验地图把视觉和语音线索聚合到任务阶段，适合做汇报和人工解释。",
        "anomaly_highlights": "高关注时刻图标出低愉悦、高唤醒或突变片段，只代表建议回看的优先级。",
    }


def render_statistics_markdown(summary: dict[str, Any]) -> str:
    overall = summary.get("overall", {})
    lines = [
        "# 统计分析摘要",
        "",
        "## 整体趋势",
        "",
        f"- 阶段数：{overall.get('stage_count', 0)}",
        f"- 总时长：{overall.get('duration_text', '')}",
        f"- 趋势判断：{overall.get('trend', '')}",
        f"- 高关注时刻数量：{overall.get('anomaly_count', 0)}",
        "",
        "## 图表含义",
        "",
    ]
    for label, text in summary.get("visualization_meaning", {}).items():
        lines.append(f"- `{label}`：{text}")

    lines.extend(
        [
            "",
            "## 阶段统计",
            "",
            "| 时间段 | 阶段 | 体验语调 | 视觉V | 视觉A | 语音V | 语音A | 高关注数 | 人工备注 |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary.get("stage_summaries", []):
        lines.append(
            "| "
            f"{row.get('time_range', '')} | {row.get('stage_label', '')} | {row.get('experience_tone', '')} | "
            f"{_fmt(row.get('visual_valence_mean'))} | {_fmt(row.get('visual_arousal_mean'))} | "
            f"{_fmt(row.get('audio_valence_mean'))} | {_fmt(row.get('audio_arousal_mean'))} | "
            f"{row.get('anomaly_count', 0)} | {row.get('researcher_note', '')} |"
        )

    lines.extend(["", "## 建议重点回看", ""])
    review_moments = summary.get("review_moments", [])
    if not review_moments:
        lines.append("当前规则下没有明显高关注片段。")
    else:
        for item in review_moments:
            lines.append(
                "- "
                f"{item.get('time_range', '')}，{item.get('stage_label', '')}，"
                f"{item.get('modality', '')}，原因：{item.get('reason', '')}"
            )
    lines.extend(["", f"> {summary.get('evidence_boundary', '')}", ""])
    return "\n".join(lines)
