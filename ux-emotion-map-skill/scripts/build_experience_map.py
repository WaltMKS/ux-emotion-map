from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def parse_stage_segments(text: str | None, duration_s: float, window_s: float) -> list[dict[str, Any]]:
    if text is None or not text.strip():
        segments = []
        start = 0.0
        idx = 1
        while start < max(duration_s, window_s):
            end = min(start + window_s, max(duration_s, window_s))
            segments.append({"start_s": start, "end_s": end, "stage_label": f"阶段{idx}"})
            start = end
            idx += 1
        return segments

    segments = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.replace("，", ",").split(",")]
        if len(parts) < 3:
            continue
        try:
            start_s = parse_time_to_seconds(parts[0])
            end_s = parse_time_to_seconds(parts[1])
        except ValueError:
            continue
        if end_s <= start_s:
            continue
        segments.append({"start_s": start_s, "end_s": end_s, "stage_label": parts[2]})
    if not segments:
        return parse_stage_segments(None, duration_s, window_s)
    return segments


def parse_time_to_seconds(value: str) -> float:
    value = value.strip()
    if ":" not in value:
        return float(value)
    parts = [float(part) for part in value.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"Invalid time value: {value}")


def dominant_emotion(series: pd.Series) -> str:
    values = [str(item) for item in series.dropna().tolist() if str(item).strip()]
    if not values:
        return ""
    return pd.Series(values).mode().iloc[0]


def mean_or_nan(series: pd.Series) -> float:
    if series.empty:
        return float("nan")
    return float(pd.to_numeric(series, errors="coerce").mean())


def classify_experience_tone(
    visual_valence: float | None,
    visual_arousal: float | None,
    audio_valence: float | None,
    audio_arousal: float | None,
) -> str:
    valences = [v for v in [visual_valence, audio_valence] if v is not None and np.isfinite(v)]
    arousals = [v for v in [visual_arousal, audio_arousal] if v is not None and np.isfinite(v)]
    if not valences and not arousals:
        return "待复核"
    valence = float(np.mean(valences)) if valences else 0.0
    arousal = float(np.mean(arousals)) if arousals else 0.5
    if valence >= 0.25 and arousal < 0.65:
        return "积极顺畅"
    if valence >= 0.25 and arousal >= 0.65:
        return "积极高唤醒"
    if valence <= -0.2 and arousal >= 0.6:
        return "高唤醒低愉悦"
    if valence <= -0.2:
        return "低愉悦"
    if arousal >= 0.72:
        return "高唤醒"
    return "平稳"


def build_experience_map(
    visual_csv: str | Path,
    audio_csv: str | Path | None,
    output_dir: str | Path,
    *,
    stage_segments_text: str | None = None,
    window_s: float = 60.0,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    visual_df = pd.read_csv(visual_csv)
    visual_df["timestamp_s"] = pd.to_numeric(visual_df["timestamp_s"], errors="coerce")
    for col in ["valence", "arousal"]:
        visual_df[col] = pd.to_numeric(visual_df[col], errors="coerce")

    audio_df = pd.DataFrame()
    if audio_csv and Path(audio_csv).is_file():
        audio_df = pd.read_csv(audio_csv)
        for col in ["segment_start_s", "segment_end_s", "segment_mid_s", "audio_valence", "audio_arousal", "audio_dominance"]:
            if col in audio_df.columns:
                audio_df[col] = pd.to_numeric(audio_df[col], errors="coerce")

    duration_candidates = []
    if not visual_df.empty:
        duration_candidates.append(float(visual_df["timestamp_s"].max()))
    if not audio_df.empty and "segment_end_s" in audio_df:
        duration_candidates.append(float(audio_df["segment_end_s"].max()))
    duration_s = max(duration_candidates) if duration_candidates else window_s

    stages = parse_stage_segments(stage_segments_text, duration_s, window_s)
    rows = []
    for stage in stages:
        start_s = float(stage["start_s"])
        end_s = float(stage["end_s"])
        visual_slice = visual_df[
            (visual_df["timestamp_s"] >= start_s) & (visual_df["timestamp_s"] < end_s)
        ]
        audio_slice = audio_df
        if not audio_df.empty and "segment_mid_s" in audio_df:
            audio_slice = audio_df[
                (audio_df["segment_mid_s"] >= start_s) & (audio_df["segment_mid_s"] < end_s)
            ]

        visual_valence = mean_or_nan(visual_slice["valence"]) if not visual_slice.empty else float("nan")
        visual_arousal = mean_or_nan(visual_slice["arousal"]) if not visual_slice.empty else float("nan")
        audio_valence = (
            mean_or_nan(audio_slice["audio_valence"])
            if not audio_slice.empty and "audio_valence" in audio_slice
            else float("nan")
        )
        audio_arousal = (
            mean_or_nan(audio_slice["audio_arousal"])
            if not audio_slice.empty and "audio_arousal" in audio_slice
            else float("nan")
        )
        tone = classify_experience_tone(
            visual_valence,
            visual_arousal,
            audio_valence,
            audio_arousal,
        )
        rows.append(
            {
                "time_start_s": round(start_s, 3),
                "time_end_s": round(end_s, 3),
                "stage_label": stage["stage_label"],
                "visual_valence_mean": round_or_blank(visual_valence),
                "visual_arousal_mean": round_or_blank(visual_arousal),
                "dominant_visual_emotion": dominant_emotion(visual_slice["emotion"]) if not visual_slice.empty else "",
                "audio_valence_mean": round_or_blank(audio_valence),
                "audio_arousal_mean": round_or_blank(audio_arousal),
                "experience_tone": tone,
                "review_note": "人工复核：结合任务目标、界面画面和被试口述解释该阶段体验。",
            }
        )

    experience_df = pd.DataFrame(rows)
    experience_csv = output_path / "experience_map.csv"
    experience_df.to_csv(experience_csv, index=False, encoding="utf-8-sig")

    plot_paths = plot_outputs(visual_df, audio_df, experience_df, output_path)
    anomaly_result = build_anomaly_highlights(visual_df, audio_df, experience_df, output_path)
    plot_paths.update(anomaly_result["plot_paths"])
    return {
        "experience_csv": str(experience_csv.resolve()),
        "anomaly_csv": str(anomaly_result["anomaly_csv"].resolve()),
        "plot_paths": {key: str(path.resolve()) for key, path in plot_paths.items()},
        "duration_s": duration_s,
        "rows": rows,
        "anomaly_rows": anomaly_result["rows"],
    }


def round_or_blank(value: float) -> str:
    if value is None or not np.isfinite(value):
        return ""
    return f"{float(value):.6f}"


def robust_scale(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if values.empty:
        return 1.0
    median = float(values.median())
    mad = float(np.median(np.abs(values - median)))
    scale = mad * 1.4826
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(values.std(ddof=0))
    if not np.isfinite(scale) or scale < 1e-6:
        return 1.0
    return scale


def robust_low_scores(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    median = float(values.dropna().median()) if values.notna().any() else 0.0
    return ((median - values) / robust_scale(values)).clip(lower=0).fillna(0)


def robust_high_scores(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    median = float(values.dropna().median()) if values.notna().any() else 0.0
    return ((values - median) / robust_scale(values)).clip(lower=0).fillna(0)


def robust_change_scores(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    diffs = values.diff().abs().fillna(0)
    return (diffs / robust_scale(diffs)).clip(lower=0).fillna(0)


def estimate_window(points: pd.Series, default_s: float) -> float:
    values = pd.to_numeric(points, errors="coerce").dropna().sort_values()
    if len(values) < 2:
        return default_s
    diffs = values.diff().dropna()
    diffs = diffs[diffs > 0]
    if diffs.empty:
        return default_s
    return max(default_s, float(diffs.median()))


def stage_label_for_time(experience_df: pd.DataFrame, time_s: float) -> str:
    if experience_df.empty:
        return ""
    rows = experience_df[
        (pd.to_numeric(experience_df["time_start_s"], errors="coerce") <= time_s)
        & (pd.to_numeric(experience_df["time_end_s"], errors="coerce") >= time_s)
    ]
    if rows.empty:
        return ""
    return str(rows.iloc[0].get("stage_label", ""))


def score_severity(score: float) -> str:
    if score >= 3.0:
        return "高"
    if score >= 2.0:
        return "中"
    return "低"


def merge_reason(parts: list[str]) -> str:
    ordered = []
    for part in parts:
        if part and part not in ordered:
            ordered.append(part)
    return "；".join(ordered) if ordered else "相对波动较高"


def build_anomaly_highlights(
    visual_df: pd.DataFrame,
    audio_df: pd.DataFrame,
    experience_df: pd.DataFrame,
    output_dir: Path,
    *,
    max_rows: int = 10,
    min_score: float = 1.2,
) -> dict[str, Any]:
    rows = detect_anomaly_rows(visual_df, audio_df, experience_df, max_rows=max_rows, min_score=min_score)
    anomaly_df = pd.DataFrame(
        rows,
        columns=[
            "rank",
            "time_start_s",
            "time_end_s",
            "time_mid_s",
            "stage_label",
            "modality",
            "severity",
            "anomaly_score",
            "reason",
            "review_note",
        ],
    )
    anomaly_csv = output_dir / "anomaly_highlights.csv"
    anomaly_df.to_csv(anomaly_csv, index=False, encoding="utf-8-sig")
    plot_paths = plot_anomaly_highlights(visual_df, audio_df, anomaly_df, output_dir)
    return {"anomaly_csv": anomaly_csv, "plot_paths": plot_paths, "rows": rows}


def detect_anomaly_rows(
    visual_df: pd.DataFrame,
    audio_df: pd.DataFrame,
    experience_df: pd.DataFrame,
    *,
    max_rows: int,
    min_score: float,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []

    if not visual_df.empty and {"timestamp_s", "valence", "arousal"}.issubset(visual_df.columns):
        visual = visual_df.sort_values("timestamp_s").copy()
        visual_window = estimate_window(visual["timestamp_s"], 4.0)
        low_valence = robust_low_scores(visual["valence"])
        high_arousal = robust_high_scores(visual["arousal"])
        valence_change = robust_change_scores(visual["valence"])
        arousal_change = robust_change_scores(visual["arousal"])
        for idx, row in visual.iterrows():
            emotion = str(row.get("emotion", ""))
            reasons: list[str] = []
            score_parts = [
                float(low_valence.loc[idx]),
                float(high_arousal.loc[idx]),
                float(valence_change.loc[idx]) * 0.85,
                float(arousal_change.loc[idx]) * 0.85,
            ]
            if float(row.get("valence", 0.0)) <= -0.2 or low_valence.loc[idx] >= 1.4:
                reasons.append("视觉低愉悦")
            if high_arousal.loc[idx] >= 1.4:
                reasons.append("视觉高唤醒")
            if valence_change.loc[idx] >= 1.6 or arousal_change.loc[idx] >= 1.6:
                reasons.append("视觉情绪突变")
            if emotion in {"Anger", "Contempt", "Disgust", "Fear", "Sadness"}:
                reasons.append(f"负向表情：{emotion}")
                score_parts.append(0.8)
            score = max(score_parts)
            if score < min_score and not reasons:
                continue
            time_mid = float(row["timestamp_s"])
            candidates.append(
                {
                    "time_start_s": max(0.0, time_mid - visual_window / 2),
                    "time_end_s": time_mid + visual_window / 2,
                    "time_mid_s": time_mid,
                    "stage_label": stage_label_for_time(experience_df, time_mid),
                    "modality": "visual",
                    "anomaly_score": score,
                    "reason": merge_reason(reasons),
                }
            )

    if not audio_df.empty and {"segment_mid_s", "audio_valence", "audio_arousal"}.issubset(audio_df.columns):
        audio = audio_df.sort_values("segment_mid_s").copy()
        low_valence = robust_low_scores(audio["audio_valence"])
        high_arousal = robust_high_scores(audio["audio_arousal"])
        valence_change = robust_change_scores(audio["audio_valence"])
        arousal_change = robust_change_scores(audio["audio_arousal"])
        for idx, row in audio.iterrows():
            reasons = []
            score_parts = [
                float(low_valence.loc[idx]),
                float(high_arousal.loc[idx]),
                float(valence_change.loc[idx]) * 0.85,
                float(arousal_change.loc[idx]) * 0.85,
            ]
            audio_valence = float(row.get("audio_valence", 0.5))
            audio_arousal = float(row.get("audio_arousal", 0.5))
            if audio_valence <= 0.25 or low_valence.loc[idx] >= 1.4:
                reasons.append("语音低愉悦")
            if audio_arousal >= 0.85 or high_arousal.loc[idx] >= 1.4:
                reasons.append("语音高唤醒")
            if valence_change.loc[idx] >= 1.6 or arousal_change.loc[idx] >= 1.6:
                reasons.append("语音情绪突变")
            score = max(score_parts)
            if audio_arousal >= 0.85:
                score = max(score, 1.5 + (audio_arousal - 0.85) * 5)
            if audio_valence <= 0.25:
                score = max(score, 1.5 + (0.25 - audio_valence) * 5)
            if score < min_score and not reasons:
                continue
            start_s = float(row.get("segment_start_s", row["segment_mid_s"]))
            end_s = float(row.get("segment_end_s", row["segment_mid_s"]))
            time_mid = float(row["segment_mid_s"])
            candidates.append(
                {
                    "time_start_s": max(0.0, start_s),
                    "time_end_s": max(end_s, start_s),
                    "time_mid_s": time_mid,
                    "stage_label": stage_label_for_time(experience_df, time_mid),
                    "modality": "audio",
                    "anomaly_score": score,
                    "reason": merge_reason(reasons),
                }
            )

    if not candidates:
        return []

    candidates.sort(key=lambda item: item["anomaly_score"], reverse=True)
    selected: list[dict[str, Any]] = []
    for candidate in candidates:
        overlap = False
        for item in selected:
            same_modality = item["modality"] == candidate["modality"]
            near_time = abs(item["time_mid_s"] - candidate["time_mid_s"]) < 8.0
            if same_modality and near_time:
                overlap = True
                break
        if overlap:
            continue
        selected.append(candidate)
        if len(selected) >= max_rows:
            break

    selected.sort(key=lambda item: item["time_mid_s"])
    for rank, item in enumerate(selected, start=1):
        item["rank"] = rank
        item["time_start_s"] = round(float(item["time_start_s"]), 3)
        item["time_end_s"] = round(float(item["time_end_s"]), 3)
        item["time_mid_s"] = round(float(item["time_mid_s"]), 3)
        item["anomaly_score"] = round(float(item["anomaly_score"]), 3)
        item["severity"] = score_severity(float(item["anomaly_score"]))
        item["review_note"] = "建议人工回看该时间段：它只是情绪高关注线索，不等同于可用性问题结论。"
    return selected


def plot_outputs(
    visual_df: pd.DataFrame,
    audio_df: pd.DataFrame,
    experience_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    if not visual_df.empty:
        fig, ax = plt.subplots(figsize=(12, 4.8))
        ax.plot(visual_df["timestamp_s"], visual_df["valence"], label="visual_valence", linewidth=1.8)
        ax.plot(visual_df["timestamp_s"], visual_df["arousal"], label="visual_arousal", linewidth=1.8)
        ax.axhline(0, color="#888888", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Score")
        ax.set_title("Visual Valence / Arousal Timeline")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = output_dir / "visual_va_timeline.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths["visual_va_timeline"] = path

        label_order = EMOTION_LABEL_ORDER
        label_to_y = {label: idx for idx, label in enumerate(label_order)}
        y_values = [label_to_y.get(str(label), -1) for label in visual_df["emotion"]]
        fig, ax = plt.subplots(figsize=(12, 4.8))
        ax.scatter(visual_df["timestamp_s"], y_values, s=30, alpha=0.75)
        ax.set_yticks(list(label_to_y.values()))
        ax.set_yticklabels(label_order)
        ax.set_xlabel("Time (s)")
        ax.set_title("Dominant Visual Emotion Timeline")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        path = output_dir / "visual_discrete_emotion.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths["visual_discrete_emotion"] = path

    if not audio_df.empty and {"audio_valence", "audio_arousal", "segment_mid_s"}.issubset(audio_df.columns):
        fig, ax = plt.subplots(figsize=(12, 4.8))
        ax.plot(audio_df["segment_mid_s"], audio_df["audio_valence"], label="audio_valence", linewidth=1.8)
        ax.plot(audio_df["segment_mid_s"], audio_df["audio_arousal"], label="audio_arousal", linewidth=1.8)
        if "audio_dominance" in audio_df.columns:
            ax.plot(audio_df["segment_mid_s"], audio_df["audio_dominance"], label="audio_dominance", linewidth=1.2, alpha=0.7)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.set_title("Audio Valence / Arousal Timeline")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = output_dir / "audio_va_timeline.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths["audio_va_timeline"] = path

    if not experience_df.empty:
        plot_experience_map(experience_df, output_dir, paths)
    return paths


def plot_anomaly_highlights(
    visual_df: pd.DataFrame,
    audio_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.0), sharex=True)
    visual_ax, audio_ax = axes

    if not visual_df.empty and {"timestamp_s", "valence", "arousal"}.issubset(visual_df.columns):
        visual_ax.plot(visual_df["timestamp_s"], visual_df["valence"], label="visual_valence", linewidth=1.8)
        visual_ax.plot(visual_df["timestamp_s"], visual_df["arousal"], label="visual_arousal", linewidth=1.8)
        visual_ax.axhline(0, color="#888888", linewidth=0.8, alpha=0.5)
    visual_ax.set_ylabel("Visual score")
    visual_ax.set_title("Highlighted Emotion Moments for Human Review")
    visual_ax.grid(alpha=0.25)
    handles, labels = visual_ax.get_legend_handles_labels()
    if handles:
        visual_ax.legend(loc="upper right")

    if not audio_df.empty and {"segment_mid_s", "audio_valence", "audio_arousal"}.issubset(audio_df.columns):
        audio_ax.plot(audio_df["segment_mid_s"], audio_df["audio_valence"], label="audio_valence", linewidth=1.8)
        audio_ax.plot(audio_df["segment_mid_s"], audio_df["audio_arousal"], label="audio_arousal", linewidth=1.8)
        audio_ax.set_ylim(0, 1)
    audio_ax.set_xlabel("Time (s)")
    audio_ax.set_ylabel("Audio score")
    audio_ax.grid(alpha=0.25)
    handles, labels = audio_ax.get_legend_handles_labels()
    if handles:
        audio_ax.legend(loc="upper right")

    color_map = {"visual": "#f97316", "audio": "#ef4444"}
    for _, row in anomaly_df.iterrows():
        color = color_map.get(str(row.get("modality", "")), "#7c3aed")
        start_s = float(row["time_start_s"])
        end_s = float(row["time_end_s"])
        rank = int(row["rank"])
        target_ax = visual_ax if row.get("modality") == "visual" else audio_ax
        for ax in axes:
            ax.axvspan(start_s, end_s, color=color, alpha=0.14)
        y_min, y_max = target_ax.get_ylim()
        target_ax.text(
            (start_s + end_s) / 2,
            y_max,
            f"#{rank}",
            color=color,
            ha="center",
            va="top",
            fontsize=9,
            fontweight="bold",
        )

    if anomaly_df.empty:
        visual_ax.text(
            0.5,
            0.5,
            "No highlighted moments under current rules",
            transform=visual_ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            color="#666666",
        )

    fig.tight_layout()
    path = output_dir / "anomaly_highlights.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"anomaly_highlights": path}


def plot_experience_map(experience_df: pd.DataFrame, output_dir: Path, paths: dict[str, Path]) -> None:
    labels = experience_df["stage_label"].astype(str).tolist()
    x = np.arange(len(labels))
    visual_valence = pd.to_numeric(experience_df["visual_valence_mean"], errors="coerce")
    visual_arousal = pd.to_numeric(experience_df["visual_arousal_mean"], errors="coerce")
    audio_valence = pd.to_numeric(experience_df["audio_valence_mean"], errors="coerce")
    audio_arousal = pd.to_numeric(experience_df["audio_arousal_mean"], errors="coerce")

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.6), 5.2))
    ax.plot(x, visual_valence, marker="o", label="visual_valence")
    ax.plot(x, visual_arousal, marker="o", label="visual_arousal")
    if audio_valence.notna().any():
        ax.plot(x, audio_valence, marker="s", label="audio_valence")
    if audio_arousal.notna().any():
        ax.plot(x, audio_arousal, marker="s", label="audio_arousal")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title("UX Emotion Map by Stage")
    ax.set_ylabel("Mean score")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "experience_map.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths["experience_map"] = path


EMOTION_LABEL_ORDER = [
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build UX emotion map from visual/audio CSV files")
    parser.add_argument("--visual-csv", required=True)
    parser.add_argument("--audio-csv", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--window-s", type=float, default=60.0)
    parser.add_argument("--stage-segments", default=None, help="Optional text file with start,end,label lines")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    stage_text = Path(args.stage_segments).read_text(encoding="utf-8") if args.stage_segments else None
    result = build_experience_map(
        args.visual_csv,
        args.audio_csv,
        args.output_dir,
        stage_segments_text=stage_text,
        window_s=args.window_s,
    )
    print(result["experience_csv"])


if __name__ == "__main__":
    main()
