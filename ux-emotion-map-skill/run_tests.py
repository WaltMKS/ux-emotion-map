from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd

from scripts.build_experience_map import build_experience_map
from scripts.insight_llm import generate_insight_report
from scripts.statistics_report import build_statistical_summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def test_build_map_and_statistics(tmp: Path) -> None:
    visual_csv = tmp / "visual_emotion.csv"
    audio_csv = tmp / "audio_va.csv"
    write_csv(
        visual_csv,
        [
            {"timestamp_s": 0, "emotion": "Neutral", "valence": 0.1, "arousal": -0.1},
            {"timestamp_s": 2, "emotion": "Happiness", "valence": 0.4, "arousal": 0.2},
            {"timestamp_s": 4, "emotion": "Neutral", "valence": -0.2, "arousal": 0.1},
            {"timestamp_s": 6, "emotion": "Sadness", "valence": -0.5, "arousal": 0.4}
        ],
    )
    write_csv(
        audio_csv,
        [
            {"segment_start_s": 0, "segment_end_s": 4, "segment_mid_s": 2, "audio_valence": 0.7, "audio_arousal": 0.6, "audio_dominance": 0.5},
            {"segment_start_s": 4, "segment_end_s": 8, "segment_mid_s": 6, "audio_valence": 0.2, "audio_arousal": 0.9, "audio_dominance": 0.5}
        ],
    )
    result = build_experience_map(
        visual_csv,
        audio_csv,
        tmp,
        stage_segments_text="00:00,00:04,阶段A\n00:04,00:08,阶段B",
        window_s=4,
    )
    experience_df = pd.read_csv(result["experience_csv"])
    assert len(experience_df) == 2
    assert {"time_start_s", "time_end_s", "stage_label", "experience_tone"}.issubset(experience_df.columns)
    experience_df["researcher_note"] = ["用户开始探索", "用户对反馈产生疑问"]

    summary = build_statistical_summary(
        result["experience_csv"],
        tmp,
        anomaly_csv=result["anomaly_csv"],
        visual_csv=visual_csv,
        audio_csv=audio_csv,
        experience_table=experience_df,
    )
    assert summary["overall"]["stage_count"] == 2
    assert "statistics_summary_json" in summary["files"]
    assert Path(summary["files"]["statistics_summary_json"]).is_file()
    assert any(row["researcher_note"] for row in summary["stage_summaries"])


def test_missing_api_key_fallback(tmp: Path) -> None:
    original_key = os.environ.pop("OPENAI_API_KEY", None)
    try:
        (tmp / "experience_map.png").write_bytes(b"fake-png")
        (tmp / "anomaly_highlights.png").write_bytes(b"fake-png")
        summary = {
            "overall": {"stage_count": 1, "duration_text": "00:08", "trend": "整体较平稳", "anomaly_count": 0},
            "stage_summaries": [
                {"time_range": "00:00-00:08", "stage_label": "阶段A", "experience_tone": "平稳", "anomaly_count": 0, "researcher_note": "测试备注"}
            ],
            "evidence_boundary": "测试边界"
        }
        result = generate_insight_report(summary, tmp, project_root=tmp, env_path=tmp / ".env.missing")
        assert result["status"] == "missing_api_key"
        assert not result["used_llm"]
        assert Path(result["report_path"]).is_file()
        assert "未调用 LLM" in result["report_text"]
        assert "### 配图：阶段体验地图" in result["report_text"]
        assert "### 配图：异常/高关注时刻高亮图" in result["report_text"]
        assert "data:image/png;base64," in result["report_text"]
        saved_text = Path(result["report_path"]).read_text(encoding="utf-8")
        assert "![阶段体验地图](experience_map.png)" in saved_text
        assert "![异常/高关注时刻高亮图](anomaly_highlights.png)" in saved_text
    finally:
        if original_key is not None:
            os.environ["OPENAI_API_KEY"] = original_key


def test_pipeline_requires_ui_video() -> None:
    from app import run_pipeline

    try:
        run_pipeline(
            None,
            None,
            "",
            True,
            2.0,
            4.0,
            2.0,
            True,
            60.0,
            1,
            1,
        )
    except Exception as exc:
        assert "视频" in str(exc)
    else:
        raise AssertionError("run_pipeline should require an explicitly selected video.")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        test_build_map_and_statistics(tmp)
        test_missing_api_key_fallback(tmp)
        test_pipeline_requires_ui_video()
    print("All tests passed.")


if __name__ == "__main__":
    main()
