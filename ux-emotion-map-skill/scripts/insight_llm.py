from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"

CHART_ASSETS = [
    {
        "filename": "visual_va_timeline.png",
        "title": "视觉 VA 曲线",
        "section": "可视化意味着什么",
        "description": "用于查看视觉表情线索中的愉悦度和唤醒度变化。",
    },
    {
        "filename": "visual_discrete_emotion.png",
        "title": "视觉离散情绪时间线",
        "section": "可视化意味着什么",
        "description": "用于查看不同阶段主导表情类别的变化。",
    },
    {
        "filename": "audio_va_timeline.png",
        "title": "语音 VA 曲线",
        "section": "可视化意味着什么",
        "description": "用于查看语音情绪线索中的愉悦度、唤醒度和支配度变化。",
    },
    {
        "filename": "experience_map.png",
        "title": "阶段体验地图",
        "section": "阶段洞察",
        "description": "用于比较各任务阶段的综合情绪趋势。",
    },
    {
        "filename": "anomaly_highlights.png",
        "title": "异常/高关注时刻高亮图",
        "section": "重点回看片段",
        "description": "用于定位建议人工复核的高关注片段。",
    },
]


def load_env_file(path: str | Path | None) -> dict[str, str]:
    if path is None:
        return {}
    env_path = Path(path)
    if not env_path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip().lstrip("\ufeff")
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def resolve_llm_config(project_root: str | Path, env_path: str | Path | None = None) -> dict[str, str]:
    root = Path(project_root)
    file_values = load_env_file(env_path or root / ".env")
    return {
        "api_key": os.environ.get("OPENAI_API_KEY") or file_values.get("OPENAI_API_KEY", ""),
        "base_url": os.environ.get("OPENAI_BASE_URL") or file_values.get("OPENAI_BASE_URL", DEFAULT_BASE_URL),
        "model": os.environ.get("OPENAI_MODEL") or file_values.get("OPENAI_MODEL", DEFAULT_MODEL),
    }


def generate_insight_report(
    summary: dict[str, Any],
    output_dir: str | Path,
    *,
    project_root: str | Path,
    env_path: str | Path | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    report_path = output_path / "insight_report.md"
    config = resolve_llm_config(project_root, env_path=env_path)
    available_charts = collect_chart_assets(output_path)

    if not config["api_key"]:
        text = _fallback_report(summary, "未配置 OPENAI_API_KEY，因此没有调用 LLM。")
        file_text = insert_charts_into_report(text, available_charts, embed_images=False)
        preview_text = insert_charts_into_report(text, available_charts, embed_images=True)
        report_path.write_text(file_text, encoding="utf-8")
        return {
            "report_path": str(report_path.resolve()),
            "report_text": preview_text,
            "status": "missing_api_key",
            "used_llm": False,
        }

    try:
        text = _call_openai_compatible_chat(summary, config, available_charts=available_charts)
        file_text = insert_charts_into_report(text, available_charts, embed_images=False)
        preview_text = insert_charts_into_report(text, available_charts, embed_images=True)
        report_path.write_text(file_text, encoding="utf-8")
        return {
            "report_path": str(report_path.resolve()),
            "report_text": preview_text,
            "status": "ok",
            "used_llm": True,
        }
    except Exception as exc:  # Keep the UI usable even when the network/model fails.
        text = _fallback_report(summary, f"LLM 调用失败：{exc}")
        file_text = insert_charts_into_report(text, available_charts, embed_images=False)
        preview_text = insert_charts_into_report(text, available_charts, embed_images=True)
        report_path.write_text(file_text, encoding="utf-8")
        return {
            "report_path": str(report_path.resolve()),
            "report_text": preview_text,
            "status": "llm_error",
            "used_llm": False,
        }


def _chat_endpoint(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    return f"{clean}/chat/completions"


def collect_chart_assets(output_dir: Path) -> list[dict[str, str]]:
    charts = []
    for asset in CHART_ASSETS:
        path = output_dir / asset["filename"]
        if path.is_file():
            charts.append(
                {
                    **asset,
                    "relative_path": path.name,
                    "absolute_path": str(path.resolve()),
                }
            )
    return charts


def insert_charts_into_report(
    text: str,
    charts: list[dict[str, str]],
    *,
    embed_images: bool,
) -> str:
    if not charts:
        return text.strip()
    result = text.rstrip()
    inserted_indexes: set[int] = set()
    for section in _ordered_sections(charts):
        section_indexes = [idx for idx, chart in enumerate(charts) if chart["section"] == section]
        block = _render_chart_block([charts[idx] for idx in section_indexes], embed_images=embed_images)
        if not block:
            continue
        new_result, inserted = _insert_block_after_section(result, section, block)
        if inserted:
            result = new_result
            inserted_indexes.update(section_indexes)

    remaining = [chart for idx, chart in enumerate(charts) if idx not in inserted_indexes]
    if remaining:
        result = result.rstrip() + "\n\n## 补充图表\n\n" + _render_chart_block(remaining, embed_images=embed_images).lstrip()
    return result.rstrip()


def _ordered_sections(charts: list[dict[str, str]]) -> list[str]:
    sections = []
    for chart in charts:
        section = chart["section"]
        if section not in sections:
            sections.append(section)
    return sections


def _insert_block_after_section(text: str, section: str, block: str) -> tuple[str, bool]:
    lines = text.splitlines()
    heading_index = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#") and _normalize_heading(stripped) == _normalize_heading(section):
            heading_index = idx
            break
    if heading_index is None:
        return text, False

    insert_at = len(lines)
    for idx in range(heading_index + 1, len(lines)):
        stripped = lines[idx].strip()
        if stripped.startswith("## "):
            insert_at = idx
            break
    new_lines = lines[:insert_at]
    if new_lines and new_lines[-1].strip():
        new_lines.append("")
    new_lines.extend(block.strip().splitlines())
    if insert_at < len(lines) and new_lines[-1].strip():
        new_lines.append("")
    new_lines.extend(lines[insert_at:])
    return "\n".join(new_lines), True


def _normalize_heading(value: str) -> str:
    text = value.lstrip("#").strip()
    if "." in text[:4]:
        maybe_number, rest = text.split(".", 1)
        if maybe_number.strip().isdigit():
            text = rest.strip()
    return text.replace("：", ":").split(":")[0].strip()


def _render_chart_block(charts: list[dict[str, str]], *, embed_images: bool) -> str:
    lines: list[str] = []
    for chart in charts:
        title = chart["title"]
        description = chart["description"]
        image_src = chart["relative_path"]
        if embed_images:
            image_src = _image_data_url(Path(chart["absolute_path"])) or chart["relative_path"]
        lines.extend(
            [
                f"### 配图：{title}",
                "",
                description,
                "",
                f"![{title}]({image_src})",
                "",
            ]
        )
    return "\n".join(lines)


def _image_data_url(path: Path) -> str | None:
    if not path.is_file():
        return None
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(path.suffix.lower())
    if not mime:
        return None
    try:
        data = base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        return None
    return f"data:{mime};base64,{data}"


def _call_openai_compatible_chat(
    summary: dict[str, Any],
    config: dict[str, str],
    *,
    available_charts: list[dict[str, str]],
) -> str:
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2)
    if len(summary_text) > 24000:
        summary_text = summary_text[:24000] + "\n...（统计摘要过长，已截断）"
    chart_text = "\n".join(
        f"- {chart['title']}（对应章节：{chart['section']}）"
        for chart in available_charts
    ) or "本次没有可插入图表。"

    messages = [
        {
            "role": "system",
            "content": (
                "你是一名谨慎的 UX 研究与产品洞察分析师。"
                "你只能根据提供的统计摘要、阶段名、高关注时刻和研究者人工备注进行解释。"
                "不要声称看过原始视频或音频；不要把情绪线索直接等同于确定的可用性问题。"
                "原因解释必须引用阶段名、统计指标、高关注原因或 researcher_note。"
            ),
        },
        {
            "role": "user",
            "content": (
                "请生成一份中文产品洞察报告，结构为：\n"
                "1. 结论摘要：3-5 条。\n"
                "2. 可视化意味着什么：解释各类图表应该如何读。\n"
                "3. 阶段洞察：逐阶段说明情绪表现、可能原因和证据。\n"
                "4. 重点回看片段：列出需要人工复核的时间段和原因。\n"
                "5. 设计/研究建议：给出下一步研究或产品优化建议。\n"
                "请保持产品洞察风格，表达清楚但保留证据边界。\n\n"
                "本次报告可插入以下图表。你只能依据图表标题理解其用途，不要声称直接看到了图片内容：\n"
                f"{chart_text}\n\n"
                f"统计摘要 JSON：\n```json\n{summary_text}\n```"
            ),
        },
    ]
    body = json.dumps(
        {
            "model": config["model"],
            "messages": messages,
            "temperature": 0.35,
        },
        ensure_ascii=True,
    ).encode("utf-8")
    request = urllib.request.Request(
        _chat_endpoint(config["base_url"]),
        data=body,
        headers={
            "Authorization": f"Bearer {config['api_key']}",
            "Content-Type": "application/json; charset=utf-8",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError("LLM 响应中没有 choices。")
    content = choices[0].get("message", {}).get("content")
    if not content:
        raise RuntimeError("LLM 响应中没有 message.content。")
    return str(content).strip()


def _fallback_report(summary: dict[str, Any], reason: str) -> str:
    overall = summary.get("overall", {})
    lines = [
        "# 产品洞察报告（未调用 LLM）",
        "",
        f"> {reason}",
        "",
        "## 结论摘要",
        "",
        f"- 阶段数：{overall.get('stage_count', 0)}",
        f"- 总时长：{overall.get('duration_text', '')}",
        f"- 整体趋势：{overall.get('trend', '')}",
        f"- 高关注时刻数量：{overall.get('anomaly_count', 0)}",
        "",
        "## 可视化意味着什么",
        "",
        "视觉、语音和阶段图表用于把模型输出组织成可复核线索；图片会作为本章节配图插入。",
        "",
        "## 阶段洞察",
        "",
    ]
    for row in summary.get("stage_summaries", []):
        note = row.get("researcher_note") or "未填写人工观察备注"
        lines.append(
            "- "
            f"{row.get('time_range', '')} {row.get('stage_label', '')}："
            f"体验语调={row.get('experience_tone', '')}，"
            f"高关注数={row.get('anomaly_count', 0)}，"
            f"人工备注={note}。"
        )
    lines.extend(
        [
            "",
            "## 重点回看片段",
            "",
            "请优先查看高关注时刻图和异常列表；这些片段只代表建议回看的优先级。",
            "",
            "## 设计/研究建议",
            "",
            "补充 researcher_note 后重新生成报告，可以让原因解释更接近真实任务上下文。",
            "",
            "## 如何启用 LLM 报告",
            "",
            "复制 `.env.example` 为 `.env`，填写 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL`，"
            "然后重新点击“生成洞察报告”。",
            "",
            f"> {summary.get('evidence_boundary', '')}",
            "",
        ]
    )
    return "\n".join(lines)
