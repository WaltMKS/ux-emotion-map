# 用户体验情绪地图 Skill

本项目将“可用性测试（轻声思维法）”重构为一个可运行的多模态情绪分析 Skill。终期版在中期 MVP 的基础上增加了三项能力：

- 终期演示流程：启动后不预载视频、音频或阶段分段，所有输入都在界面中手动选择或填写。
- 统计分析：基于视觉/语音情绪 CSV、阶段体验地图和高关注时刻生成 `statistics_summary.json` 与 `statistics_summary.md`。
- 二段式洞察报告：先运行分析，再填写 `researcher_note` 人工观察备注，再由研究者自主选择是否继续用 OpenAI-compatible LLM 生成 `insight_report.md`。

本 Skill 不自动判断困惑行为、错误操作或可用性问题。它输出的是可复核的情绪线索和产品洞察草稿，需要研究者结合任务目标、界面画面和原始录像做最终解释。

## 目录结构

```text
ux_emotion_map_skill/
  app.py
  run_tests.py
  requirements.txt
  .env.example
  scripts/
    analyze_video_emotion.py
    analyze_audio_va.py
    build_experience_map.py
    generate_report.py
    statistics_report.py
    insight_llm.py
  sample_data/
    final_demo_dataset/
    课堂示例_5分钟_山见客糯玉米_20260526/
  tests/
  docs/
```

## 终期演示输入

演示时在界面中手动选择视频文件。为了方便整理素材，建议把新视频放入：

```text
sample_data/final_demo_dataset/demo_video.mp4
```

音频有就手动选择；没有音频时，在界面中勾选“没有音频时从视频提取”。建议素材目录如下：

```text
sample_data/final_demo_dataset/demo_video.mp4
sample_data/final_demo_dataset/demo_audio.mp3   # 可选
```

阶段分段直接在界面文本框中填写，格式如下：

```text
00:00,00:30,进入任务与初始探索
00:30,01:20,关键操作与决策
01:20,02:00,结果确认与反馈
```

如果没有选择音频且勾选了“没有音频时从视频提取”，系统会尝试用 ffmpeg 从所选视频抽取音频；如果抽取失败，会降级为视觉-only 分析。系统不会自动使用任何旧示例音频。

## 安装

建议使用 Python 3.10、3.11 或 3.12：

```powershell
cd "G:\BaiduSyncdisk\研究生\学习\智能设计系统与管理策略\中期\ux_emotion_map_skill"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.org/simple
```

## 模型部署说明

GitHub 仓库不包含模型文件、虚拟环境、`.env` 和大体积输出文件。完整运行分析前，需要在本地准备模型文件：

```text
models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx
models/audio_emotion/wav2small/model.safetensors
```

语音模型可通过脚本下载到本地：

```powershell
.\.venv\Scripts\python.exe scripts\download_models.py
```

注意：该脚本会检查视觉 ONNX 模型是否已经存在，并下载/检查语音模型。视觉模型 `enet_b0_8_va_mtl.onnx` 体积较大，未随 GitHub 仓库提交；如换机器部署，需要手动将该文件放到 `models/affectnet_emotions/onnx/` 目录下。

如果只是检查项目结构、界面说明和统计/LLM fallback 逻辑，可以先运行轻量测试：

```powershell
.\.venv\Scripts\python.exe run_tests.py
```

## LLM 配置

复制 `.env.example` 为 `.env`，填写 OpenAI-compatible 配置：

```text
OPENAI_API_KEY=你的 key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

不配置 API Key 也可以运行完整分析流程；“生成洞察报告”是可选协作步骤。若研究者选择点击但未配置 Key，系统会生成本地 fallback 报告，并提示缺少 Key。

LLM 只接收 `statistics_summary.json` 中的统计摘要和界面里的 `researcher_note`，不会接收原始视频或音频；是否继续与 AI 协作由研究者决定。

## 启动

双击：

```text
start_gradio.bat
```

或手动运行：

```powershell
.\.venv\Scripts\python.exe app.py
```

打开：

```text
http://127.0.0.1:7860
```

## 终期演示流程

1. 在“数据与参数”页手动选择视频。
2. 有音频就选择音频；没有音频就勾选“没有音频时从视频提取”。
3. 在阶段分段文本框中直接填写 `开始,结束,阶段名`。
4. 点击“运行分析”。
5. 在“统计与人工修正”页查看体验地图，并在 `researcher_note` 列写入人工观察备注。
6. 自主决定是否点击“生成洞察报告”；如果不点击，统计摘要和人工备注仍可作为交付依据。
7. 在“图表”和“下载”页查看并导出结果。

运行后会在 `outputs/run_<时间戳>/` 下生成：

- `visual_emotion.csv`
- `audio_va.csv` 或视觉-only fallback
- `experience_map.csv`
- `experience_map_reviewed.csv`
- `anomaly_highlights.csv`
- `statistics_summary.json`
- `statistics_summary.md`
- `experience_map_report.md`
- `insight_report.md`
- 多张 PNG 图表

## 测试

快速测试不运行重模型，只验证聚合、统计和无 API Key fallback：

```powershell
.\.venv\Scripts\python.exe run_tests.py
```

测试数据说明位于：

```text
test_data.json
tests/reference_answers.json
tests/baseline_results.json
```

## 汇报口径

建议在终期汇报中这样表述：

> 终期版将中期的端到端 MVP 打磨为“可分析、可修正、可解释”的 Skill。AI 负责生成视觉/语音情绪线索、统计摘要和洞察报告草稿；研究者负责阶段划分、人工观察备注和最终可用性解释。情绪曲线是证据线索，不直接等同于问题结论。
