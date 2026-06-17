# GitHub 上传与部署说明

## 1. GitHub 上传什么

GitHub 仓库建议只上传 Skill 源码和说明文档，不上传模型、虚拟环境、API Key、正式测试视频和大体积输出。

建议上传目录：`中期/ux_emotion_map_skill/`

应包含：

- `app.py`
- `requirements.txt`
- `README.md`
- `.env.example`
- `.gitignore`
- `run_tests.py`
- `test_data.json`
- `start_gradio.bat`
- `start_gradio.ps1`
- `scripts/`
- `docs/`
- `tests/`
- `sample_data/final_demo_dataset/`

不上传：

- `.venv/`
- `.env`
- `models/`
- `outputs/`
- `logs/`
- `__pycache__/`
- `.mp4` / `.wav` / `.mp3` 等大体积媒体文件

## 2. GitHub 网页上传方式

适合不想用命令行的情况。

1. 打开 GitHub，点击右上角 `+`，选择 `New repository`。
2. Repository name 建议填写：`ux-emotion-map-skill`。
3. 选择 `Private` 或 `Public`。如果不确定，建议选 `Private`。
4. 不要勾选自动生成 README，因为项目里已有 `README.md`。
5. 创建仓库后，点击 `uploading an existing file`。
6. 将 `中期/ux_emotion_map_skill/` 中除 `.venv/`、`.env`、`models/`、`outputs/`、`logs/`、`__pycache__/` 之外的文件拖进去。
7. 点击 `Commit changes`。

这种方式最简单，但文件夹较多时容易漏文件；如果会用命令行，建议使用下面的 Git 命令方式。

## 3. Git 命令上传方式

在 PowerShell 中运行：

```powershell
cd "G:\BaiduSyncdisk\研究生\学习\智能设计系统与管理策略\中期\ux_emotion_map_skill"
git init
git add .
git status
git commit -m "Final UX emotion map skill"
git branch -M main
git remote add origin https://github.com/你的用户名/ux-emotion-map-skill.git
git push -u origin main
```

如果 GitHub 仓库已经存在，并且 `remote origin` 已经添加过，可以只运行：

```powershell
git add .
git commit -m "Update final skill deliverables"
git push
```

上传前请务必检查：

```powershell
git status --ignored
```

确认 `.env`、`.venv/`、`models/` 和 `outputs/` 没有进入待提交列表。

## 4. 老师如何部署使用

老师或同学拿到 GitHub 仓库后，可按以下步骤部署。

### 4.1 克隆项目

```powershell
git clone https://github.com/你的用户名/ux-emotion-map-skill.git
cd ux-emotion-map-skill
```

### 4.2 创建环境并安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.org/simple
```

建议 Python 版本为 3.10、3.11 或 3.12。

### 4.3 准备模型文件

GitHub 仓库不包含模型文件。完整运行分析前，需要准备：

```text
models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx
models/audio_emotion/wav2small/model.safetensors
```

语音模型可运行脚本下载：

```powershell
.\.venv\Scripts\python.exe scripts\download_models.py
```

视觉模型 `enet_b0_8_va_mtl.onnx` 未随仓库提交，需要手动放入：

```text
models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx
```

如果只检查代码结构和统计/LLM fallback 逻辑，不准备模型也可以先运行：

```powershell
.\.venv\Scripts\python.exe run_tests.py
```

### 4.4 配置可选 LLM

如果需要生成 OpenAI-compatible 洞察报告，复制 `.env.example` 为 `.env`：

```powershell
Copy-Item .env.example .env
```

填写：

```text
OPENAI_API_KEY=你的 key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

不配置 API Key 也可以运行完整分析流程；点击“生成洞察报告”时会生成本地 fallback 报告。

### 4.5 启动界面

```powershell
.\.venv\Scripts\python.exe app.py
```

浏览器打开：

```text
http://127.0.0.1:7860
```

界面使用流程：

1. 选择视频文件。
2. 有音频就选择音频；没有音频就勾选“没有音频时从视频提取”。
3. 在阶段文本框填写 `开始,结束,阶段名`。
4. 点击“运行分析”。
5. 在体验地图中填写 `researcher_note`。
6. 自主决定是否点击“生成洞察报告”。
7. 在下载区导出 CSV、JSON、Markdown 和图表。

## 5. 课程提交包和 GitHub 的区别

课程提交包可以包含：

- 终期报告 Markdown
- 截图
- 演示录屏
- `1080p.mp4`
- `360p.mp4`
- 正式测试输出 `run_20260617_131304`

GitHub 仓库建议只包含源码和部署说明，不包含模型、视频和大体积输出。

