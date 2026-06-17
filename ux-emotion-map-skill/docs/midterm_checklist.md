# 中期汇报材料清单

## 已放入本目录的材料

- 可运行 Gradio 原型：`app.py`
- 视频情绪脚本：`scripts/analyze_video_emotion.py`
- 语音 VA 脚本：`scripts/analyze_audio_va.py`
- 体验地图合并脚本：`scripts/build_experience_map.py`
- 报告生成脚本：`scripts/generate_report.py`
- 模型检查脚本：`scripts/download_models.py`
- 最小视觉模型：`models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx`
- 示例数据：`sample_data/课堂示例_5分钟_山见客糯玉米_20260526`
- Skill 设计文档：`docs/skill_design_v1.md`
- 运行说明：`README.md`

## 运行后会生成的材料

- `outputs/run_<时间戳>/visual_emotion.csv`
- `outputs/run_<时间戳>/audio_va.csv`
- `outputs/run_<时间戳>/experience_map.csv`
- `outputs/run_<时间戳>/anomaly_highlights.csv`
- `outputs/run_<时间戳>/visual_va_timeline.png`
- `outputs/run_<时间戳>/visual_discrete_emotion.png`
- `outputs/run_<时间戳>/audio_va_timeline.png`
- `outputs/run_<时间戳>/experience_map.png`
- `outputs/run_<时间戳>/anomaly_highlights.png`
- `outputs/run_<时间戳>/experience_map_report.md`

## 需要人工补充到 PPT 的内容

- 小组成员和角色分工：方法专家、Vibe Coder、测试与文档。
- 项目仓库地址或本地目录说明。
- Vibe Coding 对话记录：总轮次、最有效提示词、最坑报错和解决方式。
- 当前示例素材说明：这是直播片段转化为课堂演示素材，用来验证情绪地图 Skill 的端到端流程。
- 中期汇报截图：Gradio 界面、运行过程、五张图表、体验地图表格、异常/高关注时刻表格。
- 已知问题：不做 UI 状态、鼠标行为、错误弹窗、困惑行为自动检测。

## PPT 建议结构

1. 项目概览：从可用性测试到用户体验情绪地图 Skill。
2. 方法五要素拆解：输入、过程、输出、决策点、痛点。
3. AI 能力映射：视觉处理、语音处理、时间序列聚合、报告生成。
4. Skill 架构：管道式 + 交互式混合架构。
5. Human-in-the-Loop：阶段输入和体验解释由研究者负责。
6. MVP 三轮开发：数据准备、核心 AI 分析、Gradio 集成。
7. MVP 演示：输入示例数据，输出体验地图和报告。
8. 评估框架：准确性、一致性、可解释性、效率、体验。
9. Vibe Coding 经验和下一步。

## 汇报时建议强调

- 本 MVP 满足“可运行、端到端、有意义”。
- 本地模型路线与课程示例的 API 路线不同，但仍然符合“AI 可执行、人与 AI 协同”的课程目标。
- 情绪曲线是辅助线索，不替代研究者对可用性问题的判断。
