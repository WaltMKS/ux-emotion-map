# 终期演示数据集占位目录

本目录只用于整理终期演示素材。实际演示时，需要在界面中手动选择视频和音频；应用启动时不会自动预载这里的文件。

```text
sample_data/final_demo_dataset/
  demo_video.mp4
  demo_audio.mp3        # 可选；缺失时系统会尝试用 ffmpeg 从视频抽音频
```

阶段分段直接在界面文本框中填写，推荐格式：

```text
00:00,00:30,进入任务与初始探索
00:30,01:20,关键操作与决策
01:20,02:00,结果确认与反馈
```

注意：`demo_video.mp4` 和 `demo_audio.mp3` 不会发送给 LLM。LLM 只接收统计摘要和研究者在界面里填写的 `researcher_note`。
