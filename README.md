# AI漫导 - AI漫剧生成工具 (Python版)

输入创意描述，AI 自动生成剧本、分镜图片、视频片段，并合成完整视频。

## 技术栈

- Gradio UI
- 硅基流动 API（Qwen3 编排 / FLUX.1 生图 / Wan2.1 生视频）
- FFmpeg 视频合成

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 确保 FFmpeg 已安装
brew install ffmpeg  # macOS

# 设置 API Key（硅基流动）
export SILICONFLOW_API_KEY="your-api-key"

# 启动
python app.py
```

浏览器打开 http://localhost:7860

## 工作流程

1. 用户输入创意描述
2. Qwen3 构思剧本大纲（角色、场景）
3. FLUX.1-schnell 生成角色参考图 + 各场景分镜图
4. Wan2.1 基于分镜图生成视频片段
5. FFmpeg 合成完整视频
