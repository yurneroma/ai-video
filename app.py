"""AI漫导 - Gradio 主界面"""

from __future__ import annotations

import asyncio
import logging
import os

import gradio as gr

from config import load_config
from agent import react_agent
from utils.video_merge import merge_videos

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)

config = load_config()


def _collect_videos_from_events(events: list) -> list[str]:
    """从事件列表中收集所有视频路径"""
    return [e["path"] for e in events if e.get("type") == "video" and e.get("path")]


async def _run_agent(
    user_input: str,
    scene_count: int,
    character_count: int,
    style: str,
    chatbot: list,
):
    """运行 Agent 并实时更新聊天界面"""
    if not config.api_key:
        chatbot = [*chatbot, {"role": "assistant", "content": "❌ 请先设置环境变量 SILICONFLOW_API_KEY"}]
        yield chatbot, None, "未配置 API Key"
        return

    if not user_input.strip():
        yield chatbot, None, "等待输入"
        return

    chatbot = [*chatbot, {"role": "user", "content": user_input}]
    yield chatbot, None, "开始生成..."

    thinking_buffer = ""
    generated_events: list[dict] = []
    current_response = ""

    async for event in react_agent.run(
        config,
        user_input,
        scene_count=scene_count,
        character_count=character_count,
        style=style,
    ):
        if event.type == "thinking":
            thinking_buffer += event.content
            current_response = f"🤔 **思考中...**\n\n{thinking_buffer}"
            display_chatbot = [*chatbot, {"role": "assistant", "content": current_response}]
            yield display_chatbot, None, f"迭代中... (思考)"

        elif event.type == "tool_call":
            action = event.data.get("action", "")
            current_response += f"\n\n🔧 **调用工具:** {action}"
            display_chatbot = [*chatbot, {"role": "assistant", "content": current_response}]
            yield display_chatbot, None, f"执行: {action}"
            thinking_buffer = ""

        elif event.type == "image":
            image_path = event.content
            scene_idx = event.data.get("scene_index", "?")
            generated_events.append({"type": "image", "path": image_path, "scene": scene_idx})

            if os.path.isfile(image_path):
                img_md = f"\n\n🖼️ **场景 {scene_idx} 图片:**\n![scene_{scene_idx}]({image_path})"
            else:
                img_md = f"\n\n🖼️ **场景 {scene_idx} 图片:** {image_path}"
            current_response += img_md
            display_chatbot = [*chatbot, {"role": "assistant", "content": current_response}]
            yield display_chatbot, None, f"图片已生成: 场景 {scene_idx}"

        elif event.type == "video":
            video_path = event.content
            scene_idx = event.data.get("scene_index", "?")
            generated_events.append({"type": "video", "path": video_path, "scene": scene_idx})
            current_response += f"\n\n🎬 **场景 {scene_idx} 视频已生成**"
            display_chatbot = [*chatbot, {"role": "assistant", "content": current_response}]
            yield display_chatbot, video_path, f"视频已生成: 场景 {scene_idx}"

        elif event.type == "error":
            current_response += f"\n\n⚠️ {event.content}"
            display_chatbot = [*chatbot, {"role": "assistant", "content": current_response}]
            yield display_chatbot, None, f"错误: {event.content}"

        elif event.type == "complete":
            current_response += f"\n\n✅ {event.content}"
            # 尝试合成最终视频
            video_paths = _collect_videos_from_events(generated_events)
            final_video = None
            if len(video_paths) > 1:
                try:
                    current_response += "\n\n🎬 **正在合成最终视频...**"
                    display_chatbot = [*chatbot, {"role": "assistant", "content": current_response}]
                    yield display_chatbot, None, "合成视频中..."

                    final_video = merge_videos(config, video_paths)
                    current_response += f"\n\n🎉 **最终视频已合成:** {final_video}"
                except Exception as e:
                    current_response += f"\n\n⚠️ 视频合成失败: {e}"
            elif len(video_paths) == 1:
                final_video = video_paths[0]

            chatbot = [*chatbot, {"role": "assistant", "content": current_response}]
            yield chatbot, final_video, "完成"
            return

    # 循环结束但没有 complete 事件
    chatbot = [*chatbot, {"role": "assistant", "content": current_response}]
    yield chatbot, None, "完成"


def run_sync(user_input, scene_count, character_count, style, chatbot):
    """同步包装器"""
    loop = asyncio.new_event_loop()
    gen = _run_agent(user_input, scene_count, character_count, style, chatbot)

    async def collect():
        results = []
        async for item in gen:
            results.append(item)
        return results

    results = loop.run_until_complete(collect())
    loop.close()
    for r in results:
        yield r


def build_ui() -> gr.Blocks:
    """构建 Gradio 界面"""
    with gr.Blocks(
        title="AI漫导 - AI漫剧生成工具",
    ) as app:
        gr.Markdown("# 🎬 AI漫导\n输入你的创意，AI 自动生成漫剧视频")

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="对话",
                    height=500,
                )
                with gr.Row():
                    user_input = gr.Textbox(
                        label="输入你的创意",
                        placeholder="例如：制作一个樱花树下女孩读书的唯美视频",
                        scale=4,
                    )
                    submit_btn = gr.Button("🚀 开始生成", variant="primary", scale=1)

            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ 参数设置")
                scene_count = gr.Slider(
                    minimum=1, maximum=15, value=7, step=1,
                    label="场景数量",
                )
                character_count = gr.Slider(
                    minimum=1, maximum=5, value=2, step=1,
                    label="角色数量",
                )
                style = gr.Dropdown(
                    choices=["动漫风格", "写实风格", "水彩风格", "赛博朋克", "中国水墨", "像素风格"],
                    value="动漫风格",
                    label="画面风格",
                )
                status = gr.Textbox(label="状态", interactive=False)
                video_output = gr.Video(label="生成的视频")

        submit_btn.click(
            fn=run_sync,
            inputs=[user_input, scene_count, character_count, style, chatbot],
            outputs=[chatbot, video_output, status],
        )
        user_input.submit(
            fn=run_sync,
            inputs=[user_input, scene_count, character_count, style, chatbot],
            outputs=[chatbot, video_output, status],
        )

    return app


if __name__ == "__main__":
    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Soft(),
    )
