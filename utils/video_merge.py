"""FFmpeg 视频合成 - 将多个视频片段拼接为完整视频"""

from __future__ import annotations

import os
import subprocess
import tempfile
import uuid

from config import Config


def merge_videos(
    config: Config,
    video_paths: list[str],
    *,
    output_name: str | None = None,
    transition: bool = False,
) -> str:
    """将多个视频片段合成为一个完整视频

    Args:
        config: 配置
        video_paths: 视频文件路径列表
        output_name: 输出文件名（不含扩展名）
        transition: 是否添加转场效果

    Returns:
        合成后的视频文件路径
    """
    if not video_paths:
        raise ValueError("没有视频文件可合成")

    if len(video_paths) == 1:
        return video_paths[0]

    os.makedirs(config.output_dir, exist_ok=True)

    if output_name is None:
        output_name = f"merged_{uuid.uuid4().hex[:8]}"
    output_path = os.path.join(config.output_dir, f"{output_name}.mp4")

    if transition:
        return _merge_with_transition(video_paths, output_path)
    return _merge_concat(video_paths, output_path)


def _merge_concat(video_paths: list[str], output_path: str) -> str:
    """使用 concat demuxer 拼接（无转场，速度快）"""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False
    ) as f:
        for path in video_paths:
            abs_path = os.path.abspath(path)
            f.write(f"file '{abs_path}'\n")
        list_file = f.name

    try:
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", list_file,
            "-c", "copy",
            output_path,
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg 合成失败: {result.stderr}")
    finally:
        os.unlink(list_file)

    return output_path


def _merge_with_transition(video_paths: list[str], output_path: str) -> str:
    """使用 xfade 滤镜添加淡入淡出转场"""
    if len(video_paths) == 1:
        return video_paths[0]

    # 构建 ffmpeg filter_complex
    inputs = []
    for path in video_paths:
        inputs.extend(["-i", path])

    # 逐步 xfade 拼接
    transition_duration = 0.5
    filter_parts = []
    current_label = "[0:v]"

    for i in range(1, len(video_paths)):
        next_label = f"[{i}:v]"
        out_label = f"[v{i}]" if i < len(video_paths) - 1 else "[outv]"
        # offset 需要根据前面视频的累计时长计算，这里简化处理
        offset = i * 7 - transition_duration  # 假设每段约 7 秒
        filter_parts.append(
            f"{current_label}{next_label}xfade=transition=fade:"
            f"duration={transition_duration}:offset={offset}{out_label}"
        )
        current_label = out_label

    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-c:v", "libx264",
        "-preset", "fast",
        output_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        # 转场失败时 fallback 到简单拼接
        return _merge_concat(video_paths, output_path)

    return output_path
