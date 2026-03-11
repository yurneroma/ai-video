"""配置模块 - 苍何 API 和默认参数"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # 硅基流动 API
    api_base_url: str = "https://api.siliconflow.cn"
    api_key: str = ""

    # 模型名称
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    image_model: str = "Kwai-Kolors/Kolors"
    video_model: str = "Wan-AI/Wan2.2-T2V-A14B"
    video_i2v_model: str = "Wan-AI/Wan2.2-I2V-A14B"

    # 默认参数
    scene_count: int = 7
    character_count: int = 2
    aspect_ratio: str = "16:9"
    video_seconds: int = 8

    # 超时
    llm_timeout: int = 60
    image_timeout: int = 300
    video_poll_interval: int = 10
    video_max_wait: int = 600

    # Agent
    max_iterations: int = 15

    # 输出目录
    output_dir: str = "outputs"


def load_config() -> Config:
    """从环境变量加载配置"""
    api_key = os.environ.get("SILICONFLOW_API_KEY", "")
    if not api_key:
        print("警告: 未设置 SILICONFLOW_API_KEY 环境变量")

    base_url = os.environ.get("SILICONFLOW_API_BASE_URL", Config.api_base_url)

    return Config(
        api_base_url=base_url,
        api_key=api_key,
    )
