"""图片生成服务 - 硅基流动 API"""

from __future__ import annotations

import logging
import os
import uuid

import httpx

from config import Config

logger = logging.getLogger(__name__)


async def generate_image(
    config: Config,
    prompt: str,
    *,
    reference_image_url: str | None = None,
    aspect_ratio: str = "16:9",
) -> str:
    """生成图片，返回本地保存路径"""
    url = f"{config.api_base_url}/v1/images/generations"
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }

    full_prompt = _clean_prompt(prompt)
    if reference_image_url:
        full_prompt = f"{full_prompt}, consistent with reference character style"

    image_size = _aspect_to_size(aspect_ratio)
    payload: dict = {
        "model": config.image_model,
        "prompt": full_prompt,
        "image_size": image_size,
        "batch_size": 1,
        "num_inference_steps": 20,
        "guidance_scale": 7.5,
    }

    logger.info(
        "[IMAGE] 请求: model=%s, size=%s, prompt=%.80s...",
        config.image_model, image_size, full_prompt,
    )

    async with httpx.AsyncClient(timeout=config.image_timeout) as client:
        resp = await client.post(url, headers=headers, json=payload)
        logger.info("[IMAGE] 响应状态: %d", resp.status_code)
        if resp.status_code != 200:
            logger.error("[IMAGE] 错误响应: %s", resp.text[:500])
        resp.raise_for_status()
        data = resp.json()

    if "images" not in data or not data["images"]:
        logger.error("[IMAGE] 响应中无图片数据: %s", data)
        raise ValueError("图片生成响应中未找到图片数据")

    image_url = data["images"][0]["url"]
    logger.info("[IMAGE] 图片 URL: %s", image_url[:100])

    local_path = await _download_image(config, image_url)
    logger.info("[IMAGE] 已下载到: %s", local_path)
    return local_path


def _clean_prompt(prompt: str) -> str:
    """清洗 prompt"""
    cleaned = " ".join(prompt.split())
    if len(cleaned) > 2000:
        cleaned = cleaned[:2000]
    return cleaned


def _aspect_to_size(aspect_ratio: str) -> str:
    """宽高比转换为硅基流动支持的尺寸"""
    mapping = {
        "16:9": "1280x720",
        "9:16": "720x1280",
        "1:1": "960x960",
        "4:3": "1024x768",
        "3:4": "768x1024",
    }
    return mapping.get(aspect_ratio, "1280x720")


async def _download_image(config: Config, image_url: str) -> str:
    """下载图片到本地"""
    os.makedirs(config.output_dir, exist_ok=True)
    filename = f"img_{uuid.uuid4().hex[:8]}.png"
    filepath = os.path.join(config.output_dir, filename)

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.get(image_url)
        resp.raise_for_status()
        with open(filepath, "wb") as f:
            f.write(resp.content)

    return filepath
