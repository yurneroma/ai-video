"""视频生成服务 - 硅基流动 API (Wan2.2 异步任务)"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import uuid
from typing import Any, Callable

import httpx

from config import Config

logger = logging.getLogger(__name__)


async def generate_video(
    config: Config,
    prompt: str,
    *,
    image_url: str | None = None,
    seconds: int = 8,
    aspect_ratio: str = "16:9",
    on_progress: Callable[[str], None] | None = None,
) -> str:
    """生成视频，异步轮询直到完成，返回本地路径"""
    logger.info(
        "[VIDEO] 开始生成: image_url=%s, prompt=%.80s...",
        image_url, prompt,
    )

    request_id = await _submit_task(
        config, prompt, image_url, aspect_ratio,
    )

    if on_progress:
        on_progress(f"视频任务已提交: {request_id}")

    video_url = await _poll_task(config, request_id, on_progress)

    local_path = await _download_video(config, video_url)
    logger.info("[VIDEO] 完成: %s", local_path)
    return local_path


async def _submit_task(
    config: Config,
    prompt: str,
    image_url: str | None,
    aspect_ratio: str,
) -> str:
    """提交视频生成任务，返回 requestId"""
    url = f"{config.api_base_url}/v1/video/submit"
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }

    image_size = _aspect_to_video_size(aspect_ratio)

    # 如果有本地图片文件，使用 I2V 模型
    if image_url and os.path.isfile(image_url):
        model = config.video_i2v_model
        image_b64 = _encode_image_base64(image_url)
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "image_size": image_size,
            "image": image_b64,
        }
        logger.info(
            "[VIDEO] 提交 I2V 任务: model=%s, size=%s, "
            "image=%s, b64_len=%d",
            model, image_size, image_url, len(image_b64),
        )
    else:
        # 没有图片或图片路径无效，使用 T2V 模型
        model = config.video_model
        payload = {
            "model": model,
            "prompt": prompt,
            "image_size": image_size,
        }
        if image_url:
            logger.warning(
                "[VIDEO] image_url 不是本地文件，回退到 T2V: %s",
                image_url,
            )
        logger.info(
            "[VIDEO] 提交 T2V 任务: model=%s, size=%s",
            model, image_size,
        )

    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(url, headers=headers, json=payload)
        logger.info("[VIDEO] 提交响应状态: %d", resp.status_code)
        if resp.status_code != 200:
            body = resp.text[:500]
            logger.error("[VIDEO] 提交失败: %s", body)
            raise RuntimeError(f"视频任务提交失败 ({resp.status_code}): {body}")
        data = resp.json()

    request_id = data.get("requestId", "")
    if not request_id:
        logger.error("[VIDEO] 响应中无 requestId: %s", data)
        raise ValueError(f"未获取到 requestId: {data}")

    logger.info("[VIDEO] 任务已提交: requestId=%s", request_id)
    return request_id


async def _poll_task(
    config: Config,
    request_id: str,
    on_progress: Callable[[str], None] | None,
) -> str:
    """轮询任务状态直到完成，返回视频 URL"""
    url = f"{config.api_base_url}/v1/video/status"
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }

    elapsed = 0
    async with httpx.AsyncClient(timeout=config.llm_timeout) as client:
        while elapsed < config.video_max_wait:
            resp = await client.post(
                url, headers=headers,
                json={"requestId": request_id},
            )
            resp.raise_for_status()
            data = resp.json()

            status = data.get("status", "")
            logger.info(
                "[VIDEO] 轮询 %s: status=%s (%ds)",
                request_id, status, elapsed,
            )

            if status == "Succeed":
                videos = (
                    data.get("results", {})
                    .get("videos", [])
                )
                if not videos:
                    logger.error("[VIDEO] 完成但无视频: %s", data)
                    raise ValueError(f"任务完成但未找到视频: {data}")
                video_url = videos[0]["url"]
                logger.info("[VIDEO] 视频 URL: %s", video_url[:100])
                return video_url

            if status == "Failed":
                reason = data.get("reason", "未知错误")
                logger.error("[VIDEO] 生成失败: %s", reason)
                raise RuntimeError(f"视频生成失败: {reason}")

            if on_progress:
                on_progress(
                    f"视频生成中 ({status})... "
                    f"({elapsed}s / {config.video_max_wait}s)"
                )

            await asyncio.sleep(config.video_poll_interval)
            elapsed += config.video_poll_interval

    raise TimeoutError(f"视频生成超时 ({config.video_max_wait}s)")


async def _download_video(
    config: Config, video_url: str,
) -> str:
    """下载视频到本地"""
    os.makedirs(config.output_dir, exist_ok=True)
    filename = f"vid_{uuid.uuid4().hex[:8]}.mp4"
    filepath = os.path.join(config.output_dir, filename)

    logger.info("[VIDEO] 下载视频: %s", video_url[:100])
    async with httpx.AsyncClient(timeout=300) as client:
        resp = await client.get(video_url)
        resp.raise_for_status()
        with open(filepath, "wb") as f:
            f.write(resp.content)

    logger.info("[VIDEO] 已下载: %s (%.1fMB)", filepath, os.path.getsize(filepath) / 1024 / 1024)
    return filepath


def _aspect_to_video_size(aspect_ratio: str) -> str:
    """宽高比转换为硅基流动视频支持的尺寸"""
    mapping = {
        "16:9": "1280x720",
        "9:16": "720x1280",
        "1:1": "960x960",
    }
    return mapping.get(aspect_ratio, "1280x720")


def _encode_image_base64(image_path: str) -> str:
    """将本地图片编码为 base64 data URI"""
    with open(image_path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    ext = os.path.splitext(image_path)[1].lstrip(".")
    if ext == "jpg":
        ext = "jpeg"
    return f"data:image/{ext};base64,{data}"
