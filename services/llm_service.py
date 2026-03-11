"""LLM 服务 - 硅基流动 API (OpenAI 兼容格式)"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from config import Config

logger = logging.getLogger(__name__)


async def chat_completion(
    config: Config,
    messages: list[dict[str, str]],
    *,
    stream: bool = True,
) -> AsyncGenerator[str, None]:
    """流式调用 LLM chat completions"""
    url = f"{config.api_base_url}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": config.llm_model,
        "messages": messages,
        "stream": stream,
        "temperature": 0.7,
        "max_tokens": 4096,
    }

    logger.info(
        "[LLM] 请求: model=%s, messages=%d条, stream=%s",
        config.llm_model, len(messages), stream,
    )

    if not stream:
        async with httpx.AsyncClient(timeout=config.llm_timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
            logger.info("[LLM] 响应状态: %d", resp.status_code)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            logger.info("[LLM] 非流式响应长度: %d", len(content))
            yield content
        return

    async with httpx.AsyncClient(timeout=config.llm_timeout) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            logger.info("[LLM] 流式响应状态: %d", resp.status_code)
            resp.raise_for_status()
            chunk_count = 0
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                chunk_str = line[6:].strip()
                if chunk_str == "[DONE]":
                    logger.info("[LLM] 流式完成, 共 %d 个 chunk", chunk_count)
                    break
                try:
                    chunk = json.loads(chunk_str)
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        chunk_count += 1
                        yield content
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue


async def chat_completion_full(
    config: Config,
    messages: list[dict[str, str]],
) -> str:
    """非流式调用，返回完整响应"""
    parts: list[str] = []
    async for chunk in chat_completion(config, messages, stream=False):
        parts.append(chunk)
    return "".join(parts)
