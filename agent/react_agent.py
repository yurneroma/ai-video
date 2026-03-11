"""ReAct Agent 核心 - 推理 + 行动循环"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from config import Config
from models.schemas import AgentCommand, ToolResult
from agent.prompts import build_system_prompt
from services import llm_service, image_service, video_service

logger = logging.getLogger(__name__)


@dataclass
class AgentState:
    """Agent 运行状态（每次运行创建新实例）"""
    messages: list[dict[str, str]] = field(default_factory=list)
    scenes: dict[int, dict[str, str | None]] = field(default_factory=dict)
    character_refs: dict[str, str] = field(default_factory=dict)
    iteration: int = 0
    cancelled: bool = False


@dataclass(frozen=True)
class AgentEvent:
    """Agent 产生的事件，用于 UI 展示"""
    type: str  # thinking / tool_call / tool_result / image / video / complete / error
    content: str
    data: dict[str, Any] = field(default_factory=dict)


async def run(
    config: Config,
    user_prompt: str,
    *,
    scene_count: int = 7,
    character_count: int = 2,
    style: str = "动漫风格",
) -> AsyncGenerator[AgentEvent, None]:
    """运行 ReAct Agent，yield 事件流"""
    system_prompt = build_system_prompt(scene_count, character_count, style)
    state = AgentState(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )

    yield AgentEvent(type="thinking", content="开始构思剧本...")

    while state.iteration < config.max_iterations and not state.cancelled:
        state = _with_iteration(state, state.iteration + 1)
        logger.info("[AGENT] === 迭代 %d/%d ===", state.iteration, config.max_iterations)

        # 1. 调用 LLM 获取响应
        full_response = ""
        try:
            async for chunk in llm_service.chat_completion(config, state.messages):
                full_response += chunk
                yield AgentEvent(type="thinking", content=chunk)
        except Exception as e:
            logger.error("[AGENT] LLM 调用失败: %s", e)
            yield AgentEvent(type="error", content=f"LLM 调用失败: {e}")
            return

        if not full_response.strip():
            logger.error("[AGENT] LLM 返回空响应")
            yield AgentEvent(type="error", content="LLM 返回空响应")
            return

        logger.info("[AGENT] LLM 响应长度: %d, 前200字: %.200s", len(full_response), full_response)

        # 2. 将 LLM 响应加入历史
        state = _append_message(state, "assistant", full_response)

        # 3. 解析 JSON 命令
        command = _parse_command(full_response)
        if command is None:
            logger.info("[AGENT] 未解析到命令，继续下一轮")
            state = _append_message(
                state, "user",
                "好的，请继续。如果需要生成图片或视频，请返回 JSON 命令。"
            )
            continue

        logger.info("[AGENT] 解析到命令: action=%s, params=%s", command.action, json.dumps(command.params, ensure_ascii=False)[:200])

        yield AgentEvent(
            type="tool_call",
            content=f"执行: {command.action}",
            data={"action": command.action, "params": command.params},
        )

        # 4. 执行工具
        if command.action == "complete":
            message = command.params.get("message", "任务完成")
            logger.info("[AGENT] 任务完成: %s", message)
            yield AgentEvent(type="complete", content=message)
            return

        tool_result = await _execute_tool(config, state, command)

        logger.info("[AGENT] 工具结果: success=%s, data=%s, error=%s",
                     tool_result.success,
                     (tool_result.data or "")[:200],
                     tool_result.error)

        # 5. 处理结果
        if tool_result.success:
            yield _tool_result_event(command, tool_result)
            # 更新场景数据
            state = _update_scenes(state, command, tool_result)
        else:
            yield AgentEvent(
                type="error",
                content=f"工具执行失败: {tool_result.error}",
            )

        # 6. 将工具结果回传给 LLM
        result_text = (
            f"TOOL_RESULT: {json.dumps(tool_result.to_dict(), ensure_ascii=False)}"
        )
        state = _append_message(state, "user", result_text)

    if state.cancelled:
        yield AgentEvent(type="complete", content="任务已取消")
    else:
        yield AgentEvent(type="complete", content="已达到最大迭代次数，任务结束")


def _with_iteration(state: AgentState, iteration: int) -> AgentState:
    """返回更新了迭代次数的新状态"""
    return AgentState(
        messages=state.messages,
        scenes=state.scenes,
        character_refs=state.character_refs,
        iteration=iteration,
        cancelled=state.cancelled,
    )


def _append_message(state: AgentState, role: str, content: str) -> AgentState:
    """返回追加了消息的新状态"""
    return AgentState(
        messages=[*state.messages, {"role": role, "content": content}],
        scenes=state.scenes,
        character_refs=state.character_refs,
        iteration=state.iteration,
        cancelled=state.cancelled,
    )


def _update_scenes(
    state: AgentState, command: AgentCommand, result: ToolResult
) -> AgentState:
    """根据工具结果更新场景数据"""
    new_scenes = dict(state.scenes)
    new_refs = dict(state.character_refs)

    scene_idx = command.params.get("scene_index")

    if command.action == "generate_image":
        if command.params.get("is_reference"):
            char_name = command.params.get("character_name", "unknown")
            new_refs = {**new_refs, char_name: result.data or ""}
        elif scene_idx is not None:
            scene = dict(new_scenes.get(scene_idx, {}))
            scene["image_url"] = result.data
            new_scenes[scene_idx] = scene

    elif command.action == "generate_video" and scene_idx is not None:
        scene = dict(new_scenes.get(scene_idx, {}))
        scene["video_url"] = result.data
        new_scenes[scene_idx] = scene

    return AgentState(
        messages=state.messages,
        scenes=new_scenes,
        character_refs=new_refs,
        iteration=state.iteration,
        cancelled=state.cancelled,
    )


def _tool_result_event(command: AgentCommand, result: ToolResult) -> AgentEvent:
    """根据工具类型生成对应的 UI 事件"""
    if command.action == "generate_image":
        return AgentEvent(
            type="image",
            content=result.data or "",
            data={"scene_index": command.params.get("scene_index")},
        )
    if command.action == "generate_video":
        return AgentEvent(
            type="video",
            content=result.data or "",
            data={"scene_index": command.params.get("scene_index")},
        )
    return AgentEvent(type="tool_result", content=str(result.data))


async def _execute_tool(
    config: Config, state: AgentState, command: AgentCommand
) -> ToolResult:
    """执行工具命令"""
    try:
        if command.action == "generate_image":
            return await _exec_image(config, state, command)
        if command.action == "generate_video":
            return await _exec_video(config, command)
        return ToolResult(
            tool_name=command.action,
            success=False,
            error=f"未知工具: {command.action}",
        )
    except Exception as e:
        return ToolResult(
            tool_name=command.action,
            success=False,
            error=str(e),
        )


async def _exec_image(
    config: Config, state: AgentState, command: AgentCommand
) -> ToolResult:
    """执行图片生成"""
    prompt = command.params.get("prompt", "")
    if not prompt:
        return ToolResult(tool_name="generate_image", success=False, error="缺少 prompt")

    # 查找角色参考图
    ref_url = None
    if not command.params.get("is_reference"):
        # 使用第一个可用的角色参考图
        refs = list(state.character_refs.values())
        if refs:
            ref_url = refs[0]

    image_path = await image_service.generate_image(
        config,
        prompt,
        reference_image_url=ref_url,
        aspect_ratio=config.aspect_ratio,
    )
    return ToolResult(tool_name="generate_image", success=True, data=image_path)


async def _exec_video(config: Config, command: AgentCommand) -> ToolResult:
    """执行视频生成"""
    prompt = command.params.get("prompt", "")
    if not prompt:
        return ToolResult(tool_name="generate_video", success=False, error="缺少 prompt")

    image_url = command.params.get("image_url")
    seconds = int(command.params.get("seconds", config.video_seconds))

    video_path = await video_service.generate_video(
        config,
        prompt,
        image_url=image_url,
        seconds=seconds,
        aspect_ratio=config.aspect_ratio,
    )
    return ToolResult(tool_name="generate_video", success=True, data=video_path)


def _parse_command(text: str) -> AgentCommand | None:
    """从 LLM 响应中提取 JSON 命令，多种 fallback 策略"""
    # 策略1: 匹配 ```json ... ``` 代码块
    match = re.search(r"```json\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        parsed = _try_parse_json(match.group(1))
        if parsed is not None:
            return AgentCommand.from_dict(parsed)

    # 策略2: 匹配 ``` ... ``` 代码块
    match = re.search(r"```\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        parsed = _try_parse_json(match.group(1))
        if parsed is not None:
            return AgentCommand.from_dict(parsed)

    # 策略3: 匹配独立的 JSON 对象 {"action": ...}
    match = re.search(r'\{"action"\s*:', text)
    if match:
        json_str = _extract_json_object(text, match.start())
        if json_str:
            parsed = _try_parse_json(json_str)
            if parsed is not None:
                return AgentCommand.from_dict(parsed)

    # 策略4: 匹配 {"message": ...} 格式
    match = re.search(r'\{"message"\s*:', text)
    if match:
        json_str = _extract_json_object(text, match.start())
        if json_str:
            parsed = _try_parse_json(json_str)
            if parsed is not None:
                return AgentCommand.from_dict(parsed)

    # 策略5: 匹配 generate_image/generate_video/complete 后跟 JSON
    # 例如: generate_image\n{"prompt": "..."}
    for action in ["generate_image", "generate_video", "complete"]:
        pattern = rf'{action}\s*\n?\s*(\{{.*?\}})'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            json_str = _extract_json_object(text, match.start(1))
            if json_str:
                parsed = _try_parse_json(json_str)
                if parsed is not None:
                    # 添加 action 字段
                    if "action" not in parsed:
                        parsed["action"] = action
                    return AgentCommand.from_dict(parsed)

    # 策略6: 匹配任意 JSON 对象 {"prompt": ...}，推断 action
    match = re.search(r'\{"prompt"\s*:', text)
    if match:
        json_str = _extract_json_object(text, match.start())
        if json_str:
            parsed = _try_parse_json(json_str)
            if parsed is not None:
                # 根据上下文推断 action
                if "is_reference" in parsed:
                    parsed["action"] = "generate_image"
                elif "image_url" in parsed or "duration" in parsed:
                    parsed["action"] = "generate_video"
                else:
                    parsed["action"] = "generate_image"
                return AgentCommand.from_dict(parsed)

    return None


def _try_parse_json(text: str) -> dict[str, Any] | None:
    """尝试解析 JSON"""
    try:
        data = json.loads(text.strip())
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    return None


def _extract_json_object(text: str, start: int) -> str | None:
    """从指定位置提取完整的 JSON 对象"""
    depth = 0
    in_string = False
    escape_next = False

    for i in range(start, len(text)):
        ch = text[i]
        if escape_next:
            escape_next = False
            continue
        if ch == "\\":
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]

    return None
