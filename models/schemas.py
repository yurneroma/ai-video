"""数据模型定义"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AgentCommand:
    """GLM 智能体返回的执行命令"""
    action: str  # generate_image / generate_video / complete
    params: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> AgentCommand:
        # 简单格式: {"message": "..."} → complete
        if "message" in data and "action" not in data:
            return AgentCommand(
                action="complete",
                params={"message": str(data.get("message", ""))},
            )
        action = data.get("action", "complete")
        params = data.get("params", {})
        # 兼容扁平格式: {"action": "generate_image", "prompt": "..."}
        # 即 prompt/scene_index 等直接在顶层而非嵌套在 params 中
        if not params and action != "complete":
            flat_params = {
                k: v for k, v in data.items()
                if k != "action"
            }
            if flat_params:
                params = flat_params
        return AgentCommand(action=action, params=params)


@dataclass(frozen=True)
class ToolResult:
    """工具执行结果"""
    tool_name: str
    success: bool
    data: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "tool": self.tool_name,
            "success": self.success,
        }
        if self.data is not None:
            result["result"] = self.data
        if self.error is not None:
            result["error"] = self.error
        return result


@dataclass(frozen=True)
class Scene:
    """单个场景"""
    index: int
    description: str
    image_url: str | None = None
    video_url: str | None = None


@dataclass(frozen=True)
class ChatMessage:
    """对话消息"""
    role: str  # system / user / assistant
    content: str
    images: list[str] = field(default_factory=list)
    videos: list[str] = field(default_factory=list)
