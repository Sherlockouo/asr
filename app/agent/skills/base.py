"""Skill base class and context/result types."""

from dataclasses import dataclass, field


@dataclass
class SkillContext:
    """Input context for a skill execution."""
    user_message: str
    selected_text: str | None = None
    target_app: str | None = None
    conversation_history: list[dict] = field(default_factory=list)
    language: str = "zh"


@dataclass
class SkillResult:
    """Output from a skill execution."""
    text: str
    skill_name: str
    artifacts: dict | None = None  # code output, file paths, etc.
    follow_up: str | None = None   # suggested follow-up question


class Skill:
    """Base class for all agent skills."""

    name: str = "base"
    description: str = "Base skill"

    async def execute(self, ctx: SkillContext, llm) -> SkillResult:
        raise NotImplementedError

    def as_tool_def(self) -> dict:
        """Return OpenAI function calling tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": {}},
            },
        }
