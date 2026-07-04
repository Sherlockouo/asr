"""Agent router: routes user messages to skills, manages conversation flow."""

import logging
import json
from typing import AsyncIterator

from .llm import LLMClient
from .memory import Memory
from .skills.base import SkillContext, SkillResult
from .skills.search import SearchSkill
from .skills.code_exec import CodeExecSkill
from .skills.file_ops import FileOpsSkill
from .skills.system_actions import SystemActionsSkill

logger = logging.getLogger("voiceinject.agent")

ROUTER_PROMPT = """You are a task routing assistant. Given a user's voice command, determine which skill to execute.

Available skills:
- "system_actions": Open URLs, search the web in browser, launch apps, search for files/images on disk, run Siri shortcuts. Use for: "打开浏览器", "搜索XXX", "打开XXX应用", "找一下图片", "查找文件"
- "search": Fetch web content and summarize. Use for: factual questions requiring web lookup, "查一下XXX最新消息"
- "code_exec": Generate and run code (Python/Shell). Use for: calculations, data processing, "写一个XXX", "算一下"
- "file_ops": Save notes, memos, read files. Use for: "记一下", "保存这段话", "创建便签", "读取文件"
- "direct": Answer directly without tools. Use for: explanations, opinions, quick answers, translations

Respond with ONLY JSON: {"skill": "skill_name", "reason": "brief reason"}

User command: {message}"""


class AgentRouter:
    """Routes messages to skills and manages agent execution loop."""

    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.memory = Memory()
        self.skills = {
            "system_actions": SystemActionsSkill(),
            "search": SearchSkill(),
            "code_exec": CodeExecSkill(),
            "file_ops": FileOpsSkill(),
        }

    async def handle_message(
        self,
        text: str,
        conversation_id: str | None = None,
        selected_text: str | None = None,
        target_app: str | None = None,
    ) -> AsyncIterator[dict]:
        """
        Process a user message. Yields status/result events:
          {"type": "thinking", "skill": "...", "status": "..."}
          {"type": "chunk", "text": "..."}
          {"type": "result", "text": "...", "skill_used": "...", "conversation_id": "..."}
        """
        # Resolve or create conversation
        if not conversation_id:
            conversation_id = self.memory.find_recent_conversation(seconds=60)
        if not conversation_id:
            conversation_id = self.memory.create_conversation(title=text[:50])

        # Save user message
        self.memory.add_message(conversation_id, "user", text)

        # Get conversation history for context
        history = self.memory.get_history(conversation_id, limit=10)

        # Route to skill
        skill_name = await self._route(text, selected_text)
        logger.info(f"[Agent] Routed to: {skill_name}")

        if skill_name == "direct":
            # Direct LLM answer with streaming
            yield {"type": "thinking", "skill": "direct", "status": "Thinking..."}

            messages = [
                {"role": "system", "content": "You are a helpful assistant. Answer concisely in the user's language. If the user provides selected text, consider it as context."},
            ]
            if selected_text:
                messages.append({"role": "system", "content": f"Selected text context:\n{selected_text}"})
            messages.extend(history)

            full_text = ""
            async for chunk in self.llm.stream(messages, temperature=0.7):
                full_text += chunk
                yield {"type": "chunk", "text": chunk}

            self.memory.add_message(conversation_id, "assistant", full_text, skill_used="direct")
            yield {"type": "result", "text": full_text, "skill_used": "direct", "conversation_id": conversation_id}

        else:
            # Execute skill
            skill = self.skills[skill_name]
            yield {"type": "thinking", "skill": skill_name, "status": f"Using {skill_name}..."}

            ctx = SkillContext(
                user_message=text,
                selected_text=selected_text,
                target_app=target_app,
                conversation_history=history,
            )

            result: SkillResult = await skill.execute(ctx, self.llm)

            self.memory.add_message(conversation_id, "assistant", result.text, skill_used=skill_name)
            yield {"type": "result", "text": result.text, "skill_used": skill_name,
                   "conversation_id": conversation_id, "artifacts": result.artifacts}

    async def _route(self, text: str, selected_text: str | None) -> str:
        """Use LLM to decide which skill to invoke."""
        msg = text
        if selected_text:
            msg += f"\n[User has selected text: {selected_text[:200]}]"

        try:
            resp = await self.llm.chat(
                [{"role": "system", "content": ROUTER_PROMPT.format(message=msg)},
                 {"role": "user", "content": msg}],
                temperature=0.1,
                max_tokens=100,
            )
            if not isinstance(resp, str):
                return "direct"

            data = json.loads(resp.strip().strip("`"))
            skill = data.get("skill", "direct")
            if skill in self.skills or skill == "direct":
                logger.info(f"[Agent] Route reason: {data.get('reason', '?')}")
                return skill
        except Exception as e:
            logger.warning(f"[Agent] Route failed: {e}, defaulting to direct")

        return "direct"

    def list_conversations(self, limit: int = 50) -> list[dict]:
        return self.memory.list_conversations(limit)

    def get_history(self, conversation_id: str) -> list[dict]:
        return self.memory.get_history(conversation_id, limit=50)

    def delete_conversation(self, conversation_id: str):
        self.memory.delete_conversation(conversation_id)
