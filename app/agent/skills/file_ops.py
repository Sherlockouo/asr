"""File operations skill: read/write files, create notes, list directory."""

import logging
import os
from pathlib import Path
from .base import Skill, SkillContext, SkillResult

logger = logging.getLogger("voiceinject.agent")

# Notes directory
NOTES_DIR = Path.home() / "VoiceInject" / "notes"

FILE_PROMPT = """You are a file assistant. The user wants to perform a file operation.
Determine what they want and describe the action.

Available operations:
- create_note: Create a note with given content
- read_file: Read a file's contents
- list_dir: List files in a directory

Respond with JSON: {"action": "...", "path": "...", "content": "..."}
Only output the JSON, nothing else.

User request: {request}"""


class FileOpsSkill(Skill):
    name = "file_ops"
    description = "Read/write local files, create notes and memos, list directory contents. Use when user wants to save something, create a note, read a file, or manage files."

    async def execute(self, ctx: SkillContext, llm) -> SkillResult:
        import json

        # Use LLM to parse intent
        messages = [
            {"role": "system", "content": FILE_PROMPT.format(request=ctx.user_message)},
            {"role": "user", "content": ctx.user_message},
        ]
        resp = await llm.chat(messages, temperature=0.1)
        if not isinstance(resp, str):
            resp = str(resp)

        try:
            action = json.loads(resp.strip().strip("`").strip())
        except json.JSONDecodeError:
            # Fallback: treat as create_note
            action = {"action": "create_note", "content": ctx.user_message}

        op = action.get("action", "create_note")

        if op == "create_note":
            return self._create_note(action.get("content", ctx.user_message), action.get("path"))
        elif op == "read_file":
            return self._read_file(action.get("path", ""))
        elif op == "list_dir":
            return self._list_dir(action.get("path", str(NOTES_DIR)))
        else:
            return SkillResult(text=f"Unknown file operation: {op}", skill_name=self.name)

    def _create_note(self, content: str, filename: str | None = None) -> SkillResult:
        NOTES_DIR.mkdir(parents=True, exist_ok=True)

        if not filename:
            from datetime import datetime
            filename = datetime.now().strftime("note_%Y%m%d_%H%M%S.md")

        path = NOTES_DIR / filename
        path.write_text(content, encoding="utf-8")

        return SkillResult(
            text=f"Note saved: {path}",
            skill_name=self.name,
            artifacts={"path": str(path), "action": "create_note"},
        )

    def _read_file(self, filepath: str) -> SkillResult:
        path = Path(filepath).expanduser()
        if not path.exists():
            return SkillResult(text=f"File not found: {path}", skill_name=self.name)

        try:
            content = path.read_text(encoding="utf-8")[:10000]
            return SkillResult(
                text=f"```\n{content}\n```",
                skill_name=self.name,
                artifacts={"path": str(path), "action": "read_file"},
            )
        except Exception as e:
            return SkillResult(text=f"Read error: {e}", skill_name=self.name)

    def _list_dir(self, dirpath: str) -> SkillResult:
        path = Path(dirpath).expanduser()
        if not path.is_dir():
            return SkillResult(text=f"Not a directory: {path}", skill_name=self.name)

        entries = sorted(path.iterdir())[:50]
        lines = [f"{'📁' if e.is_dir() else '📄'} {e.name}" for e in entries]
        text = f"Contents of {path}:\n" + "\n".join(lines)

        return SkillResult(text=text, skill_name=self.name, artifacts={"path": str(path), "action": "list_dir"})
