"""System actions skill: open URLs, launch apps, search files, run Spotlight queries."""

import logging
import subprocess
import json
from .base import Skill, SkillContext, SkillResult

logger = logging.getLogger("voiceinject.agent")

ACTION_PROMPT = """You are a macOS system action assistant. Parse the user's voice command and determine what action to take.

Available actions:
- "open_url": Open a URL in the browser. Params: {"url": "https://..."}
- "search_web": Search the web. Params: {"query": "search terms"}
- "open_app": Open a macOS application. Params: {"app_name": "Safari"}
- "search_files": Search for files using mdfind (Spotlight). Params: {"query": "search terms", "kind": "image|document|folder|any"}
- "run_shortcut": Run a Siri Shortcut. Params: {"name": "shortcut name"}
- "none": The request is not a system action.

Respond with ONLY JSON: {"action": "...", "params": {...}, "description": "brief description of what will be done"}

User command: {command}"""


class SystemActionsSkill(Skill):
    name = "system_actions"
    description = "Open URLs, search the web, launch apps, search for files/images on disk, run Siri shortcuts. Use when user wants to open something, find something, or perform a system action."

    async def execute(self, ctx: SkillContext, llm) -> SkillResult:
        messages = [
            {"role": "system", "content": ACTION_PROMPT.format(command=ctx.user_message)},
            {"role": "user", "content": ctx.user_message},
        ]
        resp = await llm.chat(messages, temperature=0.1, max_tokens=200)
        if not isinstance(resp, str):
            resp = str(resp)

        try:
            data = json.loads(resp.strip().strip("`"))
        except json.JSONDecodeError:
            return SkillResult(text="Could not parse action", skill_name=self.name)

        action = data.get("action", "none")
        params = data.get("params", {})
        desc = data.get("description", "")

        if action == "open_url":
            url = params.get("url", "")
            if url:
                subprocess.run(["open", url], check=False)
                return SkillResult(text=f"Opened: {url}", skill_name=self.name, artifacts={"action": "open_url", "url": url})

        elif action == "search_web":
            query = params.get("query", ctx.user_message)
            url = f"https://www.google.com/search?q={query}"
            subprocess.run(["open", url], check=False)
            return SkillResult(text=f"Searching: {query}", skill_name=self.name, artifacts={"action": "search_web", "query": query, "url": url})

        elif action == "open_app":
            app_name = params.get("app_name", "")
            if app_name:
                subprocess.run(["open", "-a", app_name], check=False)
                return SkillResult(text=f"Opened: {app_name}", skill_name=self.name, artifacts={"action": "open_app", "app": app_name})

        elif action == "search_files":
            query = params.get("query", "")
            kind = params.get("kind", "any")
            results = self._search_files(query, kind)
            if results:
                text = f"Found {len(results)} files:\n" + "\n".join(f"  {r}" for r in results[:10])
                # Open first result in Finder
                if results:
                    subprocess.run(["open", "-R", results[0]], check=False)
                return SkillResult(text=text, skill_name=self.name, artifacts={"action": "search_files", "files": results[:10]})
            return SkillResult(text=f"No files found for: {query}", skill_name=self.name)

        elif action == "run_shortcut":
            name = params.get("name", "")
            if name:
                subprocess.run(["shortcuts", "run", name], check=False)
                return SkillResult(text=f"Running shortcut: {name}", skill_name=self.name)

        return SkillResult(text=desc or "Action not recognized", skill_name=self.name)

    def _search_files(self, query: str, kind: str = "any") -> list[str]:
        """Search using mdfind (Spotlight)."""
        cmd = ["mdfind"]
        if kind == "image":
            cmd.extend(["-onlyin", "~", f"kMDItemContentTypeTree == public.image && kMDItemDisplayName == '*{query}*'"])
        elif kind == "document":
            cmd.extend(["-onlyin", "~", f"kMDItemContentTypeTree == public.content && kMDItemDisplayName == '*{query}*'"])
        else:
            cmd.append(query)

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            lines = [l.strip() for l in result.stdout.strip().split("\n") if l.strip()]
            return lines[:20]
        except Exception:
            return []
