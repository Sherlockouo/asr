"""Search skill: fetch web pages and summarize content."""

import logging
import httpx
from .base import Skill, SkillContext, SkillResult

logger = logging.getLogger("voiceinject.agent")

SEARCH_PROMPT = """Based on the following web page content, answer the user's question concisely.
If the content is not relevant, say so.

User question: {question}

Web content:
{content}

Answer in the same language as the question."""


class SearchSkill(Skill):
    name = "search"
    description = "Search the web for information, fetch web pages, and summarize content. Use when user asks about current events, facts, or wants information from URLs."

    async def execute(self, ctx: SkillContext, llm) -> SkillResult:
        query = ctx.user_message

        # Extract URL if present, otherwise use DuckDuckGo
        url = self._extract_url(query)
        if not url:
            url = f"https://html.duckduckgo.com/html/?q={httpx.QueryParams({'q': query})}"

        try:
            content = await self._fetch(url)
        except Exception as e:
            logger.warning(f"[Search] Fetch failed: {e}")
            return SkillResult(text=f"Search failed: {e}", skill_name=self.name)

        # Truncate to fit in context
        content = content[:8000]

        # Summarize with LLM
        messages = [
            {"role": "system", "content": SEARCH_PROMPT.format(question=query, content=content)},
            {"role": "user", "content": query},
        ]
        answer = await llm.chat(messages, temperature=0.3)

        return SkillResult(
            text=answer if isinstance(answer, str) else str(answer),
            skill_name=self.name,
            artifacts={"url": url},
        )

    async def _fetch(self, url: str) -> str:
        async with httpx.AsyncClient(timeout=10, follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "VoiceInject/2.0"})
            resp.raise_for_status()
            html = resp.text

        # Simple HTML to text
        import re
        text = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL)
        text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _extract_url(self, text: str) -> str | None:
        import re
        match = re.search(r'https?://[^\s<>"]+', text)
        return match.group(0) if match else None
