import time
from openai import AsyncOpenAI

VOICE_COMMAND_PROMPT = """你是一个智能文本助手。用户会给你一段选中的文本和一个语音指令。
你需要根据语音指令对选中的文本进行操作，然后只输出处理后的结果。

常见指令示例：
- "翻译成英文" → 翻译文本
- "翻译成中文" → 翻译文本
- "改写" / "润色" → 优化表达
- "总结" / "概括" → 生成摘要
- "修正语法" → 修复语法错误
- "变简洁" / "精简" → 缩短文本
- "扩展" / "展开" → 丰富内容
- "改成正式语气" → 调整语气
- "加标点" → 补全标点

规则：
1. 只输出处理后的文本，不要任何解释、前缀或多余的话
2. 如果指令不清楚，尽量理解用户意图并执行
3. 保持与原文相同的语言，除非指令要求翻译"""


class RewriteService:
    def __init__(self, api_key: str, base_url: str, model: str):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    async def close(self):
        await self.client.close()

    async def rewrite(self, text: str) -> tuple[str, int]:
        """Simple rewrite/polish of text."""
        start = time.monotonic()
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一个文字改写助手。改写用户提供的文字使其更清晰流畅。保持原意和语言。只输出改写结果。"},
                {"role": "user", "content": text},
            ],
            temperature=0.3,
            max_tokens=2000,
        )
        result = response.choices[0].message.content.strip()
        latency_ms = int((time.monotonic() - start) * 1000)
        return result, latency_ms

    async def voice_command(self, selected_text: str, command: str) -> tuple[str, int]:
        """Execute a voice command on selected text."""
        start = time.monotonic()

        user_msg = f"选中的文本：\n{selected_text}\n\n语音指令：{command}"

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": VOICE_COMMAND_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=4000,
        )
        result = response.choices[0].message.content.strip()
        latency_ms = int((time.monotonic() - start) * 1000)
        return result, latency_ms
