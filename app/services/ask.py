import time
from openai import AsyncOpenAI

SYSTEM_PROMPT = """你是一个全能助手。用户通过语音提问，你需要简洁、准确地回答。

规则：
1. 回答简洁明了，不要啰嗦
2. 如果是知识问题，给出准确答案
3. 如果是翻译请求，直接翻译
4. 如果是计算问题，给出结果
5. 根据用户使用的语言回答（中文提问用中文，英文提问用英文）
6. 不需要解释你是谁或你的能力"""


class AskService:
    def __init__(self, api_key: str, base_url: str, model: str):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    async def close(self):
        await self.client.close()

    async def ask(self, question: str) -> tuple[str, int]:
        """Answer a question. Returns (answer, latency_ms)."""
        start = time.monotonic()

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            temperature=0.7,
            max_tokens=2000,
        )

        answer = response.choices[0].message.content.strip()
        latency_ms = int((time.monotonic() - start) * 1000)
        return answer, latency_ms
