import time
from openai import AsyncOpenAI

LANG_NAMES = {
    "en": "English",
    "zh": "中文（简体）",
    "ja": "日本語",
    "ko": "한국어",
    "fr": "Français",
    "de": "Deutsch",
    "es": "Español",
}

SYSTEM_PROMPT = """你是一个专业翻译器。将输入文本翻译成指定的目标语言。

规则：
1. 使用当地人习惯的自然表达，不要翻译腔
2. 保持原文的语气和风格
3. 只输出翻译结果，不要任何解释、前缀或引号"""


class TranslateService:
    def __init__(self, api_key: str, base_url: str, model: str):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    async def close(self):
        await self.client.close()

    async def translate(self, text: str, target_lang: str = "en") -> tuple[str, int]:
        """Translate text to target language. Returns (translated_text, latency_ms)."""
        start = time.monotonic()

        lang_name = LANG_NAMES.get(target_lang, target_lang)
        system = f"{SYSTEM_PROMPT}\n\n目标语言：{lang_name}。将输入翻译成{lang_name}。"

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": text},
            ],
            temperature=0.3,
            max_tokens=2000,
        )

        translated = response.choices[0].message.content.strip()
        latency_ms = int((time.monotonic() - start) * 1000)
        return translated, latency_ms
