import time
import logging
import os
from difflib import SequenceMatcher
from typing import TYPE_CHECKING
from openai import AsyncOpenAI
from ..schemas import ContextType

if TYPE_CHECKING:
    from .learning import LearningStore

logger = logging.getLogger("voiceinject.polish")

SYSTEM_PROMPT = """语音转文字后处理。
通顺就原样输出；不通顺才修明显识别错误、断句和标点。
保留原意、语气、长度。中文必须输出中文；英文术语和产品名保持原样。
不要回答或解释。只输出可直接粘贴的文本。"""

REQUEST_MARKERS = (
    "帮我", "请你", "请帮", "麻烦", "能不能", "可以", "可不可以", "查一下", "搜索",
    "打开", "翻译", "总结", "解释", "写", "生成", "创建", "把", "怎么",
    "什么", "为什么", "哪里", "是否", "吗", "？", "?",
    "please", "can you", "could you", "would you", "how", "what", "why",
    "search", "open", "translate", "summarize", "explain", "write",
)

ANSWER_MARKERS = (
    "答案", "以下是", "当然", "可以的", "根据", "我建议", "建议你",
    "目前是", "目前为", "最新版本是", "最新版本为", "版本是", "版本为",
    "是：", "是:",
    "here is", "here are", "the answer is", "latest version is",
    "current version is", "you can",
)

MEANING_MARKERS = (
    "不知道", "不确定", "不清楚", "可能", "也许", "大概", "应该",
    "觉得", "感觉", "喜不喜欢", "能不能", "可不可以", "要不要",
    "是不是", "有没有", "发现", "真的是", "好玩", "啊", "呀", "呢",
    "吧", "啦", "嘛",
)


def _compact(text: str) -> str:
    return "".join(ch.lower() for ch in text if not ch.isspace())


def _contains_marker(text: str, markers: tuple[str, ...]) -> bool:
    lowered = text.lower()
    compact = _compact(text)
    for marker in markers:
        normalized_marker = marker.lower()
        if " " in normalized_marker:
            if normalized_marker in lowered:
                return True
            continue
        if _compact(normalized_marker) in compact:
            return True
    return False


def _lost_meaning_marker(original: str, polished: str) -> bool:
    original_compact = _compact(original)
    polished_compact = _compact(polished)
    return any(
        _compact(marker) in original_compact
        and _compact(marker) not in polished_compact
        for marker in MEANING_MARKERS
    )


def _looks_like_request(text: str) -> bool:
    return _contains_marker(text, REQUEST_MARKERS)


def _looks_like_answer(text: str) -> bool:
    return _contains_marker(text, ANSWER_MARKERS)


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _compact(a), _compact(b)).ratio()


def _introduces_numeric_value(original: str, polished: str) -> bool:
    original_digits = {ch for ch in original if ch.isdigit()}
    polished_digits = {ch for ch in polished if ch.isdigit()}
    return bool(polished_digits - original_digits)


def _is_safe_polish(original: str, polished: str) -> bool:
    original = original.strip()
    polished = polished.strip()
    if not polished:
        return False

    original_len = max(len(_compact(original)), 1)
    polished_len = len(_compact(polished))

    original_looks_answered = _looks_like_answer(original)
    polished_looks_answered = _looks_like_answer(polished)

    if polished_len > original_len * 2.0 and polished_looks_answered:
        return False

    if polished_looks_answered and not original_looks_answered and _similarity(original, polished) < 0.82:
        return False

    if _lost_meaning_marker(original, polished):
        return False

    if _similarity(original, polished) < 0.60:
        return False

    if (
        original_len <= 30
        and polished_len > original_len * 1.25
        and _introduces_numeric_value(original, polished)
    ):
        return False

    if _looks_like_request(original):
        if _similarity(original, polished) < 0.75:
            return False
        if polished_looks_answered and _similarity(original, polished) < 0.65:
            return False
        if not _looks_like_request(polished) and _similarity(original, polished) < 0.75:
            return False

    return True


class PolishService:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        learning_store: "LearningStore | None" = None,
    ):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.base_url = base_url
        self.model = model
        self.learning_store = learning_store
        self.max_tokens = int(os.getenv("POLISH_MAX_TOKENS", "96"))
        self.rule_limit = int(os.getenv("POLISH_RULE_LIMIT", "3"))
        self.example_limit = int(os.getenv("POLISH_EXAMPLE_LIMIT", "1"))
        self.ollama_keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", "30m")

    async def close(self):
        await self.client.close()

    async def polish(
        self,
        text: str,
        context: ContextType,
        language: str,
        focus_app: str = "",
    ) -> tuple[str, int]:
        start = time.monotonic()

        prompt = SYSTEM_PROMPT
        if self.learning_store:
            rules = self.learning_store.relevant_rules(
                text=text,
                context=context.value
                if isinstance(context, ContextType)
                else str(context),
                focus_app=focus_app,
                limit=self.rule_limit,
            )
            if rules:
                prompt += "\n规则："
                for rule in rules:
                    prompt += f"\n- {rule.source} -> {rule.target}"

            examples = self.learning_store.relevant(
                text=text,
                context=context.value
                if isinstance(context, ContextType)
                else str(context),
                focus_app=focus_app,
                limit=self.example_limit,
            )
            if examples:
                prompt += "\n例："
                for item in examples:
                    prompt += (
                        f"\n{item.model_text} => {item.final_text}"
                    )

        max_tokens = min(self.max_tokens, max(24, len(text) * 2 + 16))
        request_kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"ASR文本：{text}\n输出："},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        if "11434" in self.base_url:
            request_kwargs["extra_body"] = {
                "keep_alive": self.ollama_keep_alive,
                "options": {
                    "num_ctx": 1024,
                    "num_predict": max_tokens,
                },
            }

        response = await self.client.chat.completions.create(**request_kwargs)

        polished = response.choices[0].message.content.strip()
        if not _is_safe_polish(text, polished):
            logger.warning("Rejected unsafe polish output: raw=%r polished=%r", text, polished)
            polished = text.strip()

        latency_ms = int((time.monotonic() - start) * 1000)
        return polished, latency_ms
