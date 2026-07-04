import logging
import time

from opencc import OpenCC

from .base import ASRAdapter, ASRResult

logger = logging.getLogger("voiceinject")

_t2s = OpenCC("t2s")

# Strong prompt that guides Whisper toward accurate Chinese output
_ZH_PROMPT = "以下是普通话的句子。"

_HALLUCINATION_PATTERNS = [
    "以下是普通话的句子", "以下是普通话",
    # Common Whisper hallucinations for Chinese
    "字幕由", "字幕提供", "字幕組", "字幕组",
    "请不吝点赞", "订阅", "感谢观看", "感谢收看",
    "谢谢大家", "谢谢观看",
]


def _clean_hallucination(text: str) -> str:
    """Remove prompt echoes and common Whisper hallucinations."""
    if not text:
        return text
    for pattern in _HALLUCINATION_PATTERNS:
        text = text.replace(pattern, "").strip()
    # Remove leading/trailing punctuation left over
    text = text.strip("。，、；：""''（）,.;:")
    return text


# MLX Whisper uses HuggingFace model IDs
MLX_MODEL_MAP = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "distil-large-v3": "mlx-community/distil-whisper-large-v3",
}


class MLXWhisperAdapter(ASRAdapter):
    """ASR adapter using mlx-whisper — native Apple Silicon GPU acceleration."""

    def __init__(self, model_size: str = "large-v3-turbo"):
        self._model_size = model_size
        self._model_id = MLX_MODEL_MAP.get(model_size, model_size)
        logger.info(f"[MLXWhisper] Will use model: {self._model_size} → {self._model_id}")

    def transcribe(self, audio_path: str, language: str | None = None) -> ASRResult:
        import mlx_whisper

        start = time.monotonic()

        kwargs = {
            "path_or_hf_repo": self._model_id,
            # MLX Whisper only supports greedy decoding (no beam search)
            "temperature": (0.0, 0.2, 0.4, 0.6),    # temperature fallback: try 0 first, increase on failure
            "compression_ratio_threshold": 2.4,      # reject high compression ratio segments (hallucination)
            "no_speech_threshold": 0.6,              # reject segments likely silence
            "condition_on_previous_text": True,       # previous text as context
            "word_timestamps": False,
        }

        if language:
            kwargs["language"] = language

        # Inject strong Chinese prompt
        if language in ("zh", None):
            kwargs["initial_prompt"] = _ZH_PROMPT

        result = mlx_whisper.transcribe(audio_path, **kwargs)

        text = result.get("text", "").strip()
        detected_lang = result.get("language", language or "unknown")

        # Filter out hallucinations
        text = _clean_hallucination(text)

        # Force Traditional → Simplified
        if detected_lang == "zh" or language == "zh":
            text = _t2s.convert(text)

        latency_ms = int((time.monotonic() - start) * 1000)

        logger.info(f"[MLXWhisper] lang={detected_lang}, latency={latency_ms}ms, text={text!r}")
        return ASRResult(text=text, language=detected_lang, latency_ms=latency_ms)

    def reload(self, model_size: str | None = None, **kwargs) -> bool:
        if model_size and model_size != self._model_size:
            self._model_size = model_size
            self._model_id = MLX_MODEL_MAP.get(model_size, model_size)
            logger.info(f"[MLXWhisper] Switched to: {self._model_size} → {self._model_id}")
            return True
        return False

    @property
    def name(self) -> str:
        return f"mlx-whisper ({self._model_size})"

    @property
    def config(self) -> dict:
        return {
            "engine": "mlx-whisper",
            "model": self._model_size,
            "device": "apple-gpu",
            "compute_type": "float16",
        }
