import logging
import time

from faster_whisper import WhisperModel
from opencc import OpenCC

from .base import ASRAdapter, ASRResult

_t2s = OpenCC("t2s")

_ZH_PROMPT = "以下是普通话的句子。"

_HALLUCINATION_PATTERNS = [
    "以下是普通话的句子", "以下是普通话",
    "字幕由", "字幕提供", "字幕組", "字幕组",
    "请不吝点赞", "订阅", "感谢观看", "感谢收看",
    "谢谢大家", "谢谢观看",
]

logger = logging.getLogger("voiceinject")


def _clean_hallucination(text: str) -> str:
    if not text:
        return text
    for pattern in _HALLUCINATION_PATTERNS:
        text = text.replace(pattern, "").strip()
    text = text.strip("。，、；：""''（）,.;:")
    return text


MODEL_ID_MAP = {
    "tiny": "tiny",
    "base": "base",
    "small": "small",
    "medium": "medium",
    "large-v3": "large-v3",
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
}

AVAILABLE_MODELS = [
    {"id": "tiny", "name": "Tiny", "size": "~75MB", "quality": "Low", "speed": "Fastest"},
    {"id": "base", "name": "Base", "size": "~140MB", "quality": "Fair", "speed": "Fast"},
    {"id": "small", "name": "Small", "size": "~460MB", "quality": "Good", "speed": "Medium"},
    {"id": "medium", "name": "Medium", "size": "~1.5GB", "quality": "Great", "speed": "Slow"},
    {"id": "large-v3", "name": "Large V3", "size": "~3GB", "quality": "Best", "speed": "Slowest"},
    {"id": "large-v3-turbo", "name": "Large V3 Turbo", "size": "~1.6GB", "quality": "Great", "speed": "Fast"},
    {"id": "distil-large-v3", "name": "Distil Large V3", "size": "~1.5GB", "quality": "Great", "speed": "Fast"},
]

AVAILABLE_COMPUTE_TYPES = [
    {"id": "int8", "name": "INT8 (Recommended)", "description": "Best speed/quality balance"},
    {"id": "float16", "name": "Float16", "description": "Higher precision, needs GPU"},
    {"id": "float32", "name": "Float32", "description": "Full precision, slowest"},
]


class WhisperAdapter(ASRAdapter):
    def __init__(self, model_size: str = "base", device: str = "cpu", compute_type: str = "int8"):
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._load_model()

    def _resolve_model_id(self, model_size: str) -> str:
        return MODEL_ID_MAP.get(model_size, model_size)

    def _load_model(self):
        actual_id = self._resolve_model_id(self._model_size)
        logger.info(f"[Whisper] Loading: {self._model_size} → {actual_id} (device={self._device}, compute={self._compute_type})")
        self.model = WhisperModel(actual_id, device=self._device, compute_type=self._compute_type)
        logger.info(f"[Whisper] Model loaded: {self._model_size}")

    def reload(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        **kwargs,
    ):
        changed = False
        if model_size and model_size != self._model_size:
            self._model_size = model_size
            changed = True
        if device and device != self._device:
            self._device = device
            changed = True
        if compute_type and compute_type != self._compute_type:
            self._compute_type = compute_type
            changed = True
        if changed:
            self._load_model()
        return changed

    def transcribe(self, audio_path: str, language: str | None = None) -> ASRResult:
        start = time.monotonic()

        kwargs = {}
        if language:
            kwargs["language"] = language
        if language in ("zh", None):
            kwargs["initial_prompt"] = _ZH_PROMPT

        segments, info = self.model.transcribe(
            audio_path,
            beam_size=5,
            best_of=5,
            temperature=[0.0, 0.2, 0.4, 0.6],
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6,
            condition_on_previous_text=True,
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=300,
                speech_pad_ms=200,
            ),
            **kwargs,
        )

        text = "".join(seg.text for seg in segments).strip()
        text = _clean_hallucination(text)

        if info.language == "zh" or language == "zh":
            text = _t2s.convert(text)

        latency_ms = int((time.monotonic() - start) * 1000)

        logger.info(f"[Whisper] lang={info.language}, latency={latency_ms}ms, text={text!r}")
        return ASRResult(text=text, language=info.language, latency_ms=latency_ms)

    @property
    def name(self) -> str:
        return f"faster-whisper ({self._model_size}, {self._compute_type})"

    @property
    def config(self) -> dict:
        return {
            "engine": "whisper",
            "model": self._model_size,
            "device": self._device,
            "compute_type": self._compute_type,
        }
