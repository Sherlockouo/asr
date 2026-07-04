import os
import platform
from functools import lru_cache

from .base import ASRAdapter
from .factory import create_asr_adapter


QWEN_ASR_MODELS = (
    "Qwen/Qwen3-ASR-0.6B",
    "Qwen/Qwen3-ASR-1.7B",
)

WHISPER_MODELS = (
    "whisper-tiny",
    "whisper-base",
    "whisper-small",
    "whisper-medium",
    "whisper-large-v3",
    "whisper-large-v3-turbo",
    "whisper-distil-large-v3",
)

OPENAI_RESPONSE_FORMATS = {"json", "text", "verbose_json"}


def default_whisper_engine() -> str:
    configured = os.getenv("WHISPER_ENGINE")
    if configured:
        return configured
    return "mlx-whisper" if platform.system() == "Darwin" and platform.machine() == "arm64" else "whisper"


def normalize_whisper_model(model: str | None) -> str:
    raw = (model or os.getenv("WHISPER_MODEL") or "whisper-large-v3-turbo").strip()
    aliases = {
        "whisper": "large-v3-turbo",
        "whisper-turbo": "large-v3-turbo",
        "whisper-large": "large-v3",
        "whisper-distil": "distil-large-v3",
    }
    normalized = aliases.get(raw.lower(), raw)
    return normalized.removeprefix("whisper-")


def is_whisper_model(model: str | None) -> bool:
    value = (model or "").lower()
    return value == "whisper" or value.startswith("whisper-") or value in {m.removeprefix("whisper-") for m in WHISPER_MODELS}


def infer_engine(model: str | None, engine: str | None = None) -> str:
    if engine:
        return engine
    if is_whisper_model(model):
        return default_whisper_engine()
    return os.getenv("ASR_ENGINE", "openai-asr")


@lru_cache(maxsize=8)
def cached_adapter(
    engine: str,
    model: str,
    base_url: str,
    api_key: str,
    device: str,
    compute_type: str,
) -> ASRAdapter:
    if engine in {"whisper", "mlx-whisper"}:
        return create_asr_adapter(
            engine=engine,
            model_size=normalize_whisper_model(model),
            device=device,
            compute_type=compute_type,
        )
    return create_asr_adapter(
        engine=engine,
        model_size=model,
        model=model,
        asr_api_base_url=base_url,
        asr_api_key=api_key,
    )


def adapter_for_request(model: str | None, engine: str | None = None) -> ASRAdapter:
    selected_engine = infer_engine(model, engine)
    selected_model = model or os.getenv("ASR_MODEL", QWEN_ASR_MODELS[0])
    return cached_adapter(
        selected_engine,
        selected_model,
        os.getenv("ASR_API_BASE_URL", "http://127.0.0.1:8000/v1"),
        os.getenv("ASR_API_KEY", "local"),
        os.getenv("WHISPER_DEVICE", "cpu"),
        os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
    )


def local_model_list() -> list[dict]:
    ids = [*QWEN_ASR_MODELS, *WHISPER_MODELS]
    return [{"id": model_id, "object": "model", "owned_by": "local"} for model_id in ids]
