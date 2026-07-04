import logging

from .base import ASRAdapter

logger = logging.getLogger("voiceinject")

AVAILABLE_ENGINES = [
    {"id": "openai-asr", "name": "OpenAI-compatible local ASR", "description": "Qwen3-ASR, Moonshine, FireRedASR2 via /v1/audio/transcriptions"},
    {"id": "mlx-whisper", "name": "MLX Whisper", "description": "Apple Silicon Whisper transcription"},
    {"id": "whisper", "name": "Faster Whisper", "description": "CPU/CUDA Whisper transcription"},
    {"id": "mega-asr", "name": "Mega-ASR", "description": "Robust Qwen3-ASR path for noisy real-world audio"},
]


def create_asr_adapter(engine: str, **kwargs) -> ASRAdapter:
    """Factory to create ASR adapter by engine name."""
    if engine == "whisper":
        from .whisper_adapter import WhisperAdapter
        return WhisperAdapter(
            model_size=kwargs.get("model_size", "base"),
            device=kwargs.get("device", "cpu"),
            compute_type=kwargs.get("comp真的假的？ute_type", "int8"),
        )
    elif engine == "mlx-whisper":
        from .mlx_adapter import MLXWhisperAdapter
        return MLXWhisperAdapter(
            model_size=kwargs.get("model_size", "large-v3-turbo"),
        )
    elif engine == "mega-asr":
        from .mega_asr_adapter import DEFAULT_CKPT_DIR, DEFAULT_CODE_DIR, MegaASRAdapter
        return MegaASRAdapter(
            code_dir=kwargs.get("mega_asr_code_dir") or kwargs.get("code_dir") or DEFAULT_CODE_DIR,
            ckpt_dir=kwargs.get("mega_asr_ckpt_dir") or kwargs.get("ckpt_dir") or DEFAULT_CKPT_DIR,
            routing_enabled=kwargs.get("mega_asr_routing", True),
        )
    elif engine == "openai-asr":
        from .openai_adapter import OpenAIASRAdapter
        return OpenAIASRAdapter(
            base_url=kwargs.get("asr_api_base_url"),
            api_key=kwargs.get("asr_api_key"),
            model=kwargs.get("model_size") or kwargs.get("model") or "Qwen/Qwen3-ASR-0.6B",
        )
    else:
        raise ValueError(f"Unknown ASR engine: {engine}. Supported: openai-asr, mlx-whisper, whisper, mega-asr")
