"""Model source resolver — supports HuggingFace and ModelScope mirrors."""
import logging
import os

logger = logging.getLogger("voiceinject")

# Global source setting: "auto", "huggingface", "modelscope"
_source = os.getenv("MODEL_SOURCE", "auto")


def set_source(source: str):
    global _source
    _source = source
    logger.info(f"[ModelSource] Set to: {source}")
    if source == "modelscope":
        # Set HF mirror to ModelScope's HF-compatible endpoint
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        logger.info("[ModelSource] HF_ENDPOINT → https://hf-mirror.com")
    elif source == "huggingface":
        os.environ.pop("HF_ENDPOINT", None)
    # "auto" = don't override, let system decide


def get_source() -> str:
    return _source


def init_source():
    """Call at startup to apply env-configured source."""
    set_source(_source)
