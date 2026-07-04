import logging
import inspect
import sys
import time
from pathlib import Path
from typing import Any

from .base import ASRAdapter, ASRResult

logger = logging.getLogger("voiceinject")

DEFAULT_CODE_DIR = "third_party/Mega-ASR"
DEFAULT_CKPT_DIR = "ckpt/Mega-ASR"
_t2s = None


def _to_simplified_chinese(text: str) -> str:
    global _t2s
    if _t2s is None:
        from opencc import OpenCC
        _t2s = OpenCC("t2s")
    return _t2s.convert(text)


def _extract_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list) and all(isinstance(item, str) for item in result):
        return "".join(str(item) for item in result)
    if isinstance(result, dict):
        for key in ("text", "transcription", "sentence", "result", "answer"):
            value = result.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, list) and all(isinstance(item, str) for item in value):
                return "".join(str(item) for item in value)
        if len(result) == 1:
            only_value = next(iter(result.values()))
            if isinstance(only_value, str):
                return only_value
            if isinstance(only_value, list) and all(isinstance(item, str) for item in only_value):
                return "".join(str(item) for item in only_value)
    raise ValueError(f"Unsupported Mega-ASR inference result: {result!r}")


class MegaASRAdapter(ASRAdapter):
    """ASR adapter for zhifeixie/Mega-ASR.

    Mega-ASR is distributed as a separate codebase plus a Hugging Face checkpoint.
    Keep both paths configurable so this app can load it without vendoring a large
    research repo into the product source tree.
    """

    def __init__(
        self,
        code_dir: str = DEFAULT_CODE_DIR,
        ckpt_dir: str = DEFAULT_CKPT_DIR,
        routing_enabled: bool = True,
    ):
        self._code_dir = code_dir
        self._ckpt_dir = ckpt_dir
        self._routing_enabled = routing_enabled
        self._model = self._create_model(code_dir, ckpt_dir, routing_enabled)

    def _create_model(self, code_dir: str, ckpt_dir: str, routing_enabled: bool):
        code_path = Path(code_dir).expanduser().resolve()
        ckpt_path = Path(ckpt_dir).expanduser().resolve()
        model_path = ckpt_path / "Qwen3-ASR-1.7B"
        lora_path = ckpt_path / "mega-asr-merged"
        router_candidates = (
            ckpt_path / "audio_quality_router" / "best_acc_model.safetensors",
            ckpt_path / "audio_quality_router" / "best_acc_model.pt",
        )
        router_path = next((path for path in router_candidates if path.exists()), router_candidates[0])
        import_path = code_path / "src"

        if not code_path.exists():
            raise FileNotFoundError(
                f"Mega-ASR codebase not found at {code_path}. "
                "Clone https://github.com/xzf-thu/Mega-ASR.git there or set MEGA_ASR_CODE_DIR."
            )
        if not import_path.exists():
            raise FileNotFoundError(
                f"Mega-ASR source package not found at {import_path}. "
                "MEGA_ASR_CODE_DIR should point to a normal Mega-ASR clone."
            )
        if not model_path.exists():
            raise FileNotFoundError(
                f"Mega-ASR checkpoint not found at {ckpt_path}. "
                "Download zhifeixie/Mega-ASR and place it at ckpt/Mega-ASR or set MEGA_ASR_CKPT_DIR."
            )
        if not lora_path.exists():
            raise FileNotFoundError(
                f"Mega-ASR adaptation weights not found at {lora_path}. "
                "The checkpoint root should contain mega-asr-merged/."
            )
        if routing_enabled and not router_path.exists():
            raise FileNotFoundError(
                f"Mega-ASR router checkpoint not found under {ckpt_path / 'audio_quality_router'}. "
                "Set MEGA_ASR_ROUTING=false to disable routing."
            )

        if str(import_path) not in sys.path:
            sys.path.insert(0, str(import_path))

        try:
            from MegaASR.model.megaASR import MegaASR
        except ImportError as exc:
            raise ImportError(
                "Mega-ASR Python package is unavailable. Install the Mega-ASR repo dependencies "
                "from its requirements.txt in the backend environment."
            ) from exc

        logger.info(
            "[Mega-ASR] Loading model_path=%s routing=%s",
            model_path,
            routing_enabled,
        )
        init_kwargs = {
            "model_path": str(model_path),
            "router_checkpoint": str(router_path) if routing_enabled else None,
            "routing_enabled": routing_enabled,
        }
        if "lora_dir" in inspect.signature(MegaASR).parameters:
            init_kwargs["lora_dir"] = str(lora_path)
        model = MegaASR(**init_kwargs)
        logger.info("[Mega-ASR] Model loaded")
        return model

    def reload(
        self,
        model_path: str | None = None,
        code_dir: str | None = None,
        ckpt_dir: str | None = None,
        routing_enabled: bool | None = None,
        **kwargs,
    ) -> bool:
        if code_dir and code_dir != self._code_dir:
            raise RuntimeError(
                "Changing MEGA_ASR_CODE_DIR requires restarting the backend. "
                "Python keeps the first imported MegaASR module loaded."
            )

        next_code_dir = self._code_dir
        next_ckpt_dir = self._ckpt_dir
        next_routing = self._routing_enabled
        next_ckpt_dir = ckpt_dir or model_path
        changed = False
        if routing_enabled is not None and routing_enabled != self._routing_enabled:
            next_routing = routing_enabled
            changed = True
        if next_ckpt_dir and next_ckpt_dir != self._ckpt_dir:
            changed = True
        else:
            next_ckpt_dir = self._ckpt_dir
        if not changed:
            return False

        model = self._create_model(next_code_dir, next_ckpt_dir, next_routing)
        self._ckpt_dir = next_ckpt_dir
        self._routing_enabled = next_routing
        self._model = model
        return changed

    def transcribe(self, audio_path: str, language: str | None = None) -> ASRResult:
        if self._model is None:
            self._model = self._create_model(self._code_dir, self._ckpt_dir, self._routing_enabled)

        start = time.monotonic()
        result = self._model.infer(audio_path, return_route=True)
        text = _extract_text(result).strip()
        if language == "zh":
            text = _to_simplified_chinese(text)
        latency_ms = int((time.monotonic() - start) * 1000)

        logger.info("[Mega-ASR] latency=%sms text=%r", latency_ms, text)
        return ASRResult(text=text, language=language or "auto", latency_ms=latency_ms)

    @property
    def name(self) -> str:
        route = "routing" if self._routing_enabled else "no-routing"
        return f"Mega-ASR ({route})"

    @property
    def config(self) -> dict:
        return {
            "engine": "mega-asr",
            "model": self._ckpt_dir,
            "device": "auto",
            "compute_type": "auto",
            "code_dir": self._code_dir,
            "routing_enabled": self._routing_enabled,
        }
