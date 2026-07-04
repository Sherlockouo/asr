import os
import time
from mimetypes import guess_type
from pathlib import Path

import httpx

from .base import ASRAdapter, ASRResult


class OpenAIASRAdapter(ASRAdapter):
    """OpenAI-compatible audio transcription adapter for local ASR servers."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str = "Qwen/Qwen3-ASR-0.6B"):
        self.base_url = (base_url or os.getenv("ASR_API_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("ASR_API_KEY", "local")
        self.model = model

    def transcribe(self, audio_path: str, language: str | None = None) -> ASRResult:
        start = time.monotonic()
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = {"model": self.model}
        if language:
            data["language"] = language
        try:
            suffix = Path(audio_path).suffix or ".wav"
            media_type = guess_type(f"audio{suffix}")[0] or "application/octet-stream"
            with open(audio_path, "rb") as audio:
                files = {"file": (f"audio{suffix}", audio, media_type)}
                response = httpx.post(
                    f"{self.base_url}/audio/transcriptions",
                    headers=headers,
                    data=data,
                    files=files,
                    timeout=float(os.getenv("ASR_API_TIMEOUT", "60")),
                )
        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"Local ASR service is not running at {self.base_url}. "
                "Use Apple Speech or start Qwen/Moonshine/FireRedASR2 as an OpenAI-compatible ASR server."
            ) from exc
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()[:300]
            raise RuntimeError(f"Local ASR returned {exc.response.status_code}: {detail}") from exc
        body = response.json()
        text = body.get("text") or body.get("transcription") or body.get("result") or ""
        latency_ms = int((time.monotonic() - start) * 1000)
        return ASRResult(text=str(text).strip(), language=language or body.get("language", "auto"), latency_ms=latency_ms)

    def stream_start(
        self,
        language: str | None = None,
        sample_rate: int = 48000,
        channels: int = 1,
        sample_width: int = 4,
        context: str = "",
        chunk_size_sec: float = 1.0,
    ) -> str:
        response = httpx.post(
            f"{self.base_url}/audio/stream/start",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "language": language,
                "sample_rate": sample_rate,
                "channels": channels,
                "sample_width": sample_width,
                "context": context,
                "chunk_size_sec": chunk_size_sec,
            },
            timeout=10,
        )
        self._raise_for_status(response)
        return str(response.json()["session_id"])

    def stream_chunk(
        self,
        session_id: str,
        data: bytes,
        sample_rate: int = 48000,
        channels: int = 1,
        sample_width: int = 4,
    ) -> ASRResult | None:
        start = time.monotonic()
        response = httpx.post(
            f"{self.base_url}/audio/stream/{session_id}/chunk",
            headers={"Authorization": f"Bearer {self.api_key}"},
            params={"sample_rate": sample_rate, "channels": channels, "sample_width": sample_width},
            content=data,
            timeout=float(os.getenv("ASR_STREAM_TIMEOUT", "120")),
        )
        self._raise_for_status(response)
        body = response.json()
        if not body.get("changed") or not body.get("text"):
            return None
        return ASRResult(
            text=str(body.get("text", "")).strip(),
            language=str(body.get("language", "auto")),
            latency_ms=int((time.monotonic() - start) * 1000),
        )

    def stream_finish(self, session_id: str) -> ASRResult:
        start = time.monotonic()
        response = httpx.post(
            f"{self.base_url}/audio/stream/{session_id}/finish",
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=float(os.getenv("ASR_STREAM_TIMEOUT", "120")),
        )
        self._raise_for_status(response)
        body = response.json()
        return ASRResult(
            text=str(body.get("text", "")).strip(),
            language=str(body.get("language", "auto")),
            latency_ms=int((time.monotonic() - start) * 1000),
        )

    def stream_cancel(self, session_id: str) -> None:
        try:
            httpx.post(
                f"{self.base_url}/audio/stream/{session_id}/cancel",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=2,
            )
        except Exception:
            pass

    def reload(self, model_size: str | None = None, model: str | None = None, **kwargs) -> bool:
        next_model = model or model_size or self.model
        changed = next_model != self.model
        self.model = next_model
        if kwargs.get("base_url"):
            self.base_url = str(kwargs["base_url"]).rstrip("/")
            changed = True
        return changed

    def status(self) -> dict:
        try:
            response = httpx.get(
                f"{self.base_url}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=float(os.getenv("ASR_STATUS_TIMEOUT", "8")),
            )
            response.raise_for_status()
            models = response.json().get("data", [])
            ids = [item.get("id", "") for item in models if isinstance(item, dict)]
            return {
                "ready": True,
                "state": "ready",
                "message": "ASR service ready",
                "models": ids,
            }
        except Exception as exc:
            detail = "connection refused" if isinstance(exc, httpx.ConnectError) else str(exc)
            return {
                "ready": False,
                "state": "unavailable",
                "message": f"Local ASR service unavailable at {self.base_url} ({detail})",
                "models": [],
            }

    @property
    def name(self) -> str:
        return f"OpenAI ASR ({self.model})"

    @property
    def config(self) -> dict:
        return {
            "engine": "openai-asr",
            "model": self.model,
            "base_url": self.base_url,
        }

    def _raise_for_status(self, response: httpx.Response) -> None:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()[:300]
            raise RuntimeError(f"Local ASR returned {exc.response.status_code}: {detail}") from exc
