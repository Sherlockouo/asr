import asyncio
import os
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

from .base import ASRResult
from .runtime import OPENAI_RESPONSE_FORMATS, adapter_for_request, local_model_list

router = APIRouter(prefix="/v1", tags=["asr"])

SUPPORTED_AUDIO_EXTENSIONS = {
    ".flac",
    ".m4a",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".ogg",
    ".wav",
    ".webm",
}

CONTENT_TYPE_EXTENSIONS = {
    "audio/flac": ".flac",
    "audio/m4a": ".m4a",
    "audio/mp4": ".mp4",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
}


def _upload_suffix(file: UploadFile) -> str:
    filename_suffix = Path(file.filename or "").suffix.lower()
    if filename_suffix in SUPPORTED_AUDIO_EXTENSIONS:
        return filename_suffix
    content_suffix = CONTENT_TYPE_EXTENSIONS.get((file.content_type or "").lower())
    return content_suffix or ".wav"


async def _save_upload(file: UploadFile) -> str:
    with tempfile.NamedTemporaryFile(suffix=_upload_suffix(file), delete=False) as tmp:
        tmp.write(await file.read())
        return tmp.name


def _openai_transcription_response(
    result: ASRResult,
    *,
    model: str,
    response_format: str,
    latency_ms: int,
):
    if response_format == "text":
        return PlainTextResponse(result.text)

    if response_format == "verbose_json":
        return {
            "task": "transcribe",
            "language": result.language,
            "duration": None,
            "text": result.text,
            "segments": [],
            "model": model,
            "latency_ms": latency_ms,
        }

    return {
        "text": result.text,
        "language": result.language,
        "model": model,
        "latency_ms": latency_ms,
    }


@router.get("/models")
async def models():
    return {"object": "list", "data": local_model_list()}


@router.post("/audio/transcriptions")
async def create_transcription(
    file: UploadFile = File(...),
    model: str = Form(default=os.getenv("ASR_MODEL", "Qwen/Qwen3-ASR-0.6B")),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
    timestamp_granularities: str | None = Form(default=None),
    timestamp_granularities_array: str | None = Form(default=None, alias="timestamp_granularities[]"),
    engine: str | None = Form(default=None),
):
    del prompt, temperature, timestamp_granularities, timestamp_granularities_array
    if response_format not in OPENAI_RESPONSE_FORMATS:
        raise HTTPException(status_code=400, detail=f"Unsupported response_format: {response_format}")

    audio_path = await _save_upload(file)
    started = time.perf_counter()
    try:
        adapter = adapter_for_request(model, engine=engine)
        result = await asyncio.to_thread(adapter.transcribe, audio_path, language)
        latency_ms = max(0, round((time.perf_counter() - started) * 1000))
        return _openai_transcription_response(
            result,
            model=model,
            response_format=response_format,
            latency_ms=latency_ms,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        try:
            os.unlink(audio_path)
        except FileNotFoundError:
            pass


@router.post("/audio/translations")
async def create_translation():
    raise HTTPException(status_code=501, detail="Audio translation is not enabled in this pure ASR service.")
