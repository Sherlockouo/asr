import argparse
import threading
import time
import os
import tempfile
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

app = FastAPI(title="VoiceInject Qwen ASR Worker")
_model = None
_model_id = ""
_model_lock = threading.Lock()
_sessions: dict[str, "StreamSession"] = {}
MIN_AUDIO_RMS = float(os.getenv("ASR_MIN_RMS", "0.0001"))
LANGUAGE_MAP = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-hans": "Chinese",
    "zh-tw": "Chinese",
    "zh-hant": "Chinese",
    "en": "English",
    "en-us": "English",
    "ja": "Japanese",
    "ja-jp": "Japanese",
    "ko": "Korean",
    "ko-kr": "Korean",
}


@dataclass
class StreamSession:
    language: str | None
    context: str
    sample_rate: int
    chunk_size_sec: float
    mode: str
    state: Any = None
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    consumed_samples: int = 0
    text: str = ""
    result_language: str = ""
    started_at: float = field(default_factory=time.monotonic)


def _device_kwargs() -> dict:
    if torch.backends.mps.is_available():
        return {"device_map": "mps", "dtype": torch.float16}
    return {"device_map": "cpu", "dtype": torch.float32}


@app.get("/v1/models")
async def models():
    return {"data": [{"id": _model_id}]}


@app.post("/v1/audio/transcriptions")
async def transcribe(file: UploadFile = File(...), model: str = Form(default=""), language: str | None = Form(default=None)):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        qwen_language = _normalize_language(language)
        with _model_lock:
            results = _model.transcribe(audio=tmp_path, language=qwen_language)
        text, result_language = _first_result(results, qwen_language)
        return {"text": text, "language": result_language or qwen_language or "auto", "model": _model_id}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Qwen ASR failed: {exc}") from exc
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@app.post("/v1/audio/stream/start")
async def stream_start(body: dict):
    language = _normalize_language(body.get("language"))
    context = _normalize_context(body.get("context"))
    sample_rate = int(body.get("sample_rate") or 48000)
    chunk_size_sec = float(body.get("chunk_size_sec") or 1.0)
    mode = "native" if getattr(_model, "backend", "") == "vllm" else "rolling"
    state = None
    if mode == "native":
        with _model_lock:
            state = _model.init_streaming_state(context=context, language=language, chunk_size_sec=chunk_size_sec)
    session_id = uuid.uuid4().hex
    _sessions[session_id] = StreamSession(
        language=language,
        context=context,
        sample_rate=sample_rate,
        chunk_size_sec=chunk_size_sec,
        mode=mode,
        state=state,
    )
    return {"session_id": session_id, "mode": mode, "chunk_size_sec": chunk_size_sec}


@app.post("/v1/audio/stream/{session_id}/chunk")
async def stream_chunk(session_id: str, request: Request):
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="stream session not found")
    raw = await request.body()
    samples = _decode_pcm(raw, int(request.query_params.get("sample_width", "4")))
    if samples.size == 0:
        return _stream_payload(session, changed=False)
    previous = session.text
    if session.mode == "native":
        pcm16 = _resample(samples, session.sample_rate, 16000)
        with _model_lock:
            _model.streaming_transcribe(pcm16, session.state)
        session.text = getattr(session.state, "text", "") or ""
        session.result_language = getattr(session.state, "language", "") or ""
    else:
        session.audio = np.concatenate([session.audio, samples])
        due = session.audio.size - session.consumed_samples >= int(session.sample_rate * session.chunk_size_sec)
        if due:
            _run_rolling_transcribe(session)
            session.consumed_samples = session.audio.size
    return _stream_payload(session, changed=session.text != previous)


@app.post("/v1/audio/stream/{session_id}/finish")
async def stream_finish(session_id: str):
    session = _sessions.pop(session_id, None)
    if not session:
        raise HTTPException(status_code=404, detail="stream session not found")
    if session.mode == "native":
        with _model_lock:
            _model.finish_streaming_transcribe(session.state)
        session.text = getattr(session.state, "text", "") or ""
        session.result_language = getattr(session.state, "language", "") or ""
    else:
        _run_rolling_transcribe(session, force=True)
    return _stream_payload(session, changed=True)


@app.post("/v1/audio/stream/{session_id}/cancel")
async def stream_cancel(session_id: str):
    _sessions.pop(session_id, None)
    return {"ok": True}


def _normalize_language(language: str | None) -> str | None:
    if not language or language.lower() == "auto":
        return None
    key = language.strip().lower().replace("_", "-")
    return LANGUAGE_MAP.get(key, language)


def _normalize_context(context: object) -> str:
    text = str(context or "").strip()
    return "" if text in {"general", "chat", "doc", "email", "code_comment"} else text


def _first_result(results: Any, fallback_language: str | None) -> tuple[str, str]:
    first = results[0] if isinstance(results, list) else results
    text = first.get("text") if isinstance(first, dict) else getattr(first, "text", str(first))
    language = first.get("language") if isinstance(first, dict) else getattr(first, "language", fallback_language)
    return str(text or "").strip(), str(language or fallback_language or "auto")


def _decode_pcm(raw: bytes, sample_width: int) -> np.ndarray:
    if not raw:
        return np.zeros(0, dtype=np.float32)
    if sample_width == 2:
        return (np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0).reshape(-1)
    return np.frombuffer(raw, dtype=np.float32).astype(np.float32, copy=False).reshape(-1)


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    target_count = max(1, int(round(samples.size * target_rate / max(source_rate, 1))))
    x_old = np.arange(samples.size, dtype=np.float32)
    x_new = np.linspace(0, samples.size - 1, target_count, dtype=np.float32)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def _run_rolling_transcribe(session: StreamSession, force: bool = False):
    if session.audio.size == 0:
        return
    duration = session.audio.size / max(session.sample_rate, 1)
    rms = float(np.sqrt(np.mean(session.audio ** 2)))
    if not force and (duration < session.chunk_size_sec or rms < MIN_AUDIO_RMS):
        return
    with _model_lock:
        results = _model.transcribe(
            audio=(session.audio.copy(), session.sample_rate),
            context=session.context,
            language=session.language,
        )
    session.text, session.result_language = _first_result(results, session.language)


def _stream_payload(session: StreamSession, changed: bool) -> dict:
    return {
        "text": session.text,
        "language": session.result_language or session.language or "auto",
        "changed": changed,
        "mode": session.mode,
    }


def main():
    global _model, _model_id
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    from qwen_asr import Qwen3ASRModel

    _model_id = args.model
    _model = Qwen3ASRModel.from_pretrained(
        args.model,
        max_inference_batch_size=1,
        max_new_tokens=256,
        **_device_kwargs(),
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
