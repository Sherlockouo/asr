import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .schemas import ContextType, LearningExampleRequest, PolishRequest, PolishResponse, TranscribeResponse
from .services.asr.base import ASRAdapter
from .services.asr.factory import create_asr_adapter
from .services.learning import LearningStore
from .services.polish import PolishService
from .services.translate import TranslateService
from .services.rewrite import RewriteService
from .services.ask import AskService
from .agent.llm import LLMClient
from .agent.router import AgentRouter
from .agent.tasks import router as agent_tasks_router
from .services.asr.api import router as pure_asr_router

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("voiceinject")

polish_service: PolishService | None = None
translate_service: TranslateService | None = None
rewrite_service: RewriteService | None = None
ask_service: AskService | None = None
asr_adapter: ASRAdapter | None = None
agent_router: AgentRouter | None = None
text_llm_config: dict = {}
learning_store = LearningStore()
asr_worker_process: subprocess.Popen | None = None
asr_ensure_state = {"state": "idle", "message": "", "model": "", "ready": False}
asr_worker_log = os.path.join(tempfile.gettempdir(), "voiceinject-asr-worker.log")
MIN_AUDIO_RMS = float(os.getenv("ASR_MIN_RMS", "0.0001"))
ENV_PATH = Path(os.getenv("VOICEINJECT_ENV_FILE", Path(__file__).resolve().parents[1] / ".env"))


def _coerce_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _running_in_docker() -> bool:
    return _coerce_bool(os.getenv("VOICEINJECT_DOCKER"), False)


def _recommended_local_llm_base_url() -> str:
    if _running_in_docker():
        return "http://host.docker.internal:11434/v1"
    return "http://127.0.0.1:11434/v1"


def _normalize_local_llm_base_url(provider: str, base_url: str | None) -> str | None:
    if provider != "local" or not base_url or not _running_in_docker():
        return base_url

    normalized = base_url.strip().lower()
    if "://127.0.0.1" in normalized or "://localhost" in normalized:
        docker_default = os.getenv("LOCAL_LLM_BASE_URL", _recommended_local_llm_base_url())
        normalized_default = docker_default.strip().lower()
        if "://127.0.0.1" in normalized_default or "://localhost" in normalized_default:
            return _recommended_local_llm_base_url()
        return docker_default
    return base_url


def _env_value(value) -> str:
    text = str(value).strip()
    if not text:
        return ""
    if any(ch.isspace() for ch in text) or any(ch in text for ch in ['"', "'", "#", "$", "`", "\\"]):
        return json.dumps(text, ensure_ascii=False)
    return text


def _persist_env(updates: dict[str, object | None]) -> None:
    values = {key: value for key, value in updates.items() if value not in (None, "")}
    if not values:
        return
    ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    seen: set[str] = set()
    next_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            next_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in values:
            next_lines.append(f"{key}={_env_value(values[key])}")
            seen.add(key)
        else:
            next_lines.append(line)
    for key, value in values.items():
        if key not in seen:
            next_lines.append(f"{key}={_env_value(value)}")
    ENV_PATH.write_text("\n".join(next_lines).rstrip() + "\n", encoding="utf-8")


def _persist_asr_config(config: dict, request: dict | None = None) -> None:
    request = request or {}
    engine = config.get("engine") or request.get("engine")
    updates: dict[str, object | None] = {
        "ASR_ENGINE": engine,
        "ASR_MODEL": config.get("model") or request.get("model"),
        "ASR_API_BASE_URL": config.get("base_url") or request.get("asr_api_base_url"),
        "ASR_API_KEY": request.get("asr_api_key"),
        "WHISPER_DEVICE": config.get("device") or request.get("device"),
        "WHISPER_COMPUTE_TYPE": config.get("compute_type") or request.get("compute_type"),
        "MEGA_ASR_CODE_DIR": config.get("code_dir") or request.get("mega_asr_code_dir"),
        "MEGA_ASR_CKPT_DIR": config.get("model") if engine == "mega-asr" else request.get("mega_asr_ckpt_dir"),
        "MEGA_ASR_ROUTING": config.get("routing_enabled") if engine == "mega-asr" else request.get("mega_asr_routing"),
    }
    _persist_env(updates)


def _resolve_text_llm_config(provider: str | None = None, base_url: str | None = None, model: str | None = None) -> dict:
    provider = provider or os.getenv("LLM_PROVIDER", "local")
    if provider == "local":
        effective_base_url = base_url or os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
        effective_base_url = _normalize_local_llm_base_url(provider, effective_base_url)
        return {
            "provider": "local",
            "api_key": os.getenv("LOCAL_LLM_API_KEY", "local"),
            "base_url": effective_base_url,
            "model": model or os.getenv("LOCAL_LLM_MODEL", "qwen2.5:1.5b"),
        }

    env_prefix = provider.upper()
    api_key = os.getenv(f"{env_prefix}_API_KEY")
    if not api_key and provider == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"Missing API key for LLM_PROVIDER={provider}. "
            "Use LLM_PROVIDER=local for offline Qwen, or set the provider API key."
        )
    return {
        "provider": provider,
        "api_key": api_key,
        "base_url": base_url or os.getenv(f"{env_prefix}_BASE_URL", os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")),
        "model": model or os.getenv(f"{env_prefix}_MODEL", os.getenv("DEEPSEEK_MODEL", "deepseek-chat")),
    }


async def _configure_text_llm(config: dict):
    global polish_service, translate_service, rewrite_service, ask_service, agent_router, text_llm_config

    old_services = [polish_service, translate_service, rewrite_service, ask_service]
    old_agent = agent_router

    polish_service = PolishService(
        api_key=config["api_key"],
        base_url=config["base_url"],
        model=config["model"],
        learning_store=learning_store,
    )
    translate_service = TranslateService(api_key=config["api_key"], base_url=config["base_url"], model=config["model"])
    rewrite_service = RewriteService(api_key=config["api_key"], base_url=config["base_url"], model=config["model"])
    ask_service = AskService(api_key=config["api_key"], base_url=config["base_url"], model=config["model"])

    os.environ["LLM_PROVIDER"] = config["provider"]
    os.environ[f"{config['provider'].upper()}_BASE_URL"] = config["base_url"]
    os.environ[f"{config['provider'].upper()}_MODEL"] = config["model"]

    llm_client = LLMClient()
    agent_router = AgentRouter(llm_client)
    text_llm_config = {
        "provider": config["provider"],
        "base_url": config["base_url"],
        "model": config["model"],
    }

    for service in old_services:
        if service:
            await service.close()
    if old_agent:
        await old_agent.llm.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global polish_service, translate_service, rewrite_service, ask_service, asr_adapter, agent_router

    # Init model source (HuggingFace vs ModelScope mirror)
    from .services.asr.model_source import init_source
    init_source()

    config = _resolve_text_llm_config()
    await _configure_text_llm(config)
    logger.info(f"Text LLM initialized: provider={config['provider']}, model={config['model']}, base_url={config['base_url']}")
    logger.info(f"Agent initialized: provider={agent_router.llm.active_provider}, model={agent_router.llm.active_model}")

    asr_engine = os.getenv("ASR_ENGINE", "openai-asr")
    asr_model = os.getenv("ASR_MODEL", os.getenv("WHISPER_MODEL", "Qwen/Qwen3-ASR-0.6B"))
    asr_base_url = os.getenv("ASR_API_BASE_URL", "http://127.0.0.1:8000/v1")
    asr_adapter = create_asr_adapter(
        engine=asr_engine,
        model_size=asr_model,
        device=os.getenv("WHISPER_DEVICE", "cpu"),
        compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
        asr_api_base_url=asr_base_url,
        asr_api_key=os.getenv("ASR_API_KEY", "local"),
        model_path=os.getenv("FIRERED_MODEL_PATH", "pretrained_models/FireRedLID"),
        use_gpu=_coerce_bool(os.getenv("FIRERED_USE_GPU"), False),
        mega_asr_code_dir=os.getenv("MEGA_ASR_CODE_DIR", "third_party/Mega-ASR"),
        mega_asr_ckpt_dir=os.getenv("MEGA_ASR_CKPT_DIR", "ckpt/Mega-ASR"),
        mega_asr_routing=_coerce_bool(os.getenv("MEGA_ASR_ROUTING"), True),
    )
    logger.info(f"ASR engine: {asr_adapter.name}")
    if (
        asr_engine == "openai-asr"
        and asr_model.startswith("Qwen/")
        and _coerce_bool(os.getenv("ASR_AUTO_START", "true"), True)
    ):
        asr_ensure_state.update({"state": "starting", "message": f"Starting {asr_model}", "model": asr_model, "ready": False})
        asyncio.create_task(_bootstrap_qwen_asr(model=asr_model, base_url=asr_base_url))

    yield
    await polish_service.close()
    await translate_service.close()
    await rewrite_service.close()
    await ask_service.close()


app = FastAPI(title="VoiceInject API", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(pure_asr_router)
app.include_router(agent_tasks_router)


@app.get("/health")
async def health():
    return {"status": "ok", "asr_engine": asr_adapter.name if asr_adapter else "none"}


# ─── LLM config endpoints ───


@app.get("/v1/llm/config")
async def get_llm_config():
    return {
        "current": text_llm_config,
        "available_providers": ["local", "deepseek", "openai", "claude"],
        "recommended_local": {
            "base_url": _recommended_local_llm_base_url(),
            "models": ["qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b"],
        },
    }


@app.post("/v1/llm/config")
async def set_llm_config(body: dict):
    provider = body.get("provider", "local")
    base_url = body.get("base_url")
    model = body.get("model")
    try:
        config = _resolve_text_llm_config(provider=provider, base_url=base_url, model=model)
        await _configure_text_llm(config)
        logger.info(f"LLM reconfigured: provider={provider}, model={config['model']}, base_url={config['base_url']}")
        return {"status": "ok", "current": text_llm_config}
    except Exception as e:
        logger.error(f"LLM config failed: {e}", exc_info=True)
        return {"status": "error", "message": str(e), "current": text_llm_config}


# ─── ASR config endpoints ───


@app.get("/v1/asr/config")
async def get_asr_config():
    from .services.asr.factory import AVAILABLE_ENGINES
    from .services.asr.model_source import get_source
    available_engines = AVAILABLE_ENGINES
    return {
        "current": asr_adapter.config if asr_adapter else {},
        "model_source": get_source(),
        "available_engines": available_engines,
        "available_models": ["Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B", "moonshine", "FireRedASR2"],
        "available_compute_types": [],
    }


@app.get("/v1/asr/status")
async def get_asr_status():
    config = asr_adapter.config if asr_adapter else {}
    if hasattr(asr_adapter, "status"):
        status = await asyncio.to_thread(asr_adapter.status)
    else:
        status = {"ready": True, "state": "ready", "message": "ASR service ready", "models": []}
    if not status.get("ready") and asr_ensure_state.get("state") in {"installing", "downloading", "starting"}:
        status = {
            **status,
            "ready": False,
            "state": asr_ensure_state["state"],
            "message": asr_ensure_state["message"],
        }
    return {"current": config, **status}


@app.post("/v1/asr/ensure")
async def ensure_asr(body: dict):
    model = body.get("model") or "Qwen/Qwen3-ASR-0.6B"
    base_url = body.get("asr_api_base_url") or os.getenv("ASR_API_BASE_URL", "http://127.0.0.1:8000/v1")
    await _ensure_asr("openai-asr", model, base_url)
    _persist_asr_config(
        {"engine": "openai-asr", "model": model, "base_url": base_url},
        {"asr_api_key": body.get("asr_api_key")},
    )
    status = await get_asr_status()
    if status.get("ready"):
        asr_ensure_state.update({"state": "ready", "message": "ASR ready", "model": model, "ready": True})
        return asr_ensure_state | {"current": status.get("current", {})}

    if model.startswith("Qwen/"):
        busy = asr_ensure_state.get("state") in {"installing", "starting", "downloading"}
        if not busy or asr_ensure_state.get("model") != model:
            asr_ensure_state.update({"state": "starting", "message": f"Starting {model}", "model": model, "ready": False})
            asyncio.create_task(_bootstrap_qwen_asr(model=model, base_url=base_url))
        return asr_ensure_state | {"current": status.get("current", {})}

    return {
        "state": "unavailable",
        "ready": False,
        "model": model,
        "message": f"Automatic worker for {model} is not available yet. Use Apple Speech or Qwen3-ASR.",
        "current": status.get("current", {}),
    }


@app.post("/v1/asr/config")
async def set_asr_config(body: dict):
    global asr_adapter
    engine = body.get("engine")
    model = body.get("model")
    compute_type = body.get("compute_type")
    device = body.get("device")
    model_source = body.get("model_source")
    mega_asr_code_dir = body.get("mega_asr_code_dir")
    mega_asr_ckpt_dir = body.get("mega_asr_ckpt_dir")
    asr_api_base_url = body.get("asr_api_base_url")
    asr_api_key = body.get("asr_api_key")
    mega_asr_routing_raw = body.get("mega_asr_routing")
    mega_asr_routing = _coerce_bool(mega_asr_routing_raw, _coerce_bool(os.getenv("MEGA_ASR_ROUTING"), True))
    logger.info(f"→ ASR config: engine={engine}, model={model}, compute={compute_type}, device={device}, source={model_source}")

    # Update model download source if provided
    if model_source:
        from .services.asr.model_source import set_source
        set_source(model_source)

    # If engine changed, create a new adapter
    current_engine = asr_adapter.config.get("engine", "") if asr_adapter else ""
    if engine and engine != current_engine:
        try:
            new_adapter = await asyncio.to_thread(
                create_asr_adapter, engine,
                model_size=model or os.getenv("ASR_MODEL", "Qwen/Qwen3-ASR-0.6B"),
                device=device or "cpu",
                compute_type=compute_type or "int8",
                asr_api_base_url=asr_api_base_url or os.getenv("ASR_API_BASE_URL", "http://127.0.0.1:8000/v1"),
                asr_api_key=asr_api_key or os.getenv("ASR_API_KEY", "local"),
                mega_asr_code_dir=mega_asr_code_dir or os.getenv("MEGA_ASR_CODE_DIR", "third_party/Mega-ASR"),
                mega_asr_ckpt_dir=mega_asr_ckpt_dir or os.getenv("MEGA_ASR_CKPT_DIR", "ckpt/Mega-ASR"),
                mega_asr_routing=mega_asr_routing,
            )
            asr_adapter = new_adapter
            logger.info(f"← ASR engine switched: {asr_adapter.name}")
            _persist_asr_config(asr_adapter.config, body)
            return {"status": "ok", "reloaded": True, "current": asr_adapter.config}
        except Exception as e:
            logger.error(f"✘ ASR engine switch failed: {e}", exc_info=True)
            return {"status": "error", "message": str(e)}

    # Same engine, just reload model
    if asr_adapter:
        try:
            changed = await asyncio.to_thread(
                asr_adapter.reload,
                model_size=model,
                device=device,
                compute_type=compute_type,
                model=model,
                base_url=asr_api_base_url,
                code_dir=mega_asr_code_dir,
                ckpt_dir=mega_asr_ckpt_dir,
                routing_enabled=_coerce_bool(mega_asr_routing_raw) if mega_asr_routing_raw is not None else None,
            )
            if changed:
                logger.info(f"← ASR reloaded: {asr_adapter.name}")
            _persist_asr_config(asr_adapter.config, body)
            return {"status": "ok", "reloaded": changed, "current": asr_adapter.config}
        except Exception as e:
            logger.error(f"✘ ASR reload failed: {e}", exc_info=True)
            return {"status": "error", "message": str(e)}

    return {"status": "error", "message": "ASR adapter does not support hot-reload"}


async def _ensure_asr(engine: str | None, model: str | None, base_url: str | None = None):
    global asr_adapter
    if not engine:
        return
    current = asr_adapter.config if asr_adapter else {}
    if current.get("engine") == engine and (not model or current.get("model") == model) and (not base_url or current.get("base_url") == base_url):
        return
    result = await set_asr_config({"engine": engine, "model": model, "asr_api_base_url": base_url})
    if result.get("status") != "ok":
        raise RuntimeError(result.get("message", "ASR switch failed"))


async def _bootstrap_qwen_asr(model: str, base_url: str):
    global asr_worker_process
    from urllib.parse import urlparse

    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000

    try:
        asr_ensure_state.update({"state": "installing", "message": "Checking qwen-asr runtime", "model": model, "ready": False})
        has_qwen = subprocess.run(
            [sys.executable, "-c", "import qwen_asr"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
        if not has_qwen:
            asr_ensure_state.update({"state": "installing", "message": "Installing qwen-asr runtime", "model": model, "ready": False})
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "qwen-asr"])

        status = await get_asr_status()
        if status.get("ready") and status.get("current", {}).get("model") == model:
            asr_ensure_state.update({"state": "ready", "message": "ASR ready", "model": model, "ready": True})
            return

        if asr_worker_process and asr_worker_process.poll() is None:
            asr_worker_process.terminate()
            try:
                asr_worker_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                asr_worker_process.kill()

        asr_ensure_state.update({"state": "downloading", "message": f"Downloading/loading {model}", "model": model, "ready": False})
        log_handle = open(asr_worker_log, "ab", buffering=0)
        asr_worker_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "app.services.asr.qwen_worker",
                "--model",
                model,
                "--host",
                host,
                "--port",
                str(port),
            ],
            cwd=os.path.dirname(os.path.dirname(__file__)),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )

        asr_ensure_state.update({"state": "starting", "message": f"Starting {model}", "model": model, "ready": False})
        for _ in range(240):
            await asyncio.sleep(1)
            status = await get_asr_status()
            if status.get("ready"):
                asr_ensure_state.update({"state": "ready", "message": "ASR ready", "model": model, "ready": True})
                return
            if asr_worker_process.poll() is not None:
                raise RuntimeError(f"Qwen ASR worker exited during startup. Log: {asr_worker_log}")

        raise TimeoutError(f"Timed out starting {model}")
    except Exception as exc:
        asr_ensure_state.update({"state": "error", "message": str(exc), "model": model, "ready": False})


# ─── HTTP endpoints (kept for compatibility) ───


@app.post("/v1/polish", response_model=PolishResponse)
async def polish_text(req: PolishRequest):
    logger.info(f"→ Polish: text={req.text!r}, context={req.context}, polish={req.polish}")
    if not req.polish:
        return PolishResponse(polished_text=req.text, raw_text=req.text, latency_ms=0)
    polished, latency_ms = await polish_service.polish(
        text=req.text, context=req.context, language=req.language,
    )
    return PolishResponse(polished_text=polished, raw_text=req.text, latency_ms=latency_ms)


@app.post("/v1/learning/examples")
async def add_learning_example(req: LearningExampleRequest):
    saved = learning_store.add(
        raw_text=req.raw_text,
        model_text=req.model_text,
        final_text=req.final_text,
        context=req.context.value,
        focus_app=req.focus_app,
    )
    logger.info(f"Learning example saved={saved}: raw={req.raw_text!r}, final={req.final_text!r}")
    return {"status": "ok", "saved": saved, "count": len(learning_store.examples)}


@app.get("/v1/learning/rules")
async def list_learning_rules():
    return {"rules": [rule.__dict__ for rule in learning_store.list_rules()]}


@app.put("/v1/learning/rules")
async def replace_learning_rules(body: dict):
    count = learning_store.replace_rules(body.get("rules", []))
    return {"status": "ok", "count": count}


@app.get("/v1/ollama/models")
async def ollama_models():
    base_url = text_llm_config.get("base_url") or _recommended_local_llm_base_url()
    root = base_url.replace("/v1", "").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            response = await client.get(f"{root}/api/tags")
            response.raise_for_status()
        models = [item.get("name", "") for item in response.json().get("models", []) if item.get("name")]
        return {"status": "ok", "base_url": base_url, "models": models}
    except Exception as e:
        return {"status": "error", "base_url": base_url, "models": [], "message": str(e)}


@app.post("/v1/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    audio: UploadFile = File(...),
    context: str = Form(default="general"),
    language: str = Form(default="auto"),
    polish: bool = Form(default=True),
):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name
    try:
        lang_hint = language if language != "auto" else None
        asr_result = asr_adapter.transcribe(tmp_path, language=lang_hint)
        polish_latency = 0
        polished_text = asr_result.text
        if polish and asr_result.text:
            ctx = ContextType(context) if context in ContextType.__members__ else ContextType.general
            polished_text, polish_latency = await polish_service.polish(
                text=asr_result.text, context=ctx, language=language,
            )
        return TranscribeResponse(
            raw_text=asr_result.text, polished_text=polished_text,
            language=asr_result.language, stt_latency_ms=asr_result.latency_ms,
            polish_latency_ms=polish_latency, total_latency_ms=asr_result.latency_ms + polish_latency,
        )
    finally:
        os.unlink(tmp_path)


# ─── WebSocket endpoint: stream audio chunks, get result when done ───


@app.websocket("/v1/voice/stream")
async def voice_stream(ws: WebSocket):
    await ws.accept()
    logger.info("WS connected")

    audio_chunks: list[bytes] = []
    config = {"language": "zh", "context": "general", "polish": True, "mode": "voice_input"}
    sample_rate = 48000
    channels = 1
    sample_width = 4  # float32 = 4 bytes
    streaming_session_id: str | None = None
    last_stream_text = ""

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type", "")

            if msg_type == "session.start":
                cfg = msg.get("config", {})
                config["language"] = cfg.get("language", "zh")
                config["context"] = cfg.get("context", "general")
                config["polish"] = cfg.get("polish", True)
                config["mode"] = cfg.get("mode", "voice_input")
                config["translateTarget"] = cfg.get("translateTarget", "en")
                config["focusApp"] = cfg.get("focusApp", "")
                config["focusBundleID"] = cfg.get("focusBundleID", "")
                config["streaming"] = cfg.get("streaming", True)
                sample_rate = cfg.get("sampleRate", 48000)
                channels = cfg.get("channels", 1)
                sample_width = cfg.get("bytesPerSample", 4)
                await _ensure_asr(cfg.get("asrEngine"), cfg.get("asrModel"), cfg.get("asrAPIBaseURL"))
                audio_chunks.clear()
                last_stream_text = ""
                streaming_session_id = None
                if config["streaming"] and hasattr(asr_adapter, "stream_start"):
                    try:
                        lang = config["language"]
                        streaming_session_id = await asyncio.to_thread(
                            asr_adapter.stream_start,
                            lang if lang != "auto" else None,
                            sample_rate,
                            channels,
                            sample_width,
                            config["context"],
                            1.0,
                        )
                        logger.info(f"WS ASR stream started: {streaming_session_id}")
                    except Exception as exc:
                        logger.warning(f"WS ASR stream unavailable, using final-only ASR: {exc}")
                logger.info(f"WS session.start: {config}, rate={sample_rate}, ch={channels}")
                await ws.send_json({"type": "session.ready"})

            elif msg_type == "audio.chunk":
                import base64
                chunk = base64.b64decode(msg["data"])
                audio_chunks.append(chunk)
                if streaming_session_id and hasattr(asr_adapter, "stream_chunk"):
                    partial = await asyncio.to_thread(
                        asr_adapter.stream_chunk,
                        streaming_session_id,
                        chunk,
                        sample_rate,
                        channels,
                        sample_width,
                    )
                    if partial and partial.text and partial.text != last_stream_text:
                        last_stream_text = partial.text
                        await ws.send_json({
                            "type": "result.partial",
                            "text": partial.text,
                            "stage": "stt_stream",
                            "language": partial.language,
                            "latency_ms": partial.latency_ms,
                        })

            elif msg_type == "audio.end":
                logger.info(f"WS audio.end: {len(audio_chunks)} chunks, total={sum(len(c) for c in audio_chunks)} bytes")

                if not audio_chunks:
                    await ws.send_json({"type": "result.final", "text": "", "raw": "", "latency_ms": 0, "mode": config["mode"]})
                    continue

                # Pre-check: audio too short or silent → skip ASR (prevents hallucination)
                import numpy as np
                all_pcm = b"".join(audio_chunks)
                if sample_width == 4:
                    pcm_samples = np.frombuffer(all_pcm, dtype=np.float32)
                    audio_duration = len(pcm_samples) / max(sample_rate, 1)
                    audio_rms = float(np.sqrt(np.mean(pcm_samples ** 2))) if len(pcm_samples) > 0 else 0
                    logger.info(f"WS audio check: duration={audio_duration:.1f}s, rms={audio_rms:.4f}")

                    if audio_duration < 0.3:
                        logger.info("WS audio too short, skipping ASR")
                        await ws.send_json({"type": "result.final", "text": "", "raw": "", "latency_ms": 0, "mode": config["mode"]})
                        audio_chunks.clear()
                        continue

                    if audio_rms < MIN_AUDIO_RMS:
                        logger.info(f"WS audio silent (rms < {MIN_AUDIO_RMS}), skipping ASR")
                        await ws.send_json({"type": "result.final", "text": "", "raw": "", "latency_ms": 0, "mode": config["mode"]})
                        audio_chunks.clear()
                        continue

                tmp_path = None
                try:
                    # ASR
                    lang = config["language"]
                    lang_hint = lang if lang != "auto" else None
                    if streaming_session_id and hasattr(asr_adapter, "stream_finish"):
                        asr_result = await asyncio.to_thread(asr_adapter.stream_finish, streaming_session_id)
                        streaming_session_id = None
                        if not asr_result.text.strip():
                            tmp_path = await _write_chunks_to_wav(audio_chunks, sample_rate, channels, sample_width)
                            asr_result = await asyncio.to_thread(asr_adapter.transcribe, tmp_path, lang_hint)
                    else:
                        tmp_path = await _write_chunks_to_wav(audio_chunks, sample_rate, channels, sample_width)
                        asr_result = await asyncio.to_thread(asr_adapter.transcribe, tmp_path, lang_hint)

                    await ws.send_json({
                        "type": "result.partial",
                        "text": asr_result.text,
                        "stage": "stt",
                        "latency_ms": asr_result.latency_ms,
                    })

                    mode = config["mode"]

                    if mode == "translate":
                        # ASR → Translate to target language
                        if asr_result.text:
                            target_lang = config.get("translateTarget", "en")
                            translated, t_latency = await translate_service.translate(
                                text=asr_result.text, target_lang=target_lang
                            )
                            total = asr_result.latency_ms + t_latency
                            await ws.send_json({
                                "type": "result.final",
                                "text": translated,
                                "raw": asr_result.text,
                                "language": asr_result.language,
                                "latency_ms": total,
                                "mode": "translate",
                            })
                        else:
                            await ws.send_json({
                                "type": "result.final",
                                "text": "", "raw": "",
                                "latency_ms": asr_result.latency_ms,
                                "mode": "translate",
                            })

                    elif mode == "ask_anything":
                        # ASR → LLM answer
                        if asr_result.text:
                            answer, a_latency = await ask_service.ask(
                                question=asr_result.text
                            )
                            total = asr_result.latency_ms + a_latency
                            await ws.send_json({
                                "type": "result.final",
                                "text": answer,
                                "raw": asr_result.text,
                                "language": asr_result.language,
                                "latency_ms": total,
                                "mode": "ask_anything",
                            })
                            logger.info(f"WS ask: q={asr_result.text!r}, a={answer[:50]!r}, {total}ms")
                        else:
                            await ws.send_json({
                                "type": "result.final",
                                "text": "", "raw": "",
                                "latency_ms": asr_result.latency_ms,
                                "mode": "ask_anything",
                            })

                    else:
                        # voice_input: ASR → Polish (existing logic)
                        polished = asr_result.text
                        polish_latency = 0
                        if config["polish"] and asr_result.text:
                            ctx_str = config["context"]
                            ctx = ContextType(ctx_str) if ctx_str in ContextType.__members__ else ContextType.general
                            polished, polish_latency = await polish_service.polish(
                                text=asr_result.text, context=ctx, language=lang,
                                focus_app=config.get("focusApp", ""),
                            )

                        total = asr_result.latency_ms + polish_latency
                        await ws.send_json({
                            "type": "result.final",
                            "text": polished,
                            "raw": asr_result.text,
                            "language": asr_result.language,
                            "latency_ms": total,
                            "stt_ms": asr_result.latency_ms,
                            "polish_ms": polish_latency,
                            "mode": "voice_input",
                        })
                        logger.info(f"WS result: raw={asr_result.text!r}, polished={polished!r}, total={total}ms")

                finally:
                    if tmp_path:
                        os.unlink(tmp_path)

                audio_chunks.clear()

            elif msg_type == "rewrite.request":
                # Text operation: translate or rewrite depending on session mode
                text = msg.get("text", "")
                mode = config.get("mode", "rewrite")
                logger.info(f"WS rewrite.request (mode={mode}): {text!r}")

                if not text:
                    await ws.send_json({
                        "type": "result.final",
                        "text": "", "raw": "",
                        "latency_ms": 0,
                        "mode": mode,
                    })
                    continue

                if mode == "translate":
                    target_lang = config.get("translateTarget", "en")
                    result_text, latency = await translate_service.translate(text=text, target_lang=target_lang)
                elif mode == "ask_anything":
                    result_text, latency = await ask_service.ask(question=text)
                else:
                    result_text, latency = await rewrite_service.rewrite(text=text)

                await ws.send_json({
                    "type": "result.final",
                    "text": result_text,
                    "raw": text,
                    "latency_ms": latency,
                    "mode": mode,
                })
                logger.info(f"WS {mode}: {text!r} → {result_text!r} ({latency}ms)")

            elif msg_type == "voice_command.request":
                # Voice command on selected text
                selected_text = msg.get("selected_text", "")
                command = msg.get("command", "")
                logger.info(f"WS voice_command: cmd={command!r}, text={selected_text[:50]!r}")

                if not command:
                    await ws.send_json({
                        "type": "result.final",
                        "text": "", "raw": selected_text,
                        "latency_ms": 0,
                        "mode": "voice_command",
                    })
                    continue

                result_text, latency = await rewrite_service.voice_command(
                    selected_text=selected_text, command=command
                )
                await ws.send_json({
                    "type": "result.final",
                    "text": result_text,
                    "raw": selected_text,
                    "latency_ms": latency,
                    "mode": "voice_command",
                })
                logger.info(f"WS voice_command result: {result_text[:50]!r} ({latency}ms)")

    except WebSocketDisconnect:
        logger.info("WS disconnected")
    except Exception as e:
        logger.error(f"WS error: {e}", exc_info=True)
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        if streaming_session_id and hasattr(asr_adapter, "stream_cancel"):
            await asyncio.to_thread(asr_adapter.stream_cancel, streaming_session_id)


# ─── Agent Chat WebSocket ───


@app.websocket("/v1/agent/chat")
async def agent_chat(ws: WebSocket):
    """WebSocket for agent chat with streaming, skills, and memory."""
    await ws.accept()
    logger.info("Agent WS connected")

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type", "")

            if msg_type == "chat.message":
                text = msg.get("text", "")
                conversation_id = msg.get("conversation_id")
                selected_text = msg.get("selected_text")
                target_app = msg.get("target_app")

                if not text:
                    await ws.send_json({"type": "chat.error", "message": "Empty message"})
                    continue

                async for event in agent_router.handle_message(
                    text=text,
                    conversation_id=conversation_id,
                    selected_text=selected_text,
                    target_app=target_app,
                ):
                    event_type = event.get("type", "")
                    if event_type == "thinking":
                        await ws.send_json({"type": "chat.thinking", "skill": event["skill"], "status": event["status"]})
                    elif event_type == "chunk":
                        await ws.send_json({"type": "chat.chunk", "text": event["text"]})
                    elif event_type == "result":
                        await ws.send_json({
                            "type": "chat.result",
                            "text": event["text"],
                            "skill_used": event.get("skill_used", ""),
                            "conversation_id": event.get("conversation_id", ""),
                            "artifacts": event.get("artifacts"),
                        })

            elif msg_type == "chat.new":
                cid = agent_router.memory.create_conversation()
                await ws.send_json({"type": "chat.created", "conversation_id": cid})

    except WebSocketDisconnect:
        logger.info("Agent WS disconnected")
    except Exception as e:
        logger.error(f"Agent WS error: {e}", exc_info=True)
        try:
            await ws.send_json({"type": "chat.error", "message": str(e)})
        except Exception:
            pass


# ─── Agent HTTP endpoints ───


@app.get("/v1/agent/conversations")
async def list_conversations():
    return {"conversations": agent_router.list_conversations()}


@app.get("/v1/agent/conversations/{conversation_id}/messages")
async def get_messages(conversation_id: str):
    return {"messages": agent_router.get_history(conversation_id)}


@app.delete("/v1/agent/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    agent_router.delete_conversation(conversation_id)
    return {"status": "ok"}


@app.get("/v1/agent/config")
async def get_agent_config():
    return {
        "active_provider": agent_router.llm.active_provider,
        "active_model": agent_router.llm.active_model,
        "available_providers": agent_router.llm.available_providers,
        "skills": list(agent_router.skills.keys()),
    }


@app.post("/v1/agent/config")
async def set_agent_config(body: dict):
    provider = body.get("provider")
    model = body.get("model")
    if provider:
        try:
            agent_router.llm.set_provider(provider, model)
            return {"status": "ok", "provider": provider, "model": agent_router.llm.active_model}
        except ValueError as e:
            return {"status": "error", "message": str(e)}
    return {"status": "error", "message": "No provider specified"}


# ─── Audio processing ───


async def _write_chunks_to_wav(
    chunks: list[bytes], sample_rate: int, channels: int, sample_width: int
) -> str:
    """Concatenate raw PCM float32 chunks → clean WAV file for Whisper.

    Audio pipeline:
    - Client sends 16kHz mono float32 PCM (resampled by AVAudioEngine on device)
    - We concatenate chunks, convert float32→int16 (WAV standard), write WAV
    - No denoise, no filtering — clean signal from Apple's hardware SRC
    - Whisper's internal audio loading handles the rest
    """
    import numpy as np

    def _write():
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        all_data = b"".join(chunks)

        if sample_width == 4:  # float32 from client
            samples = np.frombuffer(all_data, dtype=np.float32)

            # Validate: check for NaN/Inf (corrupted audio)
            if np.any(np.isnan(samples)) or np.any(np.isinf(samples)):
                logger.warning("Audio contains NaN/Inf, cleaning")
                samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)

            # Clip to valid range
            samples = np.clip(samples, -1.0, 1.0)

            # Convert to int16 for WAV (Whisper prefers standard PCM WAV)
            int16_data = (samples * 32767).astype(np.int16).tobytes()
            out_sample_width = 2

            duration_sec = len(samples) / max(sample_rate, 1)
            rms = float(np.sqrt(np.mean(samples ** 2)))
            logger.info(f"Audio: {duration_sec:.1f}s, {sample_rate}Hz, RMS={rms:.4f}, samples={len(samples)}")
        else:
            int16_data = all_data
            out_sample_width = sample_width

        with wave.open(tmp.name, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(out_sample_width)
            wf.setframerate(sample_rate)
            wf.writeframes(int16_data)

        return tmp.name
    return await asyncio.to_thread(_write)
