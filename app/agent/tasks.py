"""Voice Jarvis task core.

The hot dictation path should stay fast. Open-ended voice commands become
persisted tasks with a clear state machine, event trail, worker diagnostics,
and a final result that the macOS client can show in an Inbox.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Awaitable, Callable, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator


TaskStatus = Literal["draft", "queued", "running", "completed", "failed", "archived"]
TaskIntent = Literal["research", "code", "writing", "system", "general"]
WorkerStatus = Literal["ready", "unavailable", "needs_auth", "running"]
TaskFeedback = Literal["none", "accepted", "edited", "rejected"]

APP_SUPPORT = Path.home() / "Library" / "Application Support" / "VoiceInject"
DB_PATH = APP_SUPPORT / "agent_tasks.db"
DEFAULT_CWD = Path(os.getenv("VOICEINJECT_AGENT_CWD", Path(__file__).resolve().parents[3]))
DEFAULT_TIMEOUT_SECONDS = int(os.getenv("VOICEINJECT_AGENT_TASK_TIMEOUT", "900"))
MAX_TEXT = 20000
MAX_LOG = 12000

EXTRA_BIN_DIRS = [
    str(Path.home() / ".local" / "bin"),
    str(Path.home() / ".cargo" / "bin"),
    "/opt/homebrew/bin",
    "/usr/local/bin",
]

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "draft": {"queued", "archived"},
    "queued": {"running", "failed", "archived"},
    "running": {"completed", "failed"},
    "completed": {"queued", "archived"},
    "failed": {"queued", "archived"},
    "archived": {"queued"},
}


def _now() -> float:
    return time.time()


def _new_id() -> str:
    return str(uuid.uuid4())


def _json_dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _json_loads(value: str | None, fallback):
    if not value:
        return fallback
    try:
        return json.loads(value)
    except Exception:
        return fallback


def _which(executable: str) -> str | None:
    path = os.pathsep.join(EXTRA_BIN_DIRS + os.getenv("PATH", "").split(os.pathsep))
    return shutil.which(executable, path=path)


def _redact(text: str) -> str:
    text = text.split("Exception ignored in:")[0].strip()
    text = re.sub(r"sk-[A-Za-z0-9_.-]+", "sk-REDACTED", text)
    text = re.sub(r"(?i)(api key\s*=\s*)\S+", r"\1REDACTED", text)
    text = re.sub(r"Key Hash \(Token\) =[A-Za-z0-9]+", "Key Hash (Token) =REDACTED", text)
    return text


def _friendly_error(text: str) -> str:
    redacted = _redact(text)
    lowered = redacted.lower()
    if "invalid proxy server token" in lowered or "token_not_found" in lowered:
        return "Authentication failed: invalid proxy server token. Re-authenticate the worker or update its API key."
    if "401" in lowered and any(marker in lowered for marker in ["auth", "api key", "token", "credential"]):
        return "Authentication failed: check the worker API key or login state."
    if "executable not found" in lowered:
        return redacted
    return redacted[:360] + "..." if len(redacted) > 360 else redacted


class AgentTaskCreate(BaseModel):
    text: str | None = Field(default=None, max_length=MAX_TEXT)
    raw_transcript: str | None = Field(default=None, max_length=MAX_TEXT)
    final_transcript: str | None = Field(default=None, max_length=MAX_TEXT)
    selected_text: str | None = Field(default=None, max_length=MAX_TEXT)
    target_app: str | None = Field(default=None, max_length=200)
    target_bundle_id: str | None = Field(default=None, max_length=300)
    worker: str | None = Field(default=None, description="hermes, codex, or claudecode")
    cwd: str | None = None
    max_seconds: int = Field(default=DEFAULT_TIMEOUT_SECONDS, ge=10, le=7200)
    run_async: bool = True

    @field_validator("text", "raw_transcript", "final_transcript", mode="before")
    @classmethod
    def _strip_text(cls, value):
        if value is None:
            return value
        return str(value).strip()

    def transcript(self) -> str:
        text = self.final_transcript or self.text or self.raw_transcript or ""
        text = text.strip()
        if not text:
            raise ValueError("Task transcript is empty")
        return text


class AgentTaskRetryRequest(BaseModel):
    worker: str | None = None
    max_seconds: int = Field(default=DEFAULT_TIMEOUT_SECONDS, ge=10, le=7200)
    run_async: bool = True


class AgentTaskFeedbackRequest(BaseModel):
    feedback: TaskFeedback
    note: str | None = Field(default=None, max_length=2000)


class AgentTaskEvent(BaseModel):
    id: str
    task_id: str
    type: str
    message: str
    payload: dict = Field(default_factory=dict)
    created_at: float


class AgentTaskRecord(BaseModel):
    id: str
    source: str = "voice"
    mode: str = "agent"
    title: str
    text: str
    raw_transcript: str
    final_transcript: str
    intent: TaskIntent
    routing_reason: str
    worker: str
    status: TaskStatus
    cwd: str
    selected_text: str | None = None
    target_app: str | None = None
    target_bundle_id: str | None = None
    result: str | None = None
    error: str | None = None
    artifacts: list[dict] = Field(default_factory=list)
    log: str = ""
    unread: bool = True
    user_feedback: TaskFeedback = "none"
    created_at: float
    updated_at: float
    started_at: float | None = None
    finished_at: float | None = None
    archived_at: float | None = None


@dataclass(frozen=True)
class WorkerSpec:
    id: str
    label: str
    role: str
    executable: str
    capabilities: tuple[str, ...]

    @property
    def executable_path(self) -> str | None:
        return _which(self.executable)


@dataclass(frozen=True)
class WorkerRunResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


WorkerRunner = Callable[[WorkerSpec, str, str, int], Awaitable[WorkerRunResult]]


WORKERS = {
    "hermes": WorkerSpec(
        id="hermes",
        label="Hermes",
        role="Coordinator: research, planning, general life/work tasks, cross-tool orchestration.",
        executable="hermes",
        capabilities=("research", "system", "general"),
    ),
    "codex": WorkerSpec(
        id="codex",
        label="Codex",
        role="Workspace engineer: inspect repos, implement code changes, debug build/test issues.",
        executable="codex",
        capabilities=("code", "debug", "repo"),
    ),
    "claudecode": WorkerSpec(
        id="claudecode",
        label="Claude Code",
        role="Long-form reasoning worker for writing, review, product thinking, and architecture critique.",
        executable="claude",
        capabilities=("writing", "architecture", "review"),
    ),
}


class AgentTaskStore:
    def __init__(self, db_path: Path = DB_PATH):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._create_tables()
        self._migrate_tables()

    def _create_tables(self) -> None:
        with self._lock:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_tasks (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL DEFAULT 'voice',
                    mode TEXT NOT NULL DEFAULT 'agent',
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    raw_transcript TEXT NOT NULL,
                    final_transcript TEXT NOT NULL,
                    intent TEXT NOT NULL DEFAULT 'general',
                    routing_reason TEXT NOT NULL DEFAULT '',
                    worker TEXT NOT NULL,
                    status TEXT NOT NULL,
                    cwd TEXT NOT NULL,
                    selected_text TEXT,
                    target_app TEXT,
                    target_bundle_id TEXT,
                    result TEXT,
                    error TEXT,
                    artifacts_json TEXT NOT NULL DEFAULT '[]',
                    log TEXT NOT NULL DEFAULT '',
                    unread INTEGER NOT NULL DEFAULT 1,
                    user_feedback TEXT NOT NULL DEFAULT 'none',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    archived_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_agent_tasks_updated
                    ON agent_tasks(updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_agent_tasks_status
                    ON agent_tasks(status, updated_at DESC);

                CREATE TABLE IF NOT EXISTS agent_task_events (
                    id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    FOREIGN KEY(task_id) REFERENCES agent_tasks(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_agent_events_task
                    ON agent_task_events(task_id, created_at ASC);
                """
            )
            self._db.commit()

    def _migrate_tables(self) -> None:
        columns = {row["name"] for row in self._db.execute("PRAGMA table_info(agent_tasks)").fetchall()}
        additions = {
            "source": "TEXT NOT NULL DEFAULT 'voice'",
            "mode": "TEXT NOT NULL DEFAULT 'agent'",
            "title": "TEXT NOT NULL DEFAULT ''",
            "text": "TEXT NOT NULL DEFAULT ''",
            "raw_transcript": "TEXT NOT NULL DEFAULT ''",
            "final_transcript": "TEXT NOT NULL DEFAULT ''",
            "intent": "TEXT NOT NULL DEFAULT 'general'",
            "routing_reason": "TEXT NOT NULL DEFAULT ''",
            "target_bundle_id": "TEXT",
            "artifacts_json": "TEXT NOT NULL DEFAULT '[]'",
            "unread": "INTEGER NOT NULL DEFAULT 1",
            "user_feedback": "TEXT NOT NULL DEFAULT 'none'",
            "archived_at": "REAL",
        }
        with self._lock:
            for column, ddl in additions.items():
                if column not in columns:
                    self._db.execute(f"ALTER TABLE agent_tasks ADD COLUMN {column} {ddl}")
            self._db.execute(
                """
                UPDATE agent_tasks
                SET
                    text = COALESCE(NULLIF(text, ''), final_transcript, raw_transcript),
                    raw_transcript = COALESCE(NULLIF(raw_transcript, ''), text),
                    final_transcript = COALESCE(NULLIF(final_transcript, ''), text),
                    title = COALESCE(NULLIF(title, ''), substr(COALESCE(NULLIF(final_transcript, ''), text), 1, 80))
                """
            )
            self._db.commit()

    def create_task(
        self,
        req: AgentTaskCreate,
        worker: str,
        intent: TaskIntent,
        routing_reason: str,
        cwd: str,
    ) -> AgentTaskRecord:
        final_text = req.transcript()
        raw_text = (req.raw_transcript or req.text or final_text).strip()
        now = _now()
        task = AgentTaskRecord(
            id=_new_id(),
            title=self._make_title(final_text),
            text=final_text,
            raw_transcript=raw_text,
            final_transcript=final_text,
            intent=intent,
            routing_reason=routing_reason,
            worker=worker,
            status="queued",
            cwd=cwd,
            selected_text=req.selected_text,
            target_app=req.target_app,
            target_bundle_id=req.target_bundle_id,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._db.execute(
                """
                INSERT INTO agent_tasks
                (id, source, mode, title, text, raw_transcript, final_transcript,
                 intent, routing_reason, worker, status, cwd, selected_text,
                 target_app, target_bundle_id, result, error, artifacts_json,
                 log, unread, user_feedback, created_at, updated_at,
                 started_at, finished_at, archived_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.id,
                    task.source,
                    task.mode,
                    task.title,
                    task.text,
                    task.raw_transcript,
                    task.final_transcript,
                    task.intent,
                    task.routing_reason,
                    task.worker,
                    task.status,
                    task.cwd,
                    task.selected_text,
                    task.target_app,
                    task.target_bundle_id,
                    task.result,
                    task.error,
                    _json_dumps(task.artifacts),
                    task.log,
                    int(task.unread),
                    task.user_feedback,
                    task.created_at,
                    task.updated_at,
                    task.started_at,
                    task.finished_at,
                    task.archived_at,
                ),
            )
            self._db.commit()
        self.add_event(task.id, "created", "Task created", {"worker": worker, "intent": intent})
        self.add_event(task.id, "routed", routing_reason, {"worker": worker, "intent": intent})
        return self.get(task.id) or task

    def get(self, task_id: str) -> AgentTaskRecord | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM agent_tasks WHERE id=?", (task_id,)).fetchone()
        return self._row_to_task(row) if row else None

    def list(self, limit: int = 50, include_archived: bool = False, status: str | None = None) -> list[AgentTaskRecord]:
        clauses = []
        params: list = []
        if not include_archived:
            clauses.append("status != 'archived'")
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM agent_tasks {where} ORDER BY updated_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_task(row) for row in rows]

    def transition(self, task_id: str, status: TaskStatus, event_type: str, message: str, **fields) -> AgentTaskRecord:
        task = self.get(task_id)
        if not task:
            raise KeyError(task_id)
        if status not in ALLOWED_TRANSITIONS.get(task.status, set()):
            raise ValueError(f"Invalid task transition: {task.status} -> {status}")

        now = _now()
        fields["status"] = status
        fields["updated_at"] = now
        if status == "running":
            fields.setdefault("started_at", now)
        if status in {"completed", "failed"}:
            fields.setdefault("finished_at", now)
        if status == "archived":
            fields.setdefault("archived_at", now)
            fields.setdefault("unread", 0)
        if status == "queued":
            fields.setdefault("started_at", None)
            fields.setdefault("finished_at", None)
            fields.setdefault("archived_at", None)
            fields.setdefault("unread", 1)

        updated = self.update_fields(task_id, **fields)
        self.add_event(task_id, event_type, message, {"status": status})
        return updated

    def update_fields(self, task_id: str, **fields) -> AgentTaskRecord:
        if not fields:
            task = self.get(task_id)
            if not task:
                raise KeyError(task_id)
            return task
        fields["updated_at"] = fields.get("updated_at", _now())
        if "artifacts" in fields:
            fields["artifacts_json"] = _json_dumps(fields.pop("artifacts"))
        if "unread" in fields:
            fields["unread"] = int(bool(fields["unread"]))
        assignments = ", ".join(f"{key}=?" for key in fields)
        values = list(fields.values()) + [task_id]
        with self._lock:
            self._db.execute(f"UPDATE agent_tasks SET {assignments} WHERE id=?", values)
            self._db.commit()
        task = self.get(task_id)
        if not task:
            raise KeyError(task_id)
        return task

    def append_log(self, task_id: str, line: str) -> None:
        task = self.get(task_id)
        if not task:
            return
        log = (task.log + "\n" + line).strip()[-MAX_LOG:]
        self.update_fields(task_id, log=log)
        self.add_event(task_id, "log", line)

    def add_event(self, task_id: str, type_: str, message: str, payload: dict | None = None) -> AgentTaskEvent:
        event = AgentTaskEvent(
            id=_new_id(),
            task_id=task_id,
            type=type_,
            message=message,
            payload=payload or {},
            created_at=_now(),
        )
        with self._lock:
            self._db.execute(
                """
                INSERT INTO agent_task_events (id, task_id, type, message, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (event.id, event.task_id, event.type, event.message, _json_dumps(event.payload), event.created_at),
            )
            self._db.commit()
        return event

    def events(self, task_id: str) -> list[AgentTaskEvent]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM agent_task_events WHERE task_id=? ORDER BY created_at ASC",
                (task_id,),
            ).fetchall()
        return [
            AgentTaskEvent(
                id=row["id"],
                task_id=row["task_id"],
                type=row["type"],
                message=row["message"],
                payload=_json_loads(row["payload_json"], {}),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def mark_read(self, task_id: str) -> AgentTaskRecord:
        task = self.get(task_id)
        if not task:
            raise KeyError(task_id)
        if not task.unread:
            return task
        with self._lock:
            self._db.execute("UPDATE agent_tasks SET unread=0 WHERE id=?", (task_id,))
            self._db.commit()
        self.add_event(task_id, "read", "Task result viewed")
        return self.get(task_id) or task

    def latest_worker_error(self, worker: str) -> str | None:
        with self._lock:
            row = self._db.execute(
                """
                SELECT error FROM agent_tasks
                WHERE worker=? AND status='failed' AND error IS NOT NULL AND error != ''
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (worker,),
            ).fetchone()
        return _friendly_error(row["error"]) if row else None

    def _row_to_task(self, row: sqlite3.Row) -> AgentTaskRecord:
        data = dict(row)
        artifacts = _json_loads(data.pop("artifacts_json", "[]"), [])
        text = data.get("final_transcript") or data.get("text") or data.get("raw_transcript") or ""
        return AgentTaskRecord(
            **{
                **data,
                "text": text,
                "error": _friendly_error(data["error"]) if data.get("error") else None,
                "title": data.get("title") or self._make_title(text),
                "raw_transcript": data.get("raw_transcript") or text,
                "final_transcript": data.get("final_transcript") or text,
                "routing_reason": data.get("routing_reason") or "",
                "artifacts": artifacts,
                "unread": bool(data.get("unread", 1)),
            }
        )

    def _make_title(self, text: str) -> str:
        text = " ".join(text.split())
        return text[:80] if len(text) > 80 else text


class AgentTaskService:
    def __init__(
        self,
        store: AgentTaskStore | None = None,
        worker_specs: dict[str, WorkerSpec] | None = None,
        runner: WorkerRunner | None = None,
    ):
        self.store = store or AgentTaskStore()
        self.worker_specs = worker_specs or WORKERS
        self.runner = runner or self._subprocess_runner
        self._running: dict[str, asyncio.Task] = {}
        self._last_worker_error: dict[str, str] = {}

    def workers(self) -> list[dict]:
        counts = self._active_counts()
        workers = []
        for spec in self.worker_specs.values():
            executable = spec.executable_path
            active_count = counts.get(spec.id, 0)
            last_error = self._last_worker_error.get(spec.id) or self.store.latest_worker_error(spec.id)
            status: WorkerStatus
            if active_count > 0:
                status = "running"
            elif not executable:
                status = "unavailable"
            elif last_error:
                status = "needs_auth" if self._looks_like_auth_error(last_error) else "ready"
            else:
                status = "ready"
            workers.append(
                {
                    "id": spec.id,
                    "label": spec.label,
                    "role": spec.role,
                    "status": status,
                    "available": executable is not None,
                    "executable": executable,
                    "capabilities": list(spec.capabilities),
                    "active_tasks": active_count,
                    "last_error": last_error,
                }
            )
        return workers

    async def create(self, req: AgentTaskCreate) -> AgentTaskRecord:
        try:
            transcript = req.transcript()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        worker, intent, reason = self._route(transcript, req.worker)
        if req.worker is None:
            worker, fallback_reason = self._fallback_worker(worker, intent)
            if fallback_reason:
                reason = f"{reason}; {fallback_reason}"
        cwd = self._resolve_cwd(req.cwd)
        task = self.store.create_task(req, worker, intent, reason, cwd)
        if req.run_async:
            self._running[task.id] = asyncio.create_task(self.run(task.id, req.max_seconds))
            return task
        return await self.run(task.id, req.max_seconds)

    async def run(self, task_id: str, max_seconds: int = DEFAULT_TIMEOUT_SECONDS) -> AgentTaskRecord:
        task = self._require_task(task_id)
        if task.status == "archived":
            raise HTTPException(status_code=409, detail="Archived task cannot be run")
        if task.status not in {"queued", "failed", "completed"}:
            raise HTTPException(status_code=409, detail=f"Task is not runnable from status {task.status}")
        if task.status != "queued":
            task = self.store.transition(task_id, "queued", "queued", "Task queued for rerun", result=None, error=None)

        spec = self.worker_specs[task.worker]
        if not spec.executable_path:
            msg = _friendly_error(f"{spec.label} executable not found: {spec.executable}")
            self._last_worker_error[spec.id] = msg
            return self.store.transition(task_id, "failed", "failed", msg, error=msg)

        self.store.transition(task_id, "running", "started", f"{spec.label} started")
        self.store.append_log(task_id, f"Running with {spec.label}")

        prompt = self._build_prompt(self._require_task(task_id))
        try:
            result = await self.runner(spec, prompt, task.cwd, max_seconds)
        except asyncio.TimeoutError:
            msg = f"Timed out after {max_seconds}s"
            self._last_worker_error[spec.id] = msg
            return self.store.transition(task_id, "failed", "failed", msg, error=msg)
        except Exception as exc:
            msg = _friendly_error(str(exc))
            self._last_worker_error[spec.id] = msg
            return self.store.transition(task_id, "failed", "failed", msg, error=msg)

        stdout = _redact(result.stdout.strip())
        stderr = _redact(result.stderr.strip())
        if stderr:
            self.store.append_log(task_id, stderr)

        if result.returncode == 0 and stdout:
            self._last_worker_error.pop(spec.id, None)
            return self.store.transition(
                task_id,
                "completed",
                "completed",
                f"{spec.label} completed",
                result=stdout,
                error=None,
            )

        raw_msg = stderr or f"{spec.label} returned no output" if result.returncode == 0 else stderr or f"{spec.label} exited with {result.returncode}"
        msg = _friendly_error(raw_msg)
        self._last_worker_error[spec.id] = msg
        return self.store.transition(
            task_id,
            "failed",
            "failed",
            msg,
            result=stdout or None,
            error=msg,
        )

    async def retry(self, task_id: str, req: AgentTaskRetryRequest) -> AgentTaskRecord:
        task = self._require_task(task_id)
        if task.status == "running":
            raise HTTPException(status_code=409, detail="Running task cannot be retried")
        worker = self._normalize_worker(req.worker) if req.worker else task.worker
        if worker != task.worker:
            self.store.update_fields(task_id, worker=worker, routing_reason=f"User rerouted task to {worker}")
            self.store.add_event(task_id, "routed", f"User rerouted task to {worker}", {"worker": worker})
        self.store.transition(task_id, "queued", "queued", "Task queued for retry", result=None, error=None)
        if req.run_async:
            self._running[task_id] = asyncio.create_task(self.run(task_id, req.max_seconds))
            return self._require_task(task_id)
        return await self.run(task_id, req.max_seconds)

    def archive(self, task_id: str) -> AgentTaskRecord:
        task = self._require_task(task_id)
        if task.status == "running":
            raise HTTPException(status_code=409, detail="Running task cannot be archived")
        if task.status == "archived":
            return task
        return self.store.transition(task_id, "archived", "archived", "Task archived")

    def mark_read(self, task_id: str) -> AgentTaskRecord:
        try:
            return self.store.mark_read(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Task not found") from exc

    def feedback(self, task_id: str, req: AgentTaskFeedbackRequest) -> AgentTaskRecord:
        self._require_task(task_id)
        task = self.store.update_fields(task_id, user_feedback=req.feedback)
        self.store.add_event(task_id, "feedback", req.note or req.feedback, {"feedback": req.feedback})
        return task

    def events(self, task_id: str) -> list[AgentTaskEvent]:
        self._require_task(task_id)
        return self.store.events(task_id)

    def _route(self, text: str, requested: str | None) -> tuple[str, TaskIntent, str]:
        if requested:
            worker = self._normalize_worker(requested)
            return worker, self._intent_for_worker(worker), f"User selected {worker}"

        lowered = text.lower()
        code_markers = ["repo", "代码", "修复", "实现", "bug", "接口", "测试", "build", "swift", "python", "backend"]
        research_markers = ["研究", "调研", "资讯", "搜索", "查一下", "新闻", "报告", "股票", "竞品"]
        writing_markers = ["写一篇", "总结", "润色", "方案", "复盘", "商业化", "产品", "架构", "文档"]
        system_markers = ["打开", "启动", "运行快捷指令", "找一下文件", "搜索本机"]

        if any(marker in lowered for marker in code_markers):
            return "codex", "code", "Detected code/debug/workspace intent"
        if any(marker in lowered for marker in research_markers):
            return "hermes", "research", "Detected research/current-info intent"
        if any(marker in lowered for marker in writing_markers):
            return "claudecode", "writing", "Detected writing/product/architecture intent"
        if any(marker in lowered for marker in system_markers):
            return "hermes", "system", "Detected system action intent"
        return "hermes", "general", "Default general agent routing"

    def _normalize_worker(self, requested: str) -> str:
        normalized = requested.strip().lower().replace("-", "").replace("_", "")
        aliases = {"claude": "claudecode", "claudecode": "claudecode"}
        worker = aliases.get(normalized, normalized)
        if worker not in self.worker_specs:
            raise HTTPException(status_code=400, detail=f"Unknown worker: {requested}")
        return worker

    def _intent_for_worker(self, worker: str) -> TaskIntent:
        if worker == "codex":
            return "code"
        if worker == "claudecode":
            return "writing"
        return "general"

    def _fallback_worker(self, preferred: str, intent: TaskIntent) -> tuple[str, str | None]:
        if self._worker_can_run(preferred):
            return preferred, None
        candidates = {
            "code": ("codex", "claudecode", "hermes"),
            "writing": ("claudecode", "codex", "hermes"),
            "research": ("hermes", "claudecode", "codex"),
            "system": ("hermes", "claudecode", "codex"),
            "general": ("hermes", "claudecode", "codex"),
        }.get(intent, ("hermes", "claudecode", "codex"))
        for worker in candidates:
            if worker != preferred and worker in self.worker_specs and self._worker_can_run(worker):
                return worker, f"{preferred} unavailable; fell back to {worker}"
        return preferred, None

    def _worker_can_run(self, worker: str) -> bool:
        spec = self.worker_specs[worker]
        if not spec.executable_path:
            return False
        last_error = self._last_worker_error.get(worker) or self.store.latest_worker_error(worker)
        return not (last_error and self._looks_like_auth_error(last_error))

    def _resolve_cwd(self, cwd: str | None) -> str:
        path = Path(cwd).expanduser() if cwd else DEFAULT_CWD
        if not path.exists() or not path.is_dir():
            raise HTTPException(status_code=400, detail=f"Invalid cwd: {path}")
        return str(path.resolve())

    def _require_task(self, task_id: str) -> AgentTaskRecord:
        task = self.store.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")
        return task

    def _build_prompt(self, task: AgentTaskRecord) -> str:
        parts = [
            "You are a background worker for VoiceInject, a voice-first personal agent.",
            "The user spoke a task. Complete it autonomously and return a concise deliverable.",
            "Do not ask follow-up questions unless the task is impossible without missing credentials or files.",
            "Prefer practical output: status, key findings, next action, and links/files if created.",
            "",
            f"User voice task:\n{task.final_transcript}",
        ]
        if task.selected_text:
            parts.append(f"\nSelected text context:\n{task.selected_text}")
        if task.target_app:
            parts.append(f"\nTarget app: {task.target_app}")
        parts.append(f"\nWorking directory: {task.cwd}")
        return "\n".join(parts)

    def _active_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for task in self.store.list(limit=500, include_archived=False, status="running"):
            counts[task.worker] = counts.get(task.worker, 0) + 1
        return counts

    def _looks_like_auth_error(self, message: str) -> bool:
        lowered = message.lower()
        return any(marker in lowered for marker in ["401", "auth", "token", "api key", "credential"])

    async def _subprocess_runner(self, spec: WorkerSpec, prompt: str, cwd: str, max_seconds: int) -> WorkerRunResult:
        cmd = self._build_command(spec, prompt, cwd)
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=max_seconds)
            return WorkerRunResult(
                returncode=proc.returncode or 0,
                stdout=stdout.decode("utf-8", errors="replace"),
                stderr=stderr.decode("utf-8", errors="replace"),
            )
        except asyncio.TimeoutError:
            if proc and proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise

    def _build_command(self, spec: WorkerSpec, prompt: str, cwd: str) -> list[str]:
        executable = spec.executable_path or spec.executable
        if spec.id == "hermes":
            return [executable, "chat", "-Q", "-q", prompt]
        if spec.id == "codex":
            return [
                executable,
                "exec",
                "-C",
                cwd,
                "-s",
                "workspace-write",
                "--skip-git-repo-check",
                prompt,
            ]
        return [
            executable,
            "-p",
            "--permission-mode",
            "acceptEdits",
            "--output-format",
            "text",
            prompt,
        ]


task_service = AgentTaskService()
router = APIRouter(prefix="/v1/agent", tags=["agent"])


@router.get("/workers")
async def list_workers():
    return {"workers": task_service.workers()}


@router.post("/tasks")
async def create_task(req: AgentTaskCreate):
    task = await task_service.create(req)
    return {"task": task.model_dump()}


@router.get("/tasks")
async def list_tasks(limit: int = 50, include_archived: bool = False, status: str | None = None):
    return {
        "tasks": [
            task.model_dump()
            for task in task_service.store.list(limit=limit, include_archived=include_archived, status=status)
        ]
    }


@router.get("/tasks/{task_id}")
async def get_task(task_id: str):
    task = task_service.store.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task": task.model_dump()}


@router.get("/tasks/{task_id}/events")
async def get_task_events(task_id: str):
    return {"events": [event.model_dump() for event in task_service.events(task_id)]}


@router.post("/tasks/{task_id}/retry")
async def retry_task(task_id: str, req: AgentTaskRetryRequest = AgentTaskRetryRequest()):
    task = await task_service.retry(task_id, req)
    return {"task": task.model_dump()}


@router.post("/tasks/{task_id}/archive")
async def archive_task(task_id: str):
    task = task_service.archive(task_id)
    return {"task": task.model_dump()}


@router.post("/tasks/{task_id}/read")
async def read_task(task_id: str):
    task = task_service.mark_read(task_id)
    return {"task": task.model_dump()}


@router.post("/tasks/{task_id}/feedback")
async def task_feedback(task_id: str, req: AgentTaskFeedbackRequest):
    task = task_service.feedback(task_id, req)
    return {"task": task.model_dump()}
