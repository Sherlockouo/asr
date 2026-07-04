"""Conversation memory backed by SQLite."""

import sqlite3
import uuid
import time
import logging
from pathlib import Path

logger = logging.getLogger("voiceinject.agent")

DB_PATH = Path.home() / "Library" / "Application Support" / "VoiceInject" / "conversations.db"


class Memory:
    def __init__(self):
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(DB_PATH))
        self.db.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self):
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT,
                created_at REAL,
                updated_at REAL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                skill_used TEXT,
                timestamp REAL NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            );
            CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, timestamp);
        """)

    def create_conversation(self, title: str = "") -> str:
        cid = str(uuid.uuid4())
        now = time.time()
        self.db.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?,?,?,?)",
            (cid, title, now, now),
        )
        self.db.commit()
        return cid

    def add_message(self, conversation_id: str, role: str, content: str, skill_used: str | None = None):
        now = time.time()
        self.db.execute(
            "INSERT INTO messages (conversation_id, role, content, skill_used, timestamp) VALUES (?,?,?,?,?)",
            (conversation_id, role, content, skill_used, now),
        )
        self.db.execute(
            "UPDATE conversations SET updated_at=?, title=COALESCE(NULLIF(title,''), ?) WHERE id=?",
            (now, content[:50], conversation_id),
        )
        self.db.commit()

    def get_history(self, conversation_id: str, limit: int = 20) -> list[dict]:
        """Get recent messages as [{role, content}] for LLM context."""
        rows = self.db.execute(
            "SELECT role, content FROM messages WHERE conversation_id=? ORDER BY timestamp DESC LIMIT ?",
            (conversation_id, limit),
        ).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]

    def list_conversations(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute(
            "SELECT id, title, updated_at FROM conversations ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [{"id": r[0], "title": r[1], "updated_at": r[2]} for r in rows]

    def find_recent_conversation(self, seconds: int = 60) -> str | None:
        """Find a conversation updated within the last N seconds (for follow-up questions)."""
        cutoff = time.time() - seconds
        row = self.db.execute(
            "SELECT id FROM conversations WHERE updated_at > ? ORDER BY updated_at DESC LIMIT 1",
            (cutoff,),
        ).fetchone()
        return row[0] if row else None

    def delete_conversation(self, conversation_id: str):
        self.db.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
        self.db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
        self.db.commit()
