"""会话持久化：SQLite 单文件，进程重启或多副本共享同一文件时都能读回。

表结构：
  turns(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, question TEXT, answer TEXT, tools TEXT, created_at REAL)
每次读取按 id 取该会话最近 max_turns 条；保存时用事务整体替换该会话的轮次。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .agent.memory import SessionMemory


class SqliteSessionStore:
    def __init__(self, path: str | Path, *, max_turns: int = 8) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_turns = max_turns
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS turns ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id TEXT NOT NULL, "
                "question TEXT NOT NULL, "
                "answer TEXT NOT NULL, "
                "tools TEXT NOT NULL, "
                "created_at REAL NOT NULL)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, id)")
            conn.commit()
        finally:
            conn.close()

    def get(self, session_id: str) -> SessionMemory:
        mem = SessionMemory(max_turns=self.max_turns)
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT question, answer, tools FROM turns WHERE session_id=? ORDER BY id DESC LIMIT ?",
                    (session_id, self.max_turns),
                ).fetchall()
            finally:
                conn.close()
        for question, answer, raw_tools in reversed(rows):
            try:
                tools = json.loads(raw_tools)
            except json.JSONDecodeError:
                tools = []
            mem.add(question, answer, tools if isinstance(tools, list) else [])
        return mem

    def save(self, session_id: str, memory: SessionMemory) -> None:
        turns = list(memory.turns)[-self.max_turns :]
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM turns WHERE session_id=?", (session_id,))
                conn.executemany(
                    "INSERT INTO turns(session_id, question, answer, tools, created_at) VALUES(?,?,?,?,?)",
                    [
                        (session_id, t.question, t.answer, json.dumps(list(t.tools), ensure_ascii=False), now)
                        for t in turns
                    ],
                )
                conn.commit()
            finally:
                conn.close()

    def count(self, session_id: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT COUNT(*) FROM turns WHERE session_id=?", (session_id,)).fetchone()
            finally:
                conn.close()
        return int(row[0]) if row else 0

    def clear(self, session_id: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM turns WHERE session_id=?", (session_id,))
                conn.commit()
            finally:
                conn.close()
