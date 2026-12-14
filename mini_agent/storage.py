from __future__ import annotations

import json
import sqlite3
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any

from .model import Message, encode_json

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'completed', 'failed', 'interrupted'))
);
CREATE INDEX IF NOT EXISTS turns_by_session ON turns(session_id, id);
CREATE INDEX IF NOT EXISTS running_by_session ON turns(session_id, id) WHERE status='running';

CREATE TABLE IF NOT EXISTS session_memory (
    session_id INTEGER PRIMARY KEY REFERENCES sessions(id),
    summary TEXT NOT NULL,
    last_compacted_turn_id INTEGER NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    turn_id INTEGER NOT NULL REFERENCES turns(id),
    payload TEXT NOT NULL,
    reasoning_summary TEXT
);
CREATE INDEX IF NOT EXISTS messages_by_turn ON messages(turn_id, id);

CREATE TABLE IF NOT EXISTS todos (
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    id INTEGER NOT NULL,
    title TEXT NOT NULL,
    completed INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1)),
    PRIMARY KEY (session_id, id)
);
CREATE TABLE IF NOT EXISTS tool_trace (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id),
    step INTEGER NOT NULL,
    call_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'error')),
    duration_ms INTEGER NOT NULL,
    error TEXT
);
"""


class Store:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(path, timeout=5)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.execute("PRAGMA foreign_keys = ON")
            self.db.executescript(SCHEMA)
        except sqlite3.Error:
            self.db.close()
            raise

    def close(self) -> None:
        self.db.close()

    def create_session(self, name: str) -> int:
        with self.db:
            return self.db.execute("INSERT INTO sessions(name) VALUES (?)", (name,)).lastrowid

    def sessions(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT id, name FROM sessions ORDER BY id").fetchall()

    def session(self, session_id: int) -> sqlite3.Row | None:
        return self.db.execute("SELECT id, name FROM sessions WHERE id = ?", (session_id,)).fetchone()

    def start_turn(self, session_id: int, message: Message) -> int:
        with self.db:
            turn_id = self.db.execute(
                "INSERT INTO turns(session_id) VALUES (?)", (session_id,)
            ).lastrowid
            self._insert_message(turn_id, message)
        return turn_id

    def history(self, session_id: int, before_turn: int) -> list[list[Message]]:
        rows = self.db.execute(
            """
            SELECT turns.id AS turn_id, messages.payload
            FROM turns JOIN messages ON messages.turn_id = turns.id
            WHERE turns.session_id = ? AND turns.id < ?
              AND turns.status IN ('completed', 'failed')
            ORDER BY turns.id, messages.id
            """,
            (session_id, before_turn),
        )
        return [
            [json.loads(row["payload"]) for row in group]
            for _, group in groupby(rows, key=itemgetter("turn_id"))
        ]

    def memory(self, session_id: int) -> tuple[int, dict]:
        row = self.db.execute(
            "SELECT last_compacted_turn_id, summary FROM session_memory WHERE session_id=?",
            (session_id,),
        ).fetchone()
        return (row[0], json.loads(row[1])) if row else (0, {})

    def save_memory(self, session_id: int, previous: int, through: int, summary: dict) -> bool:
        # A concurrent writer may have advanced the checkpoint during summarization.
        with self.db:
            result = self.db.execute(
                """INSERT INTO session_memory(session_id, summary, last_compacted_turn_id)
                   VALUES (?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET summary=excluded.summary,
                       last_compacted_turn_id=excluded.last_compacted_turn_id,
                       updated_at=CURRENT_TIMESTAMP
                   WHERE session_memory.last_compacted_turn_id=?""",
                (session_id, encode_json(summary), through, previous),
            )
            return result.rowcount == 1

    def compact_through(self, session_id: int, before: int, keep: int) -> int:
        row = self.db.execute(
            """SELECT id FROM turns WHERE session_id=? AND id<? AND status!='running'
               ORDER BY id DESC LIMIT 1 OFFSET ?""", (session_id, before, keep)
        ).fetchone()
        if not row:
            return 0
        running = self.db.execute(
            """SELECT MIN(id) FROM turns WHERE session_id=? AND status='running' AND id<=?""",
            (session_id, row[0]),
        ).fetchone()[0]
        return running - 1 if running else row[0]

    def load_turns(self, session_id: int, after: int, through: int, limit: int,
                   *, newest: bool = False) -> list[tuple[int, str, list[Message]]]:
        order = "DESC" if newest else "ASC"
        rows = self.db.execute(
            f"""WITH selected AS (
                    SELECT id, status FROM turns
                    WHERE session_id=? AND id>? AND id<=? AND status!='running'
                    ORDER BY id {order} LIMIT ?
                )
                SELECT s.id, s.status, m.payload FROM selected s
                JOIN messages m ON m.turn_id=s.id ORDER BY s.id, m.id""",
            (session_id, after, through, limit),
        )
        return [
            (key[0], key[1], [json.loads(row["payload"]) for row in group])
            for key, group in groupby(rows, key=itemgetter("id", "status"))
        ]

    def save_assistant(
        self, turn_id: int, message: Message, reasoning_summary: str | None,
        *, status: str | None = None,
    ) -> None:
        with self.db:
            self._insert_message(turn_id, message, reasoning_summary)
            if status is not None:
                self.db.execute("UPDATE turns SET status = ? WHERE id = ?", (status, turn_id))

    def interrupt_turn(self, turn_id: int) -> None:
        with self.db:
            self.db.execute("UPDATE turns SET status = 'interrupted' WHERE id = ?", (turn_id,))

    def _insert_message(
        self, turn_id: int, message: Message, reasoning_summary: str | None = None
    ) -> int:
        return self.db.execute(
            "INSERT INTO messages(turn_id, payload, reasoning_summary) VALUES (?, ?, ?)",
            (turn_id, encode_json(message), reasoning_summary),
        ).lastrowid

    def record_tool(
        self, turn_id: int, step: int, tool: str, message: Message, duration_ms: int,
        error: str | None = None,
    ) -> None:
        # The runtime commits this message and any tool writes together.
        message_id = self._insert_message(turn_id, message)
        self.db.execute(
            """
            INSERT INTO tool_trace(message_id, step, call_id, tool, status, duration_ms, error)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (message_id, step, message["tool_call_id"], tool,
             "error" if error else "ok", duration_ms, error),
        )

    def add_todo(self, session_id: int, title: str) -> dict[str, Any]:
        row = self.db.execute(
            """
            INSERT INTO todos(session_id, id, title)
            SELECT ?, COALESCE(MAX(id), 0) + 1, ? FROM todos WHERE session_id = ?
            RETURNING id, title, completed
            """,
            (session_id, title, session_id),
        ).fetchone()
        return self._todo(row)

    def list_todos(self, session_id: int, after_id: int) -> list[dict[str, Any]]:
        rows = self.db.execute(
            """
            SELECT id, title, completed FROM todos WHERE session_id = ? AND id > ?
            ORDER BY id LIMIT 11
            """,
            (session_id, after_id),
        )
        return [self._todo(row) for row in rows]

    def complete_todo(self, session_id: int, todo_id: int) -> dict[str, Any] | None:
        row = self.db.execute(
            """
            UPDATE todos SET completed = 1 WHERE session_id = ? AND id = ?
            RETURNING id, title, completed
            """,
            (session_id, todo_id),
        ).fetchone()
        return self._todo(row) if row else None

    @staticmethod
    def _todo(row: sqlite3.Row) -> dict[str, Any]:
        return {"id": row["id"], "title": row["title"], "completed": bool(row["completed"])}
