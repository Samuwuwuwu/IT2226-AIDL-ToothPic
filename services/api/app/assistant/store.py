import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ..agent.runtime import Answer
from ..dental.reports import Report

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, updated_at TEXT NOT NULL, report TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    status TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
    configuration TEXT NOT NULL, metrics TEXT, error TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_run ON runs(session_id) WHERE status = 'running';
CREATE INDEX IF NOT EXISTS runs_session ON runs(session_id);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    type TEXT NOT NULL, timestamp TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_run ON run_events(run_id, id);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def decode(row: sqlite3.Row, *fields: str) -> dict:
    result = dict(row)
    for field in fields:
        result[field] = json.loads(result[field]) if result[field] is not None else None
    return result


class NotFound(LookupError):
    pass


class SessionBusy(RuntimeError):
    pass


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            interrupted = {"code": "server_restart", "message": "The server restarted during the run."}
            timestamp = now()
            db.execute("""INSERT INTO run_events(run_id, type, timestamp, payload)
                       SELECT id, 'run.failed', ?, ? FROM runs WHERE status = 'running'""",
                       (timestamp, json.dumps(interrupted)))
            db.execute("UPDATE runs SET status='failed', finished_at=?, error=? WHERE status='running'",
                       (timestamp, json.dumps(interrupted)))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=2)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def create_session(self) -> dict:
        session = {"id": uuid4().hex, "title": "New conversation", "updated_at": now()}
        with self.connect() as db:
            db.execute("INSERT INTO sessions(id, title, updated_at) VALUES (:id,:title,:updated_at)", session)
        return session

    def list_sessions(self) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT id, title, updated_at FROM sessions ORDER BY updated_at DESC, rowid DESC")]

    def session(self, session_id: str) -> dict:
        with self.connect() as db:
            row = self._session(db, session_id)
            messages = db.execute("SELECT * FROM messages WHERE session_id=? ORDER BY id",
                                  (session_id,))
            run = db.execute("SELECT id FROM runs WHERE session_id=? ORDER BY rowid DESC LIMIT 1",
                             (session_id,)).fetchone()
            return {**decode(row, "report"), "messages": [decode(m, "sources") for m in messages],
                    "latest_run_id": run["id"] if run else None}

    def delete_session(self, session_id: str) -> None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._session(db, session_id, available=True)
            db.execute("DELETE FROM sessions WHERE id=?", (session_id,))

    def set_report(self, session_id: str, report: Report | None) -> None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._session(db, session_id, available=True)
            db.execute("UPDATE sessions SET report=?, updated_at=? WHERE id=?",
                       (report.model_dump_json() if report else None, now(), session_id))

    def begin_run(self, session_id: str, text: str, configuration: dict,
                  history_limit: int) -> tuple[str, list[dict], Report | None]:
        run_id, timestamp = uuid4().hex, now()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._session(db, session_id, available=True)
            report = Report.model_validate_json(row["report"]) if row["report"] else None
            report_id = report.id if report else None
            # Only completed turns are replayed to the model. Failed requests remain in the UI.
            previous = db.execute("""
                SELECT role, content FROM messages JOIN runs ON runs.id=messages.run_id
                WHERE messages.session_id=? AND runs.status='completed'
                AND (json_extract(runs.configuration, '$.report_id') IS NULL
                     OR json_extract(runs.configuration, '$.report_id') = ?)
                ORDER BY messages.id DESC LIMIT ?""", (session_id, report_id, history_limit)).fetchall()
            db.execute("INSERT INTO runs(id, session_id, status, started_at, configuration) "
                       "VALUES (?, ?, 'running', ?, ?)",
                       (run_id, session_id, timestamp, json.dumps({**configuration, "report_id": report_id})))
            db.execute("INSERT INTO messages(session_id, run_id, role, content) VALUES (?,?,'user',?)",
                       (session_id, run_id, text))
            title = row["title"] if previous or row["title"] != "New conversation" else " ".join(text.split())
            db.execute("UPDATE sessions SET title=?, updated_at=? WHERE id=?",
                       (title[:64], timestamp, session_id))
        return run_id, [dict(m) for m in reversed(previous)] + [{"role": "user", "content": text}], report

    def record(self, event: dict) -> None:
        with self.connect() as db:
            self._record(db, event)

    def finish_run(self, session_id: str, status: str, event: dict, metrics: dict,
                   error: dict | None, answer: Answer | None) -> dict | None:
        run_id = event["run_id"]
        with self.connect() as db:
            db.execute("UPDATE runs SET status=?, finished_at=?, metrics=?, error=? WHERE id=?",
                       (status, event["timestamp"], json.dumps(metrics),
                        json.dumps(error) if error else None, run_id))
            self._record(db, event)
            db.execute("UPDATE sessions SET updated_at=? WHERE id=?", (event["timestamp"], session_id))
            if answer:
                message = db.execute("""INSERT INTO messages(session_id, run_id, role, content, sources)
                    VALUES (?,?,'assistant',?,?) RETURNING *""", (
                    session_id, run_id, answer.text, json.dumps([s.model_dump(mode="json")
                                                               for s in answer.sources]),
                )).fetchone()
                return decode(message, "sources")
        return None

    def run(self, run_id: str) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise NotFound("Run not found.")
            events = db.execute("SELECT run_id, type, timestamp, payload FROM run_events "
                                "WHERE run_id=? ORDER BY id", (run_id,))
            return {**decode(row, "configuration", "metrics", "error"),
                    "events": [decode(event, "payload") for event in events]}

    @staticmethod
    def _session(db: sqlite3.Connection, session_id: str, available: bool = False) -> sqlite3.Row:
        row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise NotFound("Conversation not found.")
        if available and db.execute("SELECT 1 FROM runs WHERE session_id=? AND status='running'",
                                    (session_id,)).fetchone():
            raise SessionBusy("Wait for the current response or stop it first.")
        return row

    @staticmethod
    def _record(db: sqlite3.Connection, event: dict) -> None:
        db.execute("INSERT INTO run_events(run_id,type,timestamp,payload) VALUES (?,?,?,?)",
                   (event["run_id"], event["type"], event["timestamp"], json.dumps(event["payload"])))
