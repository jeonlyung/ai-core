"""SQLite 하나로 AI 사용 이력 · 대화 메모리 · 피드백을 보관한다.

운영에서는 이력 테이블을 별도 스키마(또는 별도 DB)로 빼고 보존기간 정책을 건다.
여기 쌓이는 question/answer 에는 마스킹된 값이 들어간다 - 원문 개인정보는 저장하지 않는다.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any

from .config import settings

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
  request_id TEXT PRIMARY KEY, ts TEXT, user_id TEXT, user_role TEXT,
  session_id TEXT, workflow TEXT, question TEXT, answer TEXT,
  kbs TEXT, citations TEXT, masked TEXT, steps TEXT,
  prompt_versions TEXT, model TEXT, degraded INTEGER,
  prompt_tokens INTEGER DEFAULT 0, completion_tokens INTEGER DEFAULT 0,
  llm_calls INTEGER DEFAULT 0, latency_ms REAL
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts DESC);

CREATE TABLE IF NOT EXISTS memory (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, user_id TEXT,
  ts TEXT, role TEXT, content TEXT
);
CREATE INDEX IF NOT EXISTS idx_memory_session ON memory(session_id, id DESC);

CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT, ts TEXT,
  user_id TEXT, score INTEGER, comment TEXT
);
"""


def conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        settings.ensure_dirs()
        _conn = sqlite3.connect(settings.db_path, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.executescript(SCHEMA)
        _conn.commit()
    return _conn


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def query(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    with _lock:
        return [dict(r) for r in conn().execute(sql, params).fetchall()]


def execute(sql: str, params: tuple = ()) -> None:
    with _lock:
        conn().execute(sql, params)
        conn().commit()


def _j(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, default=str)


# --------------------------------------------------------------------------
# AI 사용 이력
# --------------------------------------------------------------------------


def write_audit(row: dict[str, Any]) -> None:
    execute(
        """INSERT OR REPLACE INTO audit_log
        (request_id, ts, user_id, user_role, session_id, workflow, question, answer,
         kbs, citations, masked, steps, prompt_versions, model, degraded,
         prompt_tokens, completion_tokens, llm_calls, latency_ms)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            row["request_id"], now(), row["user_id"], row["user_role"], row["session_id"],
            row["workflow"], row["question"], row["answer"],
            _j(row["kbs"]), _j(row["citations"]), _j(row["masked"]), _j(row["steps"]),
            _j(row["prompt_versions"]), row["model"], int(row["degraded"]),
            row["prompt_tokens"], row["completion_tokens"], row["llm_calls"], row["latency_ms"],
        ),
    )


def recent_logs(limit: int = 50) -> list[dict[str, Any]]:
    rows = query("SELECT * FROM audit_log ORDER BY ts DESC LIMIT ?", (limit,))
    for r in rows:
        for k in ("kbs", "citations", "masked", "steps", "prompt_versions"):
            try:
                r[k] = json.loads(r[k] or "[]")
            except Exception:  # noqa: BLE001
                r[k] = []
    return rows


def stats() -> dict[str, Any]:
    by_wf = query(
        "SELECT workflow, COUNT(*) c, AVG(latency_ms) avg_ms, MAX(latency_ms) max_ms, "
        "SUM(degraded) degraded, SUM(prompt_tokens+completion_tokens) tokens "
        "FROM audit_log GROUP BY workflow ORDER BY c DESC"
    )
    total = query("SELECT COUNT(*) c, AVG(latency_ms) avg_ms, SUM(degraded) deg FROM audit_log")[0]
    return {"total": total["c"] or 0, "avg_ms": total["avg_ms"] or 0,
            "degraded": total["deg"] or 0, "by_workflow": by_wf, "feedback": feedback_summary()}


# --------------------------------------------------------------------------
# 대화 메모리 - 제품에 없으면 게이트웨이가 들고 있는다
# --------------------------------------------------------------------------


def add_memory(session_id: str, user_id: str, role: str, content: str) -> None:
    execute(
        "INSERT INTO memory (session_id, user_id, ts, role, content) VALUES (?,?,?,?,?)",
        (session_id, user_id, now(), role, content),
    )


def get_memory(session_id: str, turns: int) -> list[dict[str, str]]:
    rows = query(
        "SELECT role, content FROM memory WHERE session_id=? ORDER BY id DESC LIMIT ?",
        (session_id, turns * 2),
    )
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def clear_memory(session_id: str) -> None:
    execute("DELETE FROM memory WHERE session_id=?", (session_id,))


def add_feedback(request_id: str, user_id: str, score: int, comment: str) -> None:
    execute(
        "INSERT INTO feedback (request_id, ts, user_id, score, comment) VALUES (?,?,?,?,?)",
        (request_id, now(), user_id, score, comment),
    )


def feedback_summary() -> dict[str, int]:
    rows = query("SELECT score, COUNT(*) c FROM feedback GROUP BY score")
    return {str(r["score"]): r["c"] for r in rows}
