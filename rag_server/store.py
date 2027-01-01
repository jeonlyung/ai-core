"""솔루션이 받은 문서 원문 저장소 (SQLite 파일 하나, PVC 에 둔다).

본문은 ai-core 와 같은 방식(AICORE_DATA_KEY, AES-256-GCM)으로 암호화한다.
source: 문서를 보낸 시스템 이름. /v1/sync 는 그 시스템 문서만 통째로 바꾼다 (다른 시스템 문서는 그대로).
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from app import crypto
from app.config import settings

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


def conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        path = Path(settings.rag_db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(path, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("""CREATE TABLE IF NOT EXISTS docs (
            doc_id TEXT PRIMARY KEY, source TEXT NOT NULL, kb TEXT NOT NULL, title TEXT NOT NULL,
            content TEXT NOT NULL, updated_at TEXT NOT NULL)""")
        _conn.commit()
    return _conn


def reset() -> None:
    """테스트: 설정(rag_db_path)을 바꾼 뒤 다시 연다."""
    global _conn
    if _conn is not None:
        _conn.close()
    _conn = None


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def docs(with_content: bool = False) -> list[dict[str, Any]]:
    cols = "doc_id, source, kb, title, updated_at" + (", content" if with_content else "")
    with _lock:
        rows = [dict(r) for r in conn().execute(f"SELECT {cols} FROM docs ORDER BY kb, doc_id")]
    if with_content:
        for r in rows:
            r["content"] = crypto.dec(r["content"])
    return rows


def put(doc_id: str, source: str, kb: str, title: str, content: str) -> None:
    with _lock:
        conn().execute(
            """INSERT INTO docs (doc_id, source, kb, title, content, updated_at) VALUES (?,?,?,?,?,?)
               ON CONFLICT(doc_id) DO UPDATE SET source=excluded.source, kb=excluded.kb, title=excluded.title,
                 content=excluded.content, updated_at=excluded.updated_at""",
            (doc_id, source, kb, title, crypto.enc(content), _now()))
        conn().commit()


def delete(doc_id: str) -> bool:
    with _lock:
        n = conn().execute("DELETE FROM docs WHERE doc_id = ?", (doc_id,)).rowcount
        conn().commit()
    return n > 0


def replace_source(source: str, items: list[dict[str, str]]) -> dict[str, int]:
    """source 의 문서를 items 로 통째로 바꾼다. 한 트랜잭션이라 중간에 실패하면 아무것도 안 바뀐다."""
    t = _now()
    with _lock:
        c = conn()
        try:
            removed = c.execute("DELETE FROM docs WHERE source = ?", (source,)).rowcount
            c.executemany(
                """INSERT INTO docs (doc_id, source, kb, title, content, updated_at) VALUES (?,?,?,?,?,?)
                   ON CONFLICT(doc_id) DO UPDATE SET source=excluded.source, kb=excluded.kb, title=excluded.title,
                     content=excluded.content, updated_at=excluded.updated_at""",
                [(d["doc_id"], source, d["kb"], d["title"], crypto.enc(d["content"]), t) for d in items])
            c.commit()
        except Exception:
            c.rollback()
            raise
    return {"removed": removed, "saved": len(items)}
