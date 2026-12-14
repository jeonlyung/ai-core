"""SQLite 하나로 AI 사용 이력 · 대화 메모리 · 피드백 · 관리자 변경 · 규칙/ML 기록을 보관한다.

· question/answer 에는 마스킹된 값이 들어간다 - 원문 개인정보는 저장하지 않는다.
· AICORE_DATA_KEY 가 있으면 사람이 쓴 글(질문·답변·메모리·의견·ML 입력값)은 암호화해 저장한다 (crypto.py).
· 보관 기간이 지난 이력은 purge() 가 지운다 (기동 시 + 하루 한 번).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

from . import crypto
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
CREATE INDEX IF NOT EXISTS idx_feedback_req ON feedback(request_id);

-- 관리자가 화면에서 만든 프롬프트 버전 (이미지 안의 YAML 은 기본값, 여기는 덧붙인 버전)
CREATE TABLE IF NOT EXISTS prompt_version (
  name TEXT, version TEXT, system TEXT, user TEXT, note TEXT,
  created_by TEXT, created_at TEXT, PRIMARY KEY (name, version)
);

-- 운영 중 바꾼 설정 (prompt.active.<이름>, model.<용도>). 재시작해도 유지된다
CREATE TABLE IF NOT EXISTS setting_override (
  key TEXT PRIMARY KEY, value TEXT, changed_by TEXT, changed_at TEXT
);

-- 관리자 변경 이력 (누가 언제 무엇을 바꿨나)
CREATE TABLE IF NOT EXISTS change_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, user_id TEXT,
  kind TEXT, target TEXT, action TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_change_ts ON change_log(id DESC);

-- 품질 평가(골든 질문셋) 실행 기록
CREATE TABLE IF NOT EXISTS eval_run (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, user_id TEXT, eval_set TEXT,
  overrides TEXT, llm_mode TEXT, cases INTEGER, passed INTEGER,
  checks INTEGER, checks_ok INTEGER, avg_ms REAL, results TEXT
);

CREATE INDEX IF NOT EXISTS idx_audit_user_ts ON audit_log(user_id, ts);

-- 업무 규칙: 관리자가 만들거나 고친 규칙 (배포 YAML 은 기본값, 같은 id 면 여기 것이 우선)
CREATE TABLE IF NOT EXISTS rule_def (
  id TEXT PRIMARY KEY, body TEXT, deleted INTEGER DEFAULT 0,
  version INTEGER DEFAULT 1, changed_by TEXT, changed_at TEXT
);

-- 규칙이 걸린 기록 (차단·경고·가림·덧붙임·판단)
CREATE TABLE IF NOT EXISTS rule_hit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, request_id TEXT, user_id TEXT,
  workflow TEXT, rule_id TEXT, kind TEXT, stage TEXT, action TEXT
);
CREATE INDEX IF NOT EXISTS idx_rule_hit_ts ON rule_hit(ts);

-- ML 모델 버전 (관리자가 등록한 것. 기본 모델은 배포 YAML)
CREATE TABLE IF NOT EXISTS ml_model (
  name TEXT PRIMARY KEY, body TEXT, created_by TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS ml_version (
  name TEXT, version TEXT, body TEXT, created_by TEXT, created_at TEXT,
  PRIMARY KEY (name, version)
);

-- 예측 호출 이력 (+ 나중에 들어온 실제값으로 정확도 추적)
CREATE TABLE IF NOT EXISTS ml_prediction (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, user_id TEXT, request_id TEXT,
  model TEXT, version TEXT, features TEXT, output TEXT, prediction REAL,
  ok INTEGER, error TEXT, ms REAL, actual REAL, actual_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_ml_pred ON ml_prediction(model, id DESC);

-- 중고장터 실제 결과 (학습 데이터). 업무 시스템이 글 등록·수정·판매완료·삭제 때 알려 준다
CREATE TABLE IF NOT EXISTS listing_sample (
  item_id TEXT PRIMARY KEY, request_id TEXT, category TEXT, title TEXT,
  price INTEGER, sold INTEGER DEFAULT 0, sold_price INTEGER, deleted INTEGER DEFAULT 0,
  source TEXT, created_at TEXT, updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_listing_req ON listing_sample(request_id);
"""

# 이미 만들어진 DB 에 나중에 추가된 컬럼 (CREATE TABLE IF NOT EXISTS 로는 안 붙는다)
_ADD_COLUMNS = {
    "ml_prediction": {"label": "TEXT", "actual_label": "TEXT"},
}


def conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        settings.ensure_dirs()
        _conn = sqlite3.connect(settings.db_path, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.executescript(SCHEMA)
        for table, cols in _ADD_COLUMNS.items():
            have = {r["name"] for r in _conn.execute(f"PRAGMA table_info({table})")}
            for col, typ in cols.items():
                if col not in have:
                    _conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
        _conn.commit()
    return _conn


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def ago(**delta: float) -> str:
    """지금부터 delta 만큼 전 시각 (now() 와 같은 형식이라 문자열 비교가 된다)."""
    return (datetime.now(timezone.utc).astimezone() - timedelta(**delta)).isoformat(timespec="seconds")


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
            row["workflow"], crypto.enc(row["question"]), crypto.enc(row["answer"]),
            _j(row["kbs"]), _j(row["citations"]), _j(row["masked"]), _j(row["steps"]),
            _j(row["prompt_versions"]), row["model"], int(row["degraded"]),
            row["prompt_tokens"], row["completion_tokens"], row["llm_calls"], row["latency_ms"],
        ),
    )


def recent_logs(limit: int = 50) -> list[dict[str, Any]]:
    return [_decode(r) for r in query("SELECT * FROM audit_log ORDER BY ts DESC LIMIT ?", (limit,))]


def tokens_today(user_id: str) -> int:
    day = now()[:10]
    r = query("SELECT SUM(prompt_tokens + completion_tokens) t FROM audit_log WHERE user_id = ? AND ts >= ?",
              (user_id, day))
    return int(r[0]["t"] or 0)


def window_stats(minutes: int) -> dict[str, Any]:
    """최근 N분 지표 (알림 판단용)."""
    since_iso = ago(minutes=minutes)
    rows = query("SELECT latency_ms, degraded, request_id FROM audit_log WHERE ts >= ?", (since_iso,))
    lat = sorted(r["latency_ms"] or 0 for r in rows)
    fb = query("SELECT score, COUNT(*) c FROM feedback WHERE ts >= ? GROUP BY score", (since_iso,))
    fbd = {r["score"]: r["c"] for r in fb}
    ml = query("SELECT COUNT(*) c, SUM(1 - ok) err FROM ml_prediction WHERE ts >= ?", (since_iso,))[0]
    blocks = query("SELECT COUNT(*) c FROM rule_hit WHERE ts >= ? AND action = 'block'", (since_iso,))[0]["c"]
    return {
        "requests": len(rows),
        "degraded": sum(int(r["degraded"] or 0) for r in rows),
        "p95_ms": lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else 0.0,
        "up": fbd.get(1, 0), "down": fbd.get(-1, 0),
        "ml_calls": ml["c"] or 0, "ml_errors": ml["err"] or 0, "rule_blocks": blocks,
    }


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
        (session_id, user_id, now(), role, crypto.enc(content)),
    )


def get_memory(session_id: str, turns: int) -> list[dict[str, str]]:
    rows = query(
        "SELECT role, content FROM memory WHERE session_id=? ORDER BY id DESC LIMIT ?",
        (session_id, turns * 2),
    )
    return [{"role": r["role"], "content": crypto.dec(r["content"]) or ""} for r in reversed(rows)]


def clear_memory(session_id: str) -> None:
    execute("DELETE FROM memory WHERE session_id=?", (session_id,))


def add_feedback(request_id: str, user_id: str, score: int, comment: str) -> None:
    execute(
        "INSERT INTO feedback (request_id, ts, user_id, score, comment) VALUES (?,?,?,?,?)",
        (request_id, now(), user_id, score, crypto.enc(comment)),
    )


def feedback_summary() -> dict[str, int]:
    rows = query("SELECT score, COUNT(*) c FROM feedback GROUP BY score")
    return {str(r["score"]): r["c"] for r in rows}


# --------------------------------------------------------------------------
# 사용 이력 검색 · 품질 · 학습 데이터
# --------------------------------------------------------------------------

_JSON_COLS = ("kbs", "citations", "masked", "steps", "prompt_versions")


def _decode(r: dict[str, Any]) -> dict[str, Any]:
    for k in _JSON_COLS:
        if k in r:
            try:
                r[k] = json.loads(r[k] or "[]")
            except Exception:  # noqa: BLE001
                r[k] = []
    for k in ("question", "answer"):
        if k in r:
            r[k] = crypto.dec(r[k])
    return r


def _log_where(f: dict[str, Any]) -> tuple[str, list[Any]]:
    """검색 조건 → WHERE 절. 값은 모두 바인딩(?)으로 넘긴다."""
    where, args = ["1=1"], []
    if f.get("user"):
        where.append("a.user_id = ?"); args.append(f["user"])
    if f.get("workflow"):
        where.append("a.workflow = ?"); args.append(f["workflow"])
    if f.get("since"):
        where.append("a.ts >= ?"); args.append(f["since"])
    if f.get("until"):
        where.append("a.ts < ?"); args.append(f["until"])
    if f.get("degraded"):
        where.append("a.degraded = 1")
    if f.get("q") and not crypto.enabled():   # 암호화 중이면 DB 가 글을 못 읽으므로 search_logs 가 풀어서 찾는다
        where.append("(a.question LIKE ? OR a.answer LIKE ?)")
        like = "%" + str(f["q"]).replace("%", "").replace("_", "") + "%"
        args += [like, like]
    if f.get("prompt"):
        where.append("a.prompt_versions LIKE ?"); args.append(f'%"{f["prompt"]}"%')
    if f.get("score") is not None:
        where.append("EXISTS (SELECT 1 FROM feedback x WHERE x.request_id = a.request_id AND x.score = ?)")
        args.append(int(f["score"]))
    return " AND ".join(where), args


_ENCRYPTED_SCAN_LIMIT = 20_000  # 암호화 상태에서 검색어로 찾을 때 최근 몇 건까지 풀어 볼지


def search_logs(f: dict[str, Any], limit: int = 50, offset: int = 0) -> dict[str, Any]:
    where, args = _log_where(f)
    select = """SELECT a.*, (SELECT MIN(score) FROM feedback x WHERE x.request_id = a.request_id) AS feedback
                FROM audit_log a WHERE {where} ORDER BY a.ts DESC"""
    if f.get("q") and crypto.enabled():
        q = str(f["q"])
        cand = query(f"SELECT a.request_id, a.question, a.answer FROM audit_log a WHERE {where} "
                     "ORDER BY a.ts DESC LIMIT ?", tuple(args + [_ENCRYPTED_SCAN_LIMIT]))
        ids = [c["request_id"] for c in cand
               if q in (crypto.dec(c["question"]) or "") or q in (crypto.dec(c["answer"]) or "")]
        page = ids[offset: offset + limit]
        if not page:
            return {"total": len(ids), "rows": []}
        marks = ",".join("?" * len(page))
        rows = query(select.format(where=f"a.request_id IN ({marks})"), tuple(page))
        return {"total": len(ids), "rows": [_decode(r) for r in rows]}

    total = query(f"SELECT COUNT(*) c FROM audit_log a WHERE {where}", tuple(args))[0]["c"]
    rows = query(select.format(where=where) + " LIMIT ? OFFSET ?", tuple(args + [limit, offset]))
    return {"total": total, "rows": [_decode(r) for r in rows]}


def log_detail(request_id: str) -> dict[str, Any] | None:
    rows = query("SELECT * FROM audit_log WHERE request_id = ?", (request_id,))
    if not rows:
        return None
    r = _decode(rows[0])
    r["feedback"] = query(
        "SELECT ts, user_id, score, comment FROM feedback WHERE request_id = ? ORDER BY id", (request_id,))
    for fb in r["feedback"]:
        fb["comment"] = crypto.dec(fb["comment"])
    r["rule_hits"] = query("SELECT rule_id, kind, stage, action FROM rule_hit WHERE request_id = ? ORDER BY id",
                           (request_id,))
    return r


def quality(since: str | None = None) -> dict[str, Any]:
    """프롬프트 버전·모델별 품질 지표: 건수, 지연, 폴백 비율, 👍/👎."""
    cond, args = ("WHERE a.ts >= ?", (since,)) if since else ("", ())
    base = f"""SELECT a.request_id, a.prompt_versions, a.model, a.latency_ms, a.degraded,
                      (SELECT MIN(score) FROM feedback x WHERE x.request_id = a.request_id) AS fb
               FROM audit_log a {cond}"""
    rows = query(base, args)
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        try:
            pvs = json.loads(r["prompt_versions"] or "[]") or ["(프롬프트 없음)"]
        except Exception:  # noqa: BLE001
            pvs = ["(프롬프트 없음)"]
        for pv in pvs:
            g = groups.setdefault((pv, r["model"] or "-"), {
                "prompt": pv, "model": r["model"] or "-", "count": 0, "latency_sum": 0.0,
                "degraded": 0, "up": 0, "down": 0})
            g["count"] += 1
            g["latency_sum"] += r["latency_ms"] or 0
            g["degraded"] += int(r["degraded"] or 0)
            if r["fb"] == 1:
                g["up"] += 1
            elif r["fb"] == -1:
                g["down"] += 1
    out = []
    for g in groups.values():
        rated = g["up"] + g["down"]
        out.append({
            "prompt": g["prompt"], "model": g["model"], "count": g["count"],
            "avg_ms": round(g["latency_sum"] / g["count"], 1),
            "degraded_rate": round(g["degraded"] / g["count"], 3),
            "up": g["up"], "down": g["down"],
            "satisfaction": round(g["up"] / rated, 3) if rated else None,
        })
    out.sort(key=lambda x: (-x["count"], x["prompt"]))
    return {"groups": out, "feedback": feedback_summary()}


def finetune_rows(min_score: int = 1, workflow: str | None = None, limit: int = 5000) -> list[dict[str, Any]]:
    """파인튜닝 학습 데이터 후보: 좋은 평가를 받은 질문·답변 (이미 마스킹된 값)."""
    where, args = "", [min_score, limit]
    if workflow:
        where, args = "WHERE a.workflow = ?", [workflow, min_score, limit]
    # 한 응답에 평가가 여러 개면 가장 나쁜 점수 기준 (한 명이라도 👎 면 제외)
    rows = query(
        f"""SELECT a.request_id, a.ts, a.workflow, a.question, a.answer, a.prompt_versions, a.model,
                   MIN(f.score) AS score
            FROM audit_log a JOIN feedback f ON f.request_id = a.request_id
            {where}
            GROUP BY a.request_id HAVING MIN(f.score) >= ?
            ORDER BY a.ts DESC LIMIT ?""",
        tuple(args),
    )
    for r in rows:
        r["question"], r["answer"] = crypto.dec(r["question"]), crypto.dec(r["answer"])
    return rows


# --------------------------------------------------------------------------
# 운영 설정 덮어쓰기 · 변경 이력
# --------------------------------------------------------------------------


def get_override(key: str) -> str | None:
    rows = query("SELECT value FROM setting_override WHERE key = ?", (key,))
    return rows[0]["value"] if rows else None


def overrides(prefix: str = "") -> list[dict[str, Any]]:
    return query("SELECT * FROM setting_override WHERE key LIKE ? ORDER BY key", (prefix + "%",))


def set_override(key: str, value: str | None, user_id: str) -> None:
    if value is None:
        execute("DELETE FROM setting_override WHERE key = ?", (key,))
    else:
        execute(
            """INSERT INTO setting_override (key, value, changed_by, changed_at) VALUES (?,?,?,?)
               ON CONFLICT(key) DO UPDATE SET value=excluded.value, changed_by=excluded.changed_by,
               changed_at=excluded.changed_at""",
            (key, value, user_id, now()),
        )


def log_change(user_id: str, kind: str, target: str, action: str, detail: Any = None) -> None:
    execute(
        "INSERT INTO change_log (ts, user_id, kind, target, action, detail) VALUES (?,?,?,?,?,?)",
        (now(), user_id, kind, target, action, _j(detail) if detail is not None else ""),
    )


def changes(kind: str | None = None, target: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    where, args = ["1=1"], []
    if kind:
        where.append("kind = ?"); args.append(kind)
    if target:
        where.append("target = ?"); args.append(target)
    return query(f"SELECT * FROM change_log WHERE {' AND '.join(where)} ORDER BY id DESC LIMIT ?",
                 tuple(args + [limit]))


# --------------------------------------------------------------------------
# 관리자가 만든 프롬프트 버전
# --------------------------------------------------------------------------


def prompt_versions_db() -> list[dict[str, Any]]:
    return query("SELECT * FROM prompt_version ORDER BY name, created_at")


def add_prompt_version(name: str, version: str, system: str, user: str, note: str, created_by: str) -> None:
    execute(
        """INSERT INTO prompt_version (name, version, system, user, note, created_by, created_at)
           VALUES (?,?,?,?,?,?,?)""",
        (name, version, system, user, note, created_by, now()),
    )


# --------------------------------------------------------------------------
# 품질 평가 실행 기록
# --------------------------------------------------------------------------


def add_eval_run(row: dict[str, Any]) -> int:
    with _lock:
        cur = conn().execute(
            """INSERT INTO eval_run (ts, user_id, eval_set, overrides, llm_mode, cases, passed,
               checks, checks_ok, avg_ms, results) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (now(), row["user_id"], row["eval_set"], _j(row["overrides"]), row["llm_mode"],
             row["cases"], row["passed"], row["checks"], row["checks_ok"], row["avg_ms"],
             _j(row["results"])),
        )
        conn().commit()
        return int(cur.lastrowid)


def eval_runs(limit: int = 30) -> list[dict[str, Any]]:
    rows = query("SELECT id, ts, user_id, eval_set, overrides, llm_mode, cases, passed, checks, "
                 "checks_ok, avg_ms FROM eval_run ORDER BY id DESC LIMIT ?", (limit,))
    for r in rows:
        r["overrides"] = json.loads(r["overrides"] or "{}")
    return rows


def eval_run_detail(run_id: int) -> dict[str, Any] | None:
    rows = query("SELECT * FROM eval_run WHERE id = ?", (run_id,))
    if not rows:
        return None
    r = rows[0]
    r["overrides"] = json.loads(r["overrides"] or "{}")
    r["results"] = json.loads(r["results"] or "[]")
    return r


# --------------------------------------------------------------------------
# 업무 규칙 (관리자 수정분) · 규칙 적중 기록
# --------------------------------------------------------------------------


def rule_defs_db() -> list[dict[str, Any]]:
    rows = query("SELECT * FROM rule_def ORDER BY id")
    for r in rows:
        r["body"] = json.loads(r["body"] or "{}")
    return rows


def save_rule_def(rule_id: str, body: dict | None, user_id: str, deleted: bool = False) -> int:
    """규칙 저장 (없으면 추가). 저장할 때마다 version 이 1 씩 오른다."""
    with _lock:
        c = conn()
        cur = c.execute("SELECT version FROM rule_def WHERE id = ?", (rule_id,)).fetchone()
        version = (cur["version"] + 1) if cur else 1
        c.execute(
            """INSERT INTO rule_def (id, body, deleted, version, changed_by, changed_at) VALUES (?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET body=excluded.body, deleted=excluded.deleted,
               version=excluded.version, changed_by=excluded.changed_by, changed_at=excluded.changed_at""",
            (rule_id, _j(body or {}), int(deleted), version, user_id, now()),
        )
        c.commit()
        return version


def drop_rule_def(rule_id: str) -> None:
    execute("DELETE FROM rule_def WHERE id = ?", (rule_id,))


def add_rule_hits(hits: list[dict[str, Any]]) -> None:
    if not hits:
        return
    with _lock:
        conn().executemany(
            """INSERT INTO rule_hit (ts, request_id, user_id, workflow, rule_id, kind, stage, action)
               VALUES (?,?,?,?,?,?,?,?)""",
            [(now(), h.get("request_id", ""), h.get("user_id", ""), h.get("workflow", ""),
              h["rule_id"], h.get("kind", ""), h.get("stage", ""), h.get("action", "")) for h in hits],
        )
        conn().commit()


def rule_hit_counts(days: int = 30) -> dict[str, dict[str, int]]:
    rows = query("SELECT rule_id, action, COUNT(*) c FROM rule_hit WHERE ts >= ? GROUP BY rule_id, action",
                 (ago(days=days),))
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        out.setdefault(r["rule_id"], {})[r["action"]] = r["c"]
    return out


def recent_rule_hits(limit: int = 100, rule_id: str | None = None) -> list[dict[str, Any]]:
    if rule_id:
        return query("SELECT * FROM rule_hit WHERE rule_id = ? ORDER BY id DESC LIMIT ?", (rule_id, limit))
    return query("SELECT * FROM rule_hit ORDER BY id DESC LIMIT ?", (limit,))


# --------------------------------------------------------------------------
# ML 모델 등록 · 예측 이력
# --------------------------------------------------------------------------


def ml_models_db() -> list[dict[str, Any]]:
    rows = query("SELECT * FROM ml_model ORDER BY name")
    for r in rows:
        r["body"] = json.loads(r["body"] or "{}")
    return rows


def add_ml_model(name: str, body: dict, user_id: str) -> None:
    execute("INSERT INTO ml_model (name, body, created_by, created_at) VALUES (?,?,?,?)",
            (name, _j(body), user_id, now()))


def ml_versions_db() -> list[dict[str, Any]]:
    rows = query("SELECT * FROM ml_version ORDER BY name, created_at")
    for r in rows:
        r["body"] = json.loads(r["body"] or "{}")
    return rows


def add_ml_version(name: str, version: str, body: dict, user_id: str) -> None:
    execute("INSERT INTO ml_version (name, version, body, created_by, created_at) VALUES (?,?,?,?,?)",
            (name, version, _j(body), user_id, now()))


def add_prediction(row: dict[str, Any]) -> int:
    with _lock:
        cur = conn().execute(
            """INSERT INTO ml_prediction (ts, user_id, request_id, model, version, features, output,
               prediction, label, ok, error, ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (now(), row["user_id"], row.get("request_id", ""), row["model"], row["version"],
             crypto.enc(_j(row["features"])), _j(row.get("output")), row.get("prediction"),
             row.get("label"), int(row["ok"]), row.get("error", ""), row["ms"]),
        )
        conn().commit()
        return int(cur.lastrowid)


def set_actual(pred_id: int, actual: float | None = None, actual_label: str | None = None) -> bool:
    with _lock:
        cur = conn().execute(
            "UPDATE ml_prediction SET actual = COALESCE(?, actual), actual_label = COALESCE(?, actual_label), "
            "actual_at = ? WHERE id = ?", (actual, actual_label, now(), pred_id))
        conn().commit()
        return cur.rowcount > 0


def set_actual_for_request(request_id: str, model: str, actual: float | None = None,
                           actual_label: str | None = None) -> int:
    """한 요청(예: 판매글 초안)에서 나온 예측에 나중에 확정된 값을 붙인다."""
    if not request_id:
        return 0
    with _lock:
        cur = conn().execute(
            "UPDATE ml_prediction SET actual = COALESCE(?, actual), actual_label = COALESCE(?, actual_label), "
            "actual_at = ? WHERE request_id = ? AND model = ? AND ok = 1",
            (actual, actual_label, now(), request_id, model))
        conn().commit()
        return cur.rowcount


def predictions(model: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    if model:
        rows = query("SELECT * FROM ml_prediction WHERE model = ? ORDER BY id DESC LIMIT ?", (model, limit))
    else:
        rows = query("SELECT * FROM ml_prediction ORDER BY id DESC LIMIT ?", (limit,))
    for r in rows:
        try:
            r["features"] = json.loads(crypto.dec(r["features"]) or "{}")
        except Exception:  # noqa: BLE001
            r["features"] = {}
        r["output"] = json.loads(r["output"] or "null")
    return rows


def ml_metrics(model: str) -> list[dict[str, Any]]:
    """버전별 호출 수 · 오류율 · 평균 지연 · 실제값이 들어온 건의 MAE."""
    rows = query(
        """SELECT version, COUNT(*) calls, SUM(1 - ok) errors, AVG(ms) avg_ms, AVG(prediction) avg_pred,
                  SUM(CASE WHEN actual IS NOT NULL AND ok = 1 THEN 1 ELSE 0 END) labeled,
                  AVG(CASE WHEN actual IS NOT NULL AND ok = 1 THEN ABS(prediction - actual) END) mae,
                  AVG(CASE WHEN actual IS NOT NULL AND actual > 0 AND ok = 1
                           THEN ABS(prediction - actual) / actual END) mape,
                  SUM(CASE WHEN actual_label IS NOT NULL AND ok = 1 THEN 1 ELSE 0 END) labeled_cls,
                  AVG(CASE WHEN actual_label IS NOT NULL AND ok = 1
                           THEN (CASE WHEN label = actual_label THEN 1.0 ELSE 0.0 END) END) accuracy
           FROM ml_prediction WHERE model = ? GROUP BY version ORDER BY version""",
        (model,),
    )
    for r in rows:
        r["error_rate"] = round((r["errors"] or 0) / r["calls"], 3) if r["calls"] else 0.0
        r["labeled"] = max(r["labeled"] or 0, r.pop("labeled_cls") or 0)
        for k in ("avg_ms", "avg_pred", "mae", "mape", "accuracy"):
            r[k] = round(r[k], 3) if r[k] is not None else None
    return rows


# --------------------------------------------------------------------------
# 보관 기간
# --------------------------------------------------------------------------


def purge(audit_days: int, memory_days: int) -> dict[str, int]:
    """보관 기간이 지난 이력을 지운다. 0 이면 그 항목은 지우지 않는다."""
    out = {"audit": 0, "feedback": 0, "rule_hit": 0, "ml_prediction": 0, "memory": 0}  # 학습 데이터는 지우지 않음
    with _lock:
        c = conn()
        if audit_days > 0:
            cut = ago(days=audit_days)
            out["feedback"] = c.execute(
                "DELETE FROM feedback WHERE request_id IN (SELECT request_id FROM audit_log WHERE ts < ?)",
                (cut,)).rowcount
            out["audit"] = c.execute("DELETE FROM audit_log WHERE ts < ?", (cut,)).rowcount
            out["rule_hit"] = c.execute("DELETE FROM rule_hit WHERE ts < ?", (cut,)).rowcount
            out["ml_prediction"] = c.execute("DELETE FROM ml_prediction WHERE ts < ?", (cut,)).rowcount
        if memory_days > 0:
            out["memory"] = c.execute("DELETE FROM memory WHERE ts < ?", (ago(days=memory_days),)).rowcount
        c.commit()
    return out


# --------------------------------------------------------------------------
# 중고장터 학습 데이터 (실제 등록·판매 결과)
# --------------------------------------------------------------------------


def upsert_listing(item_id: str, *, source: str, request_id: str | None = None, category: str | None = None,
                   title: str | None = None, price: int | None = None, sold: bool | None = None,
                   sold_price: int | None = None, deleted: bool | None = None) -> dict[str, Any]:
    """비어 있는 값은 기존 값을 유지한다 (수정 이벤트는 바뀐 것만 와도 된다)."""
    with _lock:
        c = conn()
        c.execute(
            """INSERT INTO listing_sample (item_id, request_id, category, title, price, sold, sold_price,
                                           deleted, source, created_at, updated_at)
               VALUES (?,?,?,?,?,COALESCE(?,0),?,COALESCE(?,0),?,?,?)
               ON CONFLICT(item_id) DO UPDATE SET
                 request_id = COALESCE(excluded.request_id, request_id),
                 category   = COALESCE(excluded.category, category),
                 title      = COALESCE(excluded.title, title),
                 price      = COALESCE(excluded.price, price),
                 sold       = COALESCE(?, sold),
                 sold_price = COALESCE(excluded.sold_price, sold_price),
                 deleted    = COALESCE(?, deleted),
                 updated_at = excluded.updated_at""",
            (item_id, request_id, category, title, price, _b(sold), sold_price, _b(deleted), source,
             now(), now(), _b(sold), _b(deleted)),
        )
        c.commit()
        row = c.execute("SELECT * FROM listing_sample WHERE item_id = ?", (item_id,)).fetchone()
    return dict(row)


def _b(v: bool | None) -> int | None:
    return None if v is None else int(bool(v))


def listing_samples(limit: int = 50_000) -> list[dict[str, Any]]:
    return query("SELECT * FROM listing_sample WHERE deleted = 0 ORDER BY item_id LIMIT ?", (limit,))


def listing_stats() -> dict[str, Any]:
    rows = query("""SELECT category, COUNT(*) n, SUM(sold) sold, SUM(CASE WHEN price > 0 THEN 1 ELSE 0 END) priced,
                           SUM(CASE WHEN request_id IS NOT NULL AND request_id != '' THEN 1 ELSE 0 END) from_ai
                    FROM listing_sample WHERE deleted = 0 GROUP BY category ORDER BY n DESC""")
    total = query("SELECT COUNT(*) n, SUM(deleted) deleted FROM listing_sample")[0]
    return {"total": total["n"] or 0, "deleted": total["deleted"] or 0, "by_category": rows,
            "recent": query("SELECT item_id, category, title, price, sold, sold_price, source, updated_at "
                            "FROM listing_sample ORDER BY updated_at DESC LIMIT 20")}
