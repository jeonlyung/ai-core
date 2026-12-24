"""저장소: AI 사용 이력 · 대화 메모리 · 피드백 · 관리자 변경 · 규칙/ML 기록 · 학습 데이터.

DB 는 MariaDB/MySQL 이다 (AICORE_DB_URL = mysql://사용자@호스트:포트/스키마, 비밀번호는 AICORE_DB_PASSWORD).
테이블·컬럼 이름은 댕댕이월드 표준(TB_AI_*, 대문자 약어)을 따른다. 정의는 app/db/TB_AI_SCHEMA.sql 한 곳에만 있고,
처음 연결할 때 없는 테이블만 만든다 (CREATE TABLE IF NOT EXISTS).

파이썬 쪽에서 쓰는 이름(user_id, ts, request_id ...)은 그대로 두었다. DB 컬럼과의 짝은 아래 _COLS 한 표에만 있고,
SELECT 는 이 표로 만든 별칭(AS user_id ...)으로 읽기 때문에 API 응답·콘솔 화면은 DB 이름이 바뀌어도 영향이 없다.
SQL 의 값 자리는 `?` 로 쓰고, 연결 계층(_MySQL)이 드라이버 형식(%s)으로 바꿔 넘긴다.

· question/answer 에는 마스킹된 값이 들어간다 - 원문 개인정보는 저장하지 않는다.
· AICORE_DATA_KEY 가 있으면 사람이 쓴 글(질문·답변·메모리·의견·ML 입력값)은 암호화해 저장한다 (crypto.py).
· 보관 기간이 지난 이력은 purge() 가 지운다 (기동 시 + 하루 한 번).
· 시각은 한국 시간(KST)으로 DATETIME 에 넣고 읽는다 (DB 서버 시간대도 KST).
"""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from . import crypto
from .config import settings

log = logging.getLogger("aicore.store")
_lock = threading.Lock()
_conn: Any = None

SCHEMA_FILE = Path(__file__).resolve().parent / "db" / "TB_AI_SCHEMA.sql"
KST = timezone(timedelta(hours=9))

# 테이블
T_USE, T_MEM, T_FDBK = "TB_AI_USE_H", "TB_AI_MEMORY_F", "TB_AI_FEEDBACK_F"
T_PVER, T_SET, T_CHG, T_EVAL = "TB_AI_PROMPT_VER_M", "TB_AI_SETTING_M", "TB_AI_CHG_H", "TB_AI_EVAL_H"
T_RULE, T_HIT = "TB_AI_RULE_M", "TB_AI_RULE_HIT_H"
T_MLM, T_MLV, T_PRED = "TB_AI_ML_MODEL_M", "TB_AI_ML_VER_M", "TB_AI_ML_PRED_H"
T_SAMP = "TB_AI_MKT_SAMPLE_F"
T_KBDOC, T_PAIR, T_RFP = "TB_AI_KB_DOC_M", "TB_AI_TRAIN_PAIR_F", "TB_AI_RFP_M"

# 파이썬 이름 → DB 표현식. {p} 는 테이블 별칭 접두사("a." 또는 빈 값).
# 'Y'/'N' 컬럼은 파이썬에서 쓰던 0/1 로 읽는다 (예: DEGRADED_YN → degraded).
_COLS: dict[str, dict[str, str]] = {
    T_USE: {
        "request_id": "{p}REQ_ID", "ts": "{p}FST_REG_DTM", "user_id": "{p}USR_ID", "user_role": "{p}USR_ROLE_CD",
        "session_id": "{p}SESS_ID", "workflow": "{p}WF_NM", "question": "{p}QSTN_CNTS", "answer": "{p}ANS_CNTS",
        "kbs": "{p}KB_JSON", "citations": "{p}CITE_JSON", "masked": "{p}MASK_JSON", "steps": "{p}STEP_JSON",
        "prompt_versions": "{p}PROMPT_VER_JSON", "model": "{p}MODEL_NM", "degraded": "({p}DEGRADED_YN = 'Y')",
        "prompt_tokens": "{p}PROMPT_TKN_CNT", "completion_tokens": "{p}CMPL_TKN_CNT",
        "llm_calls": "{p}LLM_CALL_CNT", "latency_ms": "{p}LATENCY_MS",
    },
    T_MEM: {"id": "{p}MEM_ID", "session_id": "{p}SESS_ID", "user_id": "{p}USR_ID", "ts": "{p}FST_REG_DTM",
            "role": "{p}ROLE_CD", "content": "{p}CNTS"},
    T_FDBK: {"id": "{p}FDBK_ID", "request_id": "{p}REQ_ID", "ts": "{p}FST_REG_DTM", "user_id": "{p}USR_ID",
             "score": "{p}SCORE_VAL", "comment": "{p}CNTS"},
    T_PVER: {"name": "{p}PROMPT_NM", "version": "{p}PROMPT_VER", "system": "{p}SYS_CNTS", "user": "{p}USR_CNTS",
             "note": "{p}RMK", "created_by": "{p}FST_REG_ID", "created_at": "{p}FST_REG_DTM"},
    T_SET: {"key": "{p}SET_KEY", "value": "{p}SET_VAL", "changed_by": "{p}LST_CHG_ID", "changed_at": "{p}LST_CHG_DTM"},
    T_CHG: {"id": "{p}CHG_ID", "ts": "{p}FST_REG_DTM", "user_id": "{p}USR_ID", "kind": "{p}KIND_CD",
            "target": "{p}TARGET_NM", "action": "{p}ACT_CD", "detail": "{p}DETAIL_CNTS"},
    T_EVAL: {"id": "{p}EVAL_ID", "ts": "{p}FST_REG_DTM", "user_id": "{p}USR_ID", "eval_set": "{p}EVAL_SET_NM",
             "overrides": "{p}OVRD_JSON", "llm_mode": "{p}LLM_MODE_CD", "cases": "{p}CASE_CNT", "passed": "{p}PASS_CNT",
             "checks": "{p}CHK_CNT", "checks_ok": "{p}CHK_OK_CNT", "avg_ms": "{p}AVG_MS", "results": "{p}RESULT_JSON"},
    T_RULE: {"id": "{p}RULE_ID", "body": "{p}BODY_JSON", "deleted": "({p}USE_YN = 'N')", "version": "{p}RULE_VER",
             "changed_by": "{p}LST_CHG_ID", "changed_at": "{p}LST_CHG_DTM"},
    T_HIT: {"id": "{p}HIT_ID", "ts": "{p}FST_REG_DTM", "request_id": "{p}REQ_ID", "user_id": "{p}USR_ID",
            "workflow": "{p}WF_NM", "rule_id": "{p}RULE_ID", "kind": "{p}RULE_KIND_CD", "stage": "{p}STAGE_CD",
            "action": "{p}ACT_CD"},
    T_MLM: {"name": "{p}MODEL_NM", "body": "{p}BODY_JSON", "created_by": "{p}FST_REG_ID", "created_at": "{p}FST_REG_DTM"},
    T_MLV: {"name": "{p}MODEL_NM", "version": "{p}MODEL_VER", "body": "{p}BODY_JSON",
            "created_by": "{p}FST_REG_ID", "created_at": "{p}FST_REG_DTM"},
    T_PRED: {"id": "{p}PRED_ID", "ts": "{p}FST_REG_DTM", "user_id": "{p}USR_ID", "request_id": "{p}REQ_ID",
             "model": "{p}MODEL_NM", "version": "{p}MODEL_VER", "features": "{p}FEAT_JSON", "output": "{p}OUT_JSON",
             "prediction": "{p}PRED_VAL", "label": "{p}PRED_LABEL", "ok": "({p}SUCC_YN = 'Y')", "error": "{p}ERR_MSG",
             "ms": "{p}ELAPSED_MS", "actual": "{p}ACT_VAL", "actual_at": "{p}ACT_DTM", "actual_label": "{p}ACT_LABEL"},
    T_SAMP: {"item_id": "{p}ITEM_ID", "request_id": "{p}DRAFT_REQ_ID", "category": "{p}CTGY_CD", "title": "{p}TITLE",
             "price": "{p}PRICE", "sold": "({p}SOLD_YN = 'Y')", "sold_price": "{p}SOLD_PRICE",
             "deleted": "({p}USE_YN = 'N')", "source": "{p}SRC_CD", "created_at": "{p}FST_REG_DTM",
             "updated_at": "{p}LST_CHG_DTM"},
    T_KBDOC: {"doc_id": "{p}DOC_ID", "kb": "{p}KB_NM", "title": "{p}DOC_TITLE", "file_name": "{p}FILE_NM",
              "content": "{p}DOC_CNTS", "chars": "CHAR_LENGTH({p}DOC_CNTS)", "created_by": "{p}FST_REG_ID",
              "created_at": "{p}FST_REG_DTM", "changed_by": "{p}LST_CHG_ID", "changed_at": "{p}LST_CHG_DTM"},
    T_PAIR: {"id": "{p}PAIR_ID", "task": "{p}TASK_NM", "title": "{p}PAIR_TITLE", "src_file": "{p}SRC_FILE_NM",
             "src": "{p}SRC_CNTS", "tgt_file": "{p}TGT_FILE_NM", "tgt": "{p}TGT_CNTS", "status": "{p}STAT_CD",
             "split": "{p}SPLIT_CD", "source": "{p}SRC_CD", "note": "{p}RMK", "created_by": "{p}FST_REG_ID",
             "created_at": "{p}FST_REG_DTM", "changed_by": "{p}LST_CHG_ID", "changed_at": "{p}LST_CHG_DTM"},
    T_RFP: {"id": "{p}RFP_ID", "title": "{p}RFP_TITLE", "file_name": "{p}FILE_NM", "content": "{p}RFP_CNTS",
            "reqs": "{p}REQ_JSON", "status": "{p}STAT_CD", "progress": "{p}PROG_CNTS", "created_by": "{p}FST_REG_ID",
            "created_at": "{p}FST_REG_DTM", "changed_by": "{p}LST_CHG_ID", "changed_at": "{p}LST_CHG_DTM"},
}


def _sel(table: str, p: str = "", skip: tuple[str, ...] = ()) -> str:
    """SELECT 절: DB 컬럼을 파이썬 이름 별칭으로. p 는 테이블 별칭 접두사(예 'a.')."""
    return ", ".join(f"{expr.format(p=p)} AS `{key}`" for key, expr in _COLS[table].items() if key not in skip)


def _yn(v: bool | None) -> str | None:
    return None if v is None else ("Y" if v else "N")


def _use_yn(deleted: bool | None) -> str | None:
    """삭제됨(True) → 사용 안 함('N')"""
    return None if deleted is None else ("N" if deleted else "Y")


# --------------------------------------------------------------------------
# MySQL / MariaDB 연결 (? 자리표시자·dict 결과·rowcount 등 쓰기 편한 모양으로 감싼다)
# --------------------------------------------------------------------------


def _plain(v: Any) -> Any:
    if isinstance(v, Decimal):  # SUM/AVG 결과 → 파이썬 숫자
        return int(v) if v == v.to_integral_value() else float(v)
    if isinstance(v, datetime):  # DATETIME → 'YYYY-MM-DDTHH:MM:SS' (API 응답에 그대로 나간다)
        return v.isoformat(timespec="seconds")
    return v


def _to_mysql(sql: str, has_params: bool) -> str:
    if has_params:  # 값이 있을 때만 드라이버가 % 를 해석한다
        return sql.replace("%", "%%").replace("?", "%s")
    return sql


class _Cur:
    def __init__(self, cur) -> None:
        self._c = cur
        self.rowcount = cur.rowcount
        self.lastrowid = cur.lastrowid

    def fetchone(self) -> dict | None:
        r = self._c.fetchone()
        return None if r is None else {k: _plain(v) for k, v in r.items()}

    def fetchall(self) -> list[dict]:
        return [{k: _plain(v) for k, v in r.items()} for r in self._c.fetchall()]


class _MySQL:
    kind = "mysql"

    def __init__(self, url: str, password: str) -> None:
        import pymysql
        from pymysql.constants import CLIENT

        u = urlparse(url)
        self._args = dict(
            host=u.hostname or "localhost", port=u.port or 3306, user=unquote(u.username or ""),
            password=unquote(u.password or "") or password, database=u.path.lstrip("/"),
            charset="utf8mb4", autocommit=True, connect_timeout=5, read_timeout=30, write_timeout=30,
            cursorclass=pymysql.cursors.DictCursor,
            client_flag=CLIENT.FOUND_ROWS,  # UPDATE 의 rowcount 를 '바뀐 행'이 아니라 '맞은 행'으로
        )
        if not self._args["database"]:
            raise RuntimeError("AICORE_DB_URL 에 스키마 이름이 없습니다 (예: mysql://aicore@host:3306/ai)")
        self._pymysql = pymysql
        self._c = pymysql.connect(**self._args)

    def _alive(self):
        self._c.ping(reconnect=True)  # 오래 놀다 끊긴 연결은 다시 붙는다
        return self._c

    def execute(self, sql: str, params: tuple | list = ()) -> _Cur:
        cur = self._alive().cursor()
        cur.execute(_to_mysql(sql, bool(params)), tuple(params) if params else None)
        return _Cur(cur)

    def executemany(self, sql: str, seq: list) -> _Cur:
        cur = self._alive().cursor()
        cur.executemany(_to_mysql(sql, True), seq)
        return _Cur(cur)

    def commit(self) -> None:  # autocommit
        pass

    def close(self) -> None:
        try:
            self._c.close()
        except Exception:  # noqa: BLE001
            pass


def _schema_statements() -> list[str]:
    text = "\n".join(l for l in SCHEMA_FILE.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("--"))
    return [s.strip() for s in re.split(r";\s*(?:\n|$)", text) if s.strip()]


def conn() -> _MySQL:
    global _conn
    if _conn is None:
        if not settings.db_url:
            raise RuntimeError("AICORE_DB_URL 이 비어 있습니다 (예: mysql://aicore@127.0.0.1:3306/ai)")
        c = _MySQL(settings.db_url.replace("mariadb://", "mysql://", 1), settings.db_password)
        try:
            for ddl in _schema_statements():
                c.execute(ddl)
            # 예전(표준 이름 도입 전) 테이블이 있으면 옮긴다. 실패하면 여기서 예외가 나고 _conn 은 비어 있어서,
            # 옮기기 전에는 새 테이블에 아무것도 쓰지 않고 다음 호출 때 다시 시도한다.
            _migrate_legacy(c)
        except Exception:
            c.close()
            raise
        _conn = c
    return _conn


def ping() -> dict[str, Any]:
    try:
        query("SELECT 1 AS ok")
        return {"kind": "mysql", "ok": True}
    except Exception as e:  # noqa: BLE001
        return {"kind": "mysql", "ok": False, "error": type(e).__name__}


def now() -> str:
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")


def ago(**delta: float) -> str:
    """지금부터 delta 만큼 전 시각 (now() 와 같은 형식)."""
    return (datetime.now(KST) - timedelta(**delta)).strftime("%Y-%m-%d %H:%M:%S")


def query(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    with _lock:
        return [dict(r) for r in conn().execute(sql, params).fetchall()]


def execute(sql: str, params: tuple = ()) -> None:
    with _lock:
        conn().execute(sql, params)
        conn().commit()


def _j(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, default=str)


_BAD = object()


def _loads(v: Any, default: Any, what: str = "") -> Any:
    """DB 에 든 JSON 글을 읽는다. 비어 있으면 default, 깨져 있으면 _BAD (호출한 쪽이 그 행을 건너뛴다).

    DBeaver 등에서 값이 손으로 바뀌어도, 그 행 하나 때문에 목록 전체나 서버가 멈추지 않게 한다.
    """
    if v is None or v == "":
        return default
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        log.warning("DB 값이 올바른 JSON 이 아니라 건너뜁니다: %s", what or "(알 수 없음)")
        return _BAD


# --------------------------------------------------------------------------
# 예전 테이블(audit_log 등) → 표준 이름 테이블 이관
# --------------------------------------------------------------------------


def _kst(v: Any) -> str:
    """예전 ISO 문자열('2026-12-15T04:24:36+00:00')을 KST 'YYYY-MM-DD HH:MM:SS' 로."""
    if isinstance(v, datetime):
        d = v
    else:
        try:
            d = datetime.fromisoformat(str(v))
        except ValueError:
            return now()
    d = d.replace(tzinfo=KST) if d.tzinfo is None else d.astimezone(KST)
    return d.strftime("%Y-%m-%d %H:%M:%S")


def _from_int_yn(v: Any) -> str:
    return "Y" if v else "N"


def _from_deleted(v: Any) -> str:
    return "N" if v else "Y"


# (옛 테이블) → (새 테이블, [(새 컬럼, 옛 컬럼, 변환 함수)])
_LEGACY: dict[str, tuple[str, list[tuple[str, str, Any]]]] = {
    "audit_log": (T_USE, [
        ("REQ_ID", "request_id", None), ("FST_REG_DTM", "ts", _kst), ("USR_ID", "user_id", None),
        ("USR_ROLE_CD", "user_role", None), ("SESS_ID", "session_id", None), ("WF_NM", "workflow", None),
        ("QSTN_CNTS", "question", None), ("ANS_CNTS", "answer", None), ("KB_JSON", "kbs", None),
        ("CITE_JSON", "citations", None), ("MASK_JSON", "masked", None), ("STEP_JSON", "steps", None),
        ("PROMPT_VER_JSON", "prompt_versions", None), ("MODEL_NM", "model", None),
        ("DEGRADED_YN", "degraded", _from_int_yn), ("PROMPT_TKN_CNT", "prompt_tokens", None),
        ("CMPL_TKN_CNT", "completion_tokens", None), ("LLM_CALL_CNT", "llm_calls", None),
        ("LATENCY_MS", "latency_ms", None)]),
    "memory": (T_MEM, [
        ("MEM_ID", "id", None), ("SESS_ID", "session_id", None), ("USR_ID", "user_id", None),
        ("FST_REG_DTM", "ts", _kst), ("ROLE_CD", "role", None), ("CNTS", "content", None)]),
    "feedback": (T_FDBK, [
        ("FDBK_ID", "id", None), ("REQ_ID", "request_id", None), ("FST_REG_DTM", "ts", _kst),
        ("USR_ID", "user_id", None), ("SCORE_VAL", "score", None), ("CNTS", "comment", None)]),
    "prompt_version": (T_PVER, [
        ("PROMPT_NM", "name", None), ("PROMPT_VER", "version", None), ("SYS_CNTS", "system", None),
        ("USR_CNTS", "user", None), ("RMK", "note", None), ("FST_REG_ID", "created_by", None),
        ("FST_REG_DTM", "created_at", _kst)]),
    "setting_override": (T_SET, [
        ("SET_KEY", "key", None), ("SET_VAL", "value", None), ("FST_REG_ID", "changed_by", None),
        ("FST_REG_DTM", "changed_at", _kst), ("LST_CHG_ID", "changed_by", None), ("LST_CHG_DTM", "changed_at", _kst)]),
    "change_log": (T_CHG, [
        ("CHG_ID", "id", None), ("FST_REG_DTM", "ts", _kst), ("USR_ID", "user_id", None), ("KIND_CD", "kind", None),
        ("TARGET_NM", "target", None), ("ACT_CD", "action", None), ("DETAIL_CNTS", "detail", None)]),
    "eval_run": (T_EVAL, [
        ("EVAL_ID", "id", None), ("FST_REG_DTM", "ts", _kst), ("USR_ID", "user_id", None),
        ("EVAL_SET_NM", "eval_set", None), ("OVRD_JSON", "overrides", None), ("LLM_MODE_CD", "llm_mode", None),
        ("CASE_CNT", "cases", None), ("PASS_CNT", "passed", None), ("CHK_CNT", "checks", None),
        ("CHK_OK_CNT", "checks_ok", None), ("AVG_MS", "avg_ms", None), ("RESULT_JSON", "results", None)]),
    "rule_def": (T_RULE, [
        ("RULE_ID", "id", None), ("BODY_JSON", "body", None), ("USE_YN", "deleted", _from_deleted),
        ("RULE_VER", "version", None), ("FST_REG_ID", "changed_by", None), ("FST_REG_DTM", "changed_at", _kst),
        ("LST_CHG_ID", "changed_by", None), ("LST_CHG_DTM", "changed_at", _kst)]),
    "rule_hit": (T_HIT, [
        ("HIT_ID", "id", None), ("FST_REG_DTM", "ts", _kst), ("REQ_ID", "request_id", None),
        ("USR_ID", "user_id", None), ("WF_NM", "workflow", None), ("RULE_ID", "rule_id", None),
        ("RULE_KIND_CD", "kind", None), ("STAGE_CD", "stage", None), ("ACT_CD", "action", None)]),
    "ml_model": (T_MLM, [
        ("MODEL_NM", "name", None), ("BODY_JSON", "body", None), ("FST_REG_ID", "created_by", None),
        ("FST_REG_DTM", "created_at", _kst), ("LST_CHG_ID", "created_by", None), ("LST_CHG_DTM", "created_at", _kst)]),
    "ml_version": (T_MLV, [
        ("MODEL_NM", "name", None), ("MODEL_VER", "version", None), ("BODY_JSON", "body", None),
        ("FST_REG_ID", "created_by", None), ("FST_REG_DTM", "created_at", _kst)]),
    "ml_prediction": (T_PRED, [
        ("PRED_ID", "id", None), ("FST_REG_DTM", "ts", _kst), ("USR_ID", "user_id", None),
        ("REQ_ID", "request_id", None), ("MODEL_NM", "model", None), ("MODEL_VER", "version", None),
        ("FEAT_JSON", "features", None), ("OUT_JSON", "output", None), ("PRED_VAL", "prediction", None),
        ("PRED_LABEL", "label", None), ("SUCC_YN", "ok", _from_int_yn), ("ERR_MSG", "error", None),
        ("ELAPSED_MS", "ms", None), ("ACT_VAL", "actual", None),
        ("ACT_DTM", "actual_at", lambda v: _kst(v) if v else None), ("ACT_LABEL", "actual_label", None)]),
    "listing_sample": (T_SAMP, [
        ("ITEM_ID", "item_id", None), ("DRAFT_REQ_ID", "request_id", None), ("CTGY_CD", "category", None),
        ("TITLE", "title", None), ("PRICE", "price", None), ("SOLD_YN", "sold", _from_int_yn),
        ("SOLD_PRICE", "sold_price", None), ("USE_YN", "deleted", _from_deleted), ("SRC_CD", "source", None),
        ("FST_REG_DTM", "created_at", _kst), ("LST_CHG_DTM", "updated_at", _kst)]),
}
LEGACY_PREFIX = "ZZ_LEGACY_"


def _migrate_legacy(c: _MySQL) -> dict[str, int]:
    """예전 이름의 테이블이 있으면 표준 이름 테이블로 복사하고, 옛 테이블은 ZZ_LEGACY_<이름> 으로 바꿔 둔다.

    · id 를 그대로 옮기고 INSERT IGNORE 라서, 도중에 실패해도 다시 실행하면 이어서 된다
    · 옛 테이블은 지우지 않는다 (확인 후 직접 DROP). 이름이 바뀌어 다시 옮기는 일은 없다
    """
    moved: dict[str, int] = {}
    for old, (new, cols) in _LEGACY.items():
        found = c.execute(
            "SELECT COUNT(*) AS n FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE() AND LOWER(TABLE_NAME) = ?",
            (old,)).fetchone()["n"]
        if not found:
            continue
        rows = c.execute(f"SELECT * FROM `{old}`").fetchall()
        col_sql = ", ".join(n for n, _, _ in cols)
        marks = ", ".join("?" * len(cols))
        data = [tuple((fn(r.get(src)) if fn else r.get(src)) for _, src, fn in cols) for r in rows]
        for i in range(0, len(data), 500):
            c.executemany(f"INSERT IGNORE INTO {new} ({col_sql}) VALUES ({marks})", data[i:i + 500])
        c.execute(f"RENAME TABLE `{old}` TO `{LEGACY_PREFIX}{old}`")
        moved[old] = len(rows)
    if moved:
        c.execute(f"INSERT INTO {T_CHG} (FST_REG_DTM, USR_ID, KIND_CD, TARGET_NM, ACT_CD, DETAIL_CNTS) VALUES (?,?,?,?,?,?)",
                  (now(), "system", "ops", "db", "migrate",
                   _j({"note": "예전 테이블을 표준 이름(TB_AI_*)으로 옮김. 옛 테이블은 ZZ_LEGACY_ 접두사로 보관", "rows": moved})))
        log.info("예전 테이블 → TB_AI_* 이관 완료: %s", moved)
    return moved


# --------------------------------------------------------------------------
# AI 사용 이력
# --------------------------------------------------------------------------


def write_audit(row: dict[str, Any]) -> None:
    execute(
        f"""REPLACE INTO {T_USE}
        (REQ_ID, FST_REG_DTM, USR_ID, USR_ROLE_CD, SESS_ID, WF_NM, QSTN_CNTS, ANS_CNTS,
         KB_JSON, CITE_JSON, MASK_JSON, STEP_JSON, PROMPT_VER_JSON, MODEL_NM, DEGRADED_YN,
         PROMPT_TKN_CNT, CMPL_TKN_CNT, LLM_CALL_CNT, LATENCY_MS)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            row["request_id"], now(), row["user_id"], row["user_role"], row["session_id"],
            row["workflow"], crypto.enc(row["question"]), crypto.enc(row["answer"]),
            _j(row["kbs"]), _j(row["citations"]), _j(row["masked"]), _j(row["steps"]),
            _j(row["prompt_versions"]), row["model"], _yn(row["degraded"]),
            row["prompt_tokens"], row["completion_tokens"], row["llm_calls"], row["latency_ms"],
        ),
    )


def recent_logs(limit: int = 50) -> list[dict[str, Any]]:
    return [_decode(r) for r in query(f"SELECT {_sel(T_USE)} FROM {T_USE} ORDER BY FST_REG_DTM DESC LIMIT ?", (limit,))]


def tokens_today(user_id: str) -> int:
    day = now()[:10]
    r = query(f"SELECT SUM(PROMPT_TKN_CNT + CMPL_TKN_CNT) AS t FROM {T_USE} WHERE USR_ID = ? AND FST_REG_DTM >= ?",
              (user_id, day))
    return int(r[0]["t"] or 0)


def window_stats(minutes: int) -> dict[str, Any]:
    """최근 N분 지표 (알림 판단용)."""
    since = ago(minutes=minutes)
    rows = query(f"SELECT LATENCY_MS AS latency_ms, (DEGRADED_YN = 'Y') AS degraded FROM {T_USE} WHERE FST_REG_DTM >= ?",
                 (since,))
    lat = sorted(r["latency_ms"] or 0 for r in rows)
    fb = query(f"SELECT SCORE_VAL AS score, COUNT(*) AS c FROM {T_FDBK} WHERE FST_REG_DTM >= ? GROUP BY SCORE_VAL", (since,))
    fbd = {r["score"]: r["c"] for r in fb}
    ml = query(f"SELECT COUNT(*) AS c, SUM(CASE WHEN SUCC_YN = 'N' THEN 1 ELSE 0 END) AS err "
               f"FROM {T_PRED} WHERE FST_REG_DTM >= ?", (since,))[0]
    blocks = query(f"SELECT COUNT(*) AS c FROM {T_HIT} WHERE FST_REG_DTM >= ? AND ACT_CD = 'block'", (since,))[0]["c"]
    return {
        "requests": len(rows),
        "degraded": sum(int(r["degraded"] or 0) for r in rows),
        "p95_ms": lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else 0.0,
        "up": fbd.get(1, 0), "down": fbd.get(-1, 0),
        "ml_calls": ml["c"] or 0, "ml_errors": ml["err"] or 0, "rule_blocks": blocks,
    }


def stats() -> dict[str, Any]:
    by_wf = query(
        f"SELECT WF_NM AS workflow, COUNT(*) AS c, AVG(LATENCY_MS) AS avg_ms, MAX(LATENCY_MS) AS max_ms, "
        f"SUM(CASE WHEN DEGRADED_YN = 'Y' THEN 1 ELSE 0 END) AS degraded, "
        f"SUM(PROMPT_TKN_CNT + CMPL_TKN_CNT) AS tokens FROM {T_USE} GROUP BY WF_NM ORDER BY c DESC"
    )
    total = query(f"SELECT COUNT(*) AS c, AVG(LATENCY_MS) AS avg_ms, "
                  f"SUM(CASE WHEN DEGRADED_YN = 'Y' THEN 1 ELSE 0 END) AS deg FROM {T_USE}")[0]
    return {"total": total["c"] or 0, "avg_ms": total["avg_ms"] or 0,
            "degraded": total["deg"] or 0, "by_workflow": by_wf, "feedback": feedback_summary()}


# --------------------------------------------------------------------------
# 대화 메모리 - 제품에 없으면 게이트웨이가 들고 있는다
# --------------------------------------------------------------------------


def add_memory(session_id: str, user_id: str, role: str, content: str) -> None:
    execute(
        f"INSERT INTO {T_MEM} (SESS_ID, USR_ID, FST_REG_DTM, ROLE_CD, CNTS) VALUES (?,?,?,?,?)",
        (session_id, user_id, now(), role, crypto.enc(content)),
    )


def get_memory(session_id: str, turns: int) -> list[dict[str, str]]:
    rows = query(
        f"SELECT ROLE_CD AS role, CNTS AS content FROM {T_MEM} WHERE SESS_ID = ? ORDER BY MEM_ID DESC LIMIT ?",
        (session_id, turns * 2),
    )
    return [{"role": r["role"], "content": crypto.dec(r["content"]) or ""} for r in reversed(rows)]


def clear_memory(session_id: str) -> None:
    execute(f"DELETE FROM {T_MEM} WHERE SESS_ID = ?", (session_id,))


def add_feedback(request_id: str, user_id: str, score: int, comment: str) -> None:
    execute(
        f"INSERT INTO {T_FDBK} (REQ_ID, FST_REG_DTM, USR_ID, SCORE_VAL, CNTS) VALUES (?,?,?,?,?)",
        (request_id, now(), user_id, score, crypto.enc(comment)),
    )


def feedback_summary() -> dict[str, int]:
    rows = query(f"SELECT SCORE_VAL AS score, COUNT(*) AS c FROM {T_FDBK} GROUP BY SCORE_VAL")
    return {str(r["score"]): r["c"] for r in rows}


# --------------------------------------------------------------------------
# 사용 이력 검색 · 품질 · 학습 데이터
# --------------------------------------------------------------------------

_JSON_COLS = ("kbs", "citations", "masked", "steps", "prompt_versions")


def _none_if_bad(v: Any, fallback: Any) -> Any:
    return fallback if v is _BAD else v


def _parsed_rows(rows: list[dict[str, Any]], label) -> list[dict[str, Any]]:
    """body 컬럼을 JSON 으로 풀고, 풀 수 없는 행은 경고만 남기고 뺀다."""
    out = []
    for r in rows:
        body = _loads(r["body"], {}, label(r))
        if body is not _BAD:
            r["body"] = body
            out.append(r)
    return out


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
    """검색 조건 → WHERE 절 (테이블 별칭 a). 값은 모두 바인딩(?)으로 넘긴다."""
    where, args = ["1=1"], []
    if f.get("user"):
        where.append("a.USR_ID = ?"); args.append(f["user"])
    if f.get("workflow"):
        where.append("a.WF_NM = ?"); args.append(f["workflow"])
    if f.get("since"):
        where.append("a.FST_REG_DTM >= ?"); args.append(f["since"])
    if f.get("until"):
        where.append("a.FST_REG_DTM < ?"); args.append(f["until"])
    if f.get("degraded"):
        where.append("a.DEGRADED_YN = 'Y'")
    if f.get("q") and not crypto.enabled():   # 암호화 중이면 DB 가 글을 못 읽으므로 search_logs 가 풀어서 찾는다
        where.append("(a.QSTN_CNTS LIKE ? OR a.ANS_CNTS LIKE ?)")
        like = "%" + str(f["q"]).replace("%", "").replace("_", "") + "%"
        args += [like, like]
    if f.get("prompt"):
        where.append("a.PROMPT_VER_JSON LIKE ?"); args.append(f'%"{f["prompt"]}"%')
    if f.get("score") is not None:
        where.append(f"EXISTS (SELECT 1 FROM {T_FDBK} x WHERE x.REQ_ID = a.REQ_ID AND x.SCORE_VAL = ?)")
        args.append(int(f["score"]))
    return " AND ".join(where), args


_ENCRYPTED_SCAN_LIMIT = 20_000  # 암호화 상태에서 검색어로 찾을 때 최근 몇 건까지 풀어 볼지


def search_logs(f: dict[str, Any], limit: int = 50, offset: int = 0) -> dict[str, Any]:
    where, args = _log_where(f)
    head = (f"SELECT {_sel(T_USE, 'a.')}, (SELECT MIN(x.SCORE_VAL) FROM {T_FDBK} x WHERE x.REQ_ID = a.REQ_ID) AS feedback "
            f"FROM {T_USE} a WHERE ")
    if f.get("q") and crypto.enabled():
        q = str(f["q"])
        cand = query(f"SELECT a.REQ_ID AS request_id, a.QSTN_CNTS AS question, a.ANS_CNTS AS answer FROM {T_USE} a "
                     f"WHERE {where} ORDER BY a.FST_REG_DTM DESC LIMIT ?", tuple(args + [_ENCRYPTED_SCAN_LIMIT]))
        ids = [c["request_id"] for c in cand
               if q in (crypto.dec(c["question"]) or "") or q in (crypto.dec(c["answer"]) or "")]
        page = ids[offset: offset + limit]
        if not page:
            return {"total": len(ids), "rows": []}
        marks = ",".join("?" * len(page))
        rows = query(head + f"a.REQ_ID IN ({marks}) ORDER BY a.FST_REG_DTM DESC", tuple(page))
        return {"total": len(ids), "rows": [_decode(r) for r in rows]}

    total = query(f"SELECT COUNT(*) AS c FROM {T_USE} a WHERE {where}", tuple(args))[0]["c"]
    rows = query(head + where + " ORDER BY a.FST_REG_DTM DESC LIMIT ? OFFSET ?", tuple(args + [limit, offset]))
    return {"total": total, "rows": [_decode(r) for r in rows]}


def log_detail(request_id: str) -> dict[str, Any] | None:
    rows = query(f"SELECT {_sel(T_USE)} FROM {T_USE} WHERE REQ_ID = ?", (request_id,))
    if not rows:
        return None
    r = _decode(rows[0])
    r["feedback"] = query(
        f"SELECT {_sel(T_FDBK, skip=('id', 'request_id'))} FROM {T_FDBK} WHERE REQ_ID = ? ORDER BY FDBK_ID", (request_id,))
    for fb in r["feedback"]:
        fb["comment"] = crypto.dec(fb["comment"])
    r["rule_hits"] = query(
        f"SELECT {_sel(T_HIT, skip=('id', 'ts', 'request_id', 'user_id', 'workflow'))} FROM {T_HIT} "
        f"WHERE REQ_ID = ? ORDER BY HIT_ID", (request_id,))
    return r


def quality(since: str | None = None) -> dict[str, Any]:
    """프롬프트 버전·모델별 품질 지표: 건수, 지연, 폴백 비율, 👍/👎."""
    cond, args = ("WHERE a.FST_REG_DTM >= ?", (since,)) if since else ("", ())
    base = f"""SELECT a.REQ_ID AS request_id, a.PROMPT_VER_JSON AS prompt_versions, a.MODEL_NM AS model,
                      a.LATENCY_MS AS latency_ms, (a.DEGRADED_YN = 'Y') AS degraded,
                      (SELECT MIN(x.SCORE_VAL) FROM {T_FDBK} x WHERE x.REQ_ID = a.REQ_ID) AS fb
               FROM {T_USE} a {cond}"""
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
        where, args = "WHERE a.WF_NM = ?", [workflow, min_score, limit]
    # 한 응답에 평가가 여러 개면 가장 나쁜 점수 기준 (한 명이라도 👎 면 제외)
    rows = query(
        f"""SELECT a.REQ_ID AS request_id, a.FST_REG_DTM AS ts, a.WF_NM AS workflow, a.QSTN_CNTS AS question,
                   a.ANS_CNTS AS answer, a.PROMPT_VER_JSON AS prompt_versions, a.MODEL_NM AS model,
                   MIN(f.SCORE_VAL) AS score
            FROM {T_USE} a JOIN {T_FDBK} f ON f.REQ_ID = a.REQ_ID
            {where}
            GROUP BY a.REQ_ID HAVING MIN(f.SCORE_VAL) >= ?
            ORDER BY a.FST_REG_DTM DESC LIMIT ?""",
        tuple(args),
    )
    for r in rows:
        r["question"], r["answer"] = crypto.dec(r["question"]), crypto.dec(r["answer"])
    return rows


# --------------------------------------------------------------------------
# 운영 설정 덮어쓰기 · 변경 이력
# --------------------------------------------------------------------------


def get_override(key: str) -> str | None:
    rows = query(f"SELECT SET_VAL AS value FROM {T_SET} WHERE SET_KEY = ?", (key,))
    return rows[0]["value"] if rows else None


def overrides(prefix: str = "") -> list[dict[str, Any]]:
    return query(f"SELECT {_sel(T_SET)} FROM {T_SET} WHERE SET_KEY LIKE ? ORDER BY SET_KEY", (prefix + "%",))


def set_override(key: str, value: str | None, user_id: str) -> None:
    if value is None:
        execute(f"DELETE FROM {T_SET} WHERE SET_KEY = ?", (key,))
    else:
        t = now()
        execute(
            f"""INSERT INTO {T_SET} (SET_KEY, SET_VAL, FST_REG_DTM, FST_REG_ID, LST_CHG_DTM, LST_CHG_ID)
                VALUES (?,?,?,?,?,?)
                ON DUPLICATE KEY UPDATE SET_VAL=VALUES(SET_VAL), LST_CHG_DTM=VALUES(LST_CHG_DTM),
                LST_CHG_ID=VALUES(LST_CHG_ID)""",
            (key, value, t, user_id, t, user_id),
        )


def log_change(user_id: str, kind: str, target: str, action: str, detail: Any = None) -> None:
    execute(
        f"INSERT INTO {T_CHG} (FST_REG_DTM, USR_ID, KIND_CD, TARGET_NM, ACT_CD, DETAIL_CNTS) VALUES (?,?,?,?,?,?)",
        (now(), user_id, kind, target, action, _j(detail) if detail is not None else ""),
    )


def changes(kind: str | None = None, target: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    where, args = ["1=1"], []
    if kind:
        where.append("KIND_CD = ?"); args.append(kind)
    if target:
        where.append("TARGET_NM = ?"); args.append(target)
    return query(f"SELECT {_sel(T_CHG)} FROM {T_CHG} WHERE {' AND '.join(where)} ORDER BY CHG_ID DESC LIMIT ?",
                 tuple(args + [limit]))


# --------------------------------------------------------------------------
# 관리자가 만든 프롬프트 버전
# --------------------------------------------------------------------------


def prompt_versions_db() -> list[dict[str, Any]]:
    return query(f"SELECT {_sel(T_PVER)} FROM {T_PVER} ORDER BY PROMPT_NM, FST_REG_DTM, PROMPT_VER")


def add_prompt_version(name: str, version: str, system: str, user: str, note: str, created_by: str) -> None:
    execute(
        f"""INSERT INTO {T_PVER} (PROMPT_NM, PROMPT_VER, SYS_CNTS, USR_CNTS, RMK, FST_REG_ID, FST_REG_DTM)
            VALUES (?,?,?,?,?,?,?)""",
        (name, version, system, user, note, created_by, now()),
    )


# --------------------------------------------------------------------------
# 품질 평가 실행 기록
# --------------------------------------------------------------------------


def add_eval_run(row: dict[str, Any]) -> int:
    with _lock:
        cur = conn().execute(
            f"""INSERT INTO {T_EVAL} (FST_REG_DTM, USR_ID, EVAL_SET_NM, OVRD_JSON, LLM_MODE_CD, CASE_CNT, PASS_CNT,
                CHK_CNT, CHK_OK_CNT, AVG_MS, RESULT_JSON) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (now(), row["user_id"], row["eval_set"], _j(row["overrides"]), row["llm_mode"],
             row["cases"], row["passed"], row["checks"], row["checks_ok"], row["avg_ms"],
             _j(row["results"])),
        )
        conn().commit()
        return int(cur.lastrowid)


def eval_runs(limit: int = 30) -> list[dict[str, Any]]:
    rows = query(f"SELECT {_sel(T_EVAL, skip=('results',))} FROM {T_EVAL} ORDER BY EVAL_ID DESC LIMIT ?", (limit,))
    for r in rows:
        r["overrides"] = _none_if_bad(_loads(r["overrides"], {}, f"평가 #{r['id']} overrides"), {})
    return rows


def eval_run_detail(run_id: int) -> dict[str, Any] | None:
    rows = query(f"SELECT {_sel(T_EVAL)} FROM {T_EVAL} WHERE EVAL_ID = ?", (run_id,))
    if not rows:
        return None
    r = rows[0]
    r["overrides"] = _none_if_bad(_loads(r["overrides"], {}, f"평가 #{run_id} overrides"), {})
    r["results"] = _none_if_bad(_loads(r["results"], [], f"평가 #{run_id} results"), [])
    return r


# --------------------------------------------------------------------------
# 업무 규칙 (관리자 수정분) · 규칙 적중 기록
# --------------------------------------------------------------------------


def rule_defs_db() -> list[dict[str, Any]]:
    rows = query(f"SELECT {_sel(T_RULE)} FROM {T_RULE} ORDER BY RULE_ID")
    return _parsed_rows(rows, lambda r: f"규칙 {r['id']}")


def save_rule_def(rule_id: str, body: dict | None, user_id: str, deleted: bool = False) -> int:
    """규칙 저장 (없으면 추가). 저장할 때마다 version 이 1 씩 오른다."""
    with _lock:
        c = conn()
        cur = c.execute(f"SELECT RULE_VER AS version FROM {T_RULE} WHERE RULE_ID = ?", (rule_id,)).fetchone()
        version = (cur["version"] + 1) if cur else 1
        t = now()
        c.execute(
            f"""INSERT INTO {T_RULE} (RULE_ID, BODY_JSON, USE_YN, RULE_VER, FST_REG_DTM, FST_REG_ID, LST_CHG_DTM, LST_CHG_ID)
                VALUES (?,?,?,?,?,?,?,?)
                ON DUPLICATE KEY UPDATE BODY_JSON=VALUES(BODY_JSON), USE_YN=VALUES(USE_YN),
                RULE_VER=VALUES(RULE_VER), LST_CHG_DTM=VALUES(LST_CHG_DTM), LST_CHG_ID=VALUES(LST_CHG_ID)""",
            (rule_id, _j(body or {}), _use_yn(deleted), version, t, user_id, t, user_id),
        )
        c.commit()
        return version


def drop_rule_def(rule_id: str) -> None:
    execute(f"DELETE FROM {T_RULE} WHERE RULE_ID = ?", (rule_id,))


def add_rule_hits(hits: list[dict[str, Any]]) -> None:
    if not hits:
        return
    with _lock:
        conn().executemany(
            f"""INSERT INTO {T_HIT} (FST_REG_DTM, REQ_ID, USR_ID, WF_NM, RULE_ID, RULE_KIND_CD, STAGE_CD, ACT_CD)
                VALUES (?,?,?,?,?,?,?,?)""",
            [(now(), h.get("request_id", ""), h.get("user_id", ""), h.get("workflow", ""),
              h["rule_id"], h.get("kind", ""), h.get("stage", ""), h.get("action", "")) for h in hits],
        )
        conn().commit()


def rule_hit_counts(days: int = 30) -> dict[str, dict[str, int]]:
    rows = query(f"SELECT RULE_ID AS rule_id, ACT_CD AS action, COUNT(*) AS c FROM {T_HIT} "
                 f"WHERE FST_REG_DTM >= ? GROUP BY RULE_ID, ACT_CD", (ago(days=days),))
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        out.setdefault(r["rule_id"], {})[r["action"]] = r["c"]
    return out


def recent_rule_hits(limit: int = 100, rule_id: str | None = None) -> list[dict[str, Any]]:
    if rule_id:
        return query(f"SELECT {_sel(T_HIT)} FROM {T_HIT} WHERE RULE_ID = ? ORDER BY HIT_ID DESC LIMIT ?", (rule_id, limit))
    return query(f"SELECT {_sel(T_HIT)} FROM {T_HIT} ORDER BY HIT_ID DESC LIMIT ?", (limit,))


# --------------------------------------------------------------------------
# ML 모델 등록 · 예측 이력
# --------------------------------------------------------------------------


def ml_models_db() -> list[dict[str, Any]]:
    rows = query(f"SELECT {_sel(T_MLM)} FROM {T_MLM} ORDER BY MODEL_NM")
    return _parsed_rows(rows, lambda r: f"ML 모델 {r['name']}")


def add_ml_model(name: str, body: dict, user_id: str) -> None:
    execute(f"INSERT INTO {T_MLM} (MODEL_NM, BODY_JSON, FST_REG_DTM, FST_REG_ID, LST_CHG_DTM, LST_CHG_ID) "
            f"VALUES (?,?,?,?,?,?)", (name, _j(body), now(), user_id, now(), user_id))


def ml_versions_db() -> list[dict[str, Any]]:
    rows = query(f"SELECT {_sel(T_MLV)} FROM {T_MLV} ORDER BY MODEL_NM, FST_REG_DTM, MODEL_VER")
    return _parsed_rows(rows, lambda r: f"ML 버전 {r['name']}/{r['version']}")


def add_ml_version(name: str, version: str, body: dict, user_id: str) -> None:
    execute(f"INSERT INTO {T_MLV} (MODEL_NM, MODEL_VER, BODY_JSON, FST_REG_DTM, FST_REG_ID) VALUES (?,?,?,?,?)",
            (name, version, _j(body), now(), user_id))


def add_prediction(row: dict[str, Any]) -> int:
    with _lock:
        cur = conn().execute(
            f"""INSERT INTO {T_PRED} (FST_REG_DTM, USR_ID, REQ_ID, MODEL_NM, MODEL_VER, FEAT_JSON, OUT_JSON,
                PRED_VAL, PRED_LABEL, SUCC_YN, ERR_MSG, ELAPSED_MS) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (now(), row["user_id"], row.get("request_id", ""), row["model"], row["version"],
             crypto.enc(_j(row["features"])), _j(row.get("output")), row.get("prediction"),
             row.get("label"), _yn(row["ok"]), row.get("error", ""), row["ms"]),
        )
        conn().commit()
        return int(cur.lastrowid)


def set_actual(pred_id: int, actual: float | None = None, actual_label: str | None = None) -> bool:
    with _lock:
        cur = conn().execute(
            f"UPDATE {T_PRED} SET ACT_VAL = COALESCE(?, ACT_VAL), ACT_LABEL = COALESCE(?, ACT_LABEL), "
            f"ACT_DTM = ? WHERE PRED_ID = ?", (actual, actual_label, now(), pred_id))
        conn().commit()
        return cur.rowcount > 0


def set_actual_for_request(request_id: str, model: str, actual: float | None = None,
                           actual_label: str | None = None) -> int:
    """한 요청(예: 판매글 초안)에서 나온 예측에 나중에 확정된 값을 붙인다."""
    if not request_id:
        return 0
    with _lock:
        cur = conn().execute(
            f"UPDATE {T_PRED} SET ACT_VAL = COALESCE(?, ACT_VAL), ACT_LABEL = COALESCE(?, ACT_LABEL), "
            f"ACT_DTM = ? WHERE REQ_ID = ? AND MODEL_NM = ? AND SUCC_YN = 'Y'",
            (actual, actual_label, now(), request_id, model))
        conn().commit()
        return cur.rowcount


def predictions(model: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    if model:
        rows = query(f"SELECT {_sel(T_PRED)} FROM {T_PRED} WHERE MODEL_NM = ? ORDER BY PRED_ID DESC LIMIT ?", (model, limit))
    else:
        rows = query(f"SELECT {_sel(T_PRED)} FROM {T_PRED} ORDER BY PRED_ID DESC LIMIT ?", (limit,))
    for r in rows:
        try:
            r["features"] = json.loads(crypto.dec(r["features"]) or "{}")
        except Exception:  # noqa: BLE001
            r["features"] = {}
        r["output"] = _none_if_bad(_loads(r["output"], None, f"예측 #{r['id']} output"), None)
    return rows


def ml_metrics(model: str) -> list[dict[str, Any]]:
    """버전별 호출 수 · 오류율 · 평균 지연 · 실제값이 들어온 건의 MAE."""
    rows = query(
        f"""SELECT MODEL_VER AS version, COUNT(*) AS calls,
                  SUM(CASE WHEN SUCC_YN = 'N' THEN 1 ELSE 0 END) AS errors,
                  AVG(ELAPSED_MS) AS avg_ms, AVG(PRED_VAL) AS avg_pred,
                  SUM(CASE WHEN ACT_VAL IS NOT NULL AND SUCC_YN = 'Y' THEN 1 ELSE 0 END) AS labeled,
                  AVG(CASE WHEN ACT_VAL IS NOT NULL AND SUCC_YN = 'Y' THEN ABS(PRED_VAL - ACT_VAL) END) AS mae,
                  AVG(CASE WHEN ACT_VAL IS NOT NULL AND ACT_VAL > 0 AND SUCC_YN = 'Y'
                           THEN ABS(PRED_VAL - ACT_VAL) / ACT_VAL END) AS mape,
                  SUM(CASE WHEN ACT_LABEL IS NOT NULL AND SUCC_YN = 'Y' THEN 1 ELSE 0 END) AS labeled_cls,
                  AVG(CASE WHEN ACT_LABEL IS NOT NULL AND SUCC_YN = 'Y'
                           THEN (CASE WHEN PRED_LABEL = ACT_LABEL THEN 1.0 ELSE 0.0 END) END) AS accuracy
           FROM {T_PRED} WHERE MODEL_NM = ? GROUP BY MODEL_VER ORDER BY MODEL_VER""",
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
                f"DELETE FROM {T_FDBK} WHERE REQ_ID IN (SELECT REQ_ID FROM {T_USE} WHERE FST_REG_DTM < ?)",
                (cut,)).rowcount
            out["audit"] = c.execute(f"DELETE FROM {T_USE} WHERE FST_REG_DTM < ?", (cut,)).rowcount
            out["rule_hit"] = c.execute(f"DELETE FROM {T_HIT} WHERE FST_REG_DTM < ?", (cut,)).rowcount
            out["ml_prediction"] = c.execute(f"DELETE FROM {T_PRED} WHERE FST_REG_DTM < ?", (cut,)).rowcount
        if memory_days > 0:
            out["memory"] = c.execute(f"DELETE FROM {T_MEM} WHERE FST_REG_DTM < ?", (ago(days=memory_days),)).rowcount
        c.commit()
    return out


# --------------------------------------------------------------------------
# 중고장터 학습 데이터 (실제 등록·판매 결과)
# --------------------------------------------------------------------------


def upsert_listing(item_id: str, *, source: str, request_id: str | None = None, category: str | None = None,
                   title: str | None = None, price: int | None = None, sold: bool | None = None,
                   sold_price: int | None = None, deleted: bool | None = None) -> dict[str, Any]:
    """비어 있는 값은 기존 값을 유지한다 (수정 이벤트는 바뀐 것만 와도 된다)."""
    sold_yn, use_yn, t = _yn(sold), _use_yn(deleted), now()
    with _lock:
        c = conn()
        c.execute(
            f"""INSERT INTO {T_SAMP} (ITEM_ID, DRAFT_REQ_ID, CTGY_CD, TITLE, PRICE, SOLD_YN, SOLD_PRICE,
                                      USE_YN, SRC_CD, FST_REG_DTM, LST_CHG_DTM)
               VALUES (?,?,?,?,?,COALESCE(?,'N'),?,COALESCE(?,'Y'),?,?,?)
               ON DUPLICATE KEY UPDATE
                 DRAFT_REQ_ID = COALESCE(VALUES(DRAFT_REQ_ID), DRAFT_REQ_ID),
                 CTGY_CD      = COALESCE(VALUES(CTGY_CD), CTGY_CD),
                 TITLE        = COALESCE(VALUES(TITLE), TITLE),
                 PRICE        = COALESCE(VALUES(PRICE), PRICE),
                 SOLD_YN      = COALESCE(?, SOLD_YN),
                 SOLD_PRICE   = COALESCE(VALUES(SOLD_PRICE), SOLD_PRICE),
                 USE_YN       = COALESCE(?, USE_YN),
                 LST_CHG_DTM  = VALUES(LST_CHG_DTM)""",
            (item_id, request_id, category, title, price, sold_yn, sold_price, use_yn, source, t, t,
             sold_yn, use_yn),
        )
        c.commit()
        row = c.execute(f"SELECT {_sel(T_SAMP)} FROM {T_SAMP} WHERE ITEM_ID = ?", (item_id,)).fetchone()
    return dict(row)


def listing_samples(limit: int = 50_000) -> list[dict[str, Any]]:
    return query(f"SELECT {_sel(T_SAMP)} FROM {T_SAMP} WHERE USE_YN = 'Y' ORDER BY ITEM_ID LIMIT ?", (limit,))


def listing_stats() -> dict[str, Any]:
    rows = query(f"""SELECT CTGY_CD AS category, COUNT(*) AS n,
                           SUM(CASE WHEN SOLD_YN = 'Y' THEN 1 ELSE 0 END) AS sold,
                           SUM(CASE WHEN PRICE > 0 THEN 1 ELSE 0 END) AS priced,
                           SUM(CASE WHEN DRAFT_REQ_ID IS NOT NULL AND DRAFT_REQ_ID != '' THEN 1 ELSE 0 END) AS from_ai
                    FROM {T_SAMP} WHERE USE_YN = 'Y' GROUP BY CTGY_CD ORDER BY n DESC""")
    total = query(f"SELECT COUNT(*) AS n, SUM(CASE WHEN USE_YN = 'N' THEN 1 ELSE 0 END) AS deleted FROM {T_SAMP}")[0]
    return {"total": total["n"] or 0, "deleted": total["deleted"] or 0, "by_category": rows,
            "recent": query(f"SELECT {_sel(T_SAMP, skip=('request_id', 'deleted', 'created_at'))} FROM {T_SAMP} "
                            f"ORDER BY LST_CHG_DTM DESC LIMIT 20")}


# --------------------------------------------------------------------------
# 지식베이스 문서 (관리자 콘솔에서 올린 것. data/docs 파일 문서와 함께 색인된다)
# --------------------------------------------------------------------------


def kb_docs(with_content: bool = False) -> list[dict[str, Any]]:
    skip = () if with_content else ("content",)
    return query(f"SELECT {_sel(T_KBDOC, skip=skip)} FROM {T_KBDOC} WHERE USE_YN = 'Y' ORDER BY KB_NM, DOC_ID")


def kb_doc(doc_id: str) -> dict[str, Any] | None:
    rows = query(f"SELECT {_sel(T_KBDOC)} FROM {T_KBDOC} WHERE DOC_ID = ? AND USE_YN = 'Y'", (doc_id,))
    return rows[0] if rows else None


def save_kb_doc(doc_id: str, kb: str, title: str, content: str, file_name: str | None, user_id: str) -> None:
    """같은 ID 면 덮어쓴다 (삭제했던 문서도 다시 살아난다)."""
    t = now()
    execute(
        f"""INSERT INTO {T_KBDOC} (DOC_ID, KB_NM, DOC_TITLE, FILE_NM, DOC_CNTS, USE_YN,
                                   FST_REG_DTM, FST_REG_ID, LST_CHG_DTM, LST_CHG_ID)
            VALUES (?,?,?,?,?,'Y',?,?,?,?)
            ON DUPLICATE KEY UPDATE KB_NM = VALUES(KB_NM), DOC_TITLE = VALUES(DOC_TITLE),
              FILE_NM = COALESCE(VALUES(FILE_NM), FILE_NM), DOC_CNTS = VALUES(DOC_CNTS), USE_YN = 'Y',
              LST_CHG_DTM = VALUES(LST_CHG_DTM), LST_CHG_ID = VALUES(LST_CHG_ID)""",
        (doc_id, kb, title, file_name, content, t, user_id, t, user_id),
    )


def delete_kb_doc(doc_id: str, user_id: str) -> bool:
    with _lock:
        n = conn().execute(
            f"UPDATE {T_KBDOC} SET USE_YN = 'N', LST_CHG_DTM = ?, LST_CHG_ID = ? WHERE DOC_ID = ? AND USE_YN = 'Y'",
            (now(), user_id, doc_id)).rowcount
    return n > 0


# --------------------------------------------------------------------------
# 파인튜닝 학습 데이터 (입력 문서 → 정답 문서 짝). 본문은 사람이 쓴 글이라 암호화 설정을 따른다
# --------------------------------------------------------------------------

_PAIR_EDITABLE = {"title": "PAIR_TITLE", "src_file": "SRC_FILE_NM", "src": "SRC_CNTS", "tgt_file": "TGT_FILE_NM",
                  "tgt": "TGT_CNTS", "status": "STAT_CD", "split": "SPLIT_CD", "note": "RMK"}
_PAIR_SECRET = ("src", "tgt")


def _pair_out(r: dict[str, Any]) -> dict[str, Any]:
    for k in _PAIR_SECRET:
        if k in r:
            r[k] = crypto.dec(r[k])
    return r


def train_pairs(task: str | None = None, status: str | None = None, split: str | None = None,
                with_content: bool = False) -> list[dict[str, Any]]:
    where, args = ["USE_YN = 'Y'"], []
    for col, v in (("TASK_NM", task), ("STAT_CD", status), ("SPLIT_CD", split)):
        if v:
            where.append(f"{col} = ?"); args.append(v)
    skip = () if with_content else _PAIR_SECRET
    rows = query(f"SELECT {_sel(T_PAIR, skip=skip)} FROM {T_PAIR} WHERE {' AND '.join(where)} ORDER BY PAIR_ID DESC",
                 tuple(args))
    return [_pair_out(r) for r in rows]


def train_pair(pair_id: int) -> dict[str, Any] | None:
    rows = query(f"SELECT {_sel(T_PAIR)} FROM {T_PAIR} WHERE PAIR_ID = ? AND USE_YN = 'Y'", (pair_id,))
    return _pair_out(rows[0]) if rows else None


def add_train_pair(task: str, title: str, src: str, tgt: str, user_id: str, *, src_file: str | None = None,
                   tgt_file: str | None = None, split: str = "TRAIN", source: str = "UPLOAD",
                   note: str | None = None) -> int:
    t = now()
    with _lock:
        cur = conn().execute(
            f"""INSERT INTO {T_PAIR} (TASK_NM, PAIR_TITLE, SRC_FILE_NM, SRC_CNTS, TGT_FILE_NM, TGT_CNTS, SPLIT_CD,
                                      SRC_CD, RMK, FST_REG_DTM, FST_REG_ID, LST_CHG_DTM, LST_CHG_ID)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (task, title, src_file, crypto.enc(src), tgt_file, crypto.enc(tgt), split, source, note,
             t, user_id, t, user_id))
    return int(cur.lastrowid)


def update_train_pair(pair_id: int, changes_: dict[str, Any], user_id: str) -> bool:
    sets, args = [], []
    for k, v in changes_.items():
        if k in _PAIR_EDITABLE and v is not None:
            sets.append(f"{_PAIR_EDITABLE[k]} = ?")
            args.append(crypto.enc(v) if k in _PAIR_SECRET else v)
    if not sets:
        return train_pair(pair_id) is not None
    with _lock:
        n = conn().execute(
            f"UPDATE {T_PAIR} SET {', '.join(sets)}, LST_CHG_DTM = ?, LST_CHG_ID = ? WHERE PAIR_ID = ? AND USE_YN = 'Y'",
            tuple(args + [now(), user_id, pair_id])).rowcount
    return n > 0


def delete_train_pair(pair_id: int, user_id: str) -> bool:
    with _lock:
        n = conn().execute(
            f"UPDATE {T_PAIR} SET USE_YN = 'N', LST_CHG_DTM = ?, LST_CHG_ID = ? WHERE PAIR_ID = ? AND USE_YN = 'Y'",
            (now(), user_id, pair_id)).rowcount
    return n > 0


# --------------------------------------------------------------------------
# RFP 분석 (본문 + 요구사항 목록). 고객 문서라 암호화 설정을 따른다
# --------------------------------------------------------------------------

_RFP_EDITABLE = {"title": "RFP_TITLE", "reqs": "REQ_JSON", "status": "STAT_CD", "progress": "PROG_CNTS"}


def _rfp_out(r: dict[str, Any]) -> dict[str, Any]:
    if "content" in r:
        r["content"] = crypto.dec(r["content"])
    if "reqs" in r:
        raw = crypto.dec(r["reqs"]) if r["reqs"] else ""
        r["reqs"] = json.loads(raw) if raw else []
    return r


def rfps() -> list[dict[str, Any]]:
    rows = query(f"SELECT {_sel(T_RFP, skip=('content',))} FROM {T_RFP} WHERE USE_YN = 'Y' ORDER BY RFP_ID DESC")
    out = []
    for r in rows:
        r = _rfp_out(r)
        r["req_count"] = len(r.pop("reqs"))
        out.append(r)
    return out


def rfp(rfp_id: int, with_content: bool = True) -> dict[str, Any] | None:
    skip = () if with_content else ("content",)
    rows = query(f"SELECT {_sel(T_RFP, skip=skip)} FROM {T_RFP} WHERE RFP_ID = ? AND USE_YN = 'Y'", (rfp_id,))
    return _rfp_out(rows[0]) if rows else None


def add_rfp(title: str, content: str, user_id: str, *, file_name: str | None = None) -> int:
    t = now()
    with _lock:
        cur = conn().execute(
            f"""INSERT INTO {T_RFP} (RFP_TITLE, FILE_NM, RFP_CNTS, REQ_JSON, FST_REG_DTM, FST_REG_ID, LST_CHG_DTM, LST_CHG_ID)
                VALUES (?,?,?,?,?,?,?,?)""",
            (title, file_name, crypto.enc(content), crypto.enc("[]"), t, user_id, t, user_id))
    return int(cur.lastrowid)


def update_rfp(rfp_id: int, changes_: dict[str, Any], user_id: str) -> bool:
    sets, args = [], []
    for k, v in changes_.items():
        if k in _RFP_EDITABLE and v is not None:
            sets.append(f"{_RFP_EDITABLE[k]} = ?")
            args.append(crypto.enc(json.dumps(v, ensure_ascii=False)) if k == "reqs" else v)
    if not sets:
        return rfp(rfp_id, with_content=False) is not None
    with _lock:
        n = conn().execute(
            f"UPDATE {T_RFP} SET {', '.join(sets)}, LST_CHG_DTM = ?, LST_CHG_ID = ? WHERE RFP_ID = ? AND USE_YN = 'Y'",
            tuple(args + [now(), user_id, rfp_id])).rowcount
    return n > 0


def delete_rfp(rfp_id: int, user_id: str) -> bool:
    with _lock:
        n = conn().execute(
            f"UPDATE {T_RFP} SET USE_YN = 'N', LST_CHG_DTM = ?, LST_CHG_ID = ? WHERE RFP_ID = ? AND USE_YN = 'Y'",
            (now(), user_id, rfp_id)).rowcount
    return n > 0
