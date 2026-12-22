"""DB 스키마 표준(TB_AI_*, 대문자 약어, 주석) · 예전 테이블 이관 · 날짜 필터."""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timedelta
from urllib.parse import urlparse

import pymysql
import pytest
from fastapi.testclient import TestClient

from app import store
from app.config import settings
from app.main import app

client = TestClient(app)
ADMIN = {"Authorization": "Bearer admin-token"}
VIEWER = {"Authorization": "Bearer viewer-token"}


# --------------------------------------------------------------------------
# 이름·주석 표준
# --------------------------------------------------------------------------


def test_schema_follows_naming_standard():
    store.ping()
    tables = store.query("SELECT TABLE_NAME AS t, TABLE_COMMENT AS c, TABLE_COLLATION AS col "
                         "FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE() ORDER BY 1")
    assert len(tables) == 13
    for t in tables:
        assert re.fullmatch(r"TB_AI_[A-Z0-9_]+_[MFH]", t["t"]), f"테이블 이름 규칙 위반: {t['t']}"
        assert t["c"].strip(), f"테이블 주석 없음: {t['t']}"
        assert t["col"].startswith("utf8mb4"), t["t"]
    cols = store.query("SELECT TABLE_NAME AS t, COLUMN_NAME AS n, COLUMN_COMMENT AS c "
                       "FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = DATABASE()")
    for c in cols:
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", c["n"]), f"컬럼 이름 규칙 위반: {c['t']}.{c['n']}"
        assert c["c"].strip(), f"컬럼 주석 없음: {c['t']}.{c['n']}"
    # 시각 컬럼은 DATETIME, 여부 컬럼은 CHAR(1)
    bad = store.query(
        "SELECT TABLE_NAME AS t, COLUMN_NAME AS n, COLUMN_TYPE AS ty FROM information_schema.COLUMNS "
        "WHERE TABLE_SCHEMA = DATABASE() AND ((COLUMN_NAME LIKE '%\\_DTM' AND DATA_TYPE <> 'datetime') "
        "OR (COLUMN_NAME LIKE '%\\_YN' AND COLUMN_TYPE <> 'char(1)'))")
    assert not bad, bad
    # 인덱스 이름: IDX_<테이블>_NN
    idx = store.query("SELECT DISTINCT TABLE_NAME AS t, INDEX_NAME AS i FROM information_schema.STATISTICS "
                      "WHERE TABLE_SCHEMA = DATABASE() AND INDEX_NAME <> 'PRIMARY'")
    for i in idx:
        assert re.fullmatch(rf"(IDX|UK)_{i['t']}_\d\d", i["i"]), f"인덱스 이름 규칙 위반: {i['t']}.{i['i']}"


def test_python_keys_are_unchanged_by_renaming():
    """DB 이름이 바뀌어도 응답에 나가는 키는 그대로다."""
    r = client.post("/v1/chat", json={"question": "연차는 며칠인가요"}, headers=VIEWER).json()
    row = client.get(f"/admin/api/logs/{r['request_id']}", headers=ADMIN).json()
    for k in ("request_id", "ts", "user_id", "user_role", "workflow", "question", "answer", "citations", "steps",
              "prompt_versions", "model", "degraded", "prompt_tokens", "completion_tokens", "latency_ms",
              "feedback", "rule_hits"):
        assert k in row, k
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", row["ts"]) and row["degraded"] in (0, 1, False, True)


# --------------------------------------------------------------------------
# 예전 테이블 → TB_AI_* 이관
# --------------------------------------------------------------------------

LEGACY_DDL = [
    "CREATE TABLE audit_log (request_id VARCHAR(64) PRIMARY KEY, ts VARCHAR(40), user_id VARCHAR(255), user_role VARCHAR(50),"
    " session_id VARCHAR(255), workflow VARCHAR(100), question MEDIUMTEXT, answer MEDIUMTEXT, kbs TEXT, citations MEDIUMTEXT,"
    " masked TEXT, steps MEDIUMTEXT, prompt_versions TEXT, model VARCHAR(200), degraded TINYINT, prompt_tokens INT,"
    " completion_tokens INT, llm_calls INT, latency_ms DOUBLE)",
    "CREATE TABLE change_log (id BIGINT AUTO_INCREMENT PRIMARY KEY, ts VARCHAR(40), user_id VARCHAR(255), kind VARCHAR(50),"
    " target VARCHAR(255), action VARCHAR(50), detail MEDIUMTEXT)",
    "CREATE TABLE rule_def (id VARCHAR(64) PRIMARY KEY, body MEDIUMTEXT, deleted TINYINT, version INT,"
    " changed_by VARCHAR(255), changed_at VARCHAR(40))",
    "CREATE TABLE listing_sample (item_id VARCHAR(64) PRIMARY KEY, request_id VARCHAR(64), category VARCHAR(20),"
    " title VARCHAR(255), price INT, sold TINYINT, sold_price INT, deleted TINYINT, source VARCHAR(20),"
    " created_at VARCHAR(40), updated_at VARCHAR(40))",
    "CREATE TABLE ml_prediction (id BIGINT AUTO_INCREMENT PRIMARY KEY, ts VARCHAR(40), user_id VARCHAR(255),"
    " request_id VARCHAR(64), model VARCHAR(64), version VARCHAR(30), features MEDIUMTEXT, output MEDIUMTEXT,"
    " prediction DOUBLE, label VARCHAR(100), ok TINYINT, error TEXT, ms DOUBLE, actual DOUBLE, actual_at VARCHAR(40),"
    " actual_label VARCHAR(100))",
    "CREATE TABLE setting_override (`key` VARCHAR(191) PRIMARY KEY, value TEXT, changed_by VARCHAR(255), changed_at VARCHAR(40))",
    "CREATE TABLE ml_version (name VARCHAR(64), version VARCHAR(30), body LONGTEXT, created_by VARCHAR(255),"
    " created_at VARCHAR(40), PRIMARY KEY (name, version))",
]


@pytest.fixture
def legacy_schema():
    """예전 이름의 테이블이 든 임시 스키마를 만들고, 끝나면 지운다."""
    u = urlparse(os.environ["AICORE_DB_URL"])
    name = f"ai_test_{uuid.uuid4().hex[:8]}_lg"
    assert name.startswith("ai_test_")
    admin = pymysql.connect(host=u.hostname, port=u.port or 3306, user="aicore", password=settings.db_password,
                            charset="utf8mb4", autocommit=True)
    with admin.cursor() as cur:
        cur.execute(f"CREATE DATABASE `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
    c = store._MySQL(f"mysql://aicore@{u.hostname}:{u.port or 3306}/{name}", settings.db_password)
    try:
        for ddl in LEGACY_DDL:
            c.execute(ddl)
        yield c
    finally:
        c.close()
        with admin.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS `{name}`")
        admin.close()


def test_legacy_tables_are_migrated_once(legacy_schema):
    c = legacy_schema
    c.execute("INSERT INTO audit_log VALUES ('r1', '2026-12-15T04:24:36+00:00', 'U1', 'viewer', 's1', 'rag_qa', 'q', 'a',"
              " '[]', '[]', '[]', '[]', '[\"answer/v1\"]', 'm', 1, 10, 20, 1, 12.5)")
    c.execute("INSERT INTO change_log (id, ts, user_id, kind, target, action, detail) VALUES"
              " (7, '2026-12-14T15:00:00+09:00', 'U9001', 'prompt', 'answer', 'activate', '{}')")
    c.execute("INSERT INTO rule_def VALUES ('R1', '{}', 1, 3, 'U9001', '2026-12-15T00:00:00+00:00')")
    c.execute("INSERT INTO rule_def VALUES ('R2', '{}', 0, 1, 'U9001', '2026-12-15T00:00:00+00:00')")
    c.execute("INSERT INTO listing_sample VALUES ('i1', 'req1', 'WEAR', '니트', 9000, 1, 8500, 0, 'import',"
              " '2026-12-14T10:00:00+09:00', '2026-12-14T11:00:00+09:00')")
    c.execute("INSERT INTO listing_sample VALUES ('i2', NULL, 'TOY', '공', 3000, 0, NULL, 1, 'event',"
              " '2026-12-14T10:00:00+09:00', '2026-12-14T10:00:00+09:00')")
    c.execute("INSERT INTO ml_prediction (id, ts, user_id, request_id, model, version, prediction, label, ok, ms, actual,"
              " actual_at) VALUES (5, '2026-12-15T01:00:00+00:00', 'U1', 'req1', 'listing_price', 't1', 9100, NULL, 1, 3.5,"
              " 8500, '2026-12-15T02:00:00+00:00')")
    c.execute("INSERT INTO setting_override VALUES ('ml.active.listing_category', 't2', 'U9001', '2026-12-14T08:18:00+00:00')")
    c.execute("INSERT INTO ml_version VALUES ('listing_category', 't2', '{\"kind\": \"trained\"}', 'U9001',"
              " '2026-12-14T08:18:00+00:00')")

    for ddl in store._schema_statements():
        c.execute(ddl)
    moved = store._migrate_legacy(c)
    assert moved == {"audit_log": 1, "change_log": 1, "rule_def": 2, "listing_sample": 2, "ml_prediction": 1,
                     "setting_override": 1, "ml_version": 1}

    a = c.execute("SELECT * FROM TB_AI_USE_H").fetchone()
    assert a["REQ_ID"] == "r1" and a["DEGRADED_YN"] == "Y" and a["PROMPT_TKN_CNT"] == 10 and a["LATENCY_MS"] == 12.5
    assert a["FST_REG_DTM"] == "2026-12-15T13:24:36"          # UTC 04:24 → KST 13:24
    assert c.execute("SELECT FST_REG_DTM AS d FROM TB_AI_CHG_H WHERE CHG_ID = 7").fetchone()["d"] == "2026-12-14T15:00:00"
    rules = {r["RULE_ID"]: r for r in c.execute("SELECT * FROM TB_AI_RULE_M").fetchall()}
    assert rules["R1"]["USE_YN"] == "N" and rules["R1"]["RULE_VER"] == 3 and rules["R2"]["USE_YN"] == "Y"
    s = {r["ITEM_ID"]: r for r in c.execute("SELECT * FROM TB_AI_MKT_SAMPLE_F").fetchall()}
    assert s["i1"]["SOLD_YN"] == "Y" and s["i1"]["SOLD_PRICE"] == 8500 and s["i1"]["DRAFT_REQ_ID"] == "req1"
    assert s["i2"]["SOLD_YN"] == "N" and s["i2"]["USE_YN"] == "N"
    p = c.execute("SELECT * FROM TB_AI_ML_PRED_H WHERE PRED_ID = 5").fetchone()
    assert p["SUCC_YN"] == "Y" and p["ACT_VAL"] == 8500 and p["ACT_DTM"] == "2026-12-15T11:00:00"
    assert c.execute("SELECT SET_VAL AS v FROM TB_AI_SETTING_M WHERE SET_KEY = 'ml.active.listing_category'").fetchone()["v"] == "t2"

    # 옛 테이블은 지우지 않고 이름만 바꿔 둔다 → 두 번째 실행은 아무것도 하지 않는다
    names = {r["n"] for r in c.execute("SELECT TABLE_NAME AS n FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE()").fetchall()}
    assert "ZZ_LEGACY_audit_log" in names and "audit_log" not in names
    assert c.execute("SELECT COUNT(*) AS n FROM ZZ_LEGACY_audit_log").fetchone()["n"] == 1
    assert store._migrate_legacy(c) == {}
    assert c.execute("SELECT COUNT(*) AS n FROM TB_AI_USE_H").fetchone()["n"] == 1
    # 이관 기록이 변경 이력에 남는다
    log = c.execute("SELECT ACT_CD AS a FROM TB_AI_CHG_H WHERE TARGET_NM = 'db'").fetchall()
    assert [x["a"] for x in log] == ["migrate"]


# --------------------------------------------------------------------------
# 날짜 필터 (DATETIME)
# --------------------------------------------------------------------------


def test_log_date_filters():
    client.post("/v1/chat", json={"question": "날짜 필터 확인 datefilter-77"}, headers=VIEWER)
    d0 = datetime.now(store.KST).date()
    q = "/admin/api/logs?q=datefilter-77"
    assert client.get(f"{q}&until={d0}", headers=ADMIN).json()["total"] == 1                      # 날짜만 주면 그날 끝까지 포함
    assert client.get(f"{q}&until={d0 - timedelta(days=1)}", headers=ADMIN).json()["total"] == 0
    assert client.get(f"{q}&since={d0}", headers=ADMIN).json()["total"] == 1
    assert client.get(f"{q}&since={d0 + timedelta(days=1)}", headers=ADMIN).json()["total"] == 0
    assert client.get(f"{q}&since={d0}T00:00:00%2B09:00", headers=ADMIN).json()["total"] == 1     # 시간대가 붙어도 된다
    assert client.get("/admin/api/logs?since=abc", headers=ADMIN).status_code == 422
    assert client.get("/admin/api/logs.csv?until=2026-13-45", headers=ADMIN).status_code == 422
    assert client.get("/admin/api/quality?since=abc", headers=ADMIN).status_code == 422
    assert client.get(f"/admin/api/quality?since={d0}", headers=ADMIN).status_code == 200


# --------------------------------------------------------------------------
# 손으로 값이 망가져도 재색인(설정 다시읽기)이 멈추지 않는다
# --------------------------------------------------------------------------


def _versions(name: str) -> list[str]:
    return [v["version"] for m in client.get("/admin/api/ml/models", headers=ADMIN).json()
            if m["name"] == name for v in m["versions"]]


def test_reload_survives_a_hand_edited_row():
    """DBeaver 에서 JSON 칸을 '₩' 한 글자로 바꿔 저장한 사고: 그 행만 건너뛰고 나머지는 그대로여야 한다."""
    ok = client.post("/admin/api/ml/models/listing_category/versions", headers=ADMIN,
                     json={"version": "keep-1", "kind": "http", "endpoint": "http://localhost:9/x"})
    assert ok.status_code == 200, ok.text
    store.execute("INSERT INTO TB_AI_ML_VER_M (MODEL_NM, MODEL_VER, BODY_JSON, FST_REG_ID) "
                  "VALUES ('listing_category', 'bad-1', '₩', 'test')")
    store.execute("INSERT INTO TB_AI_RULE_M (RULE_ID, BODY_JSON, RULE_VER, USE_YN, FST_REG_ID, LST_CHG_ID) "
                  "VALUES ('BAD-RULE', '₩', 1, 'Y', 'test', 'test')")
    try:
        r = client.post("/admin/api/reload", headers=ADMIN)
        assert r.status_code == 200, r.text
        assert "keep-1" in _versions("listing_category") and "bad-1" not in _versions("listing_category")
        rules = client.get("/admin/api/rules", headers=ADMIN)
        assert rules.status_code == 200 and "BAD-RULE" not in [x["id"] for x in rules.json()["rules"]]
        assert client.get("/admin/api/rules/G-INJ-01", headers=ADMIN).status_code == 200   # 기본 규칙은 그대로
    finally:
        store.execute("DELETE FROM TB_AI_ML_VER_M WHERE MODEL_VER IN ('bad-1', 'keep-1')")
        store.execute("DELETE FROM TB_AI_RULE_M WHERE RULE_ID = 'BAD-RULE'")
        client.post("/admin/api/reload", headers=ADMIN)


def test_failed_reload_keeps_the_current_state(monkeypatch):
    """다시 읽다가 실패해도 목록이 반쯤 비지 않고 지금 상태가 그대로 남는다."""
    from app.ml import get_ml
    from app.rules import get_rules

    assert client.post("/admin/api/ml/models/listing_category/versions", headers=ADMIN,
                       json={"version": "keep-2", "kind": "http", "endpoint": "http://localhost:9/x"}).status_code == 200
    ml_before = {n: sorted(m["versions"]) for n, m in get_ml().models.items()}
    rules_before = list(get_rules().rules)
    assert "keep-2" in ml_before["listing_category"] and rules_before

    def boom():
        raise RuntimeError("DB 연결 끊김")

    monkeypatch.setattr(store, "ml_versions_db", boom)
    monkeypatch.setattr(store, "rule_defs_db", boom)
    with pytest.raises(RuntimeError):
        get_ml().reload()
    with pytest.raises(RuntimeError):
        get_rules().reload()
    assert {n: sorted(m["versions"]) for n, m in get_ml().models.items()} == ml_before
    assert list(get_rules().rules) == rules_before
    monkeypatch.undo()
    store.execute("DELETE FROM TB_AI_ML_VER_M WHERE MODEL_VER = 'keep-2'")
    get_ml().reload()
