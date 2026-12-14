"""관리자 기능: 프롬프트 버전관리 · 모델 라우팅 · 사용 이력 · 품질 평가 · 학습 데이터."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import app
from app.prompts import get_prompts

client = TestClient(app)
ADMIN = {"Authorization": "Bearer admin-token"}
VIEWER = {"Authorization": "Bearer viewer-token"}


def _chat(q: str, headers=VIEWER) -> dict:
    r = client.post("/v1/chat", json={"question": q}, headers=headers)
    assert r.status_code == 200
    return r.json()


# --------------------------------------------------------------------------
# 권한 · 입력 검증
# --------------------------------------------------------------------------


def test_every_admin_api_is_admin_only():
    for path in ["/admin/api/overview", "/admin/api/prompts", "/admin/api/models",
                 "/admin/api/eval/sets", "/admin/api/changes", "/admin/api/finetune/preview",
                 "/admin/api/logs.csv"]:
        assert client.get(path, headers=VIEWER).status_code == 403, path
        assert client.get(path).status_code == 401, path
    assert client.post("/admin/api/prompts/answer/versions", json={"system": "x"},
                       headers=VIEWER).status_code == 403


def test_input_validation():
    assert client.post("/admin/api/prompts/answer/versions", json={"system": "x" * 20_001},
                       headers=ADMIN).status_code == 422
    assert client.post("/admin/api/prompts/nope/versions", json={"system": "x", "user": "y"},
                       headers=ADMIN).status_code == 404
    assert client.get("/admin/api/logs?limit=9999", headers=ADMIN).status_code == 422
    assert client.post("/admin/api/eval/run", json={"eval_set": "../golden"}, headers=ADMIN).status_code == 404


# --------------------------------------------------------------------------
# 프롬프트 버전관리
# --------------------------------------------------------------------------


def test_prompt_version_lifecycle():
    info = {p["name"]: p for p in client.get("/admin/api/prompts", headers=ADMIN).json()}
    assert "answer" in info
    before = info["answer"]["active"]
    base = client.get(f"/admin/api/prompts/answer/{before}", headers=ADMIN).json()

    # 새 버전: 기존 변수({{question}} 등)를 빼먹으면 경고가 온다
    r = client.post("/admin/api/prompts/answer/versions", headers=ADMIN,
                    json={"system": base["system"] + "\n답변은 세 줄 이내로.", "user": "질문만: {{question}}",
                          "note": "짧게"})
    assert r.status_code == 200, r.text
    new = r.json()["version"]
    assert new not in info["answer"]["versions"]
    assert isinstance(r.json()["warnings"], list)

    # 아직 적용 전: 적용 버전은 그대로
    assert get_prompts().active("answer") == before

    # 비교
    diff = client.get(f"/admin/api/prompts/answer/diff?a={before}&b={new}", headers=ADMIN).text
    assert "+답변은 세 줄 이내로." in diff

    # 시험 실행 (mock 모델)
    t = client.post(f"/admin/api/prompts/answer/{new}/test", headers=ADMIN,
                    json={"variables": {"question": "연차는?"}})
    assert t.status_code == 200 and t.json()["version"] == new and t.json()["output"]

    # 적용 → 실제 요청에 반영
    a = client.post(f"/admin/api/prompts/answer/active?version={new}", headers=ADMIN).json()
    assert a["previous"] == before
    assert any(p == f"answer/{new}" for p in _chat("비밀번호 규칙")["prompt_versions"])

    # 다시 읽어도(DB 에 저장되어) 유지된다
    get_prompts().reload()
    assert get_prompts().active("answer") == new
    detail = next(d for d in client.get("/admin/api/prompts", headers=ADMIN).json()
                  if d["name"] == "answer")["detail"]
    assert next(d for d in detail if d["version"] == new)["source"] == "admin"

    # 이력
    hist = client.get("/admin/api/prompts/answer/history", headers=ADMIN).json()
    assert {h["action"] for h in hist} >= {"create", "activate"}

    # 원래대로
    client.post(f"/admin/api/prompts/answer/active?version={before}", headers=ADMIN)
    assert get_prompts().active("answer") == before


def test_activate_unknown_version_is_404():
    assert client.post("/admin/api/prompts/answer/active?version=v999", headers=ADMIN).status_code == 404


def test_eval_override_does_not_change_active_version():
    active = get_prompts().active("answer")
    base = get_prompts().get("answer", active)
    other = client.post("/admin/api/prompts/answer/versions", headers=ADMIN,
                        json={"system": base.system, "user": base.user, "note": "평가용"}).json()["version"]
    r = client.post("/admin/api/eval/run", headers=ADMIN,
                    json={"eval_set": "golden", "overrides": {"answer": other}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["overrides"] == {"answer": other}
    used = {p for c in body["results"] for p in c["prompt_versions"]}
    assert f"answer/{other}" in used and f"answer/{active}" not in used
    assert get_prompts().active("answer") == active  # 실행 후에도 적용 버전은 그대로

    runs = client.get("/admin/api/eval/runs", headers=ADMIN).json()
    assert runs[0]["id"] == body["id"]
    assert client.get(f"/admin/api/eval/runs/{body['id']}", headers=ADMIN).json()["results"]


def test_eval_sets_listing():
    sets = {s["name"]: s for s in client.get("/admin/api/eval/sets", headers=ADMIN).json()}
    assert sets["golden"]["available"] is True and sets["golden"]["cases"] > 0
    assert "dangdang_chat" in sets


# --------------------------------------------------------------------------
# 모델 (LLM 버전관리)
# --------------------------------------------------------------------------


def test_model_route_override_and_reset():
    m = client.get("/admin/api/models", headers=ADMIN).json()
    assert m["mode"] == "mock" and {r["purpose"] for r in m["routes"]} >= {"answer", "classify", "fallback"}
    default = next(r for r in m["routes"] if r["purpose"] == "summarize")["default"]

    r = client.put("/admin/api/models/summarize", json={"model": "test-model-x"}, headers=ADMIN).json()
    assert r["to"] == "test-model-x"
    route = next(x for x in client.get("/admin/api/models", headers=ADMIN).json()["routes"]
                 if x["purpose"] == "summarize")
    assert route["effective"] == "test-model-x" and route["override"] == "test-model-x"

    # 빈 값이면 기본값으로
    r = client.put("/admin/api/models/summarize", json={"model": ""}, headers=ADMIN).json()
    assert r["to"] == default
    hist = client.get("/admin/api/models", headers=ADMIN).json()["history"]
    assert hist[0]["target"] == "summarize"


def test_model_route_unknown_purpose():
    assert client.put("/admin/api/models/nope", json={"model": "x"}, headers=ADMIN).status_code == 404


# --------------------------------------------------------------------------
# 사용 이력 · 품질 · 학습 데이터
# --------------------------------------------------------------------------


def test_log_search_detail_and_csv():
    a = _chat("연차휴가는 며칠인가요 zqxw-marker")
    client.post("/v1/feedback", json={"request_id": a["request_id"], "score": 1, "comment": "좋음"}, headers=VIEWER)

    j = client.get("/admin/api/logs?q=zqxw-marker", headers=ADMIN).json()
    assert j["total"] == 1 and j["rows"][0]["request_id"] == a["request_id"]
    assert j["rows"][0]["feedback"] == 1
    assert client.get("/admin/api/logs?q=zqxw-marker&score=-1", headers=ADMIN).json()["total"] == 0
    assert client.get("/admin/api/logs?q=zqxw-marker&user=viewer", headers=ADMIN).json()["total"] >= 0
    assert client.get("/admin/api/logs?q=zqxw-marker&until=2000-01-01", headers=ADMIN).json()["total"] == 0

    d = client.get(f"/admin/api/logs/{a['request_id']}", headers=ADMIN).json()
    assert d["feedback"][0]["comment"] == "좋음"
    assert client.get("/admin/api/logs/does-not-exist", headers=ADMIN).status_code == 404

    csv = client.get("/admin/api/logs.csv?q=zqxw-marker", headers=ADMIN)
    assert csv.status_code == 200 and "text/csv" in csv.headers["content-type"]
    lines = csv.content.decode("utf-8-sig").strip().splitlines()
    assert lines[0].startswith("ts,request_id") and len(lines) >= 2


def test_csv_blocks_formula_injection():
    a = _chat("=HYPERLINK(\"http://x\") 연차 규정")
    text = client.get(f"/admin/api/logs.csv?q={'HYPERLINK'}", headers=ADMIN).content.decode("utf-8-sig")
    assert a["request_id"] in text
    assert ",=HYPERLINK" not in text and "'=HYPERLINK" in text


def test_quality_groups_by_prompt_and_model():
    q = client.get("/admin/api/quality", headers=ADMIN).json()
    assert q["groups"] and {"prompt", "model", "count", "up", "down"} <= set(q["groups"][0])


def test_finetune_export_only_positive():
    good = _chat("비밀번호 변경 주기 ft-good")
    bad = _chat("비밀번호 길이 ft-bad")
    client.post("/v1/feedback", json={"request_id": good["request_id"], "score": 1}, headers=VIEWER)
    client.post("/v1/feedback", json={"request_id": bad["request_id"], "score": -1}, headers=VIEWER)

    r = client.get("/admin/api/finetune/export.jsonl", headers=ADMIN)
    assert r.status_code == 200
    items = [json.loads(x) for x in r.text.splitlines() if x.strip()]
    ids = {i["meta"]["request_id"] for i in items}
    assert good["request_id"] in ids and bad["request_id"] not in ids
    assert items[0]["messages"][0]["role"] == "user" and items[0]["messages"][1]["role"] == "assistant"

    changes = client.get("/admin/api/changes?kind=finetune", headers=ADMIN).json()
    assert changes and changes[0]["action"] == "export"


def test_overview_dashboard():
    o = client.get("/admin/api/overview", headers=ADMIN).json()
    assert {"stats", "quality", "llm", "rag", "workflows", "changes"} <= set(o)
    assert o["llm"]["ok"] is True
