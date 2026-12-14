from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
VIEWER = {"Authorization": "Bearer viewer-token"}
ANALYST = {"Authorization": "Bearer analyst-token"}
ADMIN = {"Authorization": "Bearer admin-token"}


def test_auth_required():
    assert client.post("/v1/chat", json={"question": "안녕"}).status_code == 401
    assert client.post("/v1/chat", json={"question": "안녕"},
                       headers={"Authorization": "Bearer nope"}).status_code == 401


def test_chat_returns_answer_with_citation_and_steps():
    r = client.post("/v1/chat", json={"question": "비밀번호 규칙이 어떻게 되나요"}, headers=VIEWER)
    assert r.status_code == 200
    body = r.json()
    assert body["workflow"] == "rag_qa"
    assert any(c["doc_id"] == "POL-001" for c in body["citations"])
    assert [s["id"] for s in body["steps"]] == ["route", "search", "answer"]
    assert body["answer"]


def test_workflow_permission_is_enforced():
    r = client.post("/v1/chat", json={"question": "요약해줘", "workflow": "doc_report"}, headers=VIEWER)
    assert r.status_code == 403
    assert client.post("/v1/chat", json={"question": "정보보안 검토", "workflow": "doc_report"},
                       headers=ANALYST).status_code == 200


def test_unknown_workflow_is_404():
    r = client.post("/v1/chat", json={"question": "x", "workflow": "nope"}, headers=ADMIN)
    assert r.status_code == 404


def test_kb_permission_changes_the_answer_source():
    """같은 질문이라도 권한에 따라 근거가 달라야 한다."""
    q = {"question": "모의 침투 점검은 얼마나 자주 하나요"}
    viewer = client.post("/v1/chat", json=q, headers=VIEWER).json()
    admin = client.post("/v1/chat", json=q, headers=ADMIN).json()
    assert all(c["doc_id"] != "SEC-001" for c in viewer["citations"])
    assert any(c["doc_id"] == "SEC-001" for c in admin["citations"])


def test_pii_is_masked_in_response_and_log():
    r = client.post("/v1/chat", json={"question": "주민번호 780101-1234567 처리 절차"}, headers=VIEWER)
    body = r.json()
    assert "RRN" in body["masked"]
    assert "780101-1234567" not in body["answer"]
    logs = client.get("/admin/api/logs?limit=20", headers=ADMIN).json()["rows"]
    row = next(x for x in logs if x["request_id"] == body["request_id"])
    assert "780101-1234567" not in row["question"]  # 이력에도 원문을 남기지 않는다


def test_direct_workflow_run():
    r = client.post("/v1/workflows/summarize/run",
                    json={"inputs": {"question": "요약해줘", "text": "가 나 다 라 마"}},
                    headers=ANALYST)
    assert r.status_code == 200
    assert r.json()["workflow"] == "summarize"


def test_stream_emits_steps_tokens_and_final():
    with client.stream("POST", "/v1/chat/stream",
                       json={"question": "보안 사고 신고 기한"}, headers=VIEWER) as r:
        assert r.status_code == 200
        types = []
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            types.append(json.loads(payload)["type"])
    assert "step" in types and "token" in types and types[-1] == "final"


def test_memory_is_kept_per_session_and_clearable():
    client.post("/v1/chat", json={"question": "연차는 며칠인가요", "session_id": "s1"}, headers=ADMIN)
    assert client.delete("/v1/sessions/s1/memory", headers=ADMIN).json()["ok"]


def test_admin_endpoints_are_role_gated():
    assert client.get("/admin/api/logs", headers=VIEWER).status_code == 403
    assert client.get("/admin/api/logs", headers=ADMIN).status_code == 200
    assert client.get("/admin/api/workflows", headers=ADMIN).status_code == 200


def test_workflow_listing_filters_by_role():
    names = [w["name"] for w in client.get("/v1/workflows", headers=VIEWER).json()]
    assert names == ["rag_qa"]
    assert "agent_qa" in [w["name"] for w in client.get("/v1/workflows", headers=ANALYST).json()]


def test_readyz_and_metrics():
    body = client.get("/readyz").json()
    assert body["llm"]["ok"] is True and body["rag"]["chunks"] > 0
    text = client.get("/metrics").text
    assert "aicore_requests_total" in text
