"""사용자 화면(/app)과 그 화면이 쓰는 /v1 API, 관리자 검색 점검 API."""

from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
ADMIN = {"Authorization": "Bearer admin-token"}
VIEWER = {"Authorization": "Bearer viewer-token"}


def test_root_goes_to_user_app_with_csp():
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/app"
    r = client.get("/app")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "default-src" in r.headers.get("content-security-policy", "")


def test_doc_types_follow_workflow_permission():
    assert client.get("/v1/doc-types").status_code == 401
    types = client.get("/v1/doc-types", headers=ADMIN).json()
    assert types and all(t["type"] and t["title"] for t in types)
    assert not any(t["type"].startswith("doc_") for t in types)


def test_user_convert_and_xlsx():
    md = base64.b64encode("## 화면\n내용\n".encode()).decode()
    r = client.post("/v1/convert", json={"filename": "a.md", "content_b64": md}, headers=ADMIN)
    assert r.status_code == 200 and "화면" in r.json()["markdown"]
    r = client.post("/v1/export/xlsx", json={"markdown": "| a | b |\n|---|---|\n| 1 | 2 |", "filename": "x"}, headers=ADMIN)
    assert r.status_code == 200 and r.content[:2] == b"PK"
    assert client.post("/v1/export/xlsx", json={"markdown": "x"}).status_code == 401


def test_rag_inspection_admin_only():
    for path in ("/admin/api/rag/status", "/admin/api/rag/chunks?doc_id=x"):
        assert client.get(path, headers=VIEWER).status_code == 403, path
    assert client.post("/admin/api/rag/search", json={"query": "연차"}, headers=VIEWER).status_code == 403

    s = client.get("/admin/api/rag/status", headers=ADMIN).json()
    assert s["mode"] and s["chunks"] > 0 and s["knowledge_bases"]

    r = client.post("/admin/api/rag/search", json={"query": "연차는 며칠인가요", "top_k": 3}, headers=ADMIN).json()
    hits = r["hybrid"]["hits"]
    assert 0 < len(hits) <= 3 and {"doc_id", "title", "section", "kb", "score", "snippet"} <= hits[0].keys()

    chunks = client.get(f"/admin/api/rag/chunks?doc_id={hits[0]['doc_id']}", headers=ADMIN).json()
    assert chunks and all(c["chars"] > 0 for c in chunks)
    assert client.post("/admin/api/rag/search", json={"query": "x", "kbs": ["../etc"]}, headers=ADMIN).status_code == 422
