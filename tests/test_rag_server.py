"""RAG 솔루션 서버: 인증 · 권한 · 문서 넣기/동기화 · 재정렬 · 저장 암호화 · ai-core(HttpRag) 연결."""

from __future__ import annotations

import base64
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient

from app import crypto
from app import rag as rag_mod
from app.config import settings
from rag_server import main as srv
from rag_server import store
from rag_server.engine import SolutionRag
from tests.test_hybrid_rag import SynonymEmbeddings

KEY = "test-rag-key"
H = {"Authorization": f"Bearer {KEY}"}


class FakeReranker:
    """'계정' 이 들어간 조각을 맨 위로 (BM25·벡터 순서와 다르게 해서 재정렬이 실제로 먹는지 본다)."""
    ready = True

    def __init__(self):
        self.calls = 0

    def scores(self, query, texts):
        self.calls += 1
        return [5.0 if "계정" in t else -5.0 for t in texts]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "rag_db_path", tmp_path / "rag.db")
    monkeypatch.setattr(settings, "rag_api_key", KEY)
    monkeypatch.setattr(settings, "rerank_enabled", False)
    store.reset()
    rr = FakeReranker()
    monkeypatch.setattr(srv, "_engine", SolutionRag(reranker=rr, embeddings=SynonymEmbeddings(),
                                                   persist_dir=tmp_path / "vec", background=False))
    with TestClient(srv.app) as c:
        c.reranker = rr
        yield c
    store.reset()


def _put(c, doc_id, kb, content, **kw):
    return c.put(f"/v1/documents/{doc_id}", json={"title": doc_id, "kb": kb, "content": content, **kw}, headers=H)


def test_requires_api_key(client, monkeypatch):
    assert client.post("/v1/search", json={"query": "q", "knowledge_bases": ["kb_hr"]}).status_code == 401
    assert client.get("/v1/documents", headers={"Authorization": "Bearer nope"}).status_code == 401
    monkeypatch.setattr(settings, "rag_api_key", "")
    assert client.get("/v1/documents", headers=H).status_code == 503  # 키 없이 열어 두지 않는다
    assert client.get("/healthz").status_code == 200


def test_put_search_and_kb_permission(client):
    assert _put(client, "HR-1", "kb_hr", "## 퇴직 처리\n퇴직 시 인사팀에 신청서를 낸다.").json()["sections"] == 1
    _put(client, "SEC-1", "kb_restricted", "## 퇴직자 계정\n퇴직자 계정은 즉시 잠근다.")
    r = client.post("/v1/search", json={"query": "퇴사 절차", "knowledge_bases": ["kb_hr"]}, headers=H).json()
    assert [h["doc_id"] for h in r["results"]] == ["HR-1"]  # '퇴사' 글자 없이 벡터로 찾고, 권한 밖 SEC-1 은 안 나옴
    assert client.get("/v1/knowledge_bases", headers=H).json() == {"kb_hr": 1, "kb_restricted": 1}


def test_reranker_reorders_candidates(client):
    _put(client, "HR-1", "kb_hr", "## 퇴직 처리\n퇴직 시 인사팀에 신청서를 낸다.")
    _put(client, "HR-2", "kb_hr", "## 퇴직자 계정 회수\n퇴직 후 계정은 잠근다.")
    r = client.post("/v1/search", json={"query": "퇴직 처리 신청서", "knowledge_bases": ["kb_hr"]}, headers=H).json()
    assert client.reranker.calls == 1 and r["results"][0]["doc_id"] == "HR-2"
    assert 0 < r["results"][0]["score"] <= 1


def test_file_upload_and_validation(client):
    data = base64.b64encode("# 연차\n연차는 하루 단위로 쓴다.".encode()).decode()
    ok = client.put("/v1/documents/HR-9", json={"title": "연차", "kb": "kb_hr", "file_name": "a.md",
                                                 "data_base64": data}, headers=H)
    assert ok.status_code == 200 and ok.json()["sections"] == 1
    bad = client.put("/v1/documents/HR-9", json={"title": "x", "kb": "kb_hr", "file_name": "a.md",
                                                  "data_base64": "%%%"}, headers=H)
    assert bad.status_code == 400
    both = client.put("/v1/documents/HR-9", json={"title": "x", "kb": "kb_hr", "content": "a",
                                                   "file_name": "a.md", "data_base64": data}, headers=H)
    assert both.status_code == 422
    assert client.put("/v1/documents/HR-9", json={"title": "x", "kb": "bad", "content": "a"}, headers=H).status_code == 422
    hwp = client.put("/v1/documents/HR-9", json={"title": "x", "kb": "kb_hr", "file_name": "a.hwp",
                                                  "data_base64": data}, headers=H)
    assert hwp.status_code == 400 and "HWP" in hwp.json()["detail"]


def test_sync_replaces_only_its_source(client):
    _put(client, "OTHER-1", "kb_hr", "## 다른 시스템\n본문", source="erp")
    doc = lambda i: {"doc_id": f"AC-{i}", "title": f"t{i}", "kb": "kb_hr", "content": f"## 절 {i}\n본문 {i}"}  # noqa: E731
    r = client.post("/v1/sync", json={"source": "ai-core", "documents": [doc(1), doc(2)]}, headers=H).json()
    assert r["saved"] == 2
    r = client.post("/v1/sync", json={"source": "ai-core", "documents": [doc(1)]}, headers=H).json()
    assert r["removed"] == 2 and r["saved"] == 1
    assert {d["doc_id"] for d in client.get("/v1/documents", headers=H).json()} == {"AC-1", "OTHER-1"}
    clash = client.post("/v1/sync", json={"source": "ai-core", "documents": [{**doc(1), "doc_id": "OTHER-1"}]}, headers=H)
    assert clash.status_code == 409  # 다른 시스템 문서를 덮어쓰지 않는다
    assert client.delete("/v1/documents/AC-1", headers=H).status_code == 200
    assert client.delete("/v1/documents/AC-1", headers=H).status_code == 404


def test_content_is_encrypted_at_rest(client, monkeypatch):
    monkeypatch.setattr(settings, "data_key", base64.b64encode(b"k" * 32).decode())
    crypto.reset()
    try:
        _put(client, "HR-1", "kb_hr", "## 퇴직 처리\n비밀 본문")
        raw = sqlite3.connect(settings.rag_db_path).execute("SELECT content FROM docs").fetchone()[0]
        assert raw.startswith("enc1:") and "비밀" not in raw
        assert store.docs(with_content=True)[0]["content"].endswith("비밀 본문")
    finally:
        monkeypatch.setattr(settings, "data_key", "")
        crypto.reset()


@pytest.mark.asyncio
async def test_ai_core_http_rag_syncs_and_searches(client, monkeypatch):
    """ai-core 의 HttpRag → 솔루션: 재색인 때 문서를 보내고, 검색은 권한 있는 KB 로만."""
    monkeypatch.setattr(settings, "rag_base_url", "http://rag")
    monkeypatch.setattr(rag_mod.httpx, "post", lambda url, **kw: client.post(url.removeprefix("http://rag"),
                                                                          json=kw["json"], headers=kw["headers"]))
    monkeypatch.setattr(rag_mod.httpx, "get", lambda url, **kw: client.get(url.removeprefix("http://rag"),
                                                                        headers=kw["headers"]))
    real = httpx.AsyncClient
    monkeypatch.setattr(rag_mod.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.ASGITransport(app=srv.app), **kw))
    r = rag_mod.HttpRag(background=False)
    assert r.reindex() > 0
    kbs = r.knowledge_bases()
    assert kbs and all(k.startswith("kb_") for k in kbs)
    some_kb = next(iter(kbs))
    hits = await r.search("규정", [some_kb], 3)
    assert hits and all(h.kb == some_kb for h in hits)
    assert await r.search("규정", [], 3) == []

    monkeypatch.setattr(rag_mod.httpx, "post", lambda *a, **kw: (_ for _ in ()).throw(httpx.ConnectError("down")))
    assert r.reindex() == -1  # 솔루션이 꺼져도 예외 없이 -1
