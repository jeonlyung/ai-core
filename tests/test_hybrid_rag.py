"""하이브리드 RAG: BM25 가 못 찾는 '뜻이 같은 다른 단어'를 벡터가 찾아오는지, 권한·장애 대비가 지켜지는지."""

from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings

from app.rag import HybridRag

# 같은 뜻의 단어를 같은 축에 둔 가짜 임베딩 (실제 bge-m3 대신, 결과가 매번 같게)
AXES = [("퇴사", "퇴직"), ("휴가", "연차"), ("보안", "침투")]


class SynonymEmbeddings(Embeddings):
    def _one(self, t: str) -> list[float]:
        v = [float(any(w in t for w in ws)) for ws in AXES]
        return v if any(v) else [0.01, 0.01, 0.01]

    def embed_documents(self, texts):
        return [self._one(t) for t in texts]

    def embed_query(self, text):
        return self._one(text)


class BrokenEmbeddings(SynonymEmbeddings):
    def embed_documents(self, texts):
        raise ConnectionError("ollama down")


def _docs(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "HR-1.md").write_text("---\nkb: kb_hr\n---\n## 퇴직 처리\n퇴직 시 인사팀에 신청서를 낸다.\n", encoding="utf-8")
    (d / "HR-2.md").write_text("---\nkb: kb_hr\n---\n## 연차 사용\n연차는 하루 단위로 쓴다.\n", encoding="utf-8")
    (d / "SEC-1.md").write_text("---\nkb: kb_restricted\n---\n## 퇴직자 계정\n퇴직자 계정은 즉시 잠근다.\n", encoding="utf-8")
    return d


def _rag(tmp_path, emb=None):
    return HybridRag(_docs(tmp_path), embeddings=emb or SynonymEmbeddings(),
                     persist_dir=tmp_path / "vec", background=False)


@pytest.mark.asyncio
async def test_vector_finds_synonym_that_bm25_misses(tmp_path, monkeypatch):
    monkeypatch.setattr("app.rag.load_db_documents", lambda: [])
    rag = _rag(tmp_path)
    assert rag.vector_ready and rag.vector_count == 3
    hits = await rag.search("퇴사 방법", ["kb_hr"], 3)
    assert hits and hits[0].doc_id == "HR-1"  # '퇴사' 글자는 문서에 없다


@pytest.mark.asyncio
async def test_vector_respects_kb_permission(tmp_path, monkeypatch):
    monkeypatch.setattr("app.rag.load_db_documents", lambda: [])
    rag = _rag(tmp_path)
    assert all(c.kb == "kb_hr" for c in await rag.search("퇴사 계정", ["kb_hr"], 5))
    assert await rag.search("퇴사", [], 5) == []


@pytest.mark.asyncio
async def test_reindex_embeds_only_changes_and_drops_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr("app.rag.load_db_documents", lambda: [])
    rag = _rag(tmp_path)
    (rag.docs_dir / "HR-2.md").unlink()
    rag.reindex()
    assert rag.vector_count == 2 and len(rag._store().get(include=[])["ids"]) == 2


@pytest.mark.asyncio
async def test_falls_back_to_bm25_when_embedding_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("app.rag.load_db_documents", lambda: [])
    rag = _rag(tmp_path, BrokenEmbeddings())
    assert not rag.vector_ready
    hits = await rag.search("연차", ["kb_hr"], 3)
    assert hits and hits[0].doc_id == "HR-2"



def test_each_embedding_model_gets_its_own_store():
    """모델이 바뀌면 다른 저장소 → 좌표계가 다른 벡터가 섞이지 않는다."""
    assert HybridRag.collection_name("bge-m3") == "aicore_kb_bge-m3"
    assert "/" not in HybridRag.collection_name("BAAI/bge-m3") != HybridRag.collection_name("bge-m3")


def test_empty_embed_url_falls_back_to_bm25(tmp_path, monkeypatch):
    from app import rag as rag_mod

    monkeypatch.setattr(rag_mod.settings, "embed_base_url", "")
    monkeypatch.setattr("app.rag.load_db_documents", lambda: [])
    r = HybridRag(_docs(tmp_path), persist_dir=tmp_path / "vec", background=False)
    assert not r.vector_ready


class _TopReranker:
    """'연차' 가 든 조각을 맨 위로 — 하이브리드 순서와 달라야 재정렬이 먹었는지 보인다."""
    ready = True

    def scores(self, query, texts):
        return [3.0 if "연차" in t else -3.0 for t in texts]


@pytest.mark.asyncio
async def test_single_pod_hybrid_reranks(tmp_path, monkeypatch):
    """ai-core 한 파드(hybrid)에서도 재정렬까지 한다. 준비 전(ready=False)이면 건너뛴다."""
    monkeypatch.setattr("app.rag.load_db_documents", lambda: [])
    rag = HybridRag(_docs(tmp_path), embeddings=SynonymEmbeddings(), persist_dir=tmp_path / "vec",
                    background=False, reranker=_TopReranker())
    hits = await rag.search("퇴직 연차", ["kb_hr"], 2)
    assert hits[0].doc_id == "HR-2" and 0 < hits[0].score <= 1
    rag.reranker.ready = False
    assert (await rag.search("퇴직", ["kb_hr"], 1))[0].doc_id == "HR-1"
