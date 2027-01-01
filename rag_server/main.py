"""RAG 솔루션 서버 (솔루션 서버에 따로 띄운다).

    uvicorn rag_server.main:app --port 8020

ai-core 는 AICORE_RAG_MODE=http 로 이 서버를 부른다 (app/rag.py HttpRag).
  POST   /v1/search              권한 있는 KB 안에서 하이브리드 검색 + 재정렬
  PUT    /v1/documents/{doc_id}  문서 한 편 넣기/고치기 (Markdown 또는 파일 base64)
  DELETE /v1/documents/{doc_id}
  POST   /v1/sync                한 시스템(source)의 문서를 통째로 맞추기 (ai-core 가 재색인 때 씀)
  GET    /v1/documents · /v1/knowledge_bases
  GET    /healthz · /readyz      (인증 없음, 본문 없이 상태만)
인증: Authorization: Bearer <AICORE_RAG_API_KEY> (ai-core 와 같은 값).
"""

from __future__ import annotations

import base64
import binascii
import hmac
import logging
import threading
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Path
from pydantic import BaseModel, Field, model_validator

from app import docconv
from app.config import settings

from . import store
from .engine import SolutionRag
from app.rerank import Reranker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

_ID = r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$"
_KB = r"^kb_[a-z0-9_]{1,40}$"
_SRC = r"^[a-z0-9][a-z0-9_\-]{0,31}$"
_DOC_MAX = 2_000_000
_FILE_MAX = 30_000_000  # base64 글자 수 (파일 약 22MB)

_engine: SolutionRag | None = None
_reranker = Reranker()
_write = threading.Lock()  # 쓰기 + 재색인은 한 번에 하나씩


def engine() -> SolutionRag:
    global _engine
    if _engine is None:
        _engine = SolutionRag(reranker=_reranker)
    return _engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    engine()  # 원문을 읽어 BM25 를 만들고, 벡터는 뒤에서 맞춘다
    if settings.rerank_enabled:
        threading.Thread(target=_reranker.load, daemon=True).start()  # 처음엔 모델(571MB)을 받느라 오래 걸린다
    yield


app = FastAPI(title="RAG Solution", version="0.1.0", lifespan=lifespan)


def auth(authorization: Annotated[str, Header()] = "") -> None:
    key = settings.rag_api_key
    if not key:
        raise HTTPException(503, "AICORE_RAG_API_KEY 가 설정되지 않아 요청을 받지 않습니다")
    if not hmac.compare_digest(authorization.encode(), f"Bearer {key}".encode()):
        raise HTTPException(401, "API 키가 맞지 않습니다")


Auth = Annotated[None, Depends(auth)]


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    knowledge_bases: list[Annotated[str, Field(pattern=_KB)]] = Field(max_length=100)
    top_k: int = Field(6, ge=1, le=30)


class DocIn(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    kb: str = Field(pattern=_KB)
    source: str = Field("api", pattern=_SRC)
    content: str | None = Field(None, max_length=_DOC_MAX)       # Markdown
    file_name: str | None = Field(None, max_length=255)          # 파일로 줄 때: 이름(확장자로 형식 판단) + base64
    data_base64: str | None = Field(None, max_length=_FILE_MAX)

    @model_validator(mode="after")
    def _one(self) -> "DocIn":
        if (self.content is None) == (self.data_base64 is None):
            raise ValueError("content 또는 (file_name + data_base64) 중 하나만 주세요")
        if self.data_base64 is not None and not self.file_name:
            raise ValueError("파일로 줄 때는 file_name 이 필요합니다")
        return self


class SyncDoc(BaseModel):
    doc_id: str = Field(pattern=_ID)
    title: str = Field(min_length=1, max_length=255)
    kb: str = Field(pattern=_KB)
    content: str = Field(max_length=_DOC_MAX)


class SyncIn(BaseModel):
    source: str = Field(pattern=_SRC)
    documents: list[SyncDoc] = Field(max_length=20_000)


def _reindex() -> int:
    return engine().reindex()


@app.post("/v1/search")
async def search(body: SearchIn, _: Auth) -> dict:
    hits = await engine().search(body.query, body.knowledge_bases, body.top_k)
    allowed = set(body.knowledge_bases)
    return {"results": [
        {"doc_id": c.doc_id, "title": c.title, "section": c.section, "knowledge_base": c.kb,
         "content": c.text, "score": c.score}
        for c in hits if c.kb in allowed  # 권한 post-filter (엔진이 실수해도 밖으로 안 나가게)
    ]}


@app.put("/v1/documents/{doc_id}")
def put_document(doc_id: Annotated[str, Path(pattern=_ID)], body: DocIn, _: Auth) -> dict:
    content = body.content
    if content is None:
        try:
            data = base64.b64decode(body.data_base64 or "", validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, "data_base64 가 base64 가 아닙니다") from None
        try:
            content = docconv.to_markdown(body.file_name or "", data)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
    if not content.strip():
        raise HTTPException(400, "본문이 비어 있습니다")
    with _write:
        store.put(doc_id, body.source, body.kb, body.title, content)
        total = _reindex()
    sections = sum(1 for c in engine().chunks if c.doc_id == doc_id)
    return {"ok": True, "doc_id": doc_id, "sections": sections, "chunks": total}


@app.delete("/v1/documents/{doc_id}")
def delete_document(doc_id: str, _: Auth) -> dict:
    with _write:
        if not store.delete(doc_id):
            raise HTTPException(404, "없는 문서")
        total = _reindex()
    return {"ok": True, "chunks": total}


@app.post("/v1/sync")
def sync(body: SyncIn, _: Auth) -> dict:
    ids = [d.doc_id for d in body.documents]
    if len(ids) != len(set(ids)):
        raise HTTPException(400, "doc_id 가 겹칩니다")
    taken = {d["doc_id"] for d in store.docs() if d["source"] != body.source and d["doc_id"] in set(ids)}
    if taken:
        raise HTTPException(409, f"다른 시스템이 이미 쓰는 doc_id 입니다: {sorted(taken)[:5]}")
    with _write:
        r = store.replace_source(body.source, [d.model_dump() for d in body.documents])
        total = _reindex()
    return {"ok": True, **r, "chunks": total}


@app.get("/v1/documents")
def list_documents(_: Auth) -> list[dict]:
    return store.docs()


@app.get("/v1/knowledge_bases")
def knowledge_bases(_: Auth) -> dict[str, int]:
    return engine().knowledge_bases()


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/readyz")
def readyz() -> dict:
    e = engine()
    return {"chunks": len(e.chunks), "vector": e.vector_ready, "vector_chunks": e.vector_count,
            "embed_model": settings.embed_model,
            "rerank": _reranker.ready, "rerank_error": _reranker.error[:200] or None}
