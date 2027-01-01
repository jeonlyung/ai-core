"""검색 엔진: ai-core 의 HybridRag(BM25 + 벡터 + 재정렬) 그대로, 문서만 솔루션 자기 저장소에서 읽는다."""

from __future__ import annotations

from app.rag import Chunk, HybridRag, parse_document

from . import store


class SolutionRag(HybridRag):
    def _load(self) -> list[Chunk]:
        out: list[Chunk] = []
        for d in store.docs(with_content=True):
            for c in parse_document(d["content"], doc_id=d["doc_id"], title=d["title"], kb=d["kb"]):
                c.doc_id, c.kb = d["doc_id"], d["kb"]  # 저장된 KB 가 기준 (본문 머리말이 권한을 바꾸지 못하게)
                out.append(c)
        return out
