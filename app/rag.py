"""RAG 어댑터.

검색은 외부 솔루션이 맡는다는 전제라, 이 파일은 '그 제품을 어떻게 부르는가'만 담는다.
  * MockRag - 내장 BM25 + 관계 확장 + 재정렬 (제품 없이도 전체 흐름이 돌아가게)
  * HttpRag - 외부 RAG 제품 REST 어댑터 (엔드포인트·필드명만 맞추면 교체)

둘을 같은 인터페이스(search / reindex / knowledge_bases)로 두었으므로,
제품이 바뀌어도 워크플로우·게이트웨이 코드는 손대지 않는다.
재정렬은 제품에 없을 수 있어 우리 쪽에도 한 겹 둔다.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .config import settings


@dataclass
class Chunk:
    doc_id: str
    title: str
    section: str
    kb: str
    text: str
    score: float = 0.0
    related: list[str] = field(default_factory=list)

    def snippet(self, n: int = 180) -> str:
        t = " ".join(self.text.split())
        return t[:n] + ("…" if len(t) > n else "")


_WORD = re.compile(r"[0-9A-Za-z가-힣]+")


def tokenize(text: str) -> list[str]:
    """한국어 형태소 분석기 없이 쓰는 간이 토크나이저: 어절 + 음절 2-gram."""
    toks: list[str] = []
    for w in _WORD.findall(text.lower()):
        toks.append(w)
        if len(w) > 1 and re.fullmatch(r"[가-힣]+", w):
            toks.extend(w[i : i + 2] for i in range(len(w) - 1))
    return toks


# --------------------------------------------------------------------------
# 문서 적재
# --------------------------------------------------------------------------

FRONT = re.compile(r"^---\n(.*?)\n---\n", re.S)


def load_documents(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta: dict[str, str] = {}
        m = FRONT.match(raw)
        body = raw
        if m:
            for line in m.group(1).splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            body = raw[m.end() :]
        doc_id = meta.get("doc_id", path.stem)
        title = meta.get("title", path.stem)
        kb = meta.get("kb", "kb_public")
        related = [r.strip() for r in meta.get("related", "").strip("[]").split(",") if r.strip()]

        section = "서두"
        buf: list[str] = []

        def flush() -> None:
            text = "\n".join(buf).strip()
            if text:
                chunks.append(Chunk(doc_id, title, section, kb, text, related=related))

        for line in body.splitlines():
            if line.startswith("## "):
                flush()
                section = line[3:].strip()
                buf = []
            else:
                buf.append(line)
        flush()
    return chunks


# --------------------------------------------------------------------------
# 내장 검색엔진
# --------------------------------------------------------------------------


class MockRag:
    """BM25 → 그래프 확장 → 재정렬 순서. 제품 교체 시 이 클래스만 갈아끼우면 된다."""

    def __init__(self, docs_dir: Path | None = None) -> None:
        self.docs_dir = docs_dir or settings.docs_dir
        self.reindex()

    # 관리자가 문서를 올리면 호출(= 제품의 '자동 반영'에 해당)
    def reindex(self) -> int:
        self.chunks = load_documents(self.docs_dir)
        self._tf = [Counter(tokenize(c.title + " " + c.section + " " + c.text)) for c in self.chunks]
        self._len = [sum(t.values()) or 1 for t in self._tf]
        self._avg = sum(self._len) / max(len(self._len), 1)
        df: Counter[str] = Counter()
        for t in self._tf:
            df.update(t.keys())
        n = max(len(self.chunks), 1)
        self._idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        return len(self.chunks)

    def _bm25(self, q_tokens: list[str], i: int, k1: float = 1.5, b: float = 0.75) -> float:
        tf, dl = self._tf[i], self._len[i]
        s = 0.0
        for w in set(q_tokens):
            f = tf.get(w, 0)
            if not f:
                continue
            idf = self._idf.get(w, 0.0)
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self._avg))
        return s

    def _rerank(self, q_tokens: list[str], cand: list[tuple[int, float]]) -> list[tuple[int, float]]:
        """재정렬: BM25 점수 + 질의어 커버리지 + 제목/조문 일치."""
        qset = {t for t in q_tokens if len(t) > 1}
        top = max((s for _, s in cand), default=1.0) or 1.0
        out = []
        for i, s in cand:
            c = self.chunks[i]
            hay = set(self._tf[i].keys())
            coverage = len(qset & hay) / max(len(qset), 1)
            head = set(tokenize(c.title + " " + c.section))
            title_hit = len(qset & head) / max(len(qset), 1)
            out.append((i, 0.60 * (s / top) + 0.30 * coverage + 0.10 * title_hit))
        out.sort(key=lambda x: -x[1])
        return out

    async def search(self, query: str, kbs: list[str], top_k: int = 6) -> list[Chunk]:
        q = tokenize(query)
        pool = [i for i, c in enumerate(self.chunks) if c.kb in kbs]  # 권한 pre-filter
        scored = [(i, self._bm25(q, i)) for i in pool]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: -x[1])
        head = scored[: top_k * 2]

        # 그래프 확장: 상위 문서와 관계가 있는 문서를 후보에 끌어온다 (GraphRAG 흉내)
        linked: set[str] = set()
        for i, _ in head[:3]:
            linked.update(self.chunks[i].related)
            linked.add(self.chunks[i].doc_id)
        have = {i for i, _ in head}
        for i in pool:
            if i in have:
                continue
            c = self.chunks[i]
            if c.doc_id in linked:
                head.append((i, self._bm25(q, i) * 0.5 + 0.01))

        ranked = self._rerank(q, head)[:top_k]
        out = []
        for i, s in ranked:
            c = self.chunks[i]
            out.append(
                Chunk(c.doc_id, c.title, c.section, c.kb, c.text, round(s, 4), c.related)
            )
        return out

    def knowledge_bases(self) -> dict[str, int]:
        kb: Counter[str] = Counter(c.kb for c in self.chunks)
        return dict(sorted(kb.items()))


class HttpRag:
    """외부 RAG 제품용 어댑터. 엔드포인트·필드명은 제품 스펙에 맞춰 바꾼다."""

    def __init__(self) -> None:
        self.base = settings.rag_base_url.rstrip("/")
        self.key = settings.rag_api_key

    async def search(self, query: str, kbs: list[str], top_k: int = 6) -> list[Chunk]:
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        payload = {"query": query, "knowledge_bases": kbs, "top_k": top_k}
        async with httpx.AsyncClient(timeout=20) as cli:
            r = await cli.post(f"{self.base}/v1/search", json=payload, headers=headers)
            r.raise_for_status()
            body = r.json()
        out = []
        for h in body.get("results", []):
            out.append(
                Chunk(
                    doc_id=h.get("doc_id", "?"),
                    title=h.get("title", "?"),
                    section=h.get("section", ""),
                    kb=h.get("knowledge_base", "?"),
                    text=h.get("content", ""),
                    score=float(h.get("score", 0)),
                )
            )
        return out

    def reindex(self) -> int:  # 제품이 알아서 함
        return -1

    def knowledge_bases(self) -> dict[str, int]:
        return {}


_rag: MockRag | HttpRag | None = None


def get_rag() -> MockRag | HttpRag:
    global _rag
    if _rag is None:
        _rag = HttpRag() if settings.rag_mode == "http" else MockRag()
    return _rag
