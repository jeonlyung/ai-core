"""RAG 어댑터.

검색은 외부 솔루션이 맡는다는 전제라, 이 파일은 '그 제품을 어떻게 부르는가'만 담는다.
  * MockRag - 내장 BM25 + 관계 확장 + 재정렬 (제품 없이도 전체 흐름이 돌아가게)
  * HybridRag - MockRag + 벡터 검색(LangChain Chroma + Ollama 임베딩), RRF 로 합침
  * HttpRag - 외부 RAG 제품 REST 어댑터 (엔드포인트·필드명만 맞추면 교체)

둘을 같은 인터페이스(search / reindex / knowledge_bases)로 두었으므로,
제품이 바뀌어도 워크플로우·게이트웨이 코드는 손대지 않는다.
재정렬은 제품에 없을 수 있어 우리 쪽에도 한 겹 둔다.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import httpx

from .config import settings

log = logging.getLogger("aicore.rag")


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


def parse_document(raw: str, *, doc_id: str, title: str, kb: str = "kb_public") -> list[Chunk]:
    """Markdown 한 편 → '## 제목' 단위 조각. 머리말(--- ... ---)이 있으면 그 값이 인자보다 우선한다."""
    meta: dict[str, str] = {}
    m = FRONT.match(raw)
    body = raw
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        body = raw[m.end() :]
    doc_id = meta.get("doc_id", doc_id)
    title = meta.get("title", title)
    kb = meta.get("kb", kb)
    related = [r.strip() for r in meta.get("related", "").strip("[]").split(",") if r.strip()]

    chunks: list[Chunk] = []
    path: list[tuple[int, str]] = []  # 지금 위치의 제목들 [(단계, 제목)]
    buf: list[str] = []

    def flush() -> None:
        section = " > ".join(t for _, t in path) or "서두"
        parts = _split_long(buf)
        for i, text in enumerate(parts, 1):
            name = f"{section} ({i}/{len(parts)})" if len(parts) > 1 else section
            chunks.append(Chunk(doc_id, title, name, kb, text, related=related))

    for line in body.splitlines():
        h = _HEAD.match(line)
        if h:
            flush()
            level = len(h.group(1))
            path = [p for p in path if p[0] < level] + [(level, h.group(2).strip())]
            buf = []
        else:
            buf.append(line)
    flush()
    return chunks


# 제목은 # ~ ###### 모두 (Word 제목1=#, PowerPoint 슬라이드 제목=#, Excel 시트=##)
_HEAD = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
CHUNK_MAX = 1200    # 이보다 긴 구역은 다시 자른다 (제목 없는 PDF·긴 시트가 통째로 한 조각이 되지 않게)
CHUNK_TARGET = 900  # 다시 자를 때 한 조각 목표 길이
CHUNK_OVERLAP = 200  # 앞 조각 마지막 문단이 이보다 짧으면 다음 조각 앞에도 붙인다 (경계에서 문맥이 끊기지 않게)


def _blocks(lines: list[str]) -> list[list[str]]:
    """빈 줄로 나눈 문단, 연속된 | 줄은 표 하나로 묶는다."""
    out: list[list[str]] = []
    cur: list[str] = []
    in_table = False
    for ln in lines:
        is_row = ln.lstrip().startswith("|")
        if not ln.strip() or is_row != in_table:
            if cur:
                out.append(cur)
            cur = []
        in_table = is_row
        if ln.strip():
            cur.append(ln)
    if cur:
        out.append(cur)
    return out


def _split_long(lines: list[str]) -> list[str]:
    text = "\n".join(lines).strip()
    if not text:
        return []
    if len(text) <= CHUNK_MAX:
        return [text]
    # 1) 너무 큰 블록을 먼저 쪼갠다: 표는 행 묶음마다 머리(첫 두 줄)를 다시 붙이고, 글은 줄·글자 단위로
    units: list[str] = []
    for blk in _blocks(lines):
        joined = "\n".join(blk)
        if len(joined) <= CHUNK_TARGET:
            units.append(joined)
        elif blk[0].lstrip().startswith("|") and len(blk) > 2:
            head, rows, cur = blk[:2], blk[2:], []
            for r in rows:
                if cur and len("\n".join(head + cur + [r])) > CHUNK_TARGET:
                    units.append("\n".join(head + cur))
                    cur = []
                cur.append(r)
            if cur:
                units.append("\n".join(head + cur))
        else:
            cur = ""
            for ln in blk:
                while len(ln) > CHUNK_TARGET:  # 줄바꿈 없는 긴 글 (PDF 에서 흔함)
                    if cur:
                        units.append(cur)
                        cur = ""
                    units.append(ln[:CHUNK_TARGET])
                    ln = ln[CHUNK_TARGET:]
                if cur and len(cur) + len(ln) + 1 > CHUNK_TARGET:
                    units.append(cur)
                    cur = ""
                cur = f"{cur}\n{ln}" if cur else ln
            if cur:
                units.append(cur)
    # 2) 목표 길이까지 이어 붙인다. 짧은 마지막 단위는 다음 조각 앞에도 넣는다 (표 조각은 제외)
    parts: list[str] = []
    cur_units: list[str] = []
    for u in units:
        if cur_units and len("\n\n".join(cur_units + [u])) > CHUNK_TARGET:
            parts.append("\n\n".join(cur_units))
            last = cur_units[-1]
            cur_units = [last] if len(last) <= CHUNK_OVERLAP and not last.lstrip().startswith("|") else []
        cur_units.append(u)
    if cur_units:
        parts.append("\n\n".join(cur_units))
    return parts


def load_documents(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks.extend(parse_document(path.read_text(encoding="utf-8"), doc_id=path.stem, title=path.stem))
    return chunks


def load_db_documents() -> list[Chunk]:
    """관리자 콘솔에서 올린 문서(DB). DB 가 안 되면 파일 문서만으로 계속 동작한다."""
    from . import store  # store 가 무거운 연결을 여므로 쓸 때만 불러온다

    try:
        rows = store.kb_docs(with_content=True)
    except Exception as e:  # noqa: BLE001
        log.warning("DB 지식베이스 문서를 읽지 못해 파일 문서만 씁니다: %s", type(e).__name__)
        return []
    chunks: list[Chunk] = []
    for r in rows:
        # DB 의 KB·ID 가 기준이다 (본문에 머리말이 섞여 들어와도 권한 구분이 바뀌지 않게)
        for c in parse_document(r["content"] or "", doc_id=r["doc_id"], title=r["title"], kb=r["kb"]):
            c.doc_id, c.kb = r["doc_id"], r["kb"]
            chunks.append(c)
    return chunks


# --------------------------------------------------------------------------
# 내장 검색엔진
# --------------------------------------------------------------------------


class MockRag:
    """BM25 → 그래프 확장 → 재정렬 순서. 제품 교체 시 이 클래스만 갈아끼우면 된다."""

    def __init__(self, docs_dir: Path | None = None) -> None:
        self.docs_dir = docs_dir or settings.docs_dir
        self.reindex()

    def _load(self) -> list[Chunk]:
        """문서 출처. RAG 솔루션 서버는 이것만 바꿔 자기 저장소에서 읽는다."""
        return load_documents(self.docs_dir) + load_db_documents()

    # 관리자가 문서를 올리면 호출(= 제품의 '자동 반영'에 해당)
    def reindex(self) -> int:
        self.chunks = self._load()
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


def _chunk_id(c: Chunk) -> str:
    """내용이 같으면 같은 ID → 재색인 때 바뀐 조각만 다시 임베딩한다."""
    return hashlib.sha1(f"{c.kb}\x00{c.doc_id}\x00{c.section}\x00{c.text}".encode()).hexdigest()


class HybridRag(MockRag):
    """BM25(키워드) + 벡터(의미) 하이브리드. 벡터 쪽은 LangChain(Chroma + Ollama 임베딩).

    * 조각 나누기·권한 필터·관계 확장은 MockRag 그대로 쓴다.
    * 두 결과를 RRF(순위 합산)로 합친다: 양쪽 모두 상위인 조각이 맨 위로.
    * 임베딩은 뒤에서(스레드) 돌고, 준비 전이거나 Ollama 가 죽으면 BM25 만으로 답한다.
    """

    RRF_K = 60  # RRF 표준값: 1/(60+순위)

    def __init__(self, docs_dir: Path | None = None, *, embeddings=None, persist_dir: Path | None = None,
                 background: bool = True, reranker=None) -> None:
        self.reranker = reranker  # 있으면(ready) 마지막에 재정렬 모델로 순서를 다시 매긴다
        self._embeddings = embeddings
        self._persist = Path(persist_dir or settings.vector_dir)
        self._background = background
        self._vs = None
        self._lock = threading.Lock()
        self._by_id: dict[str, int] = {}
        self.vector_ready = False
        self.vector_count = 0
        super().__init__(docs_dir)

    @staticmethod
    def collection_name(model: str) -> str:
        """임베딩 모델마다 저장소를 따로: 좌표계가 다른 벡터가 섞이지 않고, 모델을 바꾸면 빈 저장소라 새로 임베딩된다."""
        return re.sub(r"[^A-Za-z0-9._-]", "-", f"aicore_kb_{model}")[:200].strip("-._")

    @staticmethod
    def _default_embeddings():
        if not settings.embed_base_url:
            raise ValueError("임베딩 주소가 비어 있습니다 (AICORE_EMBED_BASE_URL)")
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=settings.embed_model, base_url=settings.embed_base_url)

    def _store(self):
        if self._vs is None:
            import chromadb.config
            from langchain_chroma import Chroma

            emb = self._embeddings or self._default_embeddings()
            self._vs = Chroma(
                collection_name=self.collection_name(settings.embed_model),
                embedding_function=emb, persist_directory=str(self._persist),
                collection_metadata={"hnsw:space": "cosine"},
                client_settings=chromadb.config.Settings(anonymized_telemetry=False),  # 사내 문서 서버: 외부 통계 전송 끔
            )
        return self._vs

    def reindex(self) -> int:
        n = super().reindex()
        chunks = list(self.chunks)
        self._by_id = {_chunk_id(c): i for i, c in enumerate(chunks)}
        if self._background:
            threading.Thread(target=self._sync, args=(chunks,), daemon=True).start()
        else:
            self._sync(chunks)
        return n

    def _sync(self, chunks: list[Chunk]) -> None:
        """벡터 저장소를 지금 조각과 맞춘다: 없어진 건 지우고 새로 생긴 것만 임베딩."""
        with self._lock:  # 연달아 올려도 한 번에 하나씩
            try:
                vs = self._store()
                want = {_chunk_id(c): c for c in chunks}
                have = set(vs.get(include=[])["ids"])
                if stale := list(have - want.keys()):
                    vs.delete(ids=stale)
                new = [k for k in want if k not in have]
                for i in range(0, len(new), 32):
                    ids = new[i : i + 32]
                    vs.add_texts([f"{want[k].title} > {want[k].section}\n{want[k].text}" for k in ids],
                                 metadatas=[{"kb": want[k].kb, "doc_id": want[k].doc_id} for k in ids], ids=ids)
                self.vector_count = len(want)
                self.vector_ready = True
                log.info("벡터 색인 완료: 전체 %d, 새로 임베딩 %d, 삭제 %d", len(want), len(new), len(stale))
            except Exception as e:  # noqa: BLE001
                self.vector_ready = False
                log.warning("벡터 색인 실패, BM25 만 씁니다: %s: %s", type(e).__name__, e)

    def _vector(self, query: str, kbs: list[str], k: int) -> list[int]:
        hits = self._vs.similarity_search_with_relevance_scores(query, k=k, filter={"kb": {"$in": list(kbs)}})
        out = []
        for d, s in hits:
            i = self._by_id.get(d.id or "")
            if i is not None and s >= settings.vector_min_score and self.chunks[i].kb in kbs:  # 권한 post-filter
                out.append(i)
        return out

    async def search(self, query: str, kbs: list[str], top_k: int = 6) -> list[Chunk]:
        r = self.reranker
        if r is None or not r.ready:
            return await self._hybrid(query, kbs, top_k)
        cand = await self._hybrid(query, kbs, max(top_k, settings.rerank_candidates))
        if len(cand) < 2:
            return cand[:top_k]
        try:
            sc = await asyncio.to_thread(r.scores, query, [f"{c.title} > {c.section}\n{c.text}" for c in cand])
        except Exception as e:  # noqa: BLE001
            log.warning("재정렬 실패, 재정렬 없이 돌려줍니다: %s", type(e).__name__)
            return cand[:top_k]
        order = sorted(range(len(cand)), key=lambda i: -sc[i])[:top_k]
        # 점수는 0~1 (로짓 → 시그모이드). 순위만 믿고, 값 자체는 참고용
        return [replace(cand[i], score=round(1 / (1 + math.exp(-sc[i])), 4)) for i in order]

    async def _hybrid(self, query: str, kbs: list[str], top_k: int) -> list[Chunk]:
        bm = await super().search(query, kbs, top_k * 2)
        if not kbs or not self.vector_ready:
            return bm[:top_k]
        try:
            vec = await asyncio.to_thread(self._vector, query, kbs, top_k * 2)
        except Exception as e:  # noqa: BLE001
            log.warning("벡터 검색 실패, BM25 만 씁니다: %s", type(e).__name__)
            return bm[:top_k]
        score: dict[tuple[str, str], float] = {}
        pick: dict[tuple[str, str], Chunk] = {}
        for rank, c in enumerate(bm):
            key = (c.doc_id, c.section)
            score[key] = score.get(key, 0) + 1 / (self.RRF_K + rank + 1)
            pick[key] = c
        for rank, i in enumerate(vec):
            c = self.chunks[i]
            key = (c.doc_id, c.section)
            score[key] = score.get(key, 0) + 1 / (self.RRF_K + rank + 1)
            pick.setdefault(key, Chunk(c.doc_id, c.title, c.section, c.kb, c.text, 0.0, c.related))
        top = sorted(score, key=lambda k: -score[k])[:top_k]
        out = []
        for key in top:
            c = pick[key]
            out.append(Chunk(c.doc_id, c.title, c.section, c.kb, c.text, round(score[key], 4), c.related))
        return out


class HttpRag:
    """RAG 솔루션 서버(rag_server) 어댑터. 다른 제품이면 엔드포인트·필드명만 맞춘다.

    문서의 기준은 ai-core(배포 파일 data/docs + 관리자 콘솔 DB)이고, 재색인 때 /v1/sync 로 통째로 맞춘다.
    """

    SOURCE = "ai-core"

    def __init__(self, *, background: bool = True) -> None:
        self.base = settings.rag_base_url.rstrip("/")
        self.key = settings.rag_api_key
        self.chunks: list[Chunk] = []  # 솔루션이 들고 있어 여기는 비어 있다
        if background:  # 배포로 바뀐 파일 문서를 시작할 때 한 번 보낸다. 솔루션이 꺼져 있어도 ai-core 는 뜬다
            threading.Thread(target=self.reindex, daemon=True).start()

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key}"} if self.key else {}

    def _documents(self) -> list[dict[str, str]]:
        out = []
        for path in sorted(settings.docs_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            first = parse_document(raw, doc_id=path.stem, title=path.stem)[:1]  # 머리말의 doc_id·title·kb
            if first:
                out.append({"doc_id": first[0].doc_id, "title": first[0].title, "kb": first[0].kb, "content": raw})
        from . import store

        try:
            out += [{"doc_id": r["doc_id"], "title": r["title"], "kb": r["kb"], "content": r["content"] or ""}
                    for r in store.kb_docs(with_content=True)]
        except Exception as e:  # noqa: BLE001
            log.warning("DB 문서를 못 읽어 파일 문서만 보냅니다: %s", type(e).__name__)
        return out

    def reindex(self) -> int:
        """ai-core 문서 전체를 솔루션과 맞춘다. 실패하면 -1 (문서는 DB 에 남아 있어 다음 재색인 때 다시 보낸다)."""
        # shortcut: 문서 하나를 고쳐도 전체를 보낸다 (솔루션이 바뀐 조각만 임베딩하므로 비용은 전송뿐). 수천 건이 넘으면 변경분만 보내게
        try:
            r = httpx.post(f"{self.base}/v1/sync", json={"source": self.SOURCE, "documents": self._documents()},
                           headers=self._headers, timeout=120)
            r.raise_for_status()
            return int(r.json().get("chunks", -1))
        except Exception as e:  # noqa: BLE001
            log.warning("RAG 솔루션에 문서를 보내지 못했습니다: %s", type(e).__name__)
            return -1

    async def search(self, query: str, kbs: list[str], top_k: int = 6) -> list[Chunk]:
        if not kbs:
            return []
        payload = {"query": query, "knowledge_bases": kbs, "top_k": top_k}
        async with httpx.AsyncClient(timeout=20) as cli:
            r = await cli.post(f"{self.base}/v1/search", json=payload, headers=self._headers)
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

    def knowledge_bases(self) -> dict[str, int]:
        try:
            r = httpx.get(f"{self.base}/v1/knowledge_bases", headers=self._headers, timeout=10)
            r.raise_for_status()
            return {str(k): int(v) for k, v in r.json().items()}
        except Exception as e:  # noqa: BLE001
            log.warning("RAG 솔루션 지식베이스 목록을 못 읽었습니다: %s", type(e).__name__)
            return {}


_rag: MockRag | HttpRag | None = None


def get_rag() -> MockRag | HttpRag:
    global _rag
    if _rag is None:
        if settings.rag_mode == "hybrid":
            from .rerank import Reranker

            rr = Reranker()
            if settings.rerank_enabled:  # 처음엔 모델(571MB)을 받느라 오래 걸려 뒤에서. 준비 전에는 재정렬 없이 검색
                threading.Thread(target=rr.load, daemon=True).start()
            _rag = HybridRag(reranker=rr)
        else:
            _rag = HttpRag() if settings.rag_mode == "http" else MockRag()
    return _rag
