"""RAG 어댑터.

검색은 외부 솔루션이 맡는다는 전제라, 이 파일은 '그 제품을 어떻게 부르는가'만 담는다.
  * MockRag - 내장 BM25 + 관계 확장 + 재정렬 (제품 없이도 전체 흐름이 돌아가게)
  * HttpRag - 외부 RAG 제품 REST 어댑터 (엔드포인트·필드명만 맞추면 교체)

둘을 같은 인터페이스(search / reindex / knowledge_bases)로 두었으므로,
제품이 바뀌어도 워크플로우·게이트웨이 코드는 손대지 않는다.
재정렬은 제품에 없을 수 있어 우리 쪽에도 한 겹 둔다.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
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

    # 관리자가 문서를 올리면 호출(= 제품의 '자동 반영'에 해당)
    def reindex(self) -> int:
        self.chunks = load_documents(self.docs_dir) + load_db_documents()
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
