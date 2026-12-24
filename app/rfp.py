"""RFP(제안요청서) 분석: 긴 RFP 를 조각으로 나눠 조각마다 요구사항을 뽑고 하나의 목록으로 합친다.

RFP 는 수십~수백 쪽이라 모델에 한 번에 넣을 수 없다. 그래서
  1) 문단 경계에서 약 WINDOW 자씩 자르고 (쪽 표시 <!-- p.N --> 를 조각 앞에 이어 붙여 출처 쪽을 안다)
  2) 조각마다 rfp_extract 프롬프트로 JSON 요구사항을 받고 (동시에 CONCURRENCY 개)
  3) 같은 요구사항(고유번호 또는 이름)을 합치고, 고유번호가 없으면 구분별 접두어로 번호를 매긴다.
결과는 사람이 검토·수정한 뒤 설계서 작성(si_doc)의 [요구사항] 으로 넘긴다.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from . import store
from .llm import LLMError, get_llm
from .prompts import get_prompts
from .rag import _blocks
from .security import deidentify

log = logging.getLogger("aicore.rfp")

WINDOW = 5000       # 조각 하나 길이(자). 모델 길이 16K 토큰에서 출력(요구사항 JSON) 몫을 남긴다
CONCURRENCY = 3     # 동시에 부르는 조각 수 (vLLM 은 여러 요청을 같이 처리한다)
MAX_TOKENS = 3000   # 조각 하나의 요구사항 JSON 출력 한도

# 공공 SI 요구사항 분류 관례의 접두어
PREFIX = {"기능": "SFR", "성능": "PER", "인터페이스": "SIR", "데이터": "DAR", "보안": "SER", "품질": "QUR",
          "제약사항": "COR", "테스트": "TER", "장비": "ECR", "프로젝트관리": "PMR", "프로젝트지원": "PSR", "기타": "ETC"}
CATS = list(PREFIX)
ACCEPT = ["수용", "부분수용", "불수용", "검토"]
_PAGE = re.compile(r"<!-- p\.(\d+) -->")

_running: set[int] = set()  # 이 파드에서 지금 추출 중인 RFP (파드가 재시작되면 비고, 화면은 '중단됨'으로 보인다)


def is_running(rfp_id: int) -> bool:
    return rfp_id in _running


def windows(text: str, size: int = WINDOW) -> list[str]:
    """문단(표는 통째) 경계에서 size 자 안팎으로 자른다. 조각이 쪽 중간에서 시작하면 그 쪽 표시를 앞에 붙인다."""
    out: list[str] = []
    cur: list[str] = []
    cur_len, page, start = 0, "", ""

    def flush() -> None:
        nonlocal cur, cur_len
        if cur:
            body = "\n\n".join(cur)
            out.append((f"<!-- p.{start} -->\n" if start and not body.startswith("<!-- p.") else "") + body)
        cur, cur_len = [], 0

    for blk in _blocks(text.split("\n")):
        joined = "\n".join(blk)
        # 조각보다 큰 블록(긴 표 등)은 글자 수로 나눈다
        for pc in [joined] if len(joined) <= size else [joined[i:i + size] for i in range(0, len(joined), size)]:
            if cur and cur_len + len(pc) > size:
                flush()
            if not cur:
                start = page
            cur.append(pc)
            cur_len += len(pc) + 2
            for m in _PAGE.finditer(pc):
                page = m.group(1)
    flush()
    return out


def parse_items(text: str) -> list[dict[str, str]]:
    """모델 답에서 JSON 배열을 꺼낸다. 앞뒤 설명·```json 이 섞여도, 배열이 깨져도 객체만이라도 건진다."""
    t = text.strip()
    i, j = t.find("["), t.rfind("]")
    cands: list[Any] = []
    if i >= 0 and j > i:
        try:
            cands = json.loads(t[i:j + 1])
        except json.JSONDecodeError:
            cands = []
    if not cands:
        for m in re.finditer(r"\{[^{}]*\}", t):
            try:
                cands.append(json.loads(m.group(0)))
            except json.JSONDecodeError:
                continue
    out = []
    for c in cands if isinstance(cands, list) else []:
        if not isinstance(c, dict) or not str(c.get("name") or c.get("detail") or "").strip():
            continue
        cat = str(c.get("cat") or "기타").strip()
        out.append({
            "src_id": str(c.get("src_id") or "").strip()[:40],
            "cat": cat if cat in PREFIX else "기타",
            "name": str(c.get("name") or "").strip()[:200],
            "detail": str(c.get("detail") or "").strip()[:4000],
            "page": re.sub(r"[^0-9\-~, ]", "", str(c.get("page") or ""))[:20],
        })
    return out


def merge(items: list[dict[str, str]]) -> list[dict[str, str]]:
    """조각 경계에서 두 번 뽑힌 것을 합치고(고유번호, 없으면 이름 기준) 요구사항 ID 를 매긴다."""
    seen: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for it in items:
        key = it["src_id"].upper() or re.sub(r"\s+", "", it["name"])
        if key in seen:
            old = seen[key]
            if len(it["detail"]) > len(old["detail"]):
                old["detail"] = it["detail"]
            old["page"] = old["page"] or it["page"]
            continue
        seen[key] = dict(it)
        order.append(key)
    counters: dict[str, int] = {}
    used = {seen[k]["src_id"] for k in order if seen[k]["src_id"]}
    out = []
    for k in order:
        it = seen[k]
        rid = it["src_id"]
        if not rid:
            px = PREFIX[it["cat"]]
            while True:
                counters[px] = counters.get(px, 0) + 1
                rid = f"{px}-{counters[px]:03d}"
                if rid not in used:
                    break
        used.add(rid)
        out.append({"id": rid, "cat": it["cat"], "name": it["name"], "detail": it["detail"],
                    "page": it["page"], "accept": "수용", "note": ""})
    return out


async def extract(rfp_id: int, user_id: str) -> None:
    """RFP 하나의 요구사항을 뽑아 저장한다. 관리자 화면에서 BackgroundTasks 로 부른다."""
    if rfp_id in _running:
        return
    _running.add(rfp_id)
    try:
        r = store.rfp(rfp_id)
        if not r:
            return
        wins = windows(r["content"])
        total = len(wins)
        store.update_rfp(rfp_id, {"status": "RUNNING", "progress": f"0/{total} 조각", "reqs": []}, user_id)
        sem = asyncio.Semaphore(CONCURRENCY)
        results: list[list[dict[str, str]] | None] = [None] * total
        errors: list[str] = []
        done = 0

        async def one(i: int, w: str) -> None:
            nonlocal done
            async with sem:
                # RFP 에 담당자 연락처 등이 있을 수 있어 모델에 보내기 전에 가린다
                _, msgs = get_prompts().render("rfp_extract", chunk=deidentify(w).text)
                try:
                    out = await get_llm().chat(msgs, purpose="answer", temperature=0.1, max_tokens=MAX_TOKENS)
                    results[i] = parse_items(out.text)
                except LLMError as e:
                    errors.append(f"{i + 1}번 조각: {e}")
                    results[i] = []
                done += 1
                partial = merge([x for rs in results if rs for x in rs])
                store.update_rfp(rfp_id, {"progress": f"{done}/{total} 조각" + (f" · 실패 {len(errors)}" if errors else ""),
                                          "reqs": partial}, user_id)

        await asyncio.gather(*(one(i, w) for i, w in enumerate(wins)))
        reqs = merge([x for rs in results if rs for x in rs])
        failed = len(errors) == total and total > 0
        store.update_rfp(rfp_id, {
            "status": "FAILED" if failed else "DONE", "reqs": reqs,
            "progress": (f"{total}조각 · 요구사항 {len(reqs)}건" + (f" · 실패 {len(errors)}조각" if errors else ""))[:250]
                        if not failed else ("모델 호출 실패: " + errors[0])[:250]}, user_id)
        store.log_change(user_id, "rfp", str(rfp_id), "extract", {"windows": total, "reqs": len(reqs), "errors": len(errors)})
    except Exception as e:  # noqa: BLE001 - 백그라운드라 남기지 않으면 화면이 영영 '추출 중'으로 남는다
        log.exception("RFP 추출 실패")
        store.update_rfp(rfp_id, {"status": "FAILED", "progress": f"오류: {type(e).__name__}"[:250]}, user_id)
    finally:
        _running.discard(rfp_id)


def _cell(v: str) -> str:
    return str(v or "").replace("|", "\\|").replace("\r", "").replace("\n", "<br>").strip()


def to_markdown(title: str, reqs: list[dict[str, Any]], *, full: bool = True) -> str:
    """요구사항 목록 → Markdown 표. full=False 는 설계서 작성에 넣을 짧은 모양(수용여부·비고 빼고)."""
    if full:
        head = "| 요구사항ID | 구분 | 요구사항명 | 상세 내용 | 출처(쪽) | 수용여부 | 비고 |\n| --- | --- | --- | --- | --- | --- | --- |\n"
        rows = "".join(f"| {_cell(r['id'])} | {_cell(r['cat'])} | {_cell(r['name'])} | {_cell(r['detail'])} | "
                       f"{_cell(r.get('page'))} | {_cell(r.get('accept'))} | {_cell(r.get('note'))} |\n" for r in reqs)
        return f"# {title} 요구사항 정의서\n\n## 요구사항 목록\n{head}{rows}"
    head = "| 요구사항ID | 구분 | 요구사항명 | 상세 내용 |\n| --- | --- | --- | --- |\n"
    return head + "".join(f"| {_cell(r['id'])} | {_cell(r['cat'])} | {_cell(r['name'])} | {_cell(r['detail'])} |\n" for r in reqs)
