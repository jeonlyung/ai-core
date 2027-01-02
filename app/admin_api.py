"""관리자 API (운영 콘솔 /admin 이 쓰는 것). 모두 admin 역할만.

  대시보드     GET  /admin/api/overview
  사용 이력    GET  /admin/api/logs · /logs.csv · /logs/{id}
  응답 품질    GET  /admin/api/quality
  프롬프트     GET  /admin/api/prompts · /prompts/{name}/{version} · /diff · /history
               POST /admin/api/prompts/{name}/versions · /active · /{version}/test
  모델         GET  /admin/api/models        PUT /admin/api/models/{purpose}
  품질 평가    GET  /admin/api/eval/sets · /eval/runs · /eval/runs/{id}   POST /admin/api/eval/run
  학습 데이터  GET  /admin/api/finetune/preview · /finetune/export.jsonl
  변경 이력    GET  /admin/api/changes
  운영         GET  /admin/api/workflows · /workflows/{name}/source · /kb   POST /admin/api/reload
  파일 변환    POST /admin/api/convert   (Word·PDF·Excel·PowerPoint·Markdown → Markdown, 저장 안 함)
  지식베이스   GET  /admin/api/kb/docs · /kb/docs/{id}   PUT /kb/docs/{id}   DELETE /kb/docs/{id}
  양식         POST /admin/api/prompts/{name}/template   (system 의 [양식] 구역만 바꿔 새 버전)
  문서 학습    GET  /admin/api/train/pairs · /train/pairs/{id} · /train/export.jsonl
               POST /admin/api/train/pairs   PUT /train/pairs/{id}   DELETE /train/pairs/{id}
  업무 규칙    GET  /admin/api/rules · /rules/{id} · /rules/hits    PUT /rules/{id}
               POST /admin/api/rules/{id}/enabled · /rules/{id}/reset · /rules/test   DELETE /rules/{id}
  ML 모델      GET  /admin/api/ml/models · /ml/predictions · /ml/models/{name}/metrics
               POST /admin/api/ml/models · /ml/models/{name}/versions · /active · /predict · /train
  중고장터     GET  /admin/api/market/stats
  보안·알림    GET  /admin/api/security · /alerts      POST /admin/api/security/purge

관리자가 바꾼 내용(프롬프트·모델·규칙·ML·평가·내보내기)은 모두 change_log 에 남는다.
"""

from __future__ import annotations

import base64
import binascii
import csv
import io
import json
import re
import time
from datetime import datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, Query
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

from . import alerts, crypto, docconv, evaluation, limits, mdxlsx, rfp, routing, store
from .config import settings
from .deps import admin_only
from .llm import LLMError, get_llm
from .ml import MLError, get_ml
from .prompts import PromptError, get_prompts
from .rag import get_rag, load_documents
from .rules import RuleError, get_rules
from .security import User, deidentify, kb_catalog, roles
from .workflow import get_workflows

router = APIRouter(prefix="/admin/api", tags=["admin"])
Admin = Annotated[User, Depends(admin_only)]


# --------------------------------------------------------------------------
# 대시보드
# --------------------------------------------------------------------------


@router.get("/overview")
async def overview(user: Admin) -> dict:
    llm = await get_llm().health()
    kb = get_rag().knowledge_bases()
    return {
        "alerts": await alerts.check(),
        "window": {"minutes": settings.alert_window_min, **store.window_stats(settings.alert_window_min)},
        "stats": store.stats(),
        "quality": store.quality()["groups"][:10],
        "llm": {k: llm.get(k) for k in ("mode", "ok", "models", "error", "breaker_open", "routing",
                                        "calls", "errors", "tokens")},
        "rag": {"mode": settings.rag_mode, "knowledge_bases": kb},
        "workflows": get_workflows().names(),
        "changes": store.changes(limit=10),
    }


# --------------------------------------------------------------------------
# 사용 이력
# --------------------------------------------------------------------------


def _when(v: str | None, *, end_of_day: bool = False) -> str | None:
    """화면·API 에서 받은 날짜/시각 문자열을 DB 비교용 'YYYY-MM-DD HH:MM:SS'(KST)로. 형식이 틀리면 422.

    날짜만 왔을 때 end_of_day 이면 '그날 끝까지 포함'하도록 다음 날 0시를 돌려준다 (비교는 '미만').
    """
    if not v:
        return None
    try:
        d = datetime.fromisoformat(v.strip())
    except ValueError:
        raise HTTPException(422, f"날짜 형식이 올바르지 않습니다: {v[:30]} (예: 2026-12-14 또는 2026-12-14T09:00:00)") from None
    if d.tzinfo is not None:
        d = d.astimezone(store.KST).replace(tzinfo=None)
    if end_of_day and len(v.strip()) == 10:
        d = d + timedelta(days=1)
    return d.strftime("%Y-%m-%d %H:%M:%S")


def _filters(user: str | None, workflow: str | None, since: str | None, until: str | None,
             degraded: bool, q: str | None, prompt: str | None, score: int | None) -> dict[str, Any]:
    return {"user": user, "workflow": workflow, "since": _when(since), "until": _when(until, end_of_day=True),
            "degraded": degraded, "q": (q or "").strip()[:100] or None, "prompt": prompt, "score": score}


@router.get("/logs")
def logs(user: Admin, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
         u: str | None = Query(None, alias="user"), workflow: str | None = None,
         since: str | None = None, until: str | None = None, degraded: bool = False,
         q: str | None = None, prompt: str | None = None, score: int | None = Query(None, ge=-1, le=1)) -> dict:
    return store.search_logs(_filters(u, workflow, since, until, degraded, q, prompt, score), limit, offset)


_CSV_COLS = ["ts", "request_id", "user_id", "user_role", "workflow", "model", "prompt_versions",
             "question", "answer", "citations", "masked", "degraded", "prompt_tokens",
             "completion_tokens", "latency_ms", "feedback"]


def _cell(v: Any) -> str:
    s = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else ("" if v is None else str(v))
    # 엑셀 수식 주입 방지: =, +, -, @ 로 시작하면 앞에 ' 를 붙인다
    return "'" + s if s[:1] in ("=", "+", "-", "@") else s


@router.get("/logs.csv")
def logs_csv(user: Admin, u: str | None = Query(None, alias="user"), workflow: str | None = None,
             since: str | None = None, until: str | None = None, degraded: bool = False,
             q: str | None = None, prompt: str | None = None,
             score: int | None = Query(None, ge=-1, le=1)) -> Response:
    rows = store.search_logs(_filters(u, workflow, since, until, degraded, q, prompt, score), 5000, 0)["rows"]
    for r in rows:
        r["citations"] = sorted({c.get("doc_id") for c in r.get("citations") or []})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(_CSV_COLS)
    for r in rows:
        w.writerow([_cell(r.get(c)) for c in _CSV_COLS])
    store.log_change(user.id, "audit", "logs", "export_csv", {"rows": len(rows)})
    return Response(("﻿" + buf.getvalue()).encode("utf-8"), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="ai-usage-log.csv"'})


@router.get("/logs/{request_id}")
def log_detail(request_id: str, user: Admin) -> dict:
    r = store.log_detail(request_id)
    if r is None:
        raise HTTPException(404, "없는 요청 ID")
    return r


@router.get("/stats")
def stats(user: Admin) -> dict:
    return store.stats()


@router.get("/quality")
def quality(user: Admin, since: str | None = None) -> dict:
    return store.quality(_when(since))


# --------------------------------------------------------------------------
# 프롬프트 (버전관리)
#   주의: /{name}/diff, /{name}/history 를 /{name}/{version} 보다 먼저 선언해야 한다
# --------------------------------------------------------------------------


class NewVersion(BaseModel):
    system: str = Field("", max_length=20_000)
    user: str = Field("", max_length=20_000)
    note: str = Field("", max_length=500)
    activate: bool = False


class PromptTest(BaseModel):
    variables: dict[str, str] = Field(default_factory=dict)
    purpose: str = "answer"
    max_tokens: int = Field(400, ge=16, le=2048)


@router.get("/prompts")
def prompts(user: Admin) -> list[dict]:
    return get_prompts().info()


@router.get("/prompts/{name}/diff", response_class=PlainTextResponse)
def prompt_diff(name: str, a: str, b: str, user: Admin) -> str:
    try:
        return get_prompts().diff(name, a, b) or "(차이 없음)"
    except KeyError:
        raise HTTPException(404, "없는 프롬프트/버전") from None


@router.get("/prompts/{name}/history")
def prompt_history(name: str, user: Admin) -> list[dict]:
    return store.changes(kind="prompt", target=name, limit=100)


@router.get("/prompts/{name}/{version}")
def prompt_body(name: str, version: str, user: Admin) -> dict:
    try:
        p = get_prompts().get(name, version)
    except KeyError:
        raise HTTPException(404, "없는 프롬프트/버전") from None
    return {"name": p.name, "version": p.version, "system": p.system, "user": p.user,
            "active": get_prompts().active(name) == version}


@router.post("/prompts/{name}/versions")
def prompt_create(name: str, body: NewVersion, user: Admin) -> dict:
    reg = get_prompts()
    try:
        out = reg.create_version(name, body.system, body.user, body.note, user.id)
    except KeyError:
        raise HTTPException(404, f"없는 프롬프트: {name}") from None
    except PromptError as e:
        raise HTTPException(400, str(e)) from None
    if body.activate:
        out["previous"] = reg.set_active(name, out["version"], user.id)
        out["active"] = out["version"]
    return out


@router.post("/prompts/{name}/active")
def prompt_activate(name: str, version: Annotated[str, Query()], user: Admin) -> dict:
    try:
        before = get_prompts().set_active(name, version, user.id)
    except KeyError:
        raise HTTPException(404, f"{name} 에 {version} 버전이 없습니다") from None
    return {"ok": True, "name": name, "active": version, "previous": before}


@router.post("/prompts/{name}/{version}/test")
async def prompt_test(name: str, version: str, body: PromptTest, user: Admin) -> dict:
    """적용하지 않고 이 버전으로 한 번 돌려 본다 (이력에 남지 않음)."""
    try:
        p, msgs = get_prompts().render(name, version, **body.variables)
    except KeyError:
        raise HTTPException(404, "없는 프롬프트/버전") from None
    t0 = time.perf_counter()
    try:
        res = await get_llm().chat(msgs, purpose=body.purpose, temperature=0.2, max_tokens=body.max_tokens)
    except LLMError as e:
        raise HTTPException(502, f"모델 호출 실패: {e}") from None
    return {"name": name, "version": p.version, "output": res.text, "model": res.model,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "tokens": res.prompt_tokens + res.completion_tokens, "messages": msgs}


# --------------------------------------------------------------------------
# 모델 (LLM 버전관리)
# --------------------------------------------------------------------------


class RouteChange(BaseModel):
    model: str | None = Field(None, max_length=200)
    force: bool = False   # 엔진 목록에 없어도 강제로 (엔진에 모델을 나중에 올릴 때)


async def _engine_models() -> tuple[bool, list[str], str | None]:
    if settings.llm_mode == "mock":
        return True, ["mock-generator"], None
    h = await get_llm().health()
    return bool(h.get("ok")), list(h.get("models") or []), h.get("error")


@router.get("/models")
async def models(user: Admin) -> dict:
    ok, ids, err = await _engine_models()
    return {"mode": settings.llm_mode, "engine_url": settings.llm_base_url if settings.llm_mode != "mock" else None,
            "engine_ok": ok, "engine_error": err, "engine_models": ids,
            "routes": routing.routes(), "history": store.changes(kind="model", limit=50)}


@router.put("/models/{purpose}")
async def model_route(purpose: str, body: RouteChange, user: Admin) -> dict:
    if purpose not in routing.PURPOSES:
        raise HTTPException(404, f"없는 용도: {purpose}")
    target = (body.model or "").strip()
    if target and settings.llm_mode != "mock" and not body.force:
        ok, ids, err = await _engine_models()
        if ok and target not in ids:
            raise HTTPException(400, f"서빙 엔진에 없는 모델입니다: {target} (엔진에 먼저 올리거나 강제 적용)")
    return routing.set_route(purpose, target or None, user.id)


# --------------------------------------------------------------------------
# 품질 평가
# --------------------------------------------------------------------------


class EvalRun(BaseModel):
    eval_set: str = Field(..., max_length=100)
    overrides: dict[str, str] = Field(default_factory=dict)


@router.get("/eval/sets")
def eval_sets(user: Admin) -> list[dict]:
    return evaluation.list_sets()


@router.post("/eval/run")
async def eval_run(body: EvalRun, user: Admin) -> dict:
    try:
        return await evaluation.run_set(body.eval_set, body.overrides, user_id=user.id)
    except KeyError as e:
        raise HTTPException(404, f"없는 질문셋 또는 프롬프트 버전: {e}") from None


@router.get("/eval/runs")
def eval_runs(user: Admin) -> list[dict]:
    return store.eval_runs()


@router.get("/eval/runs/{run_id}")
def eval_run_detail(run_id: int, user: Admin) -> dict:
    r = store.eval_run_detail(run_id)
    if r is None:
        raise HTTPException(404, "없는 실행 기록")
    return r


# --------------------------------------------------------------------------
# 파인튜닝 학습 데이터
# --------------------------------------------------------------------------


def _finetune_items(min_score: int, workflow: str | None) -> list[dict]:
    rows = store.finetune_rows(min_score, workflow)
    return [{"messages": [{"role": "user", "content": r["question"]},
                          {"role": "assistant", "content": r["answer"]}],
             "meta": {"request_id": r["request_id"], "workflow": r["workflow"], "model": r["model"],
                      "prompt_versions": json.loads(r["prompt_versions"] or "[]"), "ts": r["ts"]}}
            for r in rows if (r["question"] or "").strip() and (r["answer"] or "").strip()]


@router.get("/finetune/preview")
def finetune_preview(user: Admin, min_score: int = Query(1, ge=-1, le=1), workflow: str | None = None) -> dict:
    items = _finetune_items(min_score, workflow)
    return {"count": len(items), "samples": items[:5]}


@router.get("/finetune/export.jsonl")
def finetune_export(user: Admin, min_score: int = Query(1, ge=-1, le=1), workflow: str | None = None) -> Response:
    items = _finetune_items(min_score, workflow)
    body = "\n".join(json.dumps(i, ensure_ascii=False) for i in items) + ("\n" if items else "")
    store.log_change(user.id, "finetune", workflow or "all", "export", {"rows": len(items), "min_score": min_score})
    return Response(body.encode("utf-8"), media_type="application/jsonl",
                    headers={"Content-Disposition": 'attachment; filename="finetune.jsonl"'})


# --------------------------------------------------------------------------
# 변경 이력 · 운영
# --------------------------------------------------------------------------


@router.get("/changes")
def changes(user: Admin, kind: str | None = None, limit: int = Query(100, ge=1, le=500)) -> list[dict]:
    return store.changes(kind=kind, limit=limit)


@router.get("/workflows")
def workflows(user: Admin) -> list[dict]:
    return get_workflows().info()


@router.get("/workflows/{name}/source", response_class=PlainTextResponse)
def workflow_source(name: str, user: Admin) -> str:
    try:
        wf = get_workflows().get(name)
    except KeyError:
        raise HTTPException(404, "없는 워크플로우") from None
    return wf.path.read_text(encoding="utf-8") if wf.path else ""


@router.post("/reload")
def reload(user: Admin) -> dict:
    """문서 재색인 + 프롬프트/워크플로우 다시 읽기. 배포 없이 흐름을 바꿀 때 쓴다."""
    chunks = get_rag().reindex()
    get_prompts().reload()
    get_rules().reload()
    get_ml().reload()
    n = get_workflows().reload()
    store.log_change(user.id, "ops", "all", "reload", {"chunks": chunks, "workflows": n})
    return {"ok": True, "chunks": chunks, "workflows": n}


@router.get("/kb")
def kb(user: Admin) -> dict:
    return get_rag().knowledge_bases()


# ---- 검색(RAG) 점검: 준비 상태 · 검색 비교 · 문서 조각 ----

@router.get("/rag/status")
def rag_status(user: Admin) -> dict:
    r = get_rag()
    rr = getattr(r, "reranker", None)
    return {"mode": settings.rag_mode, "chunks": len(getattr(r, "chunks", []) or []),
            "knowledge_bases": r.knowledge_bases(),
            "vector": getattr(r, "vector_ready", None), "vector_chunks": getattr(r, "vector_count", None),
            "embed_model": settings.embed_model if settings.rag_mode == "hybrid" else None,
            "vector_min_score": settings.vector_min_score,
            "rerank": None if rr is None else bool(rr.ready), "rerank_enabled": settings.rerank_enabled,
            "rerank_error": (getattr(rr, "error", "") or None) if rr is not None else None,
            "rerank_candidates": settings.rerank_candidates}


class RagSearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    kbs: list[Annotated[str, Field(pattern=r"^kb_[a-z0-9_]{1,40}$")]] = Field(default_factory=list, max_length=100)  # 비우면 전체
    top_k: int = Field(5, ge=1, le=20)


def _hit(c) -> dict:
    return {"doc_id": c.doc_id, "title": c.title, "section": c.section, "kb": c.kb,
            "score": c.score, "snippet": c.snippet(220)}


@router.post("/rag/search")
async def rag_search(body: RagSearchIn, user: Admin) -> dict:
    """같은 질문을 '하이브리드만' 과 '재정렬까지' 로 나란히 검색해 본다 (권한 무시: 관리자 점검용)"""
    r = get_rag()
    kbs = body.kbs or list(r.knowledge_bases()) or [c["kb"] for c in kb_catalog()]
    out: dict[str, Any] = {"kbs": kbs}
    t = time.perf_counter()
    base = await (r._hybrid(body.query, kbs, body.top_k) if hasattr(r, "_hybrid") else r.search(body.query, kbs, body.top_k))
    out["hybrid"] = {"ms": round((time.perf_counter() - t) * 1000), "hits": [_hit(c) for c in base]}
    rr = getattr(r, "reranker", None)
    if rr is not None and rr.ready:
        t = time.perf_counter()
        hits = await r.search(body.query, kbs, body.top_k)
        out["reranked"] = {"ms": round((time.perf_counter() - t) * 1000), "hits": [_hit(c) for c in hits]}
    return out


@router.get("/rag/chunks")
def rag_chunks(user: Admin, doc_id: str = Query(min_length=1, max_length=64)) -> list[dict]:
    """문서 한 편이 어떻게 조각났는지 (검색 결과가 이상할 때 먼저 볼 곳)"""
    r = get_rag()
    by_id = getattr(r, "_by_id", {})
    from .rag import _chunk_id

    return [{"section": c.section, "kb": c.kb, "chars": len(c.text), "text": c.text[:1500],
             "vector": (_chunk_id(c) in by_id) if by_id else None}
            for c in getattr(r, "chunks", []) if c.doc_id == doc_id]


@router.get("/kb/catalog")
def kb_catalog_view(user: Admin) -> list[dict]:
    """등록된 지식베이스 + 색인 조각 수 + 콘솔에서 올린 문서 수. users.yaml 에 없는데 색인에만 있는 것도 표시"""
    chunks = get_rag().knowledge_bases()
    uploaded: dict[str, int] = {}
    for d in store.kb_docs():
        uploaded[d["kb"]] = uploaded.get(d["kb"], 0) + 1
    cat = kb_catalog()
    known = {c["kb"] for c in cat}
    cat += [{"kb": k, "desc": "", "roles": [], "unregistered": True} for k in chunks if k not in known]
    return [{**c, "chunks": chunks.get(c["kb"], 0), "uploaded": uploaded.get(c["kb"], 0)} for c in cat]


# --------------------------------------------------------------------------
# 파일 변환 · 지식베이스 문서 · 양식 · 파인튜닝 학습 데이터(문서 짝)
#   파일은 브라우저가 base64 로 읽어 JSON 으로 보낸다 (멀티파트 처리 라이브러리를 따로 두지 않으려고)
# --------------------------------------------------------------------------

_ID = r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$"
_KB = r"^kb_[a-z0-9_]{1,40}$"
_TASK = r"^[a-z][a-z0-9_]{0,63}$"
_DOC_MAX = 2_000_000  # 글자 수. 설계서 한 편이 수십만 자를 넘는 일은 드물다


class ConvertIn(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_b64: str = Field(min_length=1, max_length=(docconv.MAX_BYTES * 4) // 3 + 8)


@router.post("/convert")
def convert(body: ConvertIn, user: Admin) -> dict:
    """올린 파일을 Markdown 으로 바꿔 돌려준다 (저장하지 않음). 화면에서 확인·수정한 뒤 저장한다."""
    try:
        data = base64.b64decode(body.content_b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(400, "파일 내용을 읽지 못했습니다 (base64 아님)") from None
    try:
        md = docconv.to_markdown(body.filename, data)
    except docconv.DocConvError as e:
        raise HTTPException(400, str(e)) from None
    return {"filename": body.filename, "markdown": md, "chars": len(md), "pii": deidentify(md).kinds}


class XlsxIn(BaseModel):
    markdown: str = Field(min_length=1, max_length=2_000_000)
    filename: str = Field(default="문서", max_length=100)


@router.post("/export/xlsx")
def export_xlsx(body: XlsxIn, user: Admin) -> Response:
    """AI 가 쓴 Markdown 문서를 Excel 로 (표마다 시트). 저장하지 않고 바로 내려준다."""
    from urllib.parse import quote

    name = re.sub(r'[\\/:*?"<>|\r\n]', "_", body.filename).strip() or "문서"
    return Response(mdxlsx.to_xlsx(body.markdown),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}.xlsx"})


# ---- RFP 분석 ----


class RfpIn(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    file_name: str | None = Field(default=None, max_length=255)
    content: str = Field(min_length=1, max_length=5_000_000)


class ReqItem(BaseModel):
    id: str = Field(min_length=1, max_length=40)
    cat: str
    name: str = Field(default="", max_length=200)
    detail: str = Field(default="", max_length=4000)
    page: str = Field(default="", max_length=20)
    accept: str = "수용"
    note: str = Field(default="", max_length=1000)


class RfpPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    reqs: list[ReqItem] | None = Field(default=None, max_length=3000)


def _rfp_or_404(rfp_id: int, with_content: bool = False) -> dict:
    r = store.rfp(rfp_id, with_content=with_content)
    if not r:
        raise HTTPException(404, "없는 RFP")
    return r


@router.get("/rfp")
def rfp_list(user: Admin) -> list[dict]:
    return [{**r, "running": rfp.is_running(r["id"])} for r in store.rfps()]


@router.post("/rfp")
def rfp_create(body: RfpIn, bg: BackgroundTasks, user: Admin) -> dict:
    """RFP 를 저장하고 요구사항 추출을 뒤에서 시작한다. 화면은 GET /rfp/{id} 로 진행 상황을 본다."""
    rid = store.add_rfp(body.title, body.content, user.id, file_name=body.file_name)
    store.log_change(user.id, "rfp", str(rid), "add", {"title": body.title, "chars": len(body.content)})
    bg.add_task(rfp.extract, rid, user.id)
    return {"ok": True, "id": rid, "windows": len(rfp.windows(body.content))}


@router.get("/rfp/{rfp_id}")
def rfp_detail(rfp_id: int, user: Admin) -> dict:
    r = _rfp_or_404(rfp_id, with_content=True)
    content = r.pop("content")
    return {**r, "chars": len(content), "running": rfp.is_running(rfp_id), "cats": rfp.CATS, "accepts": rfp.ACCEPT}


@router.put("/rfp/{rfp_id}")
def rfp_update(rfp_id: int, body: RfpPatch, user: Admin) -> dict:
    _rfp_or_404(rfp_id)
    if rfp.is_running(rfp_id) and body.reqs is not None:
        raise HTTPException(409, "아직 요구사항을 뽑는 중입니다. 끝난 뒤 고치세요")
    reqs = None
    if body.reqs is not None:
        ids = [r.id.strip() for r in body.reqs]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise HTTPException(400, f"요구사항 ID 가 겹칩니다: {', '.join(dup[:5])}")
        bad = [r.id for r in body.reqs if r.cat not in rfp.CATS or r.accept not in rfp.ACCEPT]
        if bad:
            raise HTTPException(400, f"구분·수용여부 값이 잘못됐습니다: {', '.join(bad[:5])}")
        reqs = [{**r.model_dump(), "id": r.id.strip()} for r in body.reqs]
    store.update_rfp(rfp_id, {"title": body.title, "reqs": reqs}, user.id)
    store.log_change(user.id, "rfp", str(rfp_id), "update",
                     {"title": body.title, "reqs": None if reqs is None else len(reqs)})
    return {"ok": True}


@router.post("/rfp/{rfp_id}/extract")
def rfp_reextract(rfp_id: int, bg: BackgroundTasks, user: Admin) -> dict:
    """요구사항을 처음부터 다시 뽑는다 (고친 목록은 덮어쓴다)"""
    _rfp_or_404(rfp_id)
    if rfp.is_running(rfp_id):
        raise HTTPException(409, "이미 뽑는 중입니다")
    bg.add_task(rfp.extract, rfp_id, user.id)
    return {"ok": True}


@router.delete("/rfp/{rfp_id}")
def rfp_delete(rfp_id: int, user: Admin) -> dict:
    if not store.delete_rfp(rfp_id, user.id):
        raise HTTPException(404, "없는 RFP")
    store.log_change(user.id, "rfp", str(rfp_id), "delete", {})
    return {"ok": True}


@router.get("/rfp/{rfp_id}/xlsx")
def rfp_xlsx(rfp_id: int, user: Admin) -> Response:
    from urllib.parse import quote

    r = _rfp_or_404(rfp_id)
    name = re.sub(r'[\\/:*?"<>|\r\n]', "_", r["title"]).strip() + " 요구사항 정의서"
    return Response(mdxlsx.to_xlsx(rfp.to_markdown(r["title"], r["reqs"])),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}.xlsx"})


# ---- 지식베이스 문서 (DB) ----

class KbDocIn(BaseModel):
    kb: str = Field(pattern=_KB)
    title: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1, max_length=_DOC_MAX)
    file_name: str | None = Field(None, max_length=255)


def _file_doc_ids() -> set[str]:
    return {c.doc_id for c in load_documents(settings.docs_dir)}


@router.get("/kb/docs")
def kb_docs(user: Admin) -> dict:
    return {"docs": store.kb_docs(), "file_docs": sorted(_file_doc_ids()), "rag_mode": settings.rag_mode}


@router.get("/kb/docs/{doc_id}")
def kb_doc(doc_id: str, user: Admin) -> dict:
    d = store.kb_doc(doc_id)
    if not d:
        raise HTTPException(404, "없는 문서")
    return d


@router.put("/kb/docs/{doc_id}")
def kb_doc_save(doc_id: Annotated[str, Path(pattern=_ID)], body: KbDocIn, user: Admin) -> dict:
    if doc_id in _file_doc_ids():
        raise HTTPException(409, f"{doc_id} 는 배포 파일(data/docs) 문서 ID 입니다. 다른 ID 를 쓰세요")
    if body.kb not in {c["kb"] for c in kb_catalog()}:
        # 어느 역할에도 없는 지식베이스에 넣으면 아무도 검색하지 못한다
        raise HTTPException(400, f"{body.kb} 는 등록되지 않은 지식베이스입니다. users.yaml 의 all_kbs·역할 kbs 에 먼저 추가하세요")
    store.save_kb_doc(doc_id, body.kb, body.title, body.content, body.file_name, user.id)
    total = get_rag().reindex()
    store.log_change(user.id, "kb", doc_id, "save", {"kb": body.kb, "title": body.title, "chars": len(body.content)})
    sections = sum(1 for c in getattr(get_rag(), "chunks", []) if c.doc_id == doc_id)
    return {"ok": True, "doc_id": doc_id, "sections": sections, "chunks": total,
            "note": "저장했지만 RAG 솔루션에 보내지 못했습니다. 솔루션이 살아나면 '다시 읽기'를 눌러 주세요"
                    if settings.rag_mode == "http" and total < 0 else ""}


@router.delete("/kb/docs/{doc_id}")
def kb_doc_delete(doc_id: str, user: Admin) -> dict:
    if not store.delete_kb_doc(doc_id, user.id):
        raise HTTPException(404, "없는 문서")
    total = get_rag().reindex()
    store.log_change(user.id, "kb", doc_id, "delete")
    return {"ok": True, "chunks": total}


# ---- 양식: 프롬프트 system 의 [양식] 구역만 바꿔 새 버전을 만든다 ----

class TemplateIn(BaseModel):
    template: str = Field(min_length=1, max_length=20_000)
    note: str = Field("", max_length=500)
    activate: bool = False


# 줄 맨 앞의 '[양식]' 부터 다음 줄 맨 앞 '[제목]' 직전까지 (본문 속 "[양식]을 따라" 같은 글자에는 걸리지 않게)
_FORM = re.compile(r"(^\[양식\][^\n]*\n)(.*?)(\n\[[^\]\n]+\][^\n]*\n)", re.S | re.M)


@router.post("/prompts/{name}/template")
def prompt_template(name: str, body: TemplateIn, user: Admin) -> dict:
    reg = get_prompts()
    try:
        cur = reg.get(name)
    except KeyError:
        raise HTTPException(404, f"없는 프롬프트: {name}") from None
    if not _FORM.search(cur.system):
        raise HTTPException(400, "이 프롬프트에는 바꿀 [양식] 구역이 없습니다 (system 에 '[양식]' 다음 '[다른 제목]' 이 있어야 합니다)")
    system = _FORM.sub(lambda m: m.group(1) + body.template.strip() + "\n" + m.group(3), cur.system, count=1)
    note = body.note or f"양식 교체 ({cur.version} 기준)"
    try:
        out = reg.create_version(name, system, cur.user, note, user.id)
    except PromptError as e:
        raise HTTPException(400, str(e)) from None
    if body.activate:
        out["previous"] = reg.set_active(name, out["version"], user.id)
        out["active"] = out["version"]
    return out


# ---- 파인튜닝 학습 데이터 (입력 문서 → 정답 문서) ----

class PairIn(BaseModel):
    task: str = Field("design_doc", pattern=_TASK)
    title: str = Field(min_length=1, max_length=255)
    src: str = Field(min_length=1, max_length=_DOC_MAX)
    tgt: str = Field(min_length=1, max_length=_DOC_MAX)
    src_file: str | None = Field(None, max_length=255)
    tgt_file: str | None = Field(None, max_length=255)
    split: str = Field("TRAIN", pattern="^(TRAIN|EVAL)$")
    source: str = Field("UPLOAD", pattern="^(UPLOAD|AI_EDIT)$")
    note: str | None = Field(None, max_length=1000)


class PairPatch(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=255)
    src: str | None = Field(None, min_length=1, max_length=_DOC_MAX)
    tgt: str | None = Field(None, min_length=1, max_length=_DOC_MAX)
    status: str | None = Field(None, pattern="^(DRAFT|APPROVED|EXCLUDED)$")
    split: str | None = Field(None, pattern="^(TRAIN|EVAL)$")
    note: str | None = Field(None, max_length=1000)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) * 2 // 3)  # 한국어는 대략 글자 1.5개에 토큰 1개 (대략치)


@router.get("/train/pairs")
def train_pairs(user: Admin, task: str | None = None, status: str | None = None, split: str | None = None) -> dict:
    rows = store.train_pairs(task, status, split)
    counts: dict[str, int] = {}
    for r in store.train_pairs(task):
        k = f"{r['status']}/{r['split']}"
        counts[k] = counts.get(k, 0) + 1
    return {"items": rows, "counts": counts}


@router.get("/train/pairs/{pair_id}")
def train_pair(pair_id: int, user: Admin) -> dict:
    p = store.train_pair(pair_id)
    if not p:
        raise HTTPException(404, "없는 학습 데이터")
    p["pii"] = {"src": deidentify(p["src"] or "").kinds, "tgt": deidentify(p["tgt"] or "").kinds}
    p["approx_tokens"] = _approx_tokens((p["src"] or "") + (p["tgt"] or ""))
    return p


@router.post("/train/pairs")
def train_pair_add(body: PairIn, user: Admin) -> dict:
    pid = store.add_train_pair(body.task, body.title, body.src, body.tgt, user.id, src_file=body.src_file,
                               tgt_file=body.tgt_file, split=body.split, source=body.source, note=body.note)
    store.log_change(user.id, "train", body.task, "add", {"id": pid, "title": body.title, "source": body.source})
    return {"ok": True, "id": pid}


@router.put("/train/pairs/{pair_id}")
def train_pair_update(pair_id: int, body: PairPatch, user: Admin) -> dict:
    if not store.update_train_pair(pair_id, body.model_dump(exclude_none=True), user.id):
        raise HTTPException(404, "없는 학습 데이터")
    store.log_change(user.id, "train", str(pair_id), "update",
                     {k: v for k, v in body.model_dump(exclude_none=True).items() if k not in ("src", "tgt")})
    return {"ok": True}


@router.delete("/train/pairs/{pair_id}")
def train_pair_delete(pair_id: int, user: Admin) -> dict:
    if not store.delete_train_pair(pair_id, user.id):
        raise HTTPException(404, "없는 학습 데이터")
    store.log_change(user.id, "train", str(pair_id), "delete")
    return {"ok": True}


def _pair_messages(task: str, src: str, tgt: str) -> list[dict[str, str]]:
    """학습 입력을 실제 서비스와 같은 모양으로: 지금 적용 중인 프롬프트(양식 포함)로 감싼다."""
    try:
        _, msgs = get_prompts().render(task, None, question=src, documents="(없음)")
    except KeyError:
        msgs = [{"role": "user", "content": src}]
    return [*msgs, {"role": "assistant", "content": tgt}]


@router.get("/train/export.jsonl")
def train_export(user: Admin, task: str = Query("design_doc", pattern=_TASK),
                 split: str = Query("TRAIN", pattern="^(TRAIN|EVAL)$")) -> Response:
    """검토완료(APPROVED)만 내보낸다. split=TRAIN 은 학습용, EVAL 은 평가용."""
    rows = store.train_pairs(task, "APPROVED", split, with_content=True)
    lines = [json.dumps({"messages": _pair_messages(task, r["src"], r["tgt"]),
                         "meta": {"id": r["id"], "title": r["title"], "source": r["source"]}}, ensure_ascii=False)
             for r in rows]
    store.log_change(user.id, "train", task, "export", {"rows": len(lines), "split": split})
    body = "\n".join(lines) + ("\n" if lines else "")
    fname = f"{task}_{split.lower()}.jsonl"
    return Response(body.encode("utf-8"), media_type="application/jsonl",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})



# --------------------------------------------------------------------------
# 업무 규칙 (Rule 엔진)
#   주의: /rules/hits, /rules/test 를 /rules/{rule_id} 보다 먼저 선언
# --------------------------------------------------------------------------


class RuleTest(BaseModel):
    stage: str | None = Field(None, pattern="^(input|output)$")   # guard 시험
    workflow: str = Field("rag_qa", max_length=100)
    text: str = Field("", max_length=8000)
    ruleset: str | None = Field(None, max_length=100)              # decision 시험
    facts: dict[str, Any] = Field(default_factory=dict)


@router.get("/rules")
def rules_list(user: Admin) -> dict:
    book = get_rules()
    hits = store.rule_hit_counts(30)
    items = [{**r, "hits_30d": hits.get(r["id"], {})} for r in book.list()]
    return {"rules": items, "rulesets": book.rulesets}


@router.get("/rules/hits")
def rules_hits(user: Admin, rule_id: str | None = None, limit: int = Query(100, ge=1, le=500)) -> list[dict]:
    return store.recent_rule_hits(limit, rule_id)


@router.post("/rules/test")
def rules_test(body: RuleTest, user: Admin) -> dict:
    """저장된 규칙을 바꾸지 않고 시험해 본다 (이력에 남지 않음)."""
    book = get_rules()
    if body.ruleset:
        try:
            return {"type": "decision", **book.decide(body.ruleset, body.facts)}
        except KeyError:
            raise HTTPException(404, f"없는 ruleset: {body.ruleset}") from None
    if not body.stage:
        raise HTTPException(400, "stage(input|output) 또는 ruleset 을 주세요")
    g = book.apply_guards(body.stage, body.text, body.workflow)
    return {"type": "guard", "blocked": g.blocked, "message": g.message, "text": g.text, "hits": g.hits}


@router.get("/rules/{rule_id}")
def rule_get(rule_id: str, user: Admin) -> dict:
    try:
        r = get_rules().get(rule_id)
    except KeyError:
        raise HTTPException(404, "없는 규칙") from None
    return {**r, "history": store.changes(kind="rule", target=rule_id, limit=50)}


@router.put("/rules/{rule_id}")
def rule_save(rule_id: str, body: dict[str, Any], user: Admin) -> dict:
    if body.get("id", rule_id) != rule_id:
        raise HTTPException(400, "주소의 id 와 본문의 id 가 다릅니다")
    clean = {k: v for k, v in body.items() if k not in ("source", "version", "changed_by", "changed_at",
                                                        "hits_30d", "history")}
    clean["id"] = rule_id
    try:
        return get_rules().save(clean, user.id)
    except RuleError as e:
        raise HTTPException(400, str(e)) from None


@router.post("/rules/{rule_id}/enabled")
def rule_enable(rule_id: str, value: bool, user: Admin) -> dict:
    try:
        return get_rules().set_enabled(rule_id, value, user.id)
    except KeyError:
        raise HTTPException(404, "없는 규칙") from None


@router.post("/rules/{rule_id}/reset")
def rule_reset(rule_id: str, user: Admin) -> dict:
    try:
        return get_rules().reset(rule_id, user.id)
    except KeyError:
        raise HTTPException(404, "배포 기본 규칙만 되돌릴 수 있습니다") from None


@router.delete("/rules/{rule_id}")
def rule_delete(rule_id: str, user: Admin) -> dict:
    try:
        return {"ok": True, "how": get_rules().delete(rule_id, user.id)}
    except KeyError:
        raise HTTPException(404, "없는 규칙") from None


# --------------------------------------------------------------------------
# ML 모델 연계
# --------------------------------------------------------------------------


class NewModel(BaseModel):
    name: str = Field(..., max_length=40)
    description: str = Field("", max_length=500)
    task: str = Field("regression", max_length=40)
    output: dict[str, Any] = Field(default_factory=dict)
    features: list[dict[str, Any]] = Field(..., max_length=100)


class NewMLVersion(BaseModel):
    version: str = Field(..., max_length=30)
    kind: str = Field("http", pattern="^(http|builtin)$")
    endpoint: str = Field("", max_length=500)
    handler: str = Field("", max_length=100)
    note: str = Field("", max_length=500)
    activate: bool = False


class MLTest(BaseModel):
    features: dict[str, Any] = Field(default_factory=dict)
    version: str | None = None


@router.get("/ml/models")
def ml_models(user: Admin) -> list[dict]:
    reg = get_ml()
    out = []
    for m in reg.info():
        m["metrics"] = store.ml_metrics(m["name"])
        m["history"] = store.changes(kind="ml", target=m["name"], limit=30)
        out.append(m)
    return out


@router.post("/ml/models")
def ml_create(body: NewModel, user: Admin) -> dict:
    try:
        get_ml().create_model(body.name, body.model_dump(exclude={"name"}), user.id)
    except MLError as e:
        raise HTTPException(400, str(e)) from None
    return {"ok": True, "name": body.name}


@router.post("/ml/models/{name}/versions")
def ml_add_version(name: str, body: NewMLVersion, user: Admin) -> dict:
    reg = get_ml()
    try:
        out = reg.add_version(name, body.version, body.model_dump(exclude={"version", "activate"}), user.id)
        if body.activate:
            out["previous"] = reg.set_active(name, body.version, user.id)
    except KeyError:
        raise HTTPException(404, f"없는 모델: {name}") from None
    except MLError as e:
        raise HTTPException(400, str(e)) from None
    return out


@router.post("/ml/models/{name}/active")
def ml_activate(name: str, version: Annotated[str, Query(max_length=30)], user: Admin) -> dict:
    try:
        before = get_ml().set_active(name, version, user.id)
    except KeyError:
        raise HTTPException(404, "없는 모델/버전") from None
    return {"ok": True, "name": name, "active": version, "previous": before}


@router.post("/ml/models/{name}/predict")
async def ml_test(name: str, body: MLTest, user: Admin) -> dict:
    """시험 호출 (예측 이력에는 admin 호출로 남는다)."""
    try:
        return await get_ml().predict(name, body.features, user_id=user.id, request_id="admin-test",
                                      version=body.version)
    except KeyError:
        raise HTTPException(404, "없는 모델/버전") from None
    except MLError as e:
        raise HTTPException(400, str(e)) from None


@router.post("/ml/models/{name}/train")
def ml_train(name: str, user: Admin, activate_if_better: bool = False) -> dict:
    """쌓인 실제 결과로 새 버전 학습. 검증 점수를 지금 적용 버전과 비교해 돌려준다."""
    try:
        return get_ml().train(name, user.id, activate_if_better=activate_if_better)
    except KeyError:
        raise HTTPException(404, f"없는 모델: {name}") from None
    except MLError as e:
        raise HTTPException(400, str(e)) from None


@router.get("/market/stats")
def market_stats(user: Admin) -> dict:
    """중고장터 학습 데이터 현황."""
    return store.listing_stats()


@router.get("/ml/predictions")
def ml_predictions(user: Admin, model: str | None = None, limit: int = Query(100, ge=1, le=500)) -> list[dict]:
    return store.predictions(model, limit)


@router.get("/ml/models/{name}/metrics")
def ml_model_metrics(name: str, user: Admin) -> list[dict]:
    return store.ml_metrics(name)


# --------------------------------------------------------------------------
# 보안 · 알림
# --------------------------------------------------------------------------


@router.get("/security")
def security_status(user: Admin) -> dict:
    """보안 설정 상태 (값 자체가 아니라 켜졌는지만 보여 준다)."""
    return {
        "db": store.ping(),
        "auth_mode": settings.auth_mode,
        "jwt": {"hs_key": bool(settings.jwt_secret), "public_key": bool(settings.jwt_public_key),
                "issuer": settings.jwt_issuer or None, "audience": settings.jwt_audience or None,
                "role_claim": settings.jwt_role_claim, "role_map": settings.jwt_role_map,
                "algorithms": settings.jwt_algorithms},
        "roles": roles(),
        "encryption": {"enabled": crypto.enabled(),
                       "fields": ["이력 질문·답변", "대화 메모리", "피드백 의견", "ML 입력값"]},
        "masking": settings.masking_enabled,
        "rate_limit": {"per_minute": settings.rate_per_minute, "by_role": settings.rate_per_minute_by_role,
                       "daily_tokens": settings.daily_token_quota, "daily_by_role": settings.daily_token_quota_by_role,
                       "rejected_since_start": limits.rejected},
        "retention": {"audit_days": settings.retention_days_audit, "memory_days": settings.retention_days_memory},
        "http_allowlist": settings.http_allowlist,
        "alerts": {"window_min": settings.alert_window_min, "degraded_rate": settings.alert_degraded_rate,
                   "p95_ms": settings.alert_p95_ms, "negative_rate": settings.alert_negative_rate,
                   "webhook": bool(settings.alert_webhook_url)},
    }


@router.post("/security/purge")
def security_purge(user: Admin) -> dict:
    n = store.purge(settings.retention_days_audit, settings.retention_days_memory)
    store.log_change(user.id, "ops", "retention", "purge", n)
    return {"ok": True, "deleted": n}


@router.get("/alerts")
async def alert_list(user: Admin) -> list[dict]:
    return await alerts.check()
