"""AI Gateway - 업무 시스템이 보는 단 하나의 길목.

업무 화면은 /v1/chat 만 알면 된다. RAG 제품 주소도, LLM 서버 주소도 모른다.
한 요청이 지나가는 순서는 늘 같다.

  인증 → 사용량 제한 → 권한(지식베이스·도구·워크플로우) → 입력 비식별화 → 입력 정책(guard)
       → 워크플로우 실행 → 출력 마스킹 → 출력 정책(guard) → 이력 저장 → 응답
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse

from . import admin_api, alerts, drafts, limits, market, store
from . import tools as tools_mod
from .admin_api import router as admin_router
from .config import settings
from .deps import current_user, limited_user
from .llm import get_llm
from .ml import MLError, get_ml
from .prompts import get_prompts
from .rag import get_rag
from .rules import GuardResult, get_rules
from .schemas import (ActualRequest, ChatRequest, ChatResponse, FeedbackRequest, ListingDraftRequest,
                      ListingDraftResponse, ListingEvent, ListingImport, PredictRequest, RunRequest, StepTrace)
from .security import User, allowed_kbs, deidentify, mask_output
from .workflow import Engine, RunResult, get_workflows

log = logging.getLogger("aicore")


async def _housekeeping() -> None:
    """보관 기간 정리(하루 한 번) + 알림 확인(5분마다, 웹훅이 있을 때)."""
    last_purge = 0.0
    while True:
        try:
            if time.time() - last_purge >= 86_400:
                n = store.purge(settings.retention_days_audit, settings.retention_days_memory)
                last_purge = time.time()
                if any(n.values()):
                    store.log_change("system", "ops", "retention", "purge", n)
            if settings.alert_webhook_url:
                await alerts.notify()
        except Exception:  # noqa: BLE001  정리 작업 실패가 서비스를 멈추게 하지 않는다
            log.exception("housekeeping 실패")
        await asyncio.sleep(300)


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    # 검색 준비(문서 읽기 → 벡터 색인·재정렬 모델은 뒤에서)를 첫 질문이 아니라 시작할 때 한다
    await asyncio.to_thread(get_rag)
    task = asyncio.create_task(_housekeeping())
    yield
    task.cancel()


app = FastAPI(title=settings.app_name, version="0.3.0", lifespan=lifespan)
app.include_router(admin_router)
STATIC = Path(__file__).parent / "static"

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
_ADMIN_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
              "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    for k, v in _SECURITY_HEADERS.items():
        resp.headers.setdefault(k, v)
    if request.url.path in ("/admin", "/app"):
        resp.headers["Content-Security-Policy"] = _ADMIN_CSP
        resp.headers["Cache-Control"] = "no-store"
    return resp


# --------------------------------------------------------------------------
# 공통 실행 경로
# --------------------------------------------------------------------------


def _prepare(req_workflow: str | None, user: User):
    name = req_workflow or settings.default_workflow
    try:
        wf = get_workflows().get(name)
    except KeyError:
        raise HTTPException(404, f"없는 워크플로우입니다: {name}") from None
    if not user.may_run(name):
        raise HTTPException(403, f"실행 권한이 없습니다: {name}")
    return wf


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _guard_input(wf_name: str, text: str) -> GuardResult:
    """입력 정책. 비식별 처리한 글에 적용한다 (원문 개인정보는 규칙 엔진에도 넘기지 않음)."""
    return get_rules().apply_guards("input", text, wf_name)


def _blocked_run(g: GuardResult) -> RunResult:
    """입력 정책에 막힌 요청: 워크플로우를 돌리지 않고 안내문으로 답한다."""
    hit = g.hits[-1]
    return RunResult(answer=g.message, steps=[StepTrace(
        id="policy", type="rule", status="blocked", detail=f"[{hit['rule_id']}] {hit['name']}")])


def _policy_view(hits: list[dict]) -> list[dict]:
    return [{k: h[k] for k in ("rule_id", "name", "stage", "action")} for h in hits if h.get("kind") == "guard"]


def _finish(
    *, request_id: str, session_id: str, wf_name: str, question_raw: str,
    de_kinds: list[str], res: RunResult, user: User, kbs: list[str], started: float,
    input_guard: GuardResult, keep_memory: bool = True,
) -> ChatResponse:
    answer, masked_out = mask_output(res.answer)
    hits = list(input_guard.hits)
    blocked = input_guard.blocked
    if not blocked:
        og = get_rules().apply_guards("output", answer, wf_name)
        hits += og.hits
        blocked = og.blocked
        answer = og.message if og.blocked else og.text
    resp = ChatResponse(
        request_id=request_id, session_id=session_id, workflow=wf_name, answer=answer,
        citations=[] if blocked else res.citations, steps=res.steps, outputs={} if blocked else res.outputs,
        masked=sorted(set(de_kinds) | set(masked_out)), degraded=res.degraded,
        usage=res.usage, latency_ms=round((time.perf_counter() - started) * 1000, 1),
        model=res.model, prompt_versions=res.prompt_versions,
        blocked=blocked, policy=_policy_view(hits),
    )
    if keep_memory and not input_guard.blocked:
        store.add_memory(session_id, user.id, "user", question_raw[:4000])
        store.add_memory(session_id, user.id, "assistant", answer[:4000])
    store.write_audit({
        "request_id": resp.request_id, "user_id": user.id, "user_role": user.role,
        "session_id": session_id, "workflow": wf_name,
        "question": mask_output(question_raw)[0], "answer": answer,
        "kbs": kbs, "citations": [c.model_dump() for c in resp.citations],
        "masked": resp.masked, "steps": [s.model_dump() for s in resp.steps],
        "prompt_versions": resp.prompt_versions, "model": resp.model,
        "degraded": resp.degraded, "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens, "llm_calls": resp.usage.llm_calls,
        "latency_ms": resp.latency_ms,
    })
    store.add_rule_hits([{**h, "request_id": request_id, "user_id": user.id, "workflow": wf_name}
                         for h in hits + res.rule_hits])
    return resp


def _history(req: ChatRequest) -> list[dict[str, str]]:
    """대화 이력. 호출 측이 보냈으면 그것(개인정보는 가려서), 아니면 서버에 저장된 세션 메모리."""
    if req.history is None:
        return store.get_memory(req.session_id, settings.memory_turns)
    recent = req.history[-settings.memory_turns * 2:]
    return [{"role": m.role, "content": deidentify(m.content).text} for m in recent]


def _inputs(wf, question: str, variables: dict[str, Any],
            history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    data = {k: "" for k in wf.inputs}
    data.update(variables)
    data["question"] = question
    # 이어지는 질문("그건 얼마예요?")을 검색할 수 있게 바로 앞 사용자 질문을 같이 넘긴다 (워크플로우가 쓰면 씀)
    data["prev_question"] = next((m["content"] for m in reversed(history or []) if m["role"] == "user"), "")
    return data


# --------------------------------------------------------------------------
# 업무 시스템용 API
# --------------------------------------------------------------------------


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, user: Annotated[User, Depends(limited_user)]) -> ChatResponse:
    started = time.perf_counter()
    rid = _new_id()
    wf = _prepare(req.workflow, user)
    kbs = allowed_kbs(user)
    de = deidentify(req.question)  # 모델·외부 제품에 원문 개인정보를 넘기지 않는다
    g = _guard_input(wf.name, de.text)
    if g.blocked:
        res = _blocked_run(g)
    else:
        ctx = tools_mod.ToolContext(user=user, kbs=kbs, variables=req.variables, request_id=rid)
        hist = _history(req)
        res = await Engine(ctx).run(wf, _inputs(wf, g.text, req.variables, hist), history=hist)
    return _finish(request_id=rid, session_id=req.session_id,
                   wf_name=wf.name, question_raw=req.question, de_kinds=de.kinds,
                   res=res, user=user, kbs=kbs, started=started, input_guard=g,
                   keep_memory=req.history is None)


@app.post("/v1/chat/stream")
async def chat_stream(req: ChatRequest, user: Annotated[User, Depends(limited_user)]):
    """SSE. 스텝 진행 상황을 먼저 흘리고 마지막 생성 스텝의 토큰을 이어 보낸다.

    출력 정책(가림·덧붙임·차단)은 다 만든 뒤에 적용되므로, 화면은 마지막 final 이벤트의 answer 로 바꿔 그려야 한다.
    """
    started = time.perf_counter()
    rid = _new_id()
    wf = _prepare(req.workflow, user)
    kbs = allowed_kbs(user)
    de = deidentify(req.question)
    g = _guard_input(wf.name, de.text)
    ctx = tools_mod.ToolContext(user=user, kbs=kbs, variables=req.variables, request_id=rid)

    async def gen():
        if g.blocked:
            res = _blocked_run(g)
            yield _sse({"type": "step", "step": res.steps[0].model_dump()})
        else:
            # 엔진은 따로 돌리고 이벤트는 큐로 받아 그때그때 흘려보낸다.
            # (다 끝난 뒤 한꺼번에 보내면 스트리밍할 이유가 없다)
            queue: asyncio.Queue[dict] = asyncio.Queue()
            done: dict[str, Any] = {}

            async def emit(event: dict) -> None:
                await queue.put(event)

            async def runner() -> None:
                try:
                    hist = _history(req)
                    done["res"] = await Engine(ctx).run(
                        wf, _inputs(wf, g.text, req.variables, hist), history=hist,
                        emit=emit, stream_final=True,
                    )
                except Exception as e:  # noqa: BLE001
                    done["error"] = f"{type(e).__name__}: {e}"
                finally:
                    await queue.put({"type": "__end__"})

            task = asyncio.create_task(runner())
            while True:
                event = await queue.get()
                if event.get("type") == "__end__":
                    break
                yield _sse(event)
            await task

            if err := done.get("error"):
                yield _sse({"type": "error", "message": err})
                yield "data: [DONE]\n\n"
                return
            res = done["res"]
            if res.citations:
                yield _sse({"type": "citations",
                            "citations": [c.model_dump() for c in res.citations]})
        resp = _finish(request_id=rid, session_id=req.session_id,
                       wf_name=wf.name, question_raw=req.question, de_kinds=de.kinds,
                       res=res, user=user, kbs=kbs, started=started, input_guard=g,
                       keep_memory=req.history is None)
        yield _sse({"type": "final", "response": resp.model_dump()})
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


@app.post("/v1/workflows/{name}/run", response_model=ChatResponse)
async def run_workflow(
    name: str, req: RunRequest, user: Annotated[User, Depends(limited_user)]
) -> ChatResponse:
    """워크플로우를 입력값으로 직접 실행한다 (배치·연계용)."""
    started = time.perf_counter()
    rid = _new_id()
    wf = _prepare(name, user)
    kbs = allowed_kbs(user)
    question = str(req.inputs.get("question", ""))
    de = deidentify(question)
    g = _guard_input(wf.name, de.text)
    if g.blocked:
        res = _blocked_run(g)
    else:
        inputs = {k: req.inputs.get(k, "") for k in wf.inputs} | {"question": g.text}
        # 질문 말고 다른 글 입력(입력 자료·양식 등)도 모델에 가기 전에 개인정보를 가린다
        for k, v in inputs.items():
            if k != "question" and isinstance(v, str) and v:
                d = deidentify(v)
                inputs[k] = d.text
                de.kinds.extend(x for x in d.kinds if x not in de.kinds)
        ctx = tools_mod.ToolContext(user=user, kbs=kbs, variables=req.inputs, request_id=rid)
        res = await Engine(ctx).run(wf, inputs)
    return _finish(request_id=rid, session_id=req.session_id,
                   wf_name=wf.name, question_raw=question, de_kinds=de.kinds,
                   res=res, user=user, kbs=kbs, started=started, input_guard=g)


@app.post("/v1/ml/{model}/predict")
async def ml_predict(model: str, req: PredictRequest, user: Annotated[User, Depends(limited_user)]) -> dict:
    """업무 시스템이 예측 모델을 직접 부른다. 도구 권한 ml_predict 가 필요하다."""
    if not user.may_use_tool("ml_predict"):
        raise HTTPException(403, "예측 모델 사용 권한이 없습니다")
    try:
        return await get_ml().predict(model, req.features, user_id=user.id, version=req.version)
    except KeyError:
        raise HTTPException(404, f"없는 모델/버전: {model}") from None
    except MLError as e:
        raise HTTPException(400 if "예측 실패" not in str(e) else 502, str(e)) from None


@app.post("/v1/ml/predictions/{pred_id}/actual")
def ml_actual(pred_id: int, req: ActualRequest, user: Annotated[User, Depends(current_user)]) -> dict:
    """나중에 확정된 실제값을 붙인다 (예: 실제 판매 가격). 버전별 정확도(MAE) 계산에 쓴다."""
    if not user.may_use_tool("ml_predict"):
        raise HTTPException(403, "예측 모델 사용 권한이 없습니다")
    if not store.set_actual(pred_id, req.actual):
        raise HTTPException(404, "없는 예측 ID")
    return {"ok": True, "prediction_id": pred_id}


@app.post("/v1/drafts/listing", response_model=ListingDraftResponse)
async def draft_listing(
    req: ListingDraftRequest, user: Annotated[User, Depends(limited_user)]
) -> ListingDraftResponse:
    """사진 → 중고거래 판매글 초안 (제목·설명·카테고리·추천가).

    권한은 워크플로우와 같은 규칙으로 'listing_draft' 실행 권한을 본다.
    사진 원본은 저장하지 않고, 이력에는 메모와 결과 글만 남긴다.
    """
    if not user.may_run("listing_draft"):
        raise HTTPException(403, "실행 권한이 없습니다: listing_draft")
    started = time.perf_counter()
    rid = _new_id()
    de = deidentify(req.hint)
    try:
        d = await drafts.listing_draft(req.images, req.categories, de.text)
    except drafts.DraftInputError as e:
        raise HTTPException(400, str(e)) from e
    # 학습된 ML 이 있으면 카테고리 보정 · 추천 가격 (예측은 이 request_id 로 남아 나중에 실제 결과와 맞춰 본다)
    await market.enhance(d, req.categories, de.text, request_id=rid, user_id=user.id)
    title, m1 = mask_output(d.title)
    content, m2 = mask_output(d.content)
    resp = ListingDraftResponse(
        request_id=rid, title=title, content=content, category=d.category,
        price=d.price, tags=d.tags, confidence=d.confidence, model=d.model, mock=d.mock,
        degraded=d.degraded, latency_ms=round((time.perf_counter() - started) * 1000, 1),
        price_range=d.price_range, price_source=d.price_source, category_source=d.category_source,
    )
    store.write_audit({
        "request_id": resp.request_id, "user_id": user.id, "user_role": user.role,
        "session_id": "drafts", "workflow": "listing_draft",
        "question": f"[사진 {len(req.images)}장] {mask_output(req.hint)[0]}",
        "answer": f"{title}\n{content}", "kbs": [], "citations": [],
        "masked": sorted(set(de.kinds) | set(m1) | set(m2)), "steps": [],
        "prompt_versions": [d.prompt_version] if d.prompt_version else [], "model": d.model,
        "degraded": d.degraded, "prompt_tokens": d.prompt_tokens,
        "completion_tokens": d.completion_tokens, "llm_calls": 0 if d.mock else 1,
        "latency_ms": resp.latency_ms,
    })
    return resp


def _market_user(user: User) -> None:
    if not user.may_run("listing_draft"):
        raise HTTPException(403, "실행 권한이 없습니다: listing_draft")


@app.post("/v1/market/listings/events")
def listing_event(req: ListingEvent, user: Annotated[User, Depends(current_user)]) -> dict:
    """판매글의 실제 결과(등록·수정·판매완료·삭제). 학습 데이터로 쌓고 AI 초안의 정확도를 잰다."""
    _market_user(user)
    return market.record_event(req.event, req.item_id, draft_request_id=req.draft_request_id,
                               category=req.category, title=req.title, price=req.price)


@app.post("/v1/market/listings/import")
def listing_import(req: ListingImport, user: Annotated[User, Depends(current_user)]) -> dict:
    """이미 있는 판매글을 한 번에 넣는다 (처음 연동할 때 학습 데이터 채우기)."""
    _market_user(user)
    n = sum(1 for e in req.items if market.record_event(
        e.event, e.item_id, draft_request_id=e.draft_request_id, category=e.category,
        title=e.title, price=e.price, source="import"))
    store.log_change(user.id, "ml", "listing_sample", "import", {"rows": n})
    return {"ok": True, "imported": n}


@app.get("/v1/workflows")
def list_workflows(user: Annotated[User, Depends(current_user)]) -> list[dict]:
    return [w for w in get_workflows().info() if user.may_run(w["name"])]


@app.get("/v1/tools")
def list_tools(user: Annotated[User, Depends(current_user)]) -> list[dict]:
    return tools_mod.catalog(user)


@app.post("/v1/feedback")
def feedback(req: FeedbackRequest, user: Annotated[User, Depends(current_user)]) -> dict:
    store.add_feedback(req.request_id, user.id, req.score, req.comment)
    return {"ok": True}


@app.delete("/v1/sessions/{session_id}/memory")
def drop_memory(session_id: str, user: Annotated[User, Depends(current_user)]) -> dict:
    store.clear_memory(session_id)
    return {"ok": True, "session_id": session_id}


@app.get("/v1/me")
def me(user: Annotated[User, Depends(current_user)]) -> dict:
    return {"id": user.id, "name": user.name, "dept": user.dept, "role": user.role,
            "kbs": user.kbs, "tools": user.tools, "workflows": user.workflows}


# ---- 사용자 화면(/app)용: 관리자 API 와 같은 처리, 권한만 일반 사용자 ----

@app.get("/v1/doc-types")
def doc_types(user: Annotated[User, Depends(current_user)]) -> list[dict]:
    """문서 작성(si_doc)에서 고를 수 있는 종류 = doc_* 프롬프트. 실행 권한이 없으면 빈 목록"""
    if not user.may_run("si_doc"):
        return []
    return [{"type": p["name"][4:], "title": p.get("description") or p["name"]}
            for p in get_prompts().info() if p["name"].startswith("doc_")]


@app.post("/v1/convert")
def convert_file(body: admin_api.ConvertIn, user: Annotated[User, Depends(limited_user)]) -> dict:
    """입력 자료 파일 → Markdown (저장하지 않음)"""
    return admin_api.convert(body, user)


@app.post("/v1/export/xlsx")
def export_xlsx(body: admin_api.XlsxIn, user: Annotated[User, Depends(current_user)]):
    return admin_api.export_xlsx(body, user)


# --------------------------------------------------------------------------
# 운영
# --------------------------------------------------------------------------


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "app": settings.app_name}


@app.get("/readyz")
async def readyz() -> JSONResponse:
    llm = await get_llm().health()
    kb = get_rag().knowledge_bases()
    body = {
        "llm": llm,
        "rag": {"mode": settings.rag_mode, "knowledge_bases": kb,
                "chunks": sum(kb.values()) if kb else None,
                "vector": getattr(get_rag(), "vector_ready", None),
                "vector_chunks": getattr(get_rag(), "vector_count", None)},
        "workflows": get_workflows().names(),
        "db": store.ping(),
    }
    return JSONResponse(body, status_code=200 if llm.get("ok") else 503)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    """Prometheus 텍스트 형식. 수집기 붙이면 그대로 읽힌다."""
    s = store.stats()
    llm = get_llm().stats
    lines = [
        "# HELP aicore_requests_total 처리한 요청 수",
        "# TYPE aicore_requests_total counter",
        f"aicore_requests_total {s['total']}",
        "# HELP aicore_degraded_total LLM 폴백으로 응답한 수",
        "# TYPE aicore_degraded_total counter",
        f"aicore_degraded_total {s['degraded']}",
        "# HELP aicore_latency_ms_avg 평균 응답 시간",
        "# TYPE aicore_latency_ms_avg gauge",
        f"aicore_latency_ms_avg {s['avg_ms']:.1f}",
        "# HELP aicore_llm_calls_total LLM 호출 수",
        "# TYPE aicore_llm_calls_total counter",
        f"aicore_llm_calls_total {llm['calls']:.0f}",
        "# HELP aicore_llm_errors_total LLM 호출 실패 수",
        "# TYPE aicore_llm_errors_total counter",
        f"aicore_llm_errors_total {llm['errors']:.0f}",
        "# HELP aicore_llm_tokens_total 누적 토큰",
        "# TYPE aicore_llm_tokens_total counter",
        f"aicore_llm_tokens_total {llm['tokens']:.0f}",
    ]
    lines += [
        "# HELP aicore_llm_breaker_open LLM 서킷 브레이커가 열려 있으면 1",
        "# TYPE aicore_llm_breaker_open gauge",
        f"aicore_llm_breaker_open {int(get_llm().breaker.open)}",
        "# HELP aicore_rate_limited_total 사용량 제한으로 거절한 요청 수 (파드 기동 후)",
        "# TYPE aicore_rate_limited_total counter",
        f'aicore_rate_limited_total{{reason="rate"}} {limits.rejected["rate"]}',
        f'aicore_rate_limited_total{{reason="quota"}} {limits.rejected["quota"]}',
        "# HELP aicore_workflow_requests_total 워크플로우별 요청 수",
        "# TYPE aicore_workflow_requests_total counter",
    ]
    for row in s["by_workflow"]:
        lines.append(f'aicore_workflow_requests_total{{workflow="{_label(row["workflow"])}"}} {row["c"]}')
    lines += ["# HELP aicore_rule_hits_total 규칙 적중 수 (최근 30일)", "# TYPE aicore_rule_hits_total gauge"]
    for rid, by_action in store.rule_hit_counts(30).items():
        for action, c in by_action.items():
            lines.append(f'aicore_rule_hits_total{{rule="{_label(rid)}",action="{_label(action)}"}} {c}')
    lines += ["# HELP aicore_ml_predictions_total 예측 모델 호출 수", "# TYPE aicore_ml_predictions_total counter"]
    for name in get_ml().names():
        for m in store.ml_metrics(name):
            lab = f'model="{_label(name)}",version="{_label(m["version"])}"'
            lines.append(f"aicore_ml_predictions_total{{{lab}}} {m['calls']}")
            lines.append(f"aicore_ml_errors_total{{{lab}}} {m['errors'] or 0}")
    lines += ["# HELP aicore_alerts_active 지금 켜진 알림 수", "# TYPE aicore_alerts_active gauge",
              f"aicore_alerts_active {len(alerts.check_sync())}"]
    return "\n".join(lines) + "\n"


def _label(v: Any) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


# --------------------------------------------------------------------------
# 관리자
# --------------------------------------------------------------------------


@app.get("/admin", response_class=HTMLResponse)
def admin_page() -> HTMLResponse:
    return HTMLResponse((STATIC / "admin.html").read_text(encoding="utf-8"))


@app.get("/app", response_class=HTMLResponse)
def user_page() -> HTMLResponse:
    """일반 사용자 화면: 질문하기(근거 표시) · 문서 작성"""
    return HTMLResponse((STATIC / "app.html").read_text(encoding="utf-8"))


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse("/app")
