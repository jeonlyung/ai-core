"""AI Gateway - 업무 시스템이 보는 단 하나의 길목.

업무 화면은 /v1/chat 만 알면 된다. RAG 제품 주소도, LLM 서버 주소도 모른다.
한 요청이 지나가는 순서는 늘 같다.

  인증 → 권한(지식베이스·도구·워크플로우) → 입력 비식별화
       → 워크플로우 실행 → 출력 마스킹 → 이력 저장 → 응답
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse

from . import drafts, store
from . import tools as tools_mod
from .config import settings
from .llm import get_llm
from .prompts import get_prompts
from .rag import get_rag
from .schemas import (ChatRequest, ChatResponse, FeedbackRequest, ListingDraftRequest,
                      ListingDraftResponse, RunRequest)
from .security import AuthError, User, allowed_kbs, authenticate, deidentify, mask_output
from .workflow import Engine, RunResult, get_workflows

app = FastAPI(title=settings.app_name, version="0.1.0")
STATIC = Path(__file__).parent / "static"


def current_user(authorization: Annotated[str | None, Header()] = None) -> User:
    try:
        return authenticate(authorization)
    except AuthError as e:
        raise HTTPException(401, str(e)) from e


def admin_only(user: Annotated[User, Depends(current_user)]) -> User:
    if user.role != "admin":
        raise HTTPException(403, "관리자만 접근할 수 있습니다")
    return user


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


def _finish(
    *, request_id: str, session_id: str, wf_name: str, question_raw: str,
    de_kinds: list[str], res: RunResult, user: User, kbs: list[str], started: float,
    keep_memory: bool = True,
) -> ChatResponse:
    answer, masked_out = mask_output(res.answer)
    resp = ChatResponse(
        request_id=request_id, session_id=session_id, workflow=wf_name, answer=answer,
        citations=res.citations, steps=res.steps, outputs=res.outputs,
        masked=sorted(set(de_kinds) | set(masked_out)), degraded=res.degraded,
        usage=res.usage, latency_ms=round((time.perf_counter() - started) * 1000, 1),
        model=res.model, prompt_versions=res.prompt_versions,
    )
    if keep_memory:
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
async def chat(req: ChatRequest, user: Annotated[User, Depends(current_user)]) -> ChatResponse:
    started = time.perf_counter()
    wf = _prepare(req.workflow, user)
    kbs = allowed_kbs(user)
    de = deidentify(req.question)  # 모델·외부 제품에 원문 개인정보를 넘기지 않는다
    ctx = tools_mod.ToolContext(user=user, kbs=kbs, variables=req.variables)
    res = await Engine(ctx).run(
        wf, _inputs(wf, de.text, req.variables, hist := _history(req)),
        history=hist,
    )
    return _finish(request_id=uuid.uuid4().hex[:12], session_id=req.session_id,
                   wf_name=wf.name, question_raw=req.question, de_kinds=de.kinds,
                   res=res, user=user, kbs=kbs, started=started,
                   keep_memory=req.history is None)


@app.post("/v1/chat/stream")
async def chat_stream(req: ChatRequest, user: Annotated[User, Depends(current_user)]):
    """SSE. 스텝 진행 상황을 먼저 흘리고 마지막 생성 스텝의 토큰을 이어 보낸다."""
    started = time.perf_counter()
    wf = _prepare(req.workflow, user)
    kbs = allowed_kbs(user)
    de = deidentify(req.question)
    ctx = tools_mod.ToolContext(user=user, kbs=kbs, variables=req.variables)

    async def gen():
        # 엔진은 따로 돌리고 이벤트는 큐로 받아 그때그때 흘려보낸다.
        # (다 끝난 뒤 한꺼번에 보내면 스트리밍할 이유가 없다)
        queue: asyncio.Queue[dict] = asyncio.Queue()
        done: dict[str, Any] = {}

        async def emit(event: dict) -> None:
            await queue.put(event)

        async def runner() -> None:
            try:
                done["res"] = await Engine(ctx).run(
                    wf, _inputs(wf, de.text, req.variables, hist := _history(req)),
                    history=hist,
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
        resp = _finish(request_id=uuid.uuid4().hex[:12], session_id=req.session_id,
                       wf_name=wf.name, question_raw=req.question, de_kinds=de.kinds,
                       res=res, user=user, kbs=kbs, started=started,
                       keep_memory=req.history is None)
        yield _sse({"type": "final", "response": resp.model_dump()})
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


@app.post("/v1/workflows/{name}/run", response_model=ChatResponse)
async def run_workflow(
    name: str, req: RunRequest, user: Annotated[User, Depends(current_user)]
) -> ChatResponse:
    """워크플로우를 입력값으로 직접 실행한다 (배치·연계용)."""
    started = time.perf_counter()
    wf = _prepare(name, user)
    kbs = allowed_kbs(user)
    question = str(req.inputs.get("question", ""))
    de = deidentify(question)
    inputs = {k: req.inputs.get(k, "") for k in wf.inputs} | {"question": de.text}
    ctx = tools_mod.ToolContext(user=user, kbs=kbs, variables=req.inputs)
    res = await Engine(ctx).run(wf, inputs)
    return _finish(request_id=uuid.uuid4().hex[:12], session_id=req.session_id,
                   wf_name=wf.name, question_raw=question, de_kinds=de.kinds,
                   res=res, user=user, kbs=kbs, started=started)


@app.post("/v1/drafts/listing", response_model=ListingDraftResponse)
async def draft_listing(
    req: ListingDraftRequest, user: Annotated[User, Depends(current_user)]
) -> ListingDraftResponse:
    """사진 → 중고거래 판매글 초안 (제목·설명·카테고리·추천가).

    권한은 워크플로우와 같은 규칙으로 'listing_draft' 실행 권한을 본다.
    사진 원본은 저장하지 않고, 이력에는 메모와 결과 글만 남긴다.
    """
    if not user.may_run("listing_draft"):
        raise HTTPException(403, "실행 권한이 없습니다: listing_draft")
    started = time.perf_counter()
    de = deidentify(req.hint)
    try:
        d = await drafts.listing_draft(req.images, req.categories, de.text)
    except drafts.DraftInputError as e:
        raise HTTPException(400, str(e)) from e
    title, m1 = mask_output(d.title)
    content, m2 = mask_output(d.content)
    resp = ListingDraftResponse(
        request_id=uuid.uuid4().hex[:12], title=title, content=content, category=d.category,
        price=d.price, tags=d.tags, confidence=d.confidence, model=d.model, mock=d.mock,
        degraded=d.degraded, latency_ms=round((time.perf_counter() - started) * 1000, 1),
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
                "chunks": sum(kb.values()) if kb else None},
        "workflows": get_workflows().names(),
        "db": settings.db_path.exists(),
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
    for row in s["by_workflow"]:
        lines.append(
            f'aicore_workflow_requests_total{{workflow="{row["workflow"]}"}} {row["c"]}'
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# 관리자
# --------------------------------------------------------------------------


@app.get("/admin/api/logs")
def admin_logs(user: Annotated[User, Depends(admin_only)], limit: int = Query(50, le=500)) -> list[dict]:
    return store.recent_logs(limit)


@app.get("/admin/api/stats")
def admin_stats(user: Annotated[User, Depends(admin_only)]) -> dict:
    return store.stats()


@app.get("/admin/api/prompts")
def admin_prompts(user: Annotated[User, Depends(admin_only)]) -> list[dict]:
    return get_prompts().info()


@app.get("/admin/api/prompts/{name}/{version}")
def admin_prompt_body(name: str, version: str, user: Annotated[User, Depends(admin_only)]) -> dict:
    try:
        p = get_prompts().get(name, version)
    except KeyError:
        raise HTTPException(404, "없는 프롬프트/버전") from None
    return {"name": p.name, "version": p.version, "system": p.system, "user": p.user}


@app.post("/admin/api/prompts/{name}/active")
def admin_set_active(
    name: str, version: Annotated[str, Query()], user: Annotated[User, Depends(admin_only)]
) -> dict:
    try:
        get_prompts().set_active(name, version)
    except KeyError:
        raise HTTPException(404, f"{name} 에 {version} 버전이 없습니다") from None
    return {"ok": True, "name": name, "active": version}


@app.get("/admin/api/workflows")
def admin_workflows(user: Annotated[User, Depends(admin_only)]) -> list[dict]:
    return get_workflows().info()


@app.get("/admin/api/workflows/{name}/source", response_class=PlainTextResponse)
def admin_workflow_source(name: str, user: Annotated[User, Depends(admin_only)]) -> str:
    try:
        wf = get_workflows().get(name)
    except KeyError:
        raise HTTPException(404, "없는 워크플로우") from None
    return wf.path.read_text(encoding="utf-8") if wf.path else ""


@app.post("/admin/api/reload")
def admin_reload(user: Annotated[User, Depends(admin_only)]) -> dict:
    """문서 재색인 + 프롬프트/워크플로우 다시 읽기. 배포 없이 흐름을 바꿀 때 쓴다."""
    chunks = get_rag().reindex()
    get_prompts().reload()
    n = get_workflows().reload()
    return {"ok": True, "chunks": chunks, "workflows": n}


@app.get("/admin/api/kb")
def admin_kb(user: Annotated[User, Depends(admin_only)]) -> dict:
    return get_rag().knowledge_bases()


@app.get("/admin", response_class=HTMLResponse)
def admin_page() -> HTMLResponse:
    return HTMLResponse((STATIC / "admin.html").read_text(encoding="utf-8"))


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse("/admin")
