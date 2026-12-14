"""도구 레지스트리 (= 에이전트 하나로 합친 자리).

Agent 를 종류별로 띄우지 않고, 도구를 함수 하나씩 등록해 두고 워크플로우가 골라 쓴다.
도구마다 JSON Schema 를 달아 두었으므로 그대로 LLM function calling 에도 쓸 수 있고,
권한(security.User.tools)으로 사용자별 호출 가능 범위가 갈린다.

도구를 추가하려면 아래 register() 한 줄만 더하면 된다. 업무 도메인 기능은
여기에 넣지 말고 http_call 로 업무 시스템 API 를 부르는 쪽을 권장한다.
"""

from __future__ import annotations

import ast
import operator
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx

from .config import settings
from .rag import Chunk, get_rag
from .security import User, enforce_kb


@dataclass
class ToolContext:
    user: User
    kbs: list[str]
    variables: dict[str, Any] = field(default_factory=dict)
    request_id: str = ""


@dataclass
class ToolResult:
    name: str
    ok: bool
    data: Any = None
    evidence: list[str] = field(default_factory=list)
    error: str = ""
    ms: float = 0.0
    chunks: list[Chunk] = field(default_factory=list)

    def summary(self) -> str:
        if not self.ok:
            return f"{self.name}: 실패 - {self.error}"
        if self.chunks:
            return f"{self.name}: {len(self.chunks)}건 검색"
        return f"{self.name}: {str(self.data)[:200]}"


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    fn: Callable[..., Awaitable[ToolResult]]

    def openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


TOOLS: dict[str, Tool] = {}


def register(name: str, description: str, parameters: dict) -> Callable:
    def deco(fn):
        TOOLS[name] = Tool(name, description, parameters, fn)
        return fn

    return deco


def _ok(name, data, evidence=None, chunks=None, t0=0.0) -> ToolResult:
    return ToolResult(name, True, data, evidence or [], "",
                      (time.perf_counter() - t0) * 1000, chunks or [])


def _fail(name, err, t0=0.0) -> ToolResult:
    return ToolResult(name, False, None, [], err, (time.perf_counter() - t0) * 1000)


# --------------------------------------------------------------------------


@register(
    "search_documents",
    "사내 문서·규정에서 질문과 관련된 조각을 검색해 근거로 돌려준다",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "검색할 문장"},
            "top_k": {"type": "integer", "default": 6},
        },
        "required": ["query"],
    },
)
async def search_documents(ctx: ToolContext, query: str, top_k: int | None = None) -> ToolResult:
    t0 = time.perf_counter()
    k = top_k or settings.max_context_chunks
    try:
        hits = await get_rag().search(query, ctx.kbs, k)
    except Exception as e:  # noqa: BLE001
        return _fail("search_documents", f"검색 오류: {e}", t0)
    kept, dropped = enforce_kb(hits, ctx.kbs)  # 권한 post-filter
    data = {
        "count": len(kept),
        "dropped_by_acl": dropped,
        "searched_kbs": ctx.kbs,
        "hits": [
            {"doc_id": c.doc_id, "title": c.title, "section": c.section,
             "kb": c.kb, "score": c.score, "snippet": c.snippet()}
            for c in kept
        ],
    }
    return _ok("search_documents", data, [f"{c.doc_id} {c.section}" for c in kept], kept, t0)


@register(
    "http_call",
    "허용된 업무 시스템 REST API 를 호출한다 (화이트리스트 주소만 가능)",
    {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "method": {"type": "string", "enum": ["GET", "POST"], "default": "GET"},
            "body": {"type": "object"},
        },
        "required": ["url"],
    },
)
async def http_call(ctx: ToolContext, url: str, method: str = "GET", body: dict | None = None) -> ToolResult:
    t0 = time.perf_counter()
    if not any(url.startswith(p) for p in settings.http_allowlist):
        return _fail("http_call", f"허용되지 않은 주소입니다: {url}", t0)
    try:
        async with httpx.AsyncClient(timeout=settings.http_tool_timeout) as cli:
            r = (
                await cli.get(url)
                if method.upper() == "GET"
                else await cli.post(url, json=body or {})
            )
            r.raise_for_status()
            data = r.json() if "json" in r.headers.get("content-type", "") else r.text[:4000]
    except Exception as e:  # noqa: BLE001
        return _fail("http_call", f"{type(e).__name__}: {e}", t0)
    return _ok("http_call", data, [f"{method.upper()} {url}"], t0=t0)


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("허용되지 않은 식입니다")


@register(
    "calculator",
    "사칙연산 계산. 모델이 숫자를 틀리게 세는 것을 막는 용도",
    {
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "예: (1200000*3)/12"}},
        "required": ["expression"],
    },
)
async def calculator(ctx: ToolContext, expression: str) -> ToolResult:
    t0 = time.perf_counter()
    try:
        value = _eval(ast.parse(expression, mode="eval").body)
    except Exception as e:  # noqa: BLE001
        return _fail("calculator", f"계산 실패: {e}", t0)
    return _ok("calculator", {"expression": expression, "value": value}, t0=t0)


@register(
    "now",
    "현재 날짜와 시각을 돌려준다",
    {"type": "object", "properties": {}},
)
async def now(ctx: ToolContext) -> ToolResult:
    t0 = time.perf_counter()
    n = datetime.now().astimezone()
    return _ok("now", {"iso": n.isoformat(timespec="seconds"),
                       "date": n.strftime("%Y-%m-%d"), "time": n.strftime("%H:%M")}, t0=t0)


@register(
    "ml_predict",
    "등록된 예측 모델(ML)을 호출한다. 입력 항목은 모델 등록부의 features 를 따른다",
    {
        "type": "object",
        "properties": {
            "model": {"type": "string", "description": "모델 이름 (예: recovery_rate)"},
            "features": {"type": "object", "description": "입력값. 모델에 없는 항목은 무시"},
        },
        "required": ["model", "features"],
    },
)
async def ml_predict(ctx: ToolContext, model: str, features: dict | None = None) -> ToolResult:
    from .ml import MLError, format_prediction, get_ml

    t0 = time.perf_counter()
    try:
        p = await get_ml().predict(model, features or {}, user_id=ctx.user.id, request_id=ctx.request_id)
    except KeyError:
        return _fail("ml_predict", f"없는 모델입니다: {model}", t0)
    except MLError as e:
        return _fail("ml_predict", str(e), t0)
    return _ok("ml_predict", {**p, "text": format_prediction(p)},
               [f"{p['model']}/{p['version']} #{p['prediction_id']}"], t0=t0)


# --------------------------------------------------------------------------


async def call_tool(ctx: ToolContext, name: str, args: dict[str, Any]) -> ToolResult:
    """권한 확인 후 실행. 워크플로우와 에이전트 루프가 공통으로 쓴다."""
    tool = TOOLS.get(name)
    if tool is None:
        return ToolResult(name, False, error=f"없는 도구입니다: {name}")
    if not ctx.user.may_use_tool(name):
        return ToolResult(name, False, error=f"권한이 없습니다: {name}")
    try:
        return await tool.fn(ctx, **args)
    except TypeError as e:
        return ToolResult(name, False, error=f"인자 오류: {e}")
    except Exception as e:  # noqa: BLE001
        return ToolResult(name, False, error=f"{type(e).__name__}: {e}")


def catalog(user: User | None = None) -> list[dict]:
    out = []
    for t in TOOLS.values():
        if user and not user.may_use_tool(t.name):
            continue
        out.append({"name": t.name, "description": t.description, "parameters": t.parameters})
    return out
