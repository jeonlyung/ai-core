"""워크플로우 엔진.

AI 처리 순서를 코드가 아니라 YAML 로 적는다. 질문 분류 → 검색 → 생성 같은 흐름을
바꾸는 데 배포가 필요 없고, 흐름 자체가 문서가 된다.

스텝 타입
  retrieve   RAG 검색 (외부 제품 호출)
  llm        프롬프트 렌더 + 생성
  classify   라벨 분류 (룰 먼저, 애매하면 작은 모델)
  tool       도구 호출
  agent      모델이 도구를 골라 가며 도는 루프 (통합 에이전트)
  parallel   하위 스텝 동시 실행
  transform  값 가공 (join/truncate/json/template)
  rule       업무 판단 규칙 묶음(ruleset)을 입력값(facts)에 적용 (rules.py)

값 참조는 ${...} 로 쓴다.  ${inputs.question}, ${search.text}, ${route.label}
조건은 when 에 적는다.  when: "${route.label} != chitchat"
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from . import routing
from . import rules as rules_mod
from . import tools as tools_mod
from .config import settings
from .llm import LLMError, get_llm
from .prompts import get_prompts
from .rag import Chunk
from .schemas import Citation, StepTrace, Usage

# --------------------------------------------------------------------------
# 워크플로우 정의
# --------------------------------------------------------------------------


@dataclass
class Workflow:
    name: str
    description: str
    inputs: list[str]
    steps: list[dict]
    output: str
    path: Path | None = None

    @staticmethod
    def from_dict(d: dict, path: Path | None = None) -> "Workflow":
        return Workflow(
            name=d["name"],
            description=d.get("description", ""),
            inputs=d.get("inputs", ["question"]),
            steps=d.get("steps", []),
            output=d.get("output", ""),
            path=path,
        )


class WorkflowRegistry:
    def __init__(self, directory: Path | None = None) -> None:
        self.dir = directory or settings.workflows_dir
        self.reload()

    def reload(self) -> int:
        self._wf: dict[str, Workflow] = {}
        for p in sorted(self.dir.glob("*.yaml")):
            d = yaml.safe_load(p.read_text(encoding="utf-8"))
            wf = Workflow.from_dict(d, p)
            self._wf[wf.name] = wf
        return len(self._wf)

    def get(self, name: str) -> Workflow:
        if name not in self._wf:
            raise KeyError(name)
        return self._wf[name]

    def names(self) -> list[str]:
        return sorted(self._wf)

    def info(self) -> list[dict]:
        return [
            {"name": w.name, "description": w.description, "inputs": w.inputs,
             "steps": [{"id": s.get("id"), "type": s.get("type")} for s in w.steps]}
            for w in self._wf.values()
        ]


_registry: WorkflowRegistry | None = None


def get_workflows() -> WorkflowRegistry:
    global _registry
    if _registry is None:
        _registry = WorkflowRegistry()
    return _registry


# --------------------------------------------------------------------------
# 표현식
# --------------------------------------------------------------------------

_EXPR = re.compile(r"\$\{\s*([^}]+?)\s*\}")


def _lookup(path: str, scope: dict) -> Any:
    cur: Any = scope
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit():
            cur = cur[int(part)] if int(part) < len(cur) else None
        else:
            return None
        if cur is None:
            return None
    return cur


def resolve(value: Any, scope: dict) -> Any:
    """문자열 전체가 하나의 ${}면 원래 타입 그대로, 섞여 있으면 문자열로 채운다."""
    if isinstance(value, str):
        m = _EXPR.fullmatch(value.strip())
        if m:
            return _lookup(m.group(1), scope)
        return _EXPR.sub(lambda mm: _stringify(_lookup(mm.group(1), scope)), value)
    if isinstance(value, dict):
        return {k: resolve(v, scope) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, scope) for v in value]
    return value


def _stringify(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, indent=2, default=str)
    return str(v)


_COND = re.compile(r"^(?P<l>.*?)\s*(?P<op>==|!=|>=|<=|>|<)\s*(?P<r>.*)$")


def check_when(expr: str | None, scope: dict) -> bool:
    if not expr:
        return True
    text = _EXPR.sub(lambda m: _stringify(_lookup(m.group(1), scope)), expr).strip()
    if m := _COND.match(text):
        left, op, right = m.group("l").strip().strip("'\""), m.group("op"), m.group("r").strip().strip("'\"")
        try:
            lf, rf = float(left), float(right)
            left, right = lf, rf  # type: ignore[assignment]
        except ValueError:
            pass
        return {
            "==": lambda: left == right, "!=": lambda: left != right,
            ">": lambda: left > right, "<": lambda: left < right,
            ">=": lambda: left >= right, "<=": lambda: left <= right,
        }[op]()
    return text.lower() not in ("", "false", "none", "0")


# --------------------------------------------------------------------------
# 실행 결과
# --------------------------------------------------------------------------


@dataclass
class RunResult:
    answer: str = ""
    steps: list[StepTrace] = field(default_factory=list)
    outputs: dict[str, Any] = field(default_factory=dict)
    citations: list[Citation] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    degraded: bool = False
    model: str = ""
    prompt_versions: list[str] = field(default_factory=list)
    rule_hits: list[dict] = field(default_factory=list)  # 판단 규칙 적중 (게이트웨이가 이력에 남긴다)


Emitter = Callable[[dict], Any] | None


class Engine:
    """워크플로우 한 건을 실행한다. 인스턴스 상태를 두지 않아 동시 실행에 안전하다."""

    def __init__(self, ctx: tools_mod.ToolContext) -> None:
        self.ctx = ctx
        self.llm = get_llm()

    async def run(
        self,
        wf: Workflow,
        inputs: dict[str, Any],
        *,
        history: list[dict[str, str]] | None = None,
        emit: Emitter = None,
        stream_final: bool = False,
    ) -> RunResult:
        scope: dict[str, Any] = {
            "inputs": inputs,
            "user": {"id": self.ctx.user.id, "name": self.ctx.user.name,
                     "role": self.ctx.user.role, "dept": self.ctx.user.dept},
            "steps": {},
        }
        res = RunResult()
        self._history = history or []
        last_id = wf.steps[-1]["id"] if wf.steps else None

        for raw in wf.steps:
            sid, stype = raw.get("id", "?"), raw.get("type", "?")
            t0 = time.perf_counter()
            if not check_when(raw.get("when"), scope):
                trace = StepTrace(id=sid, type=stype, status="skipped", detail="조건 미충족")
                res.steps.append(trace)
                scope["steps"][sid] = scope[sid] = {"skipped": True}
                await _emit(emit, {"type": "step", "step": trace.model_dump()})
                continue

            want_stream = stream_final and stype == "llm" and sid == last_id
            try:
                out = await self._exec(raw, scope, res, emit, want_stream)
                status, detail = "ok", out.get("_detail", "")
            except Exception as e:  # noqa: BLE001
                out, status, detail = {"error": str(e)}, "error", f"{type(e).__name__}: {e}"
            out.pop("_detail", None)

            scope["steps"][sid] = scope[sid] = out
            res.outputs[sid] = out
            trace = StepTrace(id=sid, type=stype, status=status, detail=detail[:300],
                              ms=round((time.perf_counter() - t0) * 1000, 1))
            res.steps.append(trace)
            await _emit(emit, {"type": "step", "step": trace.model_dump()})

        res.answer = _stringify(resolve(wf.output, scope)) if wf.output else ""
        return res

    # ------------------------------------------------------------------
    # 스텝 구현
    # ------------------------------------------------------------------

    async def _exec(self, raw: dict, scope: dict, res: RunResult, emit: Emitter, want_stream: bool) -> dict:
        kind = raw.get("type")
        fn = {
            "retrieve": self._retrieve, "llm": self._llm, "classify": self._classify,
            "tool": self._tool, "agent": self._agent, "parallel": self._parallel,
            "transform": self._transform, "rule": self._rule,
        }.get(kind)
        if fn is None:
            raise ValueError(f"알 수 없는 스텝 타입: {kind}")
        if kind == "llm":
            return await self._llm(raw, scope, res, emit, want_stream)
        if kind == "parallel":
            return await self._parallel(raw, scope, res, emit)
        if kind == "agent":
            return await self._agent(raw, scope, res)
        return await fn(raw, scope, res)  # type: ignore[arg-type]

    async def _retrieve(self, raw: dict, scope: dict, res: RunResult) -> dict:
        query = _stringify(resolve(raw.get("query", "${inputs.question}"), scope))
        top_k = resolve(raw.get("top_k", settings.max_context_chunks), scope)
        ctx = self.ctx
        if raw.get("kbs"):  # 이 단계만 특정 지식베이스로 좁힌다. 사용자 권한보다 넓어지지는 않는다
            want = list(raw["kbs"])
            ctx = replace(ctx, kbs=want if "*" in ctx.kbs else [k for k in ctx.kbs if k in want])
        r = await tools_mod.call_tool(
            ctx, "search_documents", {"query": query, "top_k": int(top_k or 6)}
        )
        if not r.ok:
            raise RuntimeError(r.error)
        res.citations.extend(
            Citation(doc_id=c.doc_id, title=c.title, section=c.section, kb=c.kb,
                     score=c.score, snippet=c.snippet())
            for c in r.chunks
        )
        return {
            "text": _format_chunks(r.chunks),
            "hits": r.data["hits"],
            "count": r.data["count"],
            "dropped_by_acl": r.data["dropped_by_acl"],
            "_detail": f"{r.data['count']}건 (권한 제외 {r.data['dropped_by_acl']}건) · {r.data['searched_kbs']}",
        }

    async def _llm(self, raw: dict, scope: dict, res: RunResult, emit: Emitter, want_stream: bool) -> dict:
        name = raw.get("prompt", "answer")
        if "${" in name:
            # 문서 종류로 프롬프트를 고르는 경우 (si_doc: prompt: doc_${inputs.doc_type})
            # 입력값이 아무 프롬프트나 부르지 못하게 doc_ 문서 양식 프롬프트로만 제한한다
            name = _stringify(resolve(name, scope)).strip()
            if not re.fullmatch(r"doc_[a-z0-9_]{1,40}", name) or name not in get_prompts().names():
                raise ValueError(f"없는 문서 종류입니다: {name}")
        purpose = raw.get("purpose", "answer")
        variables = resolve(raw.get("vars", {}), scope)
        variables = {k: _stringify(v) for k, v in variables.items()}
        prompt, msgs = get_prompts().render(name, raw.get("version"), **variables)
        res.prompt_versions.append(f"{prompt.name}/{prompt.version}")
        if raw.get("use_history") and self._history:
            msgs = [msgs[0], *self._history, msgs[1]]

        # 설계서처럼 긴 글은 단계에서 max_tokens 를 키운다 (없으면 설정값 llm_max_tokens)
        max_tokens = int(raw["max_tokens"]) if raw.get("max_tokens") else None
        temperature = float(raw.get("temperature", 0.2))
        if want_stream:
            buf: list[str] = []
            try:
                async for piece in self.llm.stream(msgs, purpose=purpose, model=raw.get("model"),
                                                   temperature=temperature, max_tokens=max_tokens):
                    buf.append(piece)
                    await _emit(emit, {"type": "token", "text": piece})
                text = "".join(buf)
                res.model = routing.model_for(purpose) if settings.llm_mode != "mock" else "mock-generator"
                return {"text": text, "_detail": f"{prompt.name}/{prompt.version} (스트리밍)"}
            except LLMError as e:
                return self._llm_fallback(raw, scope, res, str(e), emit)

        try:
            out = await self.llm.chat(msgs, purpose=purpose, model=raw.get("model"),
                                      temperature=temperature, max_tokens=max_tokens)
        except LLMError as e:
            return self._llm_fallback(raw, scope, res, str(e), emit)
        res.usage.llm_calls += 1
        res.usage.prompt_tokens += out.prompt_tokens
        res.usage.completion_tokens += out.completion_tokens
        res.usage.total_tokens = res.usage.prompt_tokens + res.usage.completion_tokens
        res.model = out.model
        return {"text": out.text, "model": out.model,
                "_detail": f"{prompt.name}/{prompt.version} · {out.model} · {out.completion_tokens}tok"}

    def _llm_fallback(self, raw: dict, scope: dict, res: RunResult, err: str, emit: Emitter) -> dict:
        """모델이 죽어도 화면이 빈손이 되지 않게. 검색 결과만이라도 돌려준다."""
        res.degraded = True
        src = raw.get("fallback_from", "search")
        docs = _lookup(f"{src}.hits", scope) or []
        lines = ["⚠ 생성 모델을 호출하지 못해 검색 결과만 전달합니다.\n"]
        for h in docs[:3]:
            lines.append(f"· [{h['doc_id']} {h['section']}] {h['title']}\n  {h['snippet']}")
        if not docs:
            lines.append("· 참고할 검색 결과도 없습니다. 잠시 후 다시 시도해 주세요.")
        return {"text": "\n".join(lines), "error": err, "_detail": f"폴백: {err[:120]}"}

    async def _classify(self, raw: dict, scope: dict, res: RunResult) -> dict:
        text = _stringify(resolve(raw.get("input", "${inputs.question}"), scope))
        labels = list(raw.get("labels", []))
        rules: dict[str, list[str]] = raw.get("rules", {}) or {}
        for label, keys in rules.items():  # 1차: 룰 (CPU, 즉시)
            if any(k in text for k in keys):
                return {"label": label, "source": "rule", "_detail": f"{label} (룰)"}
        if raw.get("llm", True):  # 2차: 작은 모델
            try:
                label = await self.llm.classify(text, labels, hint=raw.get("hint", ""),
                                                default=raw.get("default"))
                res.usage.llm_calls += 1
                return {"label": label, "source": "llm", "_detail": f"{label} (모델)"}
            except LLMError as e:
                return {"label": raw.get("default", labels[-1]), "source": "fallback",
                        "_detail": f"분류 실패 → 기본값 ({e})"}
        default = raw.get("default", labels[-1] if labels else "")
        return {"label": default, "source": "default", "_detail": f"{default} (기본값)"}

    async def _tool(self, raw: dict, scope: dict, res: RunResult) -> dict:
        name = raw["tool"]
        args = resolve(raw.get("args", {}), scope)
        r = await tools_mod.call_tool(self.ctx, name, args)
        return {"ok": r.ok, "data": r.data, "error": r.error,
                "text": _stringify(r.data), "_detail": r.summary()}

    async def _parallel(self, raw: dict, scope: dict, res: RunResult, emit: Emitter) -> dict:
        children = raw.get("steps", [])
        async def one(child: dict) -> tuple[str, dict]:
            if not check_when(child.get("when"), scope):
                return child["id"], {"skipped": True}
            try:
                out = await self._exec(child, scope, res, emit, False)
            except Exception as e:  # noqa: BLE001
                out = {"error": f"{type(e).__name__}: {e}"}
            return child["id"], out

        pairs = await asyncio.gather(*(one(c) for c in children))
        for cid, out in pairs:
            out.pop("_detail", None)
            scope["steps"][cid] = scope[cid] = out
            res.outputs[cid] = out
        return {"ran": [c["id"] for c in children], "_detail": f"{len(children)}개 동시 실행"}

    async def _agent(self, raw: dict, scope: dict, res: RunResult) -> dict:
        """모델이 도구를 골라 가며 도는 루프. 횟수 상한을 둬 무한 호출을 막는다."""
        goal = _stringify(resolve(raw.get("goal", "${inputs.question}"), scope))
        allowed = [n for n in raw.get("tools", list(tools_mod.TOOLS)) if self.ctx.user.may_use_tool(n)]
        max_steps = int(raw.get("max_steps", settings.max_agent_steps))
        calls: list[dict] = []
        observations: list[str] = []

        for i in range(max_steps):
            action = await self._next_action(goal, allowed, observations, i)
            if action is None or action.get("tool") in (None, "finish"):
                break
            r = await tools_mod.call_tool(self.ctx, action["tool"], action.get("args", {}))
            calls.append({"tool": action["tool"], "args": action.get("args", {}),
                          "ok": r.ok, "error": r.error})
            if r.chunks:
                res.citations.extend(
                    Citation(doc_id=c.doc_id, title=c.title, section=c.section, kb=c.kb,
                             score=c.score, snippet=c.snippet())
                    for c in r.chunks
                )
                observations.append(_format_chunks(r.chunks))
            else:
                observations.append(r.summary())
        return {
            "text": "\n\n".join(observations) or "(도구 결과 없음)",
            "calls": calls,
            "_detail": " → ".join(c["tool"] for c in calls) or "도구 호출 없음",
        }

    async def _next_action(self, goal: str, allowed: list[str], obs: list[str], i: int) -> dict | None:
        if settings.llm_mode == "mock":
            # 모델 없이 도는 기본 전략: 먼저 검색 한 번, 그다음 종료
            if i == 0 and "search_documents" in allowed:
                return {"tool": "search_documents", "args": {"query": goal}}
            return None
        catalog = json.dumps(tools_mod.catalog(self.ctx.user), ensure_ascii=False)
        sys_ = (
            "너는 도구를 골라 쓰는 보조원이다. 다음 JSON 하나만 출력한다.\n"
            '{"tool": "<도구명 또는 finish>", "args": {...}}\n'
            f"쓸 수 있는 도구: {catalog}\n"
            "이미 충분한 정보를 모았으면 finish 를 고른다."
        )
        usr = f"목표: {goal}\n\n지금까지 관찰:\n" + ("\n".join(obs[-2:]) or "(없음)")
        try:
            out = await self.llm.chat(
                [{"role": "system", "content": sys_}, {"role": "user", "content": usr}],
                purpose="classify", temperature=0.0, max_tokens=200,
            )
        except LLMError:
            return None
        try:
            start, end = out.text.find("{"), out.text.rfind("}")
            action = json.loads(out.text[start : end + 1])
        except Exception:  # noqa: BLE001
            return None
        return action if action.get("tool") in allowed + ["finish"] else None

    async def _rule(self, raw: dict, scope: dict, res: RunResult) -> dict:
        ruleset = raw["ruleset"]
        facts = resolve(raw.get("facts", "${inputs}"), scope) or {}
        if not isinstance(facts, dict):
            raise ValueError("rule 스텝의 facts 는 객체여야 합니다")
        d = rules_mod.get_rules().decide(ruleset, facts)
        res.rule_hits.extend({"rule_id": m["rule_id"], "kind": "decision", "stage": ruleset,
                              "action": "match"} for m in d["matched"])
        return {**d, "text": rules_mod.format_decision(d),
                "_detail": f"{d['decision']} · 적중 {len(d['matched'])}건"
                           + (f" · 누락 {','.join(d['missing'])}" if d["missing"] else "")}

    async def _transform(self, raw: dict, scope: dict, res: RunResult) -> dict:
        value = resolve(raw.get("value", ""), scope)
        op = raw.get("op", "string")
        if op == "join":
            text = str(raw.get("sep", "\n")).join(_stringify(v) for v in (value or []))
        elif op == "truncate":
            text = _stringify(value)[: int(raw.get("limit", 2000))]
        elif op == "json":
            text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
        else:
            text = _stringify(value)
        return {"text": text, "value": value, "_detail": f"{op} · {len(text)}자"}


async def _emit(emit: Emitter, event: dict) -> None:
    if emit is None:
        return
    out = emit(event)
    if asyncio.iscoroutine(out):
        await out


def _format_chunks(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        f"# [{c.doc_id} {c.section}] {c.title}\n{c.text.strip()}" for c in chunks
    ) or "(검색 결과 없음)"
