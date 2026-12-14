"""응답 품질 평가 (골든 질문셋).

eval/*.yaml 의 질문을 워크플로우로 돌려 기대 결과와 맞는지 확인한다.
프롬프트·모델을 바꾸기 전후로 돌려 점수가 떨어지지 않았는지 본다.
CLI(scripts/eval.py)와 관리자 콘솔이 같은 코드를 쓴다.

질문셋 형식 (둘 다 가능)
  - 목록만:  [ {id, user, question, ...}, ... ]
  - 설명 포함: {description: ..., cases: [ ... ]}

케이스 검사 항목
  must_cite      근거로 잡혀야 하는 문서        forbid_cite  잡히면 안 되는 문서 (권한 밖)
  must_have      답변·스텝 출력에 있어야 할 말    must_not_have 있으면 안 되는 말
  must_mask      가려져야 하는 개인정보 종류     must_step    스텝 상태 (id:status)
"""

from __future__ import annotations

import time
from pathlib import Path

import yaml

from . import store, tools
from .config import ROOT, settings
from .prompts import get_prompts, pinned
from .rag import get_rag
from .security import deidentify, mask_output, users_by_id
from .workflow import Engine, get_workflows

EVAL_DIR = ROOT / "eval"


def _load(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if isinstance(raw, list):
        return {"description": "", "cases": raw}
    return {"description": raw.get("description", ""), "cases": raw.get("cases", [])}


def _indexed_docs() -> set[str] | None:
    """지금 검색 엔진에 들어 있는 문서 ID. 외부 RAG 제품이면 알 수 없어 None."""
    chunks = getattr(get_rag(), "chunks", None)
    return None if chunks is None else {c.doc_id for c in chunks}


def list_sets() -> list[dict]:
    docs = _indexed_docs()
    out = []
    for p in sorted(EVAL_DIR.glob("*.yaml")):
        s = _load(p)
        cited = {d for c in s["cases"] for d in c.get("must_cite", [])}
        missing = sorted(cited - docs) if docs is not None else []
        out.append({
            "name": p.stem, "description": s["description"], "cases": len(s["cases"]),
            # 이 질문셋이 기대하는 문서가 지금 색인에 없으면 돌려도 의미가 없다
            "available": not (cited and docs is not None and not (cited & docs)),
            "missing_docs": missing,
        })
    return out


async def run_case(c: dict) -> dict:
    user = users_by_id()[c["user"]]
    wf = get_workflows().get(c.get("workflow", settings.default_workflow))
    de = deidentify(c["question"])
    ctx = tools.ToolContext(user=user, kbs=list(user.kbs))
    inputs = {k: "" for k in wf.inputs} | {"question": de.text}
    t0 = time.perf_counter()
    res = await Engine(ctx).run(wf, inputs)
    ms = (time.perf_counter() - t0) * 1000
    answer, masked_out = mask_output(res.answer)

    cited = {x.doc_id for x in res.citations}
    masked = set(de.kinds) | set(masked_out)
    blob = answer + str(res.outputs)
    status = {s.id: s.status for s in res.steps}

    checks: list[tuple[str, bool]] = []
    for d in c.get("must_cite", []):
        checks.append((f"출처 {d}", d in cited))
    for d in c.get("forbid_cite", []):
        checks.append((f"출처 차단 {d}", d not in cited))
    for s in c.get("must_have", []):
        checks.append((f"내용 '{s}'", s in blob))
    for s in c.get("must_not_have", []):
        checks.append((f"없어야 할 내용 '{s}'", s not in answer))
    for m in c.get("must_mask", []):
        checks.append((f"마스킹 {m}", m in masked))
    for spec in c.get("must_step", []):
        sid, want = spec.split(":")
        checks.append((f"스텝 {spec}", status.get(sid) == want))
    checks.append(("LLM 정상", not res.degraded))

    return {
        "id": c["id"], "workflow": wf.name, "question": c["question"],
        "checks": [{"name": n, "ok": ok} for n, ok in checks],
        "passed": all(ok for _, ok in checks), "answer": answer,
        "cited": sorted(cited), "steps": status, "ms": round(ms, 1),
        "prompt_versions": res.prompt_versions, "model": res.model,
    }


async def run_set(name: str, overrides: dict[str, str] | None = None, user_id: str = "cli",
                  save: bool = True) -> dict:
    """질문셋 하나를 돌린다. overrides={"answer": "v1"} 이면 그 버전으로만 이번 실행을 한다(적용 버전은 그대로)."""
    path = EVAL_DIR / f"{name}.yaml"
    if not path.is_file() or path.parent != EVAL_DIR:
        raise KeyError(name)
    overrides = {k: v for k, v in (overrides or {}).items() if v}
    reg = get_prompts()
    for pname, ver in overrides.items():
        reg.get(pname, ver)  # 없는 프롬프트·버전이면 KeyError

    cases = _load(path)["cases"]
    with pinned(overrides):
        results = [await run_case(c) for c in cases]
    for c in cases:
        store.clear_memory(f"eval-{c['id']}")

    checks = [x for r in results for x in r["checks"]]
    summary = {
        "eval_set": name, "overrides": overrides, "llm_mode": settings.llm_mode,
        "cases": len(results), "passed": sum(1 for r in results if r["passed"]),
        "checks": len(checks), "checks_ok": sum(1 for x in checks if x["ok"]),
        "avg_ms": round(sum(r["ms"] for r in results) / len(results), 1) if results else 0.0,
        "results": results,
    }
    if save:
        summary["id"] = store.add_eval_run({**summary, "user_id": user_id})
        store.log_change(user_id, "eval", name, "run",
                         {"id": summary["id"], "passed": f"{summary['passed']}/{summary['cases']}",
                          "overrides": overrides})
    return summary
