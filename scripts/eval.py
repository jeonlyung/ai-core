"""골든 질문셋으로 응답 품질을 재는 스크립트.

    python -m scripts.eval            # 요약만
    python -m scripts.eval -v         # 답변까지 출력
    python -m scripts.eval --prompt answer=v1   # 특정 프롬프트 버전으로 비교 실행

프롬프트/모델을 바꿨을 때 점수가 떨어지지 않는지 확인하는 용도.
종료 코드가 0이 아니면 CI 에서 바로 잡힌다.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# 골든 질문셋은 샘플 사내 규정 문서 기준이다 (서비스 문서는 data/docs)
import os  # noqa: E402

os.environ.setdefault("AICORE_DOCS_DIR", str(Path(__file__).resolve().parent.parent / "data" / "samples" / "docs"))

from app import store, tools  # noqa: E402
from app.config import settings  # noqa: E402
from app.prompts import get_prompts  # noqa: E402
from app.security import deidentify, mask_output, users_by_id  # noqa: E402
from app.workflow import Engine, get_workflows  # noqa: E402

GOLDEN = Path(__file__).resolve().parent.parent / "eval" / "golden.yaml"


async def run_case(c: dict) -> dict:
    user = users_by_id()[c["user"]]   # 사용자 ID (토큰은 value.env 에만 있다)
    wf = get_workflows().get(c.get("workflow", settings.default_workflow))
    de = deidentify(c["question"])
    ctx = tools.ToolContext(user=user, kbs=list(user.kbs))
    inputs = {k: "" for k in wf.inputs} | {"question": de.text}
    res = await Engine(ctx).run(wf, inputs)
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
    for m in c.get("must_mask", []):
        checks.append((f"마스킹 {m}", m in masked))
    for spec in c.get("must_step", []):
        sid, want = spec.split(":")
        checks.append((f"스텝 {spec}", status.get(sid) == want))
    checks.append(("LLM 정상", not res.degraded))

    return {
        "id": c["id"], "workflow": wf.name, "checks": checks,
        "passed": all(ok for _, ok in checks), "answer": answer,
        "cited": sorted(cited), "steps": status,
        "ms": sum(s.ms for s in res.steps),
    }


async def main(verbose: bool, overrides: list[str]) -> int:
    for ov in overrides:  # 예: answer=v1
        name, _, version = ov.partition("=")
        get_prompts().set_active(name, version)
        print(f"· 프롬프트 {name} → {version} 로 바꿔 실행합니다")

    cases = yaml.safe_load(GOLDEN.read_text(encoding="utf-8"))
    results = [await run_case(c) for c in cases]

    print(f"\n{'ID':<5}{'결과':<7}{'워크플로우':<12}{'ms':>7}  실패 항목")
    print("-" * 80)
    for r in results:
        bad = ", ".join(n for n, ok in r["checks"] if not ok) or "-"
        print(f"{r['id']:<5}{'PASS' if r['passed'] else 'FAIL':<7}{r['workflow']:<12}"
              f"{r['ms']:>7.0f}  {bad}")
        if verbose:
            print(f"      출처 {r['cited']} / 스텝 {r['steps']}")
            print("      " + r["answer"][:400].replace("\n", "\n      ") + "\n")

    n, p = len(results), sum(1 for r in results if r["passed"])
    checks = [c for r in results for c in r["checks"]]
    print("-" * 80)
    print(f"케이스 {p}/{n} · 체크 {sum(1 for _, ok in checks if ok)}/{len(checks)} · "
          f"평균 {sum(r['ms'] for r in results) / n:.0f}ms · LLM={settings.llm_mode}")
    for c in cases:
        store.clear_memory(f"eval-{c['id']}")
    return 0 if p == n else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--prompt", action="append", default=[], metavar="name=version")
    a = ap.parse_args()
    raise SystemExit(asyncio.run(main(a.verbose, a.prompt)))
