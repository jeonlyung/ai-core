"""골든 질문셋으로 응답 품질을 재는 스크립트.

    python -m scripts.eval                       # golden 질문셋, 요약만
    python -m scripts.eval -v                    # 답변까지 출력
    python -m scripts.eval --prompt answer=v1    # 이번 실행만 특정 프롬프트 버전으로 (적용 버전은 그대로)
    python -m scripts.eval --set dangdang_chat   # 다른 질문셋

프롬프트/모델을 바꿨을 때 점수가 떨어지지 않는지 확인하는 용도.
종료 코드가 0이 아니면 CI 에서 바로 잡힌다. 관리자 콘솔의 "품질 평가" 탭도 같은 코드를 쓴다.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# 기본 질문셋(golden)은 샘플 사내 규정 문서 기준이다 (서비스 문서는 data/docs)
os.environ.setdefault("AICORE_DOCS_DIR", str(Path(__file__).resolve().parent.parent / "data" / "samples" / "docs"))

from app.config import settings  # noqa: E402
from app.evaluation import run_set  # noqa: E402


async def main(name: str, verbose: bool, overrides: list[str]) -> int:
    pins = dict(ov.partition("=")[::2] for ov in overrides)  # answer=v1 → {"answer": "v1"}
    for k, v in pins.items():
        print(f"· 이번 실행만 프롬프트 {k} → {v}")
    s = await run_set(name, pins, user_id="cli", save=False)

    print(f"\n{'ID':<5}{'결과':<7}{'워크플로우':<14}{'ms':>7}  실패 항목")
    print("-" * 80)
    for r in s["results"]:
        bad = ", ".join(c["name"] for c in r["checks"] if not c["ok"]) or "-"
        print(f"{r['id']:<5}{'PASS' if r['passed'] else 'FAIL':<7}{r['workflow']:<14}{r['ms']:>7.0f}  {bad}")
        if verbose:
            print(f"      출처 {r['cited']} / 스텝 {r['steps']}")
            print("      " + r["answer"][:400].replace("\n", "\n      ") + "\n")
    print("-" * 80)
    print(f"케이스 {s['passed']}/{s['cases']} · 체크 {s['checks_ok']}/{s['checks']} · "
          f"평균 {s['avg_ms']:.0f}ms · LLM={settings.llm_mode}")
    return 0 if s["passed"] == s["cases"] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="golden", help="eval/<이름>.yaml")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--prompt", action="append", default=[], metavar="name=version")
    a = ap.parse_args()
    raise SystemExit(asyncio.run(main(a.set, a.verbose, a.prompt)))
