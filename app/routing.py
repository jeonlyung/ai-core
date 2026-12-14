"""용도별 모델 라우팅 (LLM 버전관리).

기본값은 설정(config.py, 환경변수)에서 오고, 관리자가 콘솔에서 바꾸면 DB 에 저장해 그 값을 쓴다.
재배포 없이 모델을 바꾸거나 되돌릴 수 있고, 바꾼 이력은 change_log 에 남는다.
"""

from __future__ import annotations

from . import store
from .config import settings

# 용도 → (설명, 기본값을 읽는 설정 이름)
PURPOSES: dict[str, tuple[str, str]] = {
    "answer": ("답변 생성", "model_answer"),
    "classify": ("질문 분류·판단", "model_classify"),
    "summarize": ("요약", "model_summarize"),
    "vision": ("사진 읽기", "model_vision"),
    "fallback": ("주 모델 장애 시 대체", "model_fallback"),
}


def default_for(purpose: str) -> str:
    _, attr = PURPOSES.get(purpose, PURPOSES["answer"])
    return getattr(settings, attr) or ""


def model_for(purpose: str) -> str:
    """실제로 쓸 모델. 관리자 지정이 있으면 그것, 없으면 설정 기본값."""
    if purpose not in PURPOSES:
        purpose = "answer"
    return store.get_override(f"model.{purpose}") or default_for(purpose)


def routes() -> list[dict]:
    meta = {r["key"].removeprefix("model."): r for r in store.overrides("model.")}
    out = []
    for p, (label, _) in PURPOSES.items():
        o = meta.get(p)
        out.append({"purpose": p, "label": label, "default": default_for(p),
                    "override": o["value"] if o else None, "effective": model_for(p),
                    "changed_by": o["changed_by"] if o else None, "changed_at": o["changed_at"] if o else None})
    return out


def set_route(purpose: str, model: str | None, user_id: str) -> dict:
    if purpose not in PURPOSES:
        raise KeyError(purpose)
    before = model_for(purpose)
    model = (model or "").strip() or None
    # 기본값과 같으면 덮어쓰기를 지워 설정을 따라가게 한다
    if model == default_for(purpose):
        model = None
    store.set_override(f"model.{purpose}", model, user_id)
    after = model_for(purpose)
    store.log_change(user_id, "model", purpose, "route", {"from": before, "to": after})
    return {"purpose": purpose, "from": before, "to": after}
