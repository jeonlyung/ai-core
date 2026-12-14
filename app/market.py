"""중고장터 판매글 ↔ ML.

  초안 보강  enhance()       LLM 이 사진에서 뽑은 물건 이름으로 카테고리를 보정하고 추천 가격(범위)을 채운다.
                             적용된 ML 버전이 없거나 실패하면 LLM 값을 그대로 둔다 (초안 화면이 멈추지 않게).
  결과 수집  record_event()  업무 시스템이 알려 준 실제 결과(등록·수정·판매완료·삭제)를 학습 데이터로 쌓고,
                             그 글이 AI 초안에서 나왔으면 당시 예측에 실제값을 붙여 정확도를 잰다.
"""

from __future__ import annotations

import logging

from . import store
from .config import settings
from .drafts import Draft
from .ml import MLError, get_ml
from .security import mask_output

log = logging.getLogger("aicore.market")
PRICE_MODEL = "listing_price"
CATEGORY_MODEL = "listing_category"


def _ready(name: str) -> bool:
    reg = get_ml()
    return name in reg.models and reg.active(name) is not None


async def enhance(d: Draft, categories: dict[str, str], hint: str, *, request_id: str, user_id: str) -> None:
    d.price_source = "llm" if d.price is not None else None
    d.category_source = "llm"
    if not settings.listing_ml_enabled:
        return
    text = " ".join(x for x in (hint, d.title, *d.tags) if x).strip()
    if not text:
        return
    etc = list(categories)[-1]
    reg = get_ml()

    if _ready(CATEGORY_MODEL):
        try:
            p = await reg.predict(CATEGORY_MODEL, {"text": text}, user_id=user_id, request_id=request_id)
            label, conf = p.get("label"), float(p["prediction"])
            # 모델이 '기타'로 뺐거나 초안이 기본 틀이면 학습 모델을, 아니면 아주 확실할 때만 바꾼다
            weak = d.category == etc or d.mock or d.degraded
            if label in categories and label != d.category and (weak or conf >= settings.listing_category_min_conf):
                d.category, d.category_source = label, "ml"
        except MLError as e:
            log.info("카테고리 모델 건너뜀: %s", e)

    if _ready(PRICE_MODEL):
        try:
            p = await reg.predict(PRICE_MODEL, {"category": d.category, "text": text},
                                  user_id=user_id, request_id=request_id)
            d.price, d.price_range, d.price_source = int(p["prediction"]), p.get("range"), "ml"
        except MLError as e:
            log.info("가격 모델 건너뜀: %s", e)


def record_event(event: str, item_id: str, *, draft_request_id: str | None = None, category: str | None = None,
                 title: str | None = None, price: int | None = None, source: str = "event") -> dict:
    title = mask_output(title)[0][:200] if title else None  # 제목에 전화번호 등이 있으면 가려서 저장
    rid = draft_request_id or None
    if event in ("posted", "updated"):
        row = store.upsert_listing(item_id, source=source, request_id=rid, category=category, title=title, price=price)
    elif event == "sold":
        row = store.upsert_listing(item_id, source=source, request_id=rid, category=category, title=title,
                                   price=price, sold=True, sold_price=price)
        if row["sold_price"] is None and row["price"]:
            row = store.upsert_listing(item_id, source=source, sold_price=row["price"])
    elif event == "unsold":
        row = store.upsert_listing(item_id, source=source, sold=False)
    elif event == "deleted":
        row = store.upsert_listing(item_id, source=source, deleted=True)
    else:
        raise ValueError(event)

    linked = 0
    rid = row.get("request_id")
    if rid and event != "deleted":
        if row.get("category"):
            linked += store.set_actual_for_request(rid, CATEGORY_MODEL, actual_label=row["category"])
        actual = row["sold_price"] if row.get("sold") and row.get("sold_price") else row.get("price")
        if actual and actual > 0:
            linked += store.set_actual_for_request(rid, PRICE_MODEL, actual=float(actual))
    return {"item_id": item_id, "event": event, "linked_predictions": linked}
