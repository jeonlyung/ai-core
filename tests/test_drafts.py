"""사진 → 판매글 초안 API (/v1/drafts/listing)."""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from app import drafts
from app.config import settings
from app.main import app

client = TestClient(app)
SERVICE = {"Authorization": "Bearer dangdang-service-token"}
VIEWER = {"Authorization": "Bearer viewer-token"}
CATS = {"FOOD": "사료/간식", "TOY": "장난감", "WALK": "산책용품", "ETC": "기타"}
# 1x1 PNG
PNG = "data:image/png;base64," + base64.b64encode(
    bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                  "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")
).decode()


def _req(**kw):
    body = {"images": [PNG], "categories": CATS, "hint": ""}
    body.update(kw)
    return body


def test_service_account_gets_mock_draft():
    r = client.post("/v1/drafts/listing", json=_req(hint="산책 리드줄 3m"), headers=SERVICE)
    assert r.status_code == 200
    b = r.json()
    assert b["mock"] is True
    assert b["category"] == "WALK"                 # 메모의 '리드줄' 로 카테고리 추정
    assert "산책 리드줄 3m" in b["title"]
    assert "(직접 적어 주세요)" in b["content"]   # 사진으로 알 수 없는 건 지어내지 않음
    assert b["price"] is None


def test_permission_and_auth():
    assert client.post("/v1/drafts/listing", json=_req()).status_code == 401
    assert client.post("/v1/drafts/listing", json=_req(), headers=VIEWER).status_code == 403


@pytest.mark.parametrize("images, msg", [
    (["data:text/plain;base64,aGVsbG8="], "이미지만"),
    (["data:image/png;base64," + base64.b64encode(b"not an image").decode()], "이미지 파일이 아니"),
    ([PNG] * 5, "장까지"),
])
def test_rejects_bad_images(images, msg):
    r = client.post("/v1/drafts/listing", json=_req(images=images), headers=SERVICE)
    assert r.status_code == 400
    assert msg in r.json()["detail"]


def test_hint_pii_is_masked_in_output():
    r = client.post("/v1/drafts/listing", json=_req(hint="장난감 010-1234-5678"), headers=SERVICE)
    assert r.status_code == 200
    assert "010-1234-5678" not in r.json()["title"] + r.json()["content"]


def test_parse_model_output_is_validated():
    text = '```json\n{"title": "  강아지   장난감 세트  ", "content": "깨끗해요", "category": "장난감",' \
           ' "price": "12,345원", "tags": ["공", "인형"], "confidence": 3}\n```'
    d = drafts.parse_listing(text, CATS)
    assert d.title == "강아지 장난감 세트"
    assert d.category == "TOY"          # 코드 대신 이름으로 답해도 맞춰 준다
    assert d.price == 12300             # 백 원 단위
    assert d.confidence == 1.0
    assert not d.degraded


def test_parse_garbage_is_degraded():
    d = drafts.parse_listing("죄송하지만 이미지를 볼 수 없어요", CATS)
    assert d.degraded and d.category == "ETC" and d.title == ""


async def test_openai_mode_sends_images_and_falls_back(monkeypatch):
    sent = {}

    class FakeLLM:
        async def chat(self, msgs, **kw):
            sent["msgs"], sent["kw"] = msgs, kw
            raise drafts.LLMError("down")

    monkeypatch.setattr(settings, "llm_mode", "openai")
    monkeypatch.setattr(drafts, "get_llm", lambda: FakeLLM())
    d = await drafts.listing_draft([PNG, PNG], CATS, "노즈워크 담요")
    parts = sent["msgs"][-1]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url", "image_url"]
    assert sent["kw"]["purpose"] == "vision"
    assert d.degraded and d.category == "TOY" and d.title   # 장애여도 기본 틀은 준다


def test_v2_output_is_composed_without_invented_details():
    # 작은 모델에게는 보이는 것만 받고, 본문은 정해진 틀로 만든다
    text = '{"item": "강아지 레인코트", "category": "WEAR", "color": "노란색, 흰색", ' \
           '"features": ["방수 원단", "방수 원단", "노란색 후드", "튼튼한 튼튼한 단추"], "price": 12000}'
    d = drafts.parse_listing(text, {"WEAR": "의류", **CATS}, "")   # '기타'(ETC)가 마지막
    assert d.title == "강아지 레인코트 (노란색)"           # 대표 색 하나만
    assert d.category == "WEAR" and d.price == 12000 and not d.degraded
    assert "· 특징: 노란색, 방수 원단" in d.content          # 중복·색 겹침 제거, 최대 2개
    assert "튼튼한 튼튼한" not in d.content
    assert "· 사이즈: (직접 적어 주세요)" in d.content      # 의류는 사이즈 칸
    for invented in ("양호", "넉넉", "새것", "깨끗"):
        assert invented not in d.content


def test_v2_uses_seller_hint_and_rescues_etc_category():
    text = '{"item": "자동차 시트", "category": "ETC", "color": "흰색", "features": [], "price": null}'
    cats = {"FOOD": "사료/간식", "CARRIER": "이동장/카시트", "ETC": "기타"}
    d = drafts.parse_listing(text, cats, "강아지 카시트 중형")
    assert d.title.startswith("강아지 카시트 중형")           # 판매자가 적은 이름이 우선
    assert d.category == "CARRIER"                             # '기타'로 빠져도 이름의 단서로 바로잡음
    food = drafts.parse_listing('{"item": "연어 사료 2kg", "category": "FOOD"}', cats, "")
    assert "유통기한·개봉 여부" in food.content


def test_v2_empty_item_is_degraded():
    d = drafts.parse_listing('{"item": "", "category": "TOY"}', CATS, "")
    assert d.degraded
