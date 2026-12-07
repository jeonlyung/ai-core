"""사진 → 글 초안 (중고거래 판매글).

업무 시스템은 사진과 카테고리 목록만 보낸다. 어떤 모델이 읽는지는 여기서 정한다.
  · LLM_MODE=mock   : 모델 없이 메모·카테고리로 만든 고정 초안 (화면·연동 개발용)
  · LLM_MODE=openai : 이미지 입력을 받는 모델(model_vision)에 OpenAI 호환 형식으로 보낸다
                      (vLLM 의 Gemma 3 / Qwen2.5-VL, Ollama 의 llava 등)

모델 출력은 믿지 않는다. JSON 을 뽑아낸 뒤 길이·카테고리·가격을 다시 검사해서 돌려준다.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import time
from dataclasses import dataclass, field

from .config import settings
from .llm import LLMError, get_llm
from .prompts import get_prompts

TITLE_MAX = 40
CONTENT_MAX = 1000
PRICE_MAX = 100_000_000
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp", "image/gif"}
_DATA_URL = re.compile(r"^data:(?P<mime>image/[a-z]+);base64,(?P<data>[A-Za-z0-9+/=\s]+)$")


class DraftInputError(ValueError):
    """요청이 잘못됨 (400). 메시지는 호출 측 화면에 그대로 보여도 되는 문구."""


@dataclass
class Draft:
    title: str
    content: str
    category: str
    price: int | None
    tags: list[str] = field(default_factory=list)
    confidence: float = 0.0
    model: str = ""
    mock: bool = False
    prompt_version: str = ""
    degraded: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ms: float = 0.0


def validate_images(images: list[str]) -> list[str]:
    """data URL(base64) 목록 검사. 형식·개수·크기·실제 이미지 시그니처까지 본다."""
    if not images:
        raise DraftInputError("사진을 1장 이상 보내 주세요.")
    if len(images) > settings.draft_max_images:
        raise DraftInputError(f"사진은 {settings.draft_max_images}장까지 보낼 수 있어요.")
    out = []
    for raw in images:
        m = _DATA_URL.match(raw.strip())
        if not m or m.group("mime") not in ALLOWED_MIME:
            raise DraftInputError("JPG·PNG·WEBP·GIF 이미지만 보낼 수 있어요.")
        try:
            data = base64.b64decode(m.group("data"), validate=False)
        except (binascii.Error, ValueError):
            raise DraftInputError("이미지 데이터를 읽을 수 없어요.") from None
        if len(data) > settings.draft_max_image_bytes:
            raise DraftInputError("사진 한 장이 너무 커요. 줄여서 보내 주세요.")
        if not _looks_like_image(data):
            raise DraftInputError("이미지 파일이 아니에요.")
        out.append(raw.strip())
    return out


def _looks_like_image(b: bytes) -> bool:
    return (b[:3] == b"\xff\xd8\xff" or b[:8] == b"\x89PNG\r\n\x1a\n"
            or b[:6] in (b"GIF87a", b"GIF89a") or (b[:4] == b"RIFF" and b[8:12] == b"WEBP"))


async def listing_draft(images: list[str], categories: dict[str, str], hint: str = "") -> Draft:
    """판매글 초안. categories = {코드: 이름}. 마지막 코드를 '기타' 로 본다."""
    imgs = validate_images(images)
    if not categories:
        raise DraftInputError("카테고리 목록이 비어 있어요.")
    hint = (hint or "").strip()[:200]
    t0 = time.perf_counter()

    if settings.llm_mode == "mock":
        d = _mock_listing(categories, hint, len(imgs))
        d.ms = (time.perf_counter() - t0) * 1000
        return d

    prompt, msgs = get_prompts().render(
        "listing",
        categories="\n".join(f"- {k}: {v}" for k, v in categories.items()),
        hint=hint or "(없음)", image_count=len(imgs),
    )
    # 마지막 user 메시지를 [글 + 사진들] 형식(OpenAI 호환 멀티모달)으로 바꾼다
    msgs[-1] = {"role": "user", "content": [{"type": "text", "text": msgs[-1]["content"]}]
                + [{"type": "image_url", "image_url": {"url": u}} for u in imgs]}
    try:
        res = await get_llm().chat(msgs, purpose="vision", temperature=0.3, max_tokens=700)
    except LLMError:
        d = _fallback_listing(categories, hint)
        d.prompt_version = f"listing@{prompt.version}"
        d.ms = (time.perf_counter() - t0) * 1000
        return d

    d = parse_listing(res.text, categories)
    d.model, d.prompt_version = res.model, f"listing@{prompt.version}"
    d.prompt_tokens, d.completion_tokens = res.prompt_tokens, res.completion_tokens
    d.ms = (time.perf_counter() - t0) * 1000
    return d


def parse_listing(text: str, categories: dict[str, str]) -> Draft:
    """모델 출력에서 JSON 을 꺼내 검사한다. 못 읽으면 빈 초안 + degraded."""
    codes = list(categories)
    etc = codes[-1]
    obj = _extract_json(text)
    if obj is None:
        return Draft(title="", content="", category=etc, price=None, degraded=True)

    title = " ".join(str(obj.get("title") or "").split())[:TITLE_MAX]
    content = str(obj.get("content") or "").strip()[:CONTENT_MAX]
    cat = str(obj.get("category") or "").strip().upper()
    if cat not in categories:
        # 코드 대신 이름("장난감")으로 답하는 모델도 있다
        cat = next((k for k, v in categories.items() if v and v in str(obj.get("category") or "")), etc)
    price = _to_price(obj.get("price"))
    tags = [str(t).strip()[:20] for t in (obj.get("tags") or []) if str(t).strip()][:8]
    try:
        conf = max(0.0, min(1.0, float(obj.get("confidence", 0))))
    except (TypeError, ValueError):
        conf = 0.0
    return Draft(title=title, content=content, category=cat, price=price, tags=tags, confidence=conf,
                 degraded=not (title and content))


def _extract_json(text: str) -> dict | None:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(t[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _to_price(v) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, str):
        digits = re.sub(r"[^0-9]", "", v)
        v = int(digits) if digits else None
    try:
        p = int(v)
    except (TypeError, ValueError):
        return None
    if p < 0 or p > PRICE_MAX:
        return None
    return round(p, -2) if p >= 1000 else p  # 백 원 단위로 정리


# --------------------------------------------------------------------------
# 모델 없이 도는 초안
# --------------------------------------------------------------------------

_KEYWORDS = {  # 메모에 이런 말이 있으면 그 카테고리로
    "FOOD": ("사료", "간식", "육포", "껌", "캔"), "TOY": ("장난감", "공", "인형", "노즈워크", "터그"),
    "WEAR": ("옷", "패딩", "우비", "레인코트", "하네스", "목줄"), "WALK": ("리드줄", "산책", "유모차"),
    "HOUSE": ("방석", "쿠션", "하우스", "침대", "울타리"), "CARE": ("미용", "드라이기", "발톱", "샴푸", "빗"),
    "CARRIER": ("이동장", "카시트", "가방", "캐리어"),
}


def _mock_listing(categories: dict[str, str], hint: str, n: int) -> Draft:
    codes = list(categories)
    cat = next((c for c, kws in _KEYWORDS.items() if c in categories and any(k in hint for k in kws)), codes[-1])
    label = categories[cat]
    name = hint or f"{label} 상품"
    content = (
        f"{name} 판매합니다.\n"
        f"사진 {n}장 참고해 주세요.\n"
        "구매 시기: (직접 적어 주세요)\n"
        "사용 기간·상태: (직접 적어 주세요)\n"
        + ("유통기한·개봉 여부: (직접 적어 주세요)\n" if cat == "FOOD" else "")
        + "궁금한 점은 채팅 주세요 🐾"
    )
    return Draft(title=f"{name} 팝니다"[:TITLE_MAX], content=content, category=cat, price=None,
                 tags=[label], confidence=0.0, model="mock-generator", mock=True, prompt_version="listing@mock")


def _fallback_listing(categories: dict[str, str], hint: str) -> Draft:
    """모델 장애 시: 빈 칸 대신 기본 틀을 준다 (화면이 멈추지 않게)."""
    d = _mock_listing(categories, hint, 0)
    d.content = d.content.replace("사진 0장 참고해 주세요.\n", "")
    d.model, d.mock, d.degraded = "fallback", False, True
    return d
