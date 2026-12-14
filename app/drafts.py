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
    price_range: list[int] | None = None   # ML 추천 가격 범위 [하한, 상한]
    price_source: str | None = None        # ml | llm
    category_source: str = "llm"           # ml | llm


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

    # 사진이 섞인 지시문은 CPU 에서 글자보다 훨씬 느리게 읽힌다. 카테고리는 한 줄로 짧게 넘긴다
    prompt, msgs = get_prompts().render(
        "listing",
        categories=", ".join(f"{k}={v}" for k, v in categories.items()),
        hint=hint or "(없음)", image_count=len(imgs),
    )
    # 마지막 user 메시지를 [글 + 사진들] 형식(OpenAI 호환 멀티모달)으로 바꾼다
    msgs[-1] = {"role": "user", "content": [{"type": "text", "text": msgs[-1]["content"]}]
                + [{"type": "image_url", "image_url": {"url": u}} for u in imgs]}
    try:
        res = await get_llm().chat(msgs, purpose="vision", temperature=0.2, max_tokens=200)
    except LLMError:
        d = _fallback_listing(categories, hint)
        d.prompt_version = f"listing@{prompt.version}"
        d.ms = (time.perf_counter() - t0) * 1000
        return d

    d = parse_listing(res.text, categories, hint)
    d.model, d.prompt_version = res.model, f"listing@{prompt.version}"
    d.prompt_tokens, d.completion_tokens = res.prompt_tokens, res.completion_tokens
    d.ms = (time.perf_counter() - t0) * 1000
    return d


def parse_listing(text: str, categories: dict[str, str], hint: str = "") -> Draft:
    """모델 출력에서 JSON 을 꺼내 검사한다. 못 읽으면 빈 초안 + degraded.

    v2 프롬프트는 모델에게 물건 이름·색·보이는 특징만 받고(item 필드), 본문은 compose_listing 이 틀로 만든다.
    v1 프롬프트(title·content 를 모델이 직접 씀)의 출력도 그대로 받는다.
    """
    codes = list(categories)
    etc = codes[-1]
    obj = _extract_json(text)
    if obj is None:
        return Draft(title="", content="", category=etc, price=None, degraded=True)

    cat = _to_category(obj.get("category"), categories)
    if "item" in obj:
        item = _clean(obj.get("item"), 20)
        color = _clean(re.split(r"[,/·]", str(obj.get("color") or ""))[0], 10)   # 대표 색 하나만
        features = [_clean(f, 15) for f in (obj.get("features") or []) if _clean(f, 15)][:2]
        if cat == list(categories)[-1]:
            # 모델이 '기타'로 뺐어도 물건 이름에 분명한 단서가 있으면 맞는 카테고리로 (예: 자동차 시트 → 이동장/카시트)
            cat = _guess_category(f"{hint} {item}", categories) or cat
        d = compose_listing(item, color, features, cat, categories, hint)
        d.price = _to_price(obj.get("price"))
        d.degraded = not item
        return d

    title = " ".join(str(obj.get("title") or "").split())[:TITLE_MAX]
    content = str(obj.get("content") or "").strip()[:CONTENT_MAX]
    price = _to_price(obj.get("price"))
    tags = [str(t).strip()[:20] for t in (obj.get("tags") or []) if str(t).strip()][:8]
    try:
        conf = max(0.0, min(1.0, float(obj.get("confidence", 0))))
    except (TypeError, ValueError):
        conf = 0.0
    return Draft(title=title, content=content, category=cat, price=price, tags=tags, confidence=conf,
                 degraded=not (title and content))


TODO_MARK = "(직접 적어 주세요)"
_NEEDS_SIZE = {"WEAR", "CARRIER", "HOUSE"}


def compose_listing(item: str, color: str, features: list[str], cat: str,
                    categories: dict[str, str], hint: str = "") -> Draft:
    """판매글 본문을 정해진 틀로 만든다.

    작은 모델에게 본문을 통째로 쓰게 하면 "상태 양호", "사이즈 넉넉" 처럼 사진으로 알 수 없는 말을 지어낸다.
    그래서 모델은 보이는 것(이름·색·특징)만 주고, 알 수 없는 칸은 판매자가 채우도록 비워 둔다.
    """
    name = hint or item or f"{categories.get(cat, '')} 상품".strip()
    title = name if (not color or color in name) else f"{name} ({color})"
    seen = [color] if color else []
    for f in features:
        # 색이 겹치거나("파란색 바탕") 이름을 되풀이하는 특징은 뺀다
        if f and f not in seen and f not in name and not (color and color in f):
            seen.append(f)
    lines = [f"{name} 판매합니다."]
    if seen:
        lines.append("· 특징: " + ", ".join(seen))
    lines.append(f"· 구매 시기: {TODO_MARK}")
    lines.append(f"· 사용 기간·상태: {TODO_MARK}")
    if cat in _NEEDS_SIZE:
        lines.append(f"· 사이즈: {TODO_MARK}")
    if cat == "FOOD":
        lines.append(f"· 유통기한·개봉 여부: {TODO_MARK}")
    lines.append("궁금한 점은 채팅 주세요 🐾")
    tags = [t for t in (item, categories.get(cat, "")) if t][:8]
    return Draft(title=title[:TITLE_MAX], content="\n".join(lines)[:CONTENT_MAX], category=cat,
                 price=None, tags=tags)


def _to_category(raw, categories: dict[str, str]) -> str:
    cat = str(raw or "").strip().upper()
    if cat in categories:
        return cat
    # 코드 대신 이름("장난감")으로 답하는 모델도 있다
    return next((k for k, v in categories.items() if v and v in str(raw or "")), list(categories)[-1])


def _clean(v, n: int) -> str:
    words: list[str] = []
    for w in str(v or "").split():
        if not words or words[-1] != w:   # 작은 모델이 같은 단어를 되풀이할 때가 있다 ("튼튼한 튼튼한 줄")
            words.append(w)
    return " ".join(words)[:n]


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

_KEYWORDS = {  # 메모·물건 이름에 이런 말이 있으면 그 카테고리로
    "FOOD": ("사료", "간식", "육포", "껌", "캔"), "TOY": ("장난감", "공", "인형", "노즈워크", "터그"),
    "WEAR": ("옷", "패딩", "우비", "레인코트", "하네스", "목줄"), "WALK": ("리드줄", "산책", "유모차"),
    "HOUSE": ("방석", "쿠션", "하우스", "침대", "울타리"), "CARE": ("미용", "드라이기", "발톱", "샴푸", "빗"),
    "CARRIER": ("이동장", "카시트", "가방", "캐리어", "시트", "켄넬"),
}


def _guess_category(text: str, categories: dict[str, str]) -> str | None:
    return next((c for c, kws in _KEYWORDS.items() if c in categories and any(k in text for k in kws)), None)


def _mock_listing(categories: dict[str, str], hint: str, n: int) -> Draft:
    codes = list(categories)
    cat = _guess_category(hint, categories) or codes[-1]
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
