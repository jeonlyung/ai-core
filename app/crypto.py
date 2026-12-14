"""저장 데이터 암호화 (컬럼 단위, AES-256-GCM).

질문·답변·대화 메모리·피드백 의견·ML 입력값처럼 사람이 쓴 글이나 개인 수치가 들어가는 칸만 암호화한다.
키는 AICORE_DATA_KEY (32바이트를 base64 로) — 저장소가 아니라 value.env / k8s Secret 에 둔다.
키가 없으면 평문으로 저장한다 (개발용). 이미 평문으로 쌓인 값도 그대로 읽히므로 중간에 켜도 된다.

키 만들기: python -c "import os,base64;print(base64.b64encode(os.urandom(32)).decode())"
"""

from __future__ import annotations

import base64
import binascii
import os
from functools import lru_cache

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .config import settings

PREFIX = "enc1:"


class CryptoError(RuntimeError):
    pass


@lru_cache
def _aead() -> AESGCM | None:
    raw = (settings.data_key or "").strip()
    if not raw:
        return None
    try:
        std = raw.replace("-", "+").replace("_", "/")   # url-safe base64 도 받는다
        key = base64.b64decode(std + "=" * (-len(std) % 4), validate=True)
    except (binascii.Error, ValueError) as e:
        raise CryptoError("AICORE_DATA_KEY 는 base64 여야 합니다") from e
    if len(key) != 32:
        raise CryptoError(f"AICORE_DATA_KEY 는 32바이트여야 합니다 (지금 {len(key)}바이트)")
    return AESGCM(key)


def enabled() -> bool:
    return _aead() is not None


def enc(value: str | None) -> str | None:
    if value is None or value == "":
        return value
    a = _aead()
    if a is None:
        return value
    nonce = os.urandom(12)
    ct = a.encrypt(nonce, value.encode("utf-8"), None)
    return PREFIX + base64.b64encode(nonce + ct).decode("ascii")


def dec(value: str | None) -> str | None:
    if not value or not isinstance(value, str) or not value.startswith(PREFIX):
        return value  # 평문(키 켜기 전 데이터)
    a = _aead()
    if a is None:
        return "(암호화된 값 — 키가 설정되지 않아 읽을 수 없음)"
    try:
        blob = base64.b64decode(value[len(PREFIX):])
        return a.decrypt(blob[:12], blob[12:], None).decode("utf-8")
    except Exception:  # noqa: BLE001  키가 바뀌었거나 값이 깨짐
        return "(복호화 실패 — 키 확인 필요)"


def reset() -> None:
    """설정을 바꾼 뒤(테스트) 키를 다시 읽게 한다."""
    _aead.cache_clear()
