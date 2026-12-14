"""요청마다 쓰는 공통 의존성 (인증 · 관리자 확인)."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException

from .security import AuthError, User, authenticate


def current_user(authorization: Annotated[str | None, Header()] = None) -> User:
    try:
        return authenticate(authorization)
    except AuthError as e:
        raise HTTPException(401, str(e)) from e


def limited_user(user: Annotated[User, Depends(current_user)]) -> User:
    """업무 호출용: 인증 + 사용량 제한(분당 요청 · 하루 토큰)."""
    from . import limits
    limits.check(user)
    return user


def admin_only(user: Annotated[User, Depends(current_user)]) -> User:
    if user.role != "admin":
        raise HTTPException(403, "관리자만 접근할 수 있습니다")
    return user
