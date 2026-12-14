"""사용량 제한.

  · 분당 요청 수   : 사용자별 최근 60초 요청 수 (메모리, 파드 단위)
  · 하루 토큰 한도 : 오늘 쓴 토큰 합 (이력 DB 기준)
역할별로 다르게 줄 수 있다 (rate_per_minute_by_role, daily_token_quota_by_role). 0 이면 제한 없음.
넘으면 429 + Retry-After.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException

from . import store
from .config import settings
from .security import User

_lock = threading.Lock()
_hits: dict[str, deque[float]] = defaultdict(deque)
rejected = {"rate": 0, "quota": 0}


def per_minute(role: str) -> int:
    return int(settings.rate_per_minute_by_role.get(role, settings.rate_per_minute))


def daily_quota(role: str) -> int:
    return int(settings.daily_token_quota_by_role.get(role, settings.daily_token_quota))


def check(user: User) -> None:
    limit = per_minute(user.role)
    if limit > 0:
        now = time.monotonic()
        with _lock:
            q = _hits[user.id]
            while q and now - q[0] >= 60:
                q.popleft()
            if len(q) >= limit:
                rejected["rate"] += 1
                retry = max(1, int(60 - (now - q[0])) + 1)
                raise HTTPException(429, f"요청이 너무 많습니다 (분당 {limit}회). 잠시 후 다시 시도하세요",
                                    headers={"Retry-After": str(retry)})
            q.append(now)
    quota = daily_quota(user.role)
    if quota > 0 and store.tokens_today(user.id) >= quota:
        rejected["quota"] += 1
        raise HTTPException(429, f"오늘 사용 한도({quota:,} 토큰)를 넘었습니다", headers={"Retry-After": "3600"})


def reset() -> None:
    with _lock:
        _hits.clear()
