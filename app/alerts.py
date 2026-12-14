"""운영 알림.

최근 N분(alert_window_min) 지표를 보고 기준을 넘으면 알림을 만든다.
  · 콘솔 대시보드 · /admin/api/alerts 에 표시
  · /metrics 의 aicore_alerts_active (Prometheus 가 있으면 거기서 경보)
  · alert_webhook_url 이 있으면 5분마다 확인해 새 알림을 POST (같은 알림은 30분에 한 번)
"""

from __future__ import annotations

import logging
import time

import httpx

from . import store
from .config import settings
from .llm import get_llm

log = logging.getLogger("aicore.alerts")
MIN_SAMPLES = 5
_sent: dict[str, float] = {}


def _evaluate(w: dict, breaker_open: bool, engine_ok: bool | None) -> list[dict]:
    out: list[dict] = []

    def add(code: str, level: str, msg: str, value: float, threshold: float) -> None:
        out.append({"code": code, "level": level, "message": msg,
                    "value": round(value, 3), "threshold": threshold})

    if breaker_open:
        add("llm_breaker", "critical", "LLM 서킷 브레이커가 열려 호출을 차단 중입니다", 1, 1)
    if engine_ok is False:
        add("llm_down", "critical", "LLM 서빙 엔진에 연결되지 않습니다", 0, 1)
    n = w["requests"]
    if n >= MIN_SAMPLES:
        rate = w["degraded"] / n
        if rate >= settings.alert_degraded_rate:
            add("degraded_rate", "warning", f"최근 {settings.alert_window_min}분 폴백 응답 비율이 높습니다",
                rate, settings.alert_degraded_rate)
        if w["p95_ms"] >= settings.alert_p95_ms:
            add("latency_p95", "warning", f"최근 {settings.alert_window_min}분 응답 시간 p95 가 깁니다",
                w["p95_ms"], settings.alert_p95_ms)
    rated = w["up"] + w["down"]
    if rated >= MIN_SAMPLES and w["down"] / rated >= settings.alert_negative_rate:
        add("negative_feedback", "warning", "👎 평가 비율이 높습니다", w["down"] / rated, settings.alert_negative_rate)
    if w["ml_calls"] >= MIN_SAMPLES and w["ml_errors"] / w["ml_calls"] >= 0.2:
        add("ml_errors", "warning", "예측 모델 호출 실패가 많습니다", w["ml_errors"] / w["ml_calls"], 0.2)
    if w["rule_blocks"] >= 10:
        add("policy_blocks", "warning", "입출력 정책 차단이 몰리고 있습니다 (공격·오용 의심)", w["rule_blocks"], 10)
    return out


def check_sync() -> list[dict]:
    """엔진 연결 확인 없이 (지표 수집용, 빠름)."""
    return _evaluate(store.window_stats(settings.alert_window_min), get_llm().breaker.open, None)


async def check() -> list[dict]:
    engine_ok = None
    if settings.llm_mode != "mock":
        engine_ok = bool((await get_llm().health()).get("ok"))
    return _evaluate(store.window_stats(settings.alert_window_min), get_llm().breaker.open, engine_ok)


async def notify() -> int:
    url = settings.alert_webhook_url
    if not url:
        return 0
    if not any(url.startswith(p) for p in settings.http_allowlist):
        log.warning("alert_webhook_url 이 http_allowlist 에 없어 보내지 않습니다")
        return 0
    now = time.time()
    fresh = [a for a in await check() if now - _sent.get(a["code"], 0) >= 1800]
    if not fresh:
        return 0
    async with httpx.AsyncClient(timeout=5) as cli:
        await cli.post(url, json={"source": "ai-core", "alerts": fresh,
                                  "text": "\n".join(f"[{a['level']}] {a['message']}" for a in fresh)})
    for a in fresh:
        _sent[a["code"]] = now
    return len(fresh)
