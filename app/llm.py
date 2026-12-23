"""LLM 서빙 연동 계층.

vLLM · Ollama · TGI · SGLang 모두 OpenAI 호환 API 를 내므로 클라이언트는 하나면 된다.
여기서 챙기는 것:
  · 용도별 모델 선택(answer/classify/summarize)  → 멀티모델
  · 재시도 · 타임아웃 · 폴백 모델 · 서킷 브레이커 → 장애 대응
  · 토큰 사용량 집계                              → 사용량·비용 관리
  · mock 모드                                     → GPU 없이 전체 흐름 실행

모델 교체는 설정값만 바꾸면 되고, 호출하는 쪽(워크플로우)은 "purpose" 만 안다.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from . import routing
from .config import settings


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ms: float = 0.0
    attempts: int = 1


@dataclass
class _Breaker:
    """연속 실패가 임계치를 넘으면 일정 시간 호출 자체를 끊는다.

    LLM 서버가 죽었을 때 업무 화면이 타임아웃마다 수십 초씩 멈추는 걸 막는 장치.
    """

    failures: int = 0
    opened_at: float = 0.0

    def allow(self) -> bool:
        if self.failures < settings.breaker_threshold:
            return True
        if time.time() - self.opened_at >= settings.breaker_reset_sec:
            self.failures = 0  # 반쯤 열어 한 번 시도
            return True
        return False

    def record(self, ok: bool) -> None:
        if ok:
            self.failures = 0
        else:
            self.failures += 1
            self.opened_at = time.time()

    @property
    def open(self) -> bool:
        return self.failures >= settings.breaker_threshold and (
            time.time() - self.opened_at < settings.breaker_reset_sec
        )


class LLMClient:
    def __init__(self) -> None:
        self.breaker = _Breaker()
        self.stats: dict[str, float] = {"calls": 0, "errors": 0, "tokens": 0}

    # ------------------------------------------------------------------
    # 생성
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        purpose: str = "answer",
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResult:
        model = model or routing.model_for(purpose)
        t0 = time.perf_counter()

        if settings.llm_mode == "mock":
            text = _mock_generate(messages)
            self.stats["calls"] += 1
            return LLMResult(text, "mock-generator", _approx(messages), _approx_text(text),
                             (time.perf_counter() - t0) * 1000)

        if not self.breaker.allow():
            raise LLMError("서킷 브레이커 열림 - LLM 호출을 일시 차단 중")

        last: Exception | None = None
        fallback = routing.model_for("fallback")
        candidates = [model] + ([fallback] if fallback and fallback != model else [])
        attempt = 0
        for cand in candidates:
            for _ in range(settings.llm_retries + 1):
                attempt += 1
                try:
                    res = await self._post(messages, cand, temperature, max_tokens)
                    res.ms = (time.perf_counter() - t0) * 1000
                    res.attempts = attempt
                    self.breaker.record(True)
                    self.stats["calls"] += 1
                    self.stats["tokens"] += res.prompt_tokens + res.completion_tokens
                    return res
                except Exception as e:  # noqa: BLE001
                    last = e
                    self.stats["errors"] += 1
        self.breaker.record(False)
        raise LLMError(f"{type(last).__name__}: {last}")

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        purpose: str = "answer",
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        model = model or routing.model_for(purpose)
        if settings.llm_mode == "mock":
            text = _mock_generate(messages)
            for i in range(0, len(text), 24):
                yield text[i : i + 24]
            return
        if not self.breaker.allow():
            raise LLMError("서킷 브레이커 열림 - LLM 호출을 일시 차단 중")
        try:
            async for piece in self._post_stream(messages, model, temperature, max_tokens):
                yield piece
            self.breaker.record(True)
        except Exception as e:  # noqa: BLE001
            self.breaker.record(False)
            raise LLMError(f"{type(e).__name__}: {e}") from e

    async def classify(self, text: str, labels: list[str], *, hint: str = "", default: str | None = None) -> str:
        """라벨 중 하나를 고른다. 분류는 작은 모델로 보내 GPU 부담을 줄인다.

        모델이 보기에 없는 말을 하면 default(워크플로우가 정한 안전한 값)로 간다. 없으면 마지막 라벨.
        """
        if settings.llm_mode == "mock":
            return _mock_choose(text, labels)
        sys_ = (
            "너는 분류기다. 아래 보기 중 정확히 하나만 그대로 출력한다. 설명 금지.\n"
            + "\n".join(f"- {x}" for x in labels)
            + (f"\n참고: {hint}" if hint else "")
        )
        res = await self.chat(
            [{"role": "system", "content": sys_}, {"role": "user", "content": text}],
            purpose="classify", temperature=0.0, max_tokens=12,
        )
        guess = res.text.strip().splitlines()[0].strip().lower()
        for lb in labels:
            if lb.lower() in guess:
                return lb
        return default if default in labels else labels[-1]

    # ------------------------------------------------------------------
    # 운영
    # ------------------------------------------------------------------

    async def health(self) -> dict:
        if settings.llm_mode == "mock":
            return {"mode": "mock", "ok": True, "models": ["mock-generator"],
                    "breaker_open": False, **self.stats}
        try:
            async with httpx.AsyncClient(timeout=5) as cli:
                r = await cli.get(f"{_base()}/models", headers=_headers())
                r.raise_for_status()
                ids = [m.get("id") for m in r.json().get("data", [])]
            ok = True
            err = None
        except Exception as e:  # noqa: BLE001
            ids, ok, err = [], False, str(e)
        return {
            "mode": settings.llm_mode, "target": settings.llm_target, "base_url": settings.llm_base_url,
            "ok": ok, "models": ids, "error": err,
            "breaker_open": self.breaker.open,
            "routing": {r["purpose"]: r["effective"] or None for r in routing.routes()},
            **self.stats,
        }

    # ------------------------------------------------------------------

    async def _post(self, messages, model, temperature, max_tokens) -> LLMResult:
        if max_tokens and max_tokens > settings.llm_max_tokens:
            # 긴 글(설계서 등)은 다 쓰는 데 100초를 넘기기도 한다. 한 번에 받으면 그동안 오가는 데이터가 없어
            # 앞단 프록시(RunPod/Cloudflare 약 100초)가 524 로 끊는다. 스트리밍으로 받아 모은다.
            usage: dict = {}
            parts = [p async for p in self._post_stream(messages, model, temperature, max_tokens, usage)]
            text = "".join(parts).strip()
            return LLMResult(
                text=text, model=usage.get("model", model),
                prompt_tokens=int(usage.get("prompt_tokens", 0) or _approx(messages)),
                completion_tokens=int(usage.get("completion_tokens", 0) or _approx_text(text)),
            )
        payload = {
            "model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens or settings.llm_max_tokens,
        }
        async with httpx.AsyncClient(timeout=settings.llm_timeout) as cli:
            r = await cli.post(f"{_base()}/chat/completions", json=payload, headers=_headers())
            r.raise_for_status()
            body = r.json()
        usage = body.get("usage") or {}
        return LLMResult(
            text=body["choices"][0]["message"]["content"].strip(),
            model=body.get("model", model),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )

    async def _post_stream(self, messages, model, temperature, max_tokens=None,
                           usage: dict | None = None) -> AsyncIterator[str]:
        """usage 를 주면 마지막 청크의 토큰 수와 모델명을 채운다 (서버가 include_usage 를 지원할 때)."""
        payload = {
            "model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens or settings.llm_max_tokens, "stream": True,
        }
        if usage is not None:
            payload["stream_options"] = {"include_usage": True}
        async with httpx.AsyncClient(timeout=settings.llm_timeout) as cli:
            async with cli.stream(
                "POST", f"{_base()}/chat/completions", json=payload, headers=_headers()
            ) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                        if usage is not None and chunk.get("usage"):  # 마지막 청크: choices 가 비어 있다
                            usage.update(chunk["usage"], model=chunk.get("model", model))
                        delta = chunk["choices"][0]["delta"]
                    except Exception:  # noqa: BLE001
                        continue
                    if content := delta.get("content"):
                        yield content


def _base() -> str:
    return settings.llm_base_url.rstrip("/")


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.llm_api_key}"}


def _approx_text(t: str) -> int:
    return max(1, len(t) // 3)


def _approx(messages: list[dict]) -> int:
    # 이미지가 섞인 메시지(content 가 [{type:text}, {type:image_url}] 목록)는 글 부분만 센다
    def text_of(c) -> str:
        if isinstance(c, list):
            return "".join(p.get("text", "") for p in c if isinstance(p, dict))
        return str(c)
    return _approx_text("".join(text_of(m["content"]) for m in messages))


# --------------------------------------------------------------------------
# mock 생성기 - 모델 없이 파이프라인을 끝까지 돌려보기 위한 것
# --------------------------------------------------------------------------

_SECTION = re.compile(r"\[(?P<name>[^\]\n]{1,40})\]\n(?P<body>.*?)(?=\n\[[^\]\n]{1,40}\]\n|\Z)", re.S)


def _sections(text: str) -> dict[str, str]:
    return {m.group("name"): m.group("body").strip() for m in _SECTION.finditer(text)}


def _mock_generate(messages: list[dict[str, str]]) -> str:
    user = messages[-1]["content"]
    sec = _sections(user)
    docs = sec.get("근거 문서") or sec.get("원문") or ""
    extra = sec.get("도구 결과", "")
    question = sec.get("질문", sec.get("요청", user))[:300].strip()

    out: list[str] = []
    if docs and docs not in ("(없음)", "(검색 결과 없음)"):
        blocks = [b.strip() for b in docs.split("\n\n") if b.strip()][:3]
        out.append(f"'{question}' 에 대해 확인된 내용은 다음과 같습니다.\n")
        for i, blk in enumerate(blocks, 1):
            head, _, body = blk.partition("\n")
            body = " ".join(body.split())
            tag = head.strip("# ").strip()
            out.append(f"{i}. {body[:240]} [{tag}]")
    if extra and extra != "(없음)":
        out.append("\n도구 실행 결과:\n" + extra[:500])
    if not out:
        out.append(
            f"'{question}' 에 대한 근거를 찾지 못했습니다. 질문을 더 구체적으로 적거나 "
            "관련 문서가 색인되어 있는지 확인해 주세요."
        )
    out.append("\n(※ LLM_MODE=mock 템플릿 응답입니다. 서빙 엔진을 붙이면 이 자리에 모델 생성 문장이 들어갑니다.)")
    return "\n".join(out)


def _mock_choose(text: str, labels: list[str]) -> str:
    """mock 분류기: 라벨 이름이 들어간 키워드 사전으로 고른다."""
    hints = {
        "summarize": ("요약", "정리", "간추", "줄여"),
        "report": ("보고서", "초안", "품의", "기안"),
        "lookup": ("조회", "확인해", "알려줘", "찾아"),
        "chitchat": ("안녕", "고마워", "누구니", "잘 지내"),
        "qa": (),
    }
    low = text.lower()
    for lb in labels:
        for kw in hints.get(lb, ()):  # 라벨별 키워드
            if kw in low:
                return lb
        if lb.lower() in low:
            return lb
    return labels[0]


_client: LLMClient | None = None


def get_llm() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
