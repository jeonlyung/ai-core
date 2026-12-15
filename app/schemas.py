"""API 입출력 모델. 업무 도메인 용어는 쓰지 않는다."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    doc_id: str
    title: str
    section: str
    kb: str
    score: float
    snippet: str


class StepTrace(BaseModel):
    """워크플로우 스텝 1개의 실행 기록. 운영 화면과 장애 분석의 단위."""

    id: str
    type: str
    status: str = "ok"  # ok | skipped | error
    detail: str = ""
    ms: float = 0.0


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]  # system 은 받지 않는다 (프롬프트 주입 방지)
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    session_id: str = Field(default="default", max_length=200)
    workflow: str | None = None  # 비우면 기본 워크플로우
    variables: dict[str, Any] = Field(default_factory=dict)  # 호출 측이 넘기는 추가 입력
    # 대화 이력을 호출 측(브라우저 등)이 들고 있을 때 같이 보낸다. 주면 서버 메모리 대신 이것을 쓰고 저장도 하지 않는다
    history: list[HistoryMessage] | None = Field(default=None, max_length=40)


class RunRequest(BaseModel):
    """워크플로우 직접 실행용. inputs 키는 워크플로우 정의의 inputs 와 맞춘다."""

    inputs: dict[str, Any] = Field(default_factory=dict)
    session_id: str = Field(default="default", max_length=200)


class ChatResponse(BaseModel):
    request_id: str
    session_id: str
    workflow: str
    answer: str
    citations: list[Citation] = []
    steps: list[StepTrace] = []
    outputs: dict[str, Any] = {}  # 스텝별 결과 원본
    masked: list[str] = []
    degraded: bool = False  # LLM 장애로 폴백 응답인지
    usage: Usage = Usage()
    latency_ms: float = 0.0
    model: str = ""
    prompt_versions: list[str] = []
    blocked: bool = False  # 입출력 정책(guard)에 막혀 정해진 안내문으로 답했는지
    policy: list[dict[str, Any]] = []  # 걸린 정책 [{rule_id, name, stage, action}]


class FeedbackRequest(BaseModel):
    request_id: str = Field(max_length=64)
    score: int = Field(ge=-1, le=1)
    comment: str = Field(default="", max_length=1000)


class PredictRequest(BaseModel):
    features: dict[str, Any] = Field(default_factory=dict)
    version: str | None = Field(default=None, max_length=30)  # 비우면 적용 버전


class ActualRequest(BaseModel):
    actual: float


class ListingDraftRequest(BaseModel):
    """사진 → 판매글 초안. images 는 data URL(base64), categories 는 {코드: 이름} (마지막이 '기타')."""

    images: list[str] = Field(min_length=1)
    categories: dict[str, str] = Field(min_length=1)
    hint: str = Field(default="", max_length=200)


class ListingDraftResponse(BaseModel):
    request_id: str
    title: str
    content: str
    category: str
    price: int | None = None
    tags: list[str] = []
    confidence: float = 0.0
    model: str = ""
    mock: bool = False  # LLM_MODE=mock 으로 만든 고정 초안인지
    degraded: bool = False  # 모델 장애·출력 오류로 기본 틀을 준 것인지
    latency_ms: float = 0.0
    price_range: list[int] | None = None  # ML 추천 가격 범위
    price_source: str | None = None  # ml(학습 모델) | llm(사진 보고 짐작) | None
    category_source: str = "llm"  # ml | llm


class ListingEvent(BaseModel):
    """업무 시스템이 알려 주는 판매글의 실제 결과 (학습 데이터 · 정확도 측정용)."""

    event: Literal["posted", "updated", "sold", "unsold", "deleted"]
    item_id: str = Field(min_length=1, max_length=64)
    draft_request_id: str | None = Field(default=None, max_length=64)  # AI 초안을 받아 쓴 글이면 그 request_id
    category: str | None = Field(default=None, max_length=20)
    title: str | None = Field(default=None, max_length=200)
    price: int | None = Field(default=None, ge=0, le=100_000_000)  # sold 면 판매 가격(없으면 등록 가격)


class ListingImport(BaseModel):
    items: list[ListingEvent] = Field(max_length=5000)
