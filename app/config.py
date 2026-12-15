"""설정 한 곳. 환경변수 AICORE_* 또는 .env 로 덮어쓴다.

비밀값(토큰·API 키)은 저장소에 두지 않는다. 저장소 밖의 공용 비밀 파일
(기본: ../value.env, AICORE_SECRETS_FILE 로 바꿀 수 있음)에서 AICORE_* / AI_CORE_* 키만 읽어
환경변수로 올린다. 이미 있는 환경변수가 우선이다 (서버·컨테이너에서 직접 넣은 값, 테스트 값).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
SECRET_PREFIXES = ("AICORE_", "AI_CORE_")


def load_secrets_file() -> Path | None:
    """공용 비밀 파일에서 이 서비스가 쓰는 키만 환경변수로 올린다 (DB 비밀번호 같은 남의 키는 안 읽음)."""
    path = Path(os.environ.get("AICORE_SECRETS_FILE") or ROOT.parent / "value.env")
    if not path.is_file():
        return None
    for k, v in dotenv_values(path).items():
        if k.startswith(SECRET_PREFIXES) and v is not None and k not in os.environ:
            os.environ[k] = v
    return path


load_secrets_file()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AICORE_", env_file=ROOT / ".env", extra="ignore"
    )

    app_name: str = "AI Core · LLM 게이트웨이 & 워크플로우 엔진"

    # --- LLM ---------------------------------------------------------
    llm_mode: str = "mock"  # mock | openai (vLLM·Ollama·TGI 모두 openai 호환)
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "dummy"
    llm_timeout: float = 60.0
    llm_max_tokens: int = 1024
    llm_retries: int = 2
    # 용도별 모델 alias (멀티모델 지원). 값은 서빙 엔진에 올라간 모델 id
    model_answer: str = "google/gemma-3-27b-it"
    model_classify: str = "google/gemma-3-4b-it"
    model_summarize: str = "google/gemma-3-27b-it"
    model_fallback: str = ""  # 비면 주 모델 실패 시 이 모델로 한 번 더
    # 이미지를 읽는 모델 (판매글 초안 등). Gemma 3 · Qwen2.5-VL 처럼 이미지 입력을 받는 모델 id
    model_vision: str = "google/gemma-3-27b-it"
    # 서킷 브레이커: 연속 실패가 쌓이면 일정 시간 호출을 끊고 폴백 응답
    breaker_threshold: int = 5
    breaker_reset_sec: float = 30.0

    # --- RAG (외부 솔루션) --------------------------------------------
    rag_mode: str = "mock"  # mock | http
    rag_base_url: str = "http://localhost:9000"
    rag_api_key: str = ""
    max_context_chunks: int = 6

    # --- 보안 ---------------------------------------------------------
    masking_enabled: bool = True
    memory_turns: int = 6
    # tool: http_call 이 나갈 수 있는 주소 (업무시스템 연계 화이트리스트)
    http_allowlist: list[str] = ["http://localhost", "https://api.example.com"]
    http_tool_timeout: float = 10.0

    # 인증 방식: token(users.yaml 토큰) | jwt(SSO 발급 토큰) | both
    auth_mode: str = "token"
    jwt_secret: str = ""              # HS256 공유키 (비밀값 → value.env / k8s Secret)
    jwt_public_key: str = ""          # RS256/ES256 공개키 PEM (SSO 서버 공개키)
    jwt_algorithms: list[str] = ["HS256", "RS256"]
    jwt_issuer: str = ""              # 비우면 검사 안 함
    jwt_audience: str = ""
    jwt_role_claim: str = "role"      # 역할이 들어 있는 클레임 (문자열 또는 목록)
    # SSO 의 역할/그룹 이름 → users.yaml 역할 (없으면 같은 이름을 그대로 찾는다)
    jwt_role_map: dict[str, str] = {}

    # 저장 데이터 암호화: 32바이트 키(base64). 비우면 평문 저장 (개발용)
    data_key: str = ""

    # 사용량 제한 (0 이면 끔). 역할별로 다르게: {"viewer": 20}
    rate_per_minute: int = 60
    # service 계정은 연계 시스템 하나가 여러 사용자를 대신해 부르므로 넉넉하게
    rate_per_minute_by_role: dict[str, int] = {"service": 600}
    daily_token_quota: int = 0
    daily_token_quota_by_role: dict[str, int] = {}

    # 이력 보관 기간 (일). 0 이면 지우지 않음
    retention_days_audit: int = 365
    retention_days_memory: int = 30

    # 알림 기준 (운영 대시보드 · /admin/api/alerts)
    alert_window_min: int = 60
    alert_degraded_rate: float = 0.2
    alert_p95_ms: float = 15000
    alert_negative_rate: float = 0.3
    alert_webhook_url: str = ""       # 설정하면 알림을 이 주소로 POST (http_allowlist 안이어야 함)

    # --- 업무 규칙 · ML ----------------------------------------------------
    rules_dir: Path = ROOT / "app" / "rules"
    ml_timeout: float = 10.0

    # --- 이미지 → 글 초안 (판매글 등) ----------------------------------------
    draft_max_images: int = 4
    draft_max_image_bytes: int = 4_000_000  # base64 를 풀었을 때 한 장 크기
    # 판매글 초안에 ML(카테고리 보정·추천 가격)을 쓸지. 적용된 ML 버전이 없으면 켜져 있어도 LLM 값만 쓴다
    listing_ml_enabled: bool = True
    listing_category_min_conf: float = 0.8  # LLM 이 고른 카테고리를 ML 이 뒤집으려면 이만큼 확실해야

    # --- 워크플로우 ----------------------------------------------------
    default_workflow: str = "rag_qa"
    max_agent_steps: int = 4

    # --- 경로 ---------------------------------------------------------
    docs_dir: Path = ROOT / "data" / "docs"
    prompts_dir: Path = ROOT / "app" / "prompts"
    workflows_dir: Path = ROOT / "app" / "workflows"
    users_file: Path = ROOT / "data" / "users.yaml"
    db_path: Path = ROOT / "var" / "aicore.sqlite"   # db_url 이 비어 있을 때 쓰는 SQLite 파일

    # 운영 DB. 비우면 SQLite. 예) mysql://aicore@host.lima.internal:3306/ai (MariaDB 도 같음)
    db_url: str = ""
    db_password: str = ""             # 비밀값 → value.env / k8s Secret
    # MySQL 로 바꿀 때 예전 SQLite 파일 경로를 주면, MySQL 이 비어 있을 때 한 번 자동으로 옮긴다
    db_migrate_from: str = ""

    def model_for(self, purpose: str) -> str:
        return {
            "answer": self.model_answer,
            "classify": self.model_classify,
            "summarize": self.model_summarize,
            "vision": self.model_vision,
        }.get(purpose, self.model_answer)

    def ensure_dirs(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s


settings = get_settings()
