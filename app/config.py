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

    # --- 이미지 → 글 초안 (판매글 등) ----------------------------------------
    draft_max_images: int = 4
    draft_max_image_bytes: int = 4_000_000  # base64 를 풀었을 때 한 장 크기

    # --- 워크플로우 ----------------------------------------------------
    default_workflow: str = "rag_qa"
    max_agent_steps: int = 4

    # --- 경로 ---------------------------------------------------------
    docs_dir: Path = ROOT / "data" / "docs"
    prompts_dir: Path = ROOT / "app" / "prompts"
    workflows_dir: Path = ROOT / "app" / "workflows"
    users_file: Path = ROOT / "data" / "users.yaml"
    db_path: Path = ROOT / "var" / "aicore.sqlite"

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
