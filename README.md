# AI Core — LLM 게이트웨이 & 워크플로우 엔진

업무 시스템과 AI(LLM · RAG) 사이에서 **인증·권한·개인정보 마스킹·이력·처리 순서**를 맡는 중계 계층.
모델 서빙과 문서 검색 제품은 설정값으로 갈아 끼운다.

```
업무 화면 ──▶ 게이트웨이 ──▶ 워크플로우 엔진 ──▶ 도구(통합) ──┬─▶ RAG 제품  (외부, 어댑터)
            인증·권한        분류/검색/생성       검색·계산     └─▶ LLM 서빙 (vLLM 등, OpenAI 호환)
            마스킹·이력       조건·병렬·에이전트    업무 API 호출
```

**스택**: Python 3.14 · FastAPI · Uvicorn · Pydantic · httpx · SQLite
**상세 명세**: [docs/AI-CORE_SPEC.md](docs/AI-CORE_SPEC.md) (파일별 기능 · 워크플로우 · 권한 · 설정)

## 실행

```bash
./run.sh                 # 가상환경 + 설치 + http://localhost:8000  (운영 콘솔: /admin)
PORT=8010 ./run.sh       # 포트 변경
.venv/bin/python -m pytest -q        # 테스트
.venv/bin/python -m scripts.eval     # 골든 질문셋 품질 측정
```

기본은 `mock` 모드라 GPU · 외부 제품 없이 전체 흐름이 돈다.

## 설정 · 비밀값

기본값은 `app/config.py`. 바꿀 값과 비밀값은 저장소 **밖** `../value.env` 에 `AICORE_*` 로 적는다.

```ini
# ../value.env
AICORE_TOKEN_ADMIN=...           # 사용자 토큰 (VIEWER · MEMBER · ANALYST · ADMIN)
AI_CORE_API_KEY=...              # 업무 시스템(댕댕이월드) 서비스 계정
AICORE_LLM_MODE=openai           # 실제 모델로 전환 (기본 mock)
AICORE_LLM_BASE_URL=http://gpu-server:8000/v1
AICORE_MODEL_VISION=google/gemma-3-27b-it
```

## API

| 메서드 | 경로 | 설명 |
|---|---|---|
| POST | `/v1/chat` · `/v1/chat/stream` | 질의응답 (SSE 스트리밍) |
| POST | `/v1/workflows/{name}/run` | 워크플로우 직접 실행 |
| POST | `/v1/drafts/listing` | 사진 → 중고거래 판매글 초안 |
| GET | `/v1/workflows` · `/v1/tools` · `/v1/me` | 내 권한으로 쓸 수 있는 것 |
| POST | `/v1/feedback` | 응답 평가 |
| GET | `/healthz` · `/readyz` · `/metrics` | 운영 |
| — | `/admin` | 운영 콘솔 |
