# AI Core 기술 명세

> LLM 게이트웨이 + 워크플로우 엔진 · 저장소 https://github.com/jeonlyung/ai-core · 기준일 2026-12-08

---

## 1. 한눈에 보기

| 항목 | 내용 |
|---|---|
| 역할 | 업무 시스템과 AI(LLM·RAG) 사이의 **중계·통제 계층**. 인증·권한·개인정보 마스킹·이력·처리 순서(워크플로우)를 맡는다 |
| 하지 않는 것 | 모델 학습·서빙(→ vLLM / ai-serving), 문서 색인 제품(→ 외부 RAG 솔루션) |
| 언어 | Python 3.14 (3.11 이상이면 동작) |
| 웹 프레임워크 | FastAPI (ASGI) + Uvicorn |
| 저장소(DB) | SQLite (표준 라이브러리 `sqlite3`) — 사용 이력·대화 메모리·피드백 |
| 설정 | pydantic-settings (`AICORE_*` 환경변수), 비밀값은 저장소 밖 `../value.env` |
| 기본 실행 모드 | `LLM_MODE=mock`, `RAG_MODE=mock` → GPU·외부 제품 없이 전체 흐름 동작 |
| 로컬 모델 | Ollama + `gemma3:4b` (value.env 로 전환) |
| 기본 포트 | 8010 (8000 은 ai-serving 자리라 피함, `PORT=… ./run.sh` 로 변경) |
| 규모 | 파이썬 약 2,900줄 · 테스트 51개 · 품질 측정 13케이스 |

```
                 ┌──────────── ai-core 가 맡는 영역 ────────────┐
업무 화면 ──▶ 게이트웨이 ──▶ 워크플로우 엔진 ──▶ 도구(통합) ──┬─▶ RAG 제품  (외부, 어댑터)
(Spring 등)  인증·권한        분류/검색/생성       검색·계산     └─▶ LLM 서빙 (vLLM 등, OpenAI 호환)
            마스킹·이력       조건·병렬·에이전트    업무 API 호출
```

---

## 2. 기술 스택 · 라이브러리

| 라이브러리 | 설치 버전 | 요구 버전 | 쓰는 곳 |
|---|---|---|---|
| fastapi | 0.165.0 | ≥ 0.115 | API 게이트웨이, 요청·응답 검증, 의존성 주입(인증) |
| starlette | 1.10.0 | (fastapi 포함) | SSE 스트리밍 응답, 정적 HTML |
| uvicorn[standard] | 0.54.0 | ≥ 0.30 | ASGI 서버 |
| pydantic | 2.14.4 | (fastapi 포함) | 요청·응답 모델(`schemas.py`) |
| pydantic-settings | 2.16.3 | ≥ 2.4 | 설정 클래스(`config.py`) |
| python-dotenv | 1.2.4 | ≥ 1.0 | `../value.env` 에서 비밀값 읽기 |
| httpx | 0.28.1 | ≥ 0.27 | LLM 서버·외부 RAG·업무 API 호출(비동기) |
| PyYAML | 6.0.4 | ≥ 6.0 | 워크플로우·프롬프트·사용자 정의 파일 |
| pytest | 9.2.0 | ≥ 8.0 | 테스트 |
| pytest-asyncio | 1.5.0 | ≥ 0.23 | 비동기 테스트 (`asyncio_mode = auto`) |

표준 라이브러리로 직접 구현한 것: SQLite 저장소, BM25 검색(`math`·`Counter`), 계산기 도구(`ast` 안전 평가), 개인정보 정규식, 서킷 브레이커.

---

## 3. 폴더 · 파일 구성

```
ai-core/
├─ app/                       애플리케이션
│  ├─ main.py                 API 게이트웨이 (모든 엔드포인트)
│  ├─ config.py               설정 · 비밀값 로딩
│  ├─ security.py             인증 · 권한 · 개인정보 비식별/마스킹
│  ├─ workflow.py             워크플로우 엔진 (YAML 실행기)
│  ├─ llm.py                  LLM 서빙 연동 (멀티모델·재시도·폴백·서킷브레이커·mock)
│  ├─ rag.py                  RAG 어댑터 (내장 BM25 / 외부 제품)
│  ├─ tools.py                도구 레지스트리 (검색·HTTP·계산기·시각)
│  ├─ prompts.py              프롬프트 버전관리
│  ├─ drafts.py               사진 → 판매글 초안 (이미지 모델)
│  ├─ store.py                SQLite: 이력·메모리·피드백
│  ├─ schemas.py              API 입출력 모델
│  ├─ prompts/*.yaml          프롬프트 (answer · summarize · report · listing · chatbot)
│  ├─ workflows/*.yaml        워크플로우 (rag_qa · summarize · agent_qa · doc_report · dangdang_chat)
│  └─ static/admin.html       운영 콘솔 (단일 HTML)
├─ data/
│  ├─ docs/*.md               댕댕이월드 지식 문서 (FAQ 5건 + 반려견 상식, kb_dangdang)
│  ├─ samples/docs/*.md       샘플 사내 규정 6건 (테스트·품질 측정용)
│  └─ users.yaml              mock 사용자·역할·권한 (토큰 값은 value.env)
├─ eval/golden.yaml           품질 측정 질문셋 13건
├─ scripts/eval.py            품질 측정 실행기
├─ tests/                     테스트 (conftest · api · core · drafts)
├─ var/aicore.sqlite          실행 중 생성되는 DB (git 제외)
├─ requirements.txt · pytest.ini · run.sh · README.md
└─ ../value.env               (저장소 밖) 토큰·API 키
```

---

## 4. 파일별 기능

### 4.1 `app/main.py` — API 게이트웨이 (398줄)
모든 요청이 지나는 순서: **인증 → 권한 → 입력 비식별화 → 워크플로우 실행 → 출력 마스킹 → 이력 저장 → 응답**

| 함수 | 하는 일 |
|---|---|
| `current_user` / `admin_only` | `Authorization: Bearer <토큰>` 확인, 관리자 전용 API 차단 |
| `_prepare` | 워크플로우 존재(404)·실행 권한(403) 확인 |
| `_finish` | 출력 마스킹, 대화 메모리 저장, 사용 이력(audit) 기록, 응답 조립 |
| `chat` / `chat_stream` | 질의응답 (일반 / SSE 실시간) |
| `run_workflow` | 워크플로우를 입력값으로 직접 실행 (배치·연계) |
| `draft_listing` | 사진 → 판매글 초안 (`listing_draft` 권한) |
| `metrics` | Prometheus 형식 지표 |
| `admin_*` | 운영 콘솔용 API (이력·통계·프롬프트·워크플로우·지식베이스·재적재) |

### 4.2 `app/config.py` — 설정 (107줄)
- `Settings` 클래스에 **모든 기본값**이 있다 (Java 의 `application.yml` 기본값 역할). 환경변수 `AICORE_<이름>` 으로 덮어쓴다.
- `load_secrets_file()` : 저장소 밖 `../value.env`(또는 `AICORE_SECRETS_FILE`)에서 **`AICORE_*` · `AI_CORE_*` 키만** 읽는다. DB 비밀번호 등 다른 프로젝트 키는 읽지 않고, 이미 있는 환경변수가 우선.
- `model_for(purpose)` : 용도(answer·classify·summarize·vision) → 모델 id.

### 4.3 `app/security.py` — 인증·권한·개인정보 (173줄)
| 기능 | 내용 |
|---|---|
| 사용자 | `data/users.yaml` 의 역할별 권한 + `token_env` 가 가리키는 환경변수의 토큰. 토큰이 비면 로그인 불가 |
| 권한 3종 | 지식베이스(`kbs`) · 도구(`tools`) · 워크플로우(`workflows`) |
| 검색 권한 | 검색 전 허용 지식베이스만 지정(pre-filter) + 검색 후 소속 재확인(`enforce_kb`, post-filter) |
| 비식별화 `deidentify` | 모델·외부로 보내기 전 개인정보를 토큰으로 치환 |
| 마스킹 `mask_output` | 사용자에게 주기 전 토큰과 새로 샌 값을 별표로 |
| 탐지 대상 | 주민등록번호(RRN), 카드(CARD), 휴대폰(PHONE), 사업자번호(BIZNO), 이메일(EMAIL), 계좌(ACCOUNT) |

### 4.4 `app/workflow.py` — 워크플로우 엔진 (458줄)
AI 처리 순서를 코드가 아니라 **YAML 로** 적는다. 순서를 바꿔도 재배포가 필요 없다.

| 스텝 타입 | 하는 일 |
|---|---|
| `classify` | 라벨 분류 (키워드 룰 먼저, 애매하면 작은 모델) |
| `retrieve` | RAG 검색 (사용자 허용 지식베이스만) |
| `llm` | 프롬프트 렌더 + 생성, 장애 시 `fallback_from` 결과로 대체 |
| `tool` | 도구 1회 호출 |
| `agent` | 모델이 도구를 골라 가며 반복 (최대 `max_agent_steps`) |
| `parallel` | 하위 스텝 동시 실행 |
| `transform` | 값 가공 (join · truncate · json · template) |

- 값 참조 `${inputs.question}`, `${search.text}` · 조건 `when: "${route.label} != chitchat"`
- 스텝마다 실행 기록(`StepTrace`: 상태·소요시간)을 남겨 응답과 이력에 포함.

### 4.5 `app/llm.py` — LLM 서빙 연동 (321줄)
| 기능 | 내용 |
|---|---|
| 연결 방식 | OpenAI 호환 `/chat/completions` 하나로 vLLM · Ollama · TGI · SGLang 공통 |
| 멀티모델 | 용도별 모델 라우팅 (answer · classify · summarize · vision) |
| 장애 대응 | 재시도(`llm_retries`) → 폴백 모델 → **서킷 브레이커**(연속 실패 시 일정 시간 호출 차단) |
| 스트리밍 | SSE 토큰 스트림 (`stream`) |
| 집계 | 호출 수 · 오류 수 · 토큰 수 (`/metrics`, `/readyz`) |
| mock | 모델 없이 근거 문서를 엮은 템플릿 답변·키워드 분류 |
| 이미지 | content 가 `[text, image_url…]` 인 멀티모달 메시지 지원 |

### 4.6 `app/rag.py` — RAG 어댑터 (225줄)
| 클래스 | 내용 |
|---|---|
| `MockRag` | 내장 검색: 마크다운 문서를 조각(Chunk)으로 나눠 **BM25 + 관계 확장 + 재정렬** |
| `HttpRag` | 외부 RAG 제품 REST 호출. 제품이 바뀌면 `search()` 안 필드명만 수정 |
| 공통 인터페이스 | `search` · `reindex` · `knowledge_bases` → 워크플로우·게이트웨이는 제품을 모른다 |

### 4.7 `app/tools.py` — 도구 레지스트리 (229줄)
에이전트를 종류별로 띄우지 않고 **함수 하나 = 도구 하나**로 등록 (JSON Schema 포함 → function calling 호환).

| 도구 | 내용 | 안전장치 |
|---|---|---|
| `search_documents` | 지식 문서 검색 | 사용자 지식베이스 권한 |
| `http_call` | 업무 시스템 API 호출 | 주소 허용목록(`http_allowlist`), 타임아웃 |
| `calculator` | 수식 계산 | `ast` 로 사칙연산만 허용 (eval 미사용) |
| `now` | 현재 시각 | — |

### 4.8 `app/prompts.py` — 프롬프트 버전관리 (91줄)
- `app/prompts/*.yaml` 에 버전(v1, v2 …)별 system/user 템플릿, `active` 로 사용 버전 지정.
- `{{변수}}` 치환. 운영 콘솔에서 활성 버전 교체 가능 → 응답·이력에 `프롬프트@버전` 기록.

| 프롬프트 | 용도 |
|---|---|
| `answer` | 근거 기반 답변 |
| `summarize` | 요약 + 근거 인용 |
| `report` | 검토 보고서 초안 |
| `listing` | 사진 → 판매글 JSON |
| `chatbot` | 댕댕이월드 안내 챗봇 (v1 → v2: 인사 반복·내용 섞기·없는 기능 답변 개선) |

### 4.9 `app/drafts.py` — 사진 → 판매글 초안 (202줄)
| 단계 | 내용 |
|---|---|
| 입력 검사 | data URL(base64) · 최대 4장 · 장당 4MB · JPG/PNG/WEBP/GIF **시그니처 확인** |
| mock | 메모 키워드로 카테고리 추정 + 고정 틀 (`mock: true`) |
| 실제 모델 | `model_vision` 에 사진+프롬프트 전송 (OpenAI 멀티모달 형식) |
| 출력 재검사 | JSON 추출, 제목 40자·설명 1000자, 카테고리는 받은 코드 중 하나(이름으로 와도 변환), 가격 0~1억·백 원 단위 |
| 장애 | 모델 실패 시 기본 틀 + `degraded: true` (화면이 멈추지 않게) |

### 4.10 `app/store.py` — 저장소 (151줄, SQLite)
| 테이블 | 내용 |
|---|---|
| `audit_log` | 요청별 이력: 사용자·역할·워크플로우·질문(마스킹)·답변·근거·마스킹 종류·스텝·프롬프트 버전·모델·폴백 여부·토큰·지연 |
| `memory` | 세션별 대화 기록 (최근 `memory_turns` 턴을 다음 질문에 사용) |
| `feedback` | 응답 평가 (-1 / 0 / 1 + 코멘트) |

### 4.11 `app/schemas.py` — API 모델 (91줄)
`ChatRequest` / `ChatResponse` · `RunRequest` · `FeedbackRequest` · `ListingDraftRequest` / `ListingDraftResponse` · `Citation` · `StepTrace` · `Usage`

### 4.12 `app/static/admin.html` — 운영 콘솔
탭: **질의**(스텝 추적·근거 표시) · **사용 이력** · **프롬프트**(버전 비교·교체) · **워크플로우**(YAML 보기) · **지식베이스**(문서 수·재적재). 상단에 value.env 의 관리자 토큰을 붙여 넣어 사용 (탭 세션에만 보관).

---

## 5. 워크플로우 목록 (`app/workflows/`)

| 이름 | 흐름 | 용도 |
|---|---|---|
| `rag_qa` (기본) | classify → retrieve → llm | 질문 유형 분류 후 문서 검색, 근거 붙여 답변 |
| `summarize` | retrieve → transform → llm | 받은 글 또는 검색 결과 요약 (글을 주면 검색은 건너뜀) |
| `agent_qa` | agent → llm | 모델이 도구를 골라 쓰는 질문 (계산·외부 조회) |
| `doc_report` | parallel(retrieve + tool) → llm | 검색·현재시각을 동시에 돌려 정해진 목차로 보고서 초안 |
| `dangdang_chat` | classify(분류) → classify(이어지는 질문) → retrieve → classify(답이 있나, 모델) → transform(자료 없음) / llm | 댕댕이월드 챗봇. 건강 질문은 확인을 건너뛰고 항상 병원 안내 포함 답변 |

---

## 6. API 목록

| 메서드 | 경로 | 권한 | 설명 |
|---|---|---|---|
| POST | `/v1/chat` | 로그인 + 워크플로우 권한 | 질의응답 (`history` 를 주면 서버 메모리 대신 사용·저장 안 함) |
| POST | `/v1/chat/stream` | 〃 | 같은 요청, SSE 로 스텝·토큰 실시간 |
| POST | `/v1/workflows/{name}/run` | 〃 | 워크플로우 직접 실행 |
| POST | `/v1/drafts/listing` | `listing_draft` | 사진 → 판매글 초안 |
| GET | `/v1/workflows` · `/v1/tools` · `/v1/me` | 로그인 | 내가 쓸 수 있는 것 |
| POST | `/v1/feedback` | 로그인 | 응답 평가 |
| DELETE | `/v1/sessions/{id}/memory` | 로그인 | 대화 메모리 초기화 |
| GET | `/healthz` · `/readyz` · `/metrics` | 없음 | 생존 · 준비(LLM·RAG 상태) · Prometheus 지표 |
| GET/POST | `/admin/api/*` | admin | 운영 콘솔용 |
| GET | `/admin` | (화면은 공개, API 는 admin 토큰) | 운영 콘솔 |

**Prometheus 지표**: `aicore_requests_total`, `aicore_degraded_total`, `aicore_latency_ms_avg`, `aicore_llm_calls_total` 등

---

## 7. 권한 모델 (`data/users.yaml`)

| 역할 | 지식베이스 | 도구 | 워크플로우 | 토큰 환경변수 |
|---|---|---|---|---|
| viewer (김열람) | public | 검색·시각 | rag_qa | `AICORE_TOKEN_VIEWER` |
| member (이실무) | public·ops | + 계산기 | + summarize | `AICORE_TOKEN_MEMBER` |
| analyst (박분석) | public·ops·hr | + http_call | + agent_qa·doc_report | `AICORE_TOKEN_ANALYST` |
| admin (최관리) | 전체 | 전체 | 전체 + 운영 콘솔 | `AICORE_TOKEN_ADMIN` |
| service (댕댕이월드) | kb_dangdang | 검색 | listing_draft · dangdang_chat | `AI_CORE_API_KEY` (Spring 과 공유) |

실서비스에서는 이 파일 자리가 SSO/JWT 검증 + 조직 권한 조회로 바뀐다.

---

## 8. 설정 · 비밀값

**우선순위**: 이미 있는 환경변수 → `../value.env` → `.env` → `config.py` 기본값

| 설정 (`AICORE_` 접두사) | 기본값 | 설명 |
|---|---|---|
| `LLM_MODE` | `mock` | `mock` / `openai` |
| `LLM_BASE_URL` | `http://localhost:8000/v1` | 서빙 엔진 주소 |
| `MODEL_ANSWER` · `MODEL_SUMMARIZE` | `google/gemma-3-27b-it` | 답변·요약 모델 |
| `MODEL_CLASSIFY` | `google/gemma-3-4b-it` | 분류용 작은 모델 |
| `MODEL_VISION` | `google/gemma-3-27b-it` | 사진 읽는 모델 |
| `MODEL_FALLBACK` | (없음) | 주 모델 장애 시 |
| `LLM_TIMEOUT` · `LLM_RETRIES` | 60초 · 2회 | |
| `BREAKER_THRESHOLD` · `BREAKER_RESET_SEC` | 5회 · 30초 | 서킷 브레이커 |
| `RAG_MODE` · `RAG_BASE_URL` | `mock` · `http://localhost:9000` | 외부 RAG 제품 |
| `MASKING_ENABLED` | `true` | 개인정보 마스킹 |
| `MEMORY_TURNS` | 6 | 대화 메모리 |
| `HTTP_ALLOWLIST` | localhost, api.example.com | http_call 허용 주소 |
| `DRAFT_MAX_IMAGES` · `DRAFT_MAX_IMAGE_BYTES` | 4 · 4MB | 판매글 초안 |

**비밀값 (`../value.env` 에만, git 에 없음)**: `AICORE_TOKEN_VIEWER/MEMBER/ANALYST/ADMIN`, `AI_CORE_API_KEY`, `AICORE_LLM_API_KEY`, `AICORE_RAG_API_KEY`

---

## 9. 실행 · 테스트

```bash
./run.sh                                   # 가상환경 생성 + 설치 + 8010 포트 실행
PORT=8020 ./run.sh                         # 포트 변경
.venv/bin/python -m pytest -q              # 테스트 51개 (value.env 는 읽지 않음)
.venv/bin/python -m scripts.eval           # 골든 질문셋 13케이스 품질 측정
.venv/bin/python -m scripts.eval -v --prompt answer=v1   # 프롬프트 버전 비교
```

| 테스트 파일 | 내용 |
|---|---|
| `test_api.py` | 인증, 워크플로우·지식베이스 권한, 근거·스텝 응답, 개인정보 마스킹, SSE, 대화 메모리, 관리자 API, /readyz·/metrics |
| `test_core.py` | 비식별·마스킹, 지식베이스 권한, 도구 권한·허용목록, 워크플로우 조건, 토큰 환경변수 |
| `test_chatbot.py` | 챗봇: 문서 6종 검색 정확도, 잡담·건강·자료 없음 분기, 이어지는 질문, 호출 측 이력, 권한 |
| `test_drafts.py` | 판매글 초안: 권한, 이미지 검사, 개인정보 마스킹, 모델 출력 재검사, 장애 폴백 |
| `conftest.py` | 테스트용 고정 토큰 · mock 모드 (개발 PC 설정과 무관하게) |

---

## 10. 연동 현황

| 상대 | 방식 | 상태 |
|---|---|---|
| 댕댕이월드(Spring) 중고장터 | `POST /v1/drafts/listing`, `service` 계정 | 연동 완료 · Spring `MARKET_AI_ENABLED` 로 켜고 끔 |
| 댕댕이월드(Spring) 챗봇 | `POST /v1/chat/stream` + `dangdang_chat`, 이력은 브라우저가 보냄 | 연동 완료 · Spring `CHATBOT_PROVIDER=aicore` |
| LLM 서빙 (vLLM · Ollama · ai-serving) | OpenAI 호환 API | 로컬은 Ollama + gemma3:4b 사용 중 (value.env) |
| 외부 RAG 제품 | REST 어댑터 | `RAG_MODE=http` 로 전환 (현재 내장 BM25) |
| 모니터링 (Prometheus) | `/metrics` | 수집기만 붙이면 됨 |
