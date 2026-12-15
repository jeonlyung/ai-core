# AI Core 기술 명세

> LLM 게이트웨이 + 워크플로우 엔진 · 저장소 https://github.com/jeonlyung/ai-core

---

## 1. 한눈에 보기

| 항목 | 내용 |
|---|---|
| 역할 | 업무 시스템과 AI(LLM·RAG) 사이의 **중계·통제 계층**. 인증·권한·개인정보 마스킹·이력·처리 순서(워크플로우)를 맡는다 |
| 하지 않는 것 | 모델 학습·서빙(→ vLLM / ai-serving), 문서 색인 제품(→ 외부 RAG 솔루션) |
| 언어 | Python 3.14 (3.11 이상이면 동작) |
| 웹 프레임워크 | FastAPI (ASGI) + Uvicorn |
| 저장소(DB) | MariaDB/MySQL — 스키마 `ai` 하나 (전용 계정 `aicore`). 운영(k8s)과 Mac 에서 직접 실행이 같은 데이터를 쓴다 |
| 설정 | pydantic-settings |
| 기본 실행 모드 | `LLM_MODE=mock`, `RAG_MODE=mock` → GPU·외부 제품 없이 전체 흐름 동작 |
| 로컬 모델 | Ollama + `gemma3:4b` |
| 기본 포트 | 8010 (8000 은 ai-serving 자리라 피함, `PORT=… ./run.sh` 로 변경) |
| 규모 | 테스트 109개 · 품질 측정 23케이스 (golden 13 · 챗봇 10) |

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
| python-dotenv | 1.2.4 | ≥ 1.0 | 외부 설정 파일 읽기 |
| httpx | 0.28.1 | ≥ 0.27 | LLM 서버·외부 RAG·업무 API 호출(비동기) |
| PyYAML | 6.0.4 | ≥ 6.0 | 워크플로우·프롬프트·사용자 정의 파일 |
| cryptography | 51.0.1 | ≥ 43 | 저장 데이터 암호화 (AES-256-GCM), RS256 서명 검증 |
| PyJWT | 2.15.1 | ≥ 2.9 | SSO 토큰(JWT) 검증 |
| pytest | 9.2.0 | ≥ 8.0 | 테스트 |
| pytest-asyncio | 1.5.0 | ≥ 0.23 | 비동기 테스트 (`asyncio_mode = auto`) |

표준 라이브러리로 직접 구현한 것: BM25 검색(`math`·`Counter`), 계산기 도구(`ast` 안전 평가), 개인정보 정규식, 서킷 브레이커.

---

## 3. 폴더 · 파일 구성

```
ai-core/
├─ app/                       애플리케이션
│  ├─ main.py                 API 게이트웨이 (업무용 /v1 엔드포인트)
│  ├─ admin_api.py            관리자 API (/admin/api)
│  ├─ deps.py                 인증 · 관리자 확인 공통
│  ├─ routing.py              용도별 모델 지정 (LLM 버전관리)
│  ├─ evaluation.py           응답 품질 평가 실행기
│  ├─ market.py               중고장터 판매글 ↔ ML (초안 보강 · 실제 결과 수집)
│  ├─ listing_ml.py           추천 가격 · 카테고리 학습 모델
│  ├─ rules.py                업무 규칙 엔진 (입출력 정책 · 판단 규칙)
│  ├─ ml.py                   예측 모델 연계 (등록·버전·검증·호출·정확도)
│  ├─ crypto.py               저장 데이터 암호화
│  ├─ limits.py               사용량 제한 (분당 요청 · 하루 토큰)
│  ├─ alerts.py               운영 알림
│  ├─ config.py               설정
│  ├─ security.py             인증 · 권한 · 개인정보 비식별/마스킹
│  ├─ workflow.py             워크플로우 엔진 (YAML 실행기)
│  ├─ llm.py                  LLM 서빙 연동 (멀티모델·재시도·폴백·서킷브레이커·mock)
│  ├─ rag.py                  RAG 어댑터 (내장 BM25 / 외부 제품)
│  ├─ tools.py                도구 레지스트리 (검색·HTTP·계산기·시각)
│  ├─ prompts.py              프롬프트 버전관리
│  ├─ drafts.py               사진 → 판매글 초안 (이미지 모델)
│  ├─ store.py                MariaDB 저장소: 이력·메모리·피드백·프롬프트 버전·변경 이력·평가 기록·ML
│  ├─ db/TB_AI_SCHEMA.sql     테이블 정의 (TB_AI_*, 대문자 약어, 한글 주석)
│  ├─ schemas.py              API 입출력 모델
│  ├─ prompts/*.yaml          프롬프트 (answer · summarize · report · listing · chatbot)
│  ├─ workflows/*.yaml        워크플로우 (rag_qa · summarize · agent_qa · doc_report · dangdang_chat)
│  ├─ rules/*.yaml            기본 입출력 정책 (판단 규칙 묶음은 업무가 정해지면 추가)
│  ├─ ml_models.yaml          예측 모델 등록부 (listing_price · listing_category)
│  └─ static/admin.html       운영 콘솔 (단일 HTML)
├─ data/
│  ├─ docs/*.md               댕댕이월드 지식 문서 (FAQ 5건 + 반려견 상식, kb_dangdang)
│  ├─ samples/docs/*.md       샘플 사내 규정 6건 (테스트·품질 측정용)
│  └─ users.yaml              mock 사용자·역할·권한
├─ eval/*.yaml                품질 측정 질문셋 (golden 13건 · dangdang_chat 10건)
├─ scripts/eval.py            품질 측정 실행기 (CLI)
├─ k8s/*.yaml                 k8s 배포 (ollama · ai-core + PVC)
├─ docs/                      기술 명세 · RFP 요건 대응표
├─ tests/                     테스트 (conftest · api · admin · platform · core · chatbot · drafts)
└─ requirements.txt · pytest.ini · run.sh · README.md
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
- `Settings` 클래스에 **모든 기본값**이 있다 (Java 의 `application.yml` 기본값 역할).
- `model_for(purpose)` : 용도(answer·classify·summarize·vision) → 모델 id.

### 4.3 `app/security.py` — 인증·권한·개인정보 (173줄)
| 기능 | 내용 |
|---|---|
| 사용자 | `data/users.yaml` 의 역할별 권한. 토큰이 없는 계정은 로그인 불가 |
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

### 4.8 `app/prompts.py` — 프롬프트 버전관리
- `app/prompts/*.yaml` = 배포에 들어가는 **기본 버전**(읽기 전용). 관리자가 콘솔에서 만든 버전은 DB(`TB_AI_PROMPT_VER_M`)에 쌓인다.
- 적용 버전 = 관리자 지정(DB) > YAML `active`. 재배포 없이 바꾸고 되돌릴 수 있고, 바꾼 이력은 `TB_AI_CHG_H` 에 남는다.
- 새 버전 저장 시 `{{변수}}` 누락·추가 경고, 버전 간 diff, 적용 전 시험 실행 지원.
- 품질 평가 때는 `pinned()` 로 **그 실행만** 다른 버전을 쓴다 (적용 버전은 안 바뀜).
- 응답·이력에 `프롬프트/버전` 기록.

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

### 4.10 `app/store.py` · `app/db/TB_AI_SCHEMA.sql` — 저장소 (MariaDB/MySQL)

테이블 정의(DDL)는 `app/db/TB_AI_SCHEMA.sql` 한 곳에만 있고, 앱이 처음 연결할 때 없는 테이블만 만든다. DBeaver 에서 그대로 열어 볼 수도 있다.

**이름 규칙 (댕댕이월드 `dangdang_db` 와 같음)**
| 대상 | 규칙 | 예 |
|---|---|---|
| 테이블 | `TB_<도메인>_<대상>_<구분>` 대문자. 도메인 `AI`, 구분 `M`=마스터·설정 `F`=일반 데이터 `H`=이력 | `TB_AI_USE_H` |
| 컬럼 | 대문자 약어. `*_ID` `*_NM` `*_CD` `*_YN`(CHAR 1, Y/N) `*_CNT` `*_DTM`(DATETIME) `*_JSON` `*_CNTS`(내용) | `USR_ID`, `DEGRADED_YN` |
| 공통 컬럼 | `USE_YN` `FST_REG_DTM` `FST_REG_ID` `LST_CHG_DTM` `LST_CHG_ID` (이력 테이블은 `FST_REG_DTM` 만) | |
| 인덱스 | `IDX_<테이블>_NN`, 유니크는 `UK_<테이블>_NN` | `IDX_TB_AI_USE_H_02` |
| 주석 | 모든 테이블·컬럼에 한글 `COMMENT` | |

테스트(`tests/test_schema.py`)가 이 규칙을 매번 검사한다 (이름·주석·DATETIME/CHAR(1) 타입·인덱스 이름).

| 테이블 | 내용 |
|---|---|
| `TB_AI_USE_H` | AI 사용 이력. 요청별 사용자·역할·워크플로우·질문(마스킹)·답변·근거·마스킹 종류·스텝·프롬프트 버전·모델·폴백 여부·토큰·지연 |
| `TB_AI_MEMORY_F` | 대화 메모리. 세션별 대화 기록 (최근 `memory_turns` 턴을 다음 질문에 사용) |
| `TB_AI_FEEDBACK_F` | 응답 평가 (-1 / 0 / 1 + 의견) |
| `TB_AI_PROMPT_VER_M` | 관리자가 만든 프롬프트 버전 (작성자·메모·시각) |
| `TB_AI_SETTING_M` | 관리자 지정 값 (적용 프롬프트 버전 `prompt.active.*`, 용도별 모델 `model.*`, ML 적용 버전 `ml.active.*`) |
| `TB_AI_CHG_H` | 관리자 변경 이력: 프롬프트·모델·규칙·ML 변경, 평가 실행, 내보내기, 재색인, DB 이관 |
| `TB_AI_EVAL_H` | 품질 평가 실행 이력 (질문셋·바꾼 버전·통과 수·문항별 결과) |
| `TB_AI_RULE_M` · `TB_AI_RULE_HIT_H` | 관리자가 고친 규칙(버전) · 규칙 적중 이력 |
| `TB_AI_ML_MODEL_M` · `TB_AI_ML_VER_M` · `TB_AI_ML_PRED_H` | 관리자가 등록한 모델 · 모델 버전(학습 결과물 포함) · 예측 호출 이력(+실제 값) |
| `TB_AI_MKT_SAMPLE_F` | 중고장터 실제 결과 (카테고리·제목·가격·판매완료 가격·초안 ID) — ML 학습 데이터 |

**코드와 DB 이름의 관계:** 응답 JSON·콘솔이 쓰는 이름(`user_id`, `ts`, `request_id` …)은 그대로 두었다. `store.py` 의 `_COLS` 표 한 곳이 파이썬 이름과 DB 컬럼을 짝지어 `SELECT … AS user_id` 별칭을 만든다. 그래서 DB 이름을 바꿔도 다른 모듈·화면은 영향이 없다. `'Y'/'N'` 컬럼은 파이썬에서 0/1 로 읽는다.

**시각:** `DATETIME`(한국 시간 KST). API 응답은 `2026-12-15T13:24:36` 형식이다. 이력 검색의 날짜 조건은 날짜만 주면 그날 끝까지 포함하고, 형식이 틀리면 422 를 돌려준다.

암호화 키가 있으면 질문·답변·메모리·피드백 의견·ML 입력값은 암호화해 저장한다. 보관 기간(`retention_days_*`)이 지난 이력은 하루 한 번 지운다.

- 접속 주소 `AICORE_DB_URL=mysql://aicore@호스트:3306/스키마`, 비밀번호 `AICORE_DB_PASSWORD`(value.env / k8s Secret). 값 자리는 `?` 로 쓰고 연결 계층이 드라이버 형식으로 바꾼다.
- 운영(k8s): Mac 의 MariaDB(Spring 과 같은 서버) 안 **별도 스키마 `ai`** + 전용 계정 `aicore@localhost`(`ai` 만 권한, Spring 스키마는 조회 불가). 파드는 `host.lima.internal:3306` 으로 접속. 파드 안에는 저장 파일이 없다.
- Mac 에서 직접 실행(`run.sh`)·품질 평가 스크립트의 기본 접속 대상도 `ai` 다 (`AICORE_DB_URL` 로 바꿀 수 있음).
- 테스트는 `ai` 를 쓰지 않는다. 실행할 때마다 임시 스키마 `ai_test_<무작위>` 를 만들고 끝나면 지운다 (`aicore` 는 이 이름 패턴의 스키마만 만들고 지울 수 있다).
- **예전 이름 테이블 이관:** 표준 이름 도입 전(`audit_log`, `listing_sample` …)의 테이블이 있으면 처음 연결할 때 `TB_AI_*` 로 복사한다 (id 유지, 시각은 KST 로 변환, 0/1 은 Y/N 으로). 끝나면 옛 테이블은 지우지 않고 `ZZ_LEGACY_<옛이름>` 으로 이름만 바꿔 둔다. 확인한 뒤 직접 `DROP` 하면 된다. 이관이 끝나기 전에는 새 테이블에 아무것도 쓰지 않고, 실패하면 다음 호출 때 다시 시도한다. 이관 기록은 `TB_AI_CHG_H` 에 남는다.

### 4.11 `app/schemas.py` — API 모델 (91줄)
`ChatRequest` / `ChatResponse` · `RunRequest` · `FeedbackRequest` · `ListingDraftRequest` / `ListingDraftResponse` · `Citation` · `StepTrace` · `Usage`

### 4.12 `app/routing.py` — 용도별 모델 (LLM 버전관리)
용도(답변·분류·요약·사진·장애 대체)마다 쓸 모델. 기본값은 설정, 관리자가 콘솔에서 바꾸면 DB 값 우선. 실제 엔진에 없는 모델은 막고(강제 가능), 바꾼 이력을 남긴다.

### 4.13 `app/evaluation.py` · `eval/*.yaml` — 응답 품질 평가
질문셋(`golden`: 사내 규정, `dangdang_chat`: 챗봇)을 돌려 근거 문서·필수 문구·금지 문구·마스킹·스텝 결과를 체크. 콘솔과 `scripts/eval.py` 가 같은 코드를 쓴다.

### 4.14 `app/admin_api.py` · `app/deps.py` — 관리자 API
`/admin/api/*` 전부 admin 역할만. 대시보드 · 사용 이력(검색·상세·CSV) · 품질 · 프롬프트 · 모델 · 평가 · 학습 데이터(JSONL) · 변경 이력 · 재색인.
CSV 는 엑셀 수식 주입(`=`, `+`, `-`, `@` 시작) 방지 처리.

### 4.15 `app/rules.py` · `app/rules/*.yaml` — 업무 규칙 엔진
| 종류 | 적용 위치 | 내용 |
|---|---|---|
| guard (입출력 정책) | 게이트웨이, 모든 요청 | `input`(모델에 넣기 전) / `output`(돌려주기 전). 키워드·정규식으로 찾아 `block` 거절 · `mask` 가림 · `append` 문구 덧붙임 · `warn` 기록 |
| decision (판단 규칙) | 워크플로우 `type: rule` 스텝 | ruleset 단위. `{field, op, value}` 조건(all/any), 우선순위 순으로 처음 걸린 규칙이 결론, 걸린 규칙은 모두 사유 |

배포 YAML 이 기본값, 콘솔에서 고친 규칙은 DB(버전 증가) 우선. 켜고 끄기·숨김·기본값 복귀·시험 실행, 적중은 `TB_AI_RULE_HIT_H` 와 이력 상세에 남는다.
기본 정책: 프롬프트 조작 차단, 외부 반출 표현 기록, 내부 IP 가림, 단정 표현 기록.
판단 규칙은 엔진만 있고 기본 묶음은 없다 (업무 기준이 정해지면 `app/rules/<이름>.yaml` 로 추가).

### 4.16 `app/ml.py` · `app/ml_models.yaml` — 예측 모델 연계
- 모델 = 이름 + 입력 항목(Feature: 타입·범위·필수) + 버전들. 버전 종류는 `trained`(ai-core 가 직접 학습) · `http`(사내 ML 서버, 허용목록 주소만) · `builtin`.
- 입력값을 검사하고 호출, 결과·지연·실패를 `TB_AI_ML_PRED_H` 에 남긴다. 나중에 실제값을 붙이면 버전별 오차(MAE·MAPE)·정확도를 계산한다.
- 적용 버전은 콘솔에서 바꾼다 (재배포 없음, 이력 남음). 워크플로우는 `ml_predict` 도구로, 업무 시스템은 `/v1/ml/{model}/predict` 로 부른다.

#### 중고장터 ML — `app/market.py` · `app/listing_ml.py`
```
사진 → LLM(물건 이름·색) → listing_category(카테고리 보정) → listing_price(추천 가격·범위) → 초안
판매자가 글 등록·수정·판매완료·삭제 → /v1/market/listings/events → 학습 데이터(TB_AI_MKT_SAMPLE_F) → 콘솔 "학습"
                                     (초안 ID 로 당시 예측에 실제값을 붙여 정확도 측정)
```
| 모델 | 방식 | 학습 데이터 | 초안에 쓰는 규칙 |
|---|---|---|---|
| `listing_price` | 비슷한 상품 k-최근접 가중 중앙값 → 없으면 카테고리 중앙값 → 전체 중앙값. 추천 범위 같이 | 판매자가 올린 가격, 판매완료 가격(2배 가중). 나눔(0원) 제외 | 적용 버전이 있으면 LLM 짐작 가격 대신 |
| `listing_category` | 나이브 베이즈 (단어 + 한글 2-gram) | 판매자가 최종으로 고른 카테고리 + 제목 | LLM 이 '기타'로 뺐거나 기본 틀이면 바꾸고, 그 외엔 확신 80% 이상일 때만 |

- 학습: 콘솔 > ML 모델 > "학습". 데이터의 20% 를 검증용으로 떼고(같은 상품은 늘 같은 쪽), 지금 적용 버전과 같은 검증 데이터로 비교. "더 좋으면 바로 적용" 선택 가능. 최소 10건.
- 적용 버전이 없거나 `AICORE_LISTING_ML_ENABLED=false` 면 초안은 예전처럼 LLM 값만 쓴다. 응답의 `price_source`·`category_source` 로 어느 쪽 값인지 알 수 있다.
- 학습 데이터 제목은 개인정보를 가려서 저장하고, 판매자 정보는 받지 않는다. 보관 기간 정리 대상이 아니다.
- 별도 ML 서버가 생기면 같은 입출력으로 http 버전을 등록하고 적용만 바꾸면 된다.

### 4.17 보안 — `security.py` · `crypto.py` · `limits.py`
| 기능 | 내용 |
|---|---|
| SSO(JWT) | `auth_mode` = token / jwt / both. HS256(공유키)·RS256(공개키), 만료·발급자·대상 검사, `none` 거부. 역할 클레임을 `users.yaml` 역할로 매핑 (`jwt_role_map`) |
| 저장 암호화 | AES-256-GCM 컬럼 암호화. 키가 없으면 평문(개발용), 켜기 전 평문 데이터도 그대로 읽힘. 암호화 중에도 이력 검색어 검색 가능 |
| 사용량 제한 | 사용자별 분당 요청 · 하루 토큰, 역할별 다르게. 넘으면 429 + Retry-After |
| 보관 기간 | 이력·피드백·규칙 적중·예측 이력 / 대화 메모리 각각 일수 지정, 하루 한 번 자동 정리 + 콘솔에서 즉시 |
| 보안 헤더 | nosniff · X-Frame-Options DENY · Referrer-Policy, 콘솔에는 CSP · no-store |

비밀값(JWT 키, 암호화 키, 토큰)은 저장소가 아니라 value.env / k8s Secret 에 둔다.

### 4.18 `app/alerts.py` — 운영 알림
최근 N분 지표로 판단: LLM 브레이커 열림·엔진 연결 끊김(심각), 폴백 비율·p95 응답 시간·👎 비율·예측 실패율·정책 차단 급증(주의).
콘솔 대시보드 · `/admin/api/alerts` · `/metrics`(`aicore_alerts_active`) 에 나오고, 웹훅 주소가 있으면 5분마다 새 알림을 보낸다(같은 알림 30분 간격).

### 4.19 `app/static/admin.html` — 운영 콘솔
| 탭 | 기능 |
|---|---|
| 질의 | 스트리밍 응답, 스텝 추적, 근거, 👍/👎 + 의견 |
| 대시보드 | 알림, 최근 N분 지표, 요청 수·응답 시간·폴백·만족도, 프롬프트×모델별 품질, 최근 변경 |
| 사용 이력 | 사용자·워크플로우·기간·검색어·프롬프트 버전·평가·폴백 필터, 상세, CSV |
| 프롬프트 | 버전 목록(기본/관리자 작성), 내용, 비교(diff), 새 버전 작성, 시험 실행, 적용, 이력 |
| 모델 | 엔진 연결 상태·올라간 모델, 용도별 모델 변경·기본값 복귀, 이력 |
| 품질 평가 | 질문셋 실행(이번 실행만 버전 바꾸기), 실행 기록·케이스별 결과, 👎 응답 모아보기 |
| 업무 규칙 | 규칙 목록(출처·버전·30일 적중), JSON 편집·켜고 끄기·삭제·기본값 복귀, 시험, 최근 적중 |
| ML 모델 | 학습(검증 점수 비교·바로 적용), 학습 데이터 현황, 버전별 호출·실패율·지연·실제 결과 대비 오차/정확도, 서버 주소 버전 등록·적용, 시험 예측, 예측 이력, 새 모델 등록 |
| 학습 데이터 | 👍 받은 질문·답변 미리보기, JSONL 내려받기 (파인튜닝용) |
| 보안·운영 | 인증 방식·SSO·암호화·사용량 제한·보관 기간·허용 주소 상태, 알림, 보관 기간 즉시 정리 |
| 워크플로우 · 지식베이스 · 변경 이력 | YAML 보기, 재색인, 관리자 변경 전체 기록 |

상단에 토큰을 입력해 사용 (탭 세션에만 보관). 화면의 모든 값은 HTML 이스케이프해서 그린다.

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
| POST | `/v1/ml/{model}/predict` | 도구 `ml_predict` | 예측 모델 호출 |
| POST | `/v1/ml/predictions/{id}/actual` | 도구 `ml_predict` | 확정된 실제값 등록 (정확도 추적) |
| POST | `/v1/market/listings/events` · `/import` | `listing_draft` | 판매글 실제 결과(등록·수정·판매완료·삭제) · 한꺼번에 넣기 |
| GET | `/v1/workflows` · `/v1/tools` · `/v1/me` | 로그인 | 내가 쓸 수 있는 것 |
| POST | `/v1/feedback` | 로그인 | 응답 평가 |
| DELETE | `/v1/sessions/{id}/memory` | 로그인 | 대화 메모리 초기화 |
| GET | `/healthz` · `/readyz` · `/metrics` | 없음 | 생존 · 준비(LLM·RAG 상태) · Prometheus 지표 |
| GET/POST | `/admin/api/*` | admin | 운영 콘솔용 |
| GET | `/admin` | (화면은 공개, API 는 admin 토큰) | 운영 콘솔 |

**Prometheus 지표**: `aicore_requests_total`, `aicore_degraded_total`, `aicore_latency_ms_avg`, `aicore_llm_calls_total` 등

---

## 7. 권한 모델 (`data/users.yaml`)

| 역할 | 지식베이스 | 도구 | 워크플로우 |
|---|---|---|---|
| viewer (김열람) | public | 검색·시각 | rag_qa |
| member (이실무) | public·ops | + 계산기 | + summarize |
| analyst (박분석) | public·ops·hr | + http_call·ml_predict | + agent_qa·doc_report |
| admin (최관리) | 전체 | 전체 | 전체 + 운영 콘솔 |
| service (댕댕이월드) | kb_dangdang | 검색 | listing_draft · dangdang_chat |

SSO 를 켜면(`auth_mode=jwt|both`) 사용자는 이 파일에 없어도 되고, JWT 의 역할이 위 역할 중 하나로 매핑된다. 업무 요청(`/v1/chat` 등)에는 사용량 제한이 걸린다.

---

## 8. 실행 · 테스트

```bash
./run.sh                                   # 가상환경 생성 + 설치 + 8010 포트 실행
PORT=8020 ./run.sh                         # 포트 변경
.venv/bin/python -m pytest -q              # 테스트 109개
.venv/bin/python -m scripts.eval           # 골든 질문셋 13케이스 품질 측정
.venv/bin/python -m scripts.eval -v --prompt answer=v1   # 프롬프트 버전 비교
.venv/bin/python -m scripts.eval --set dangdang_chat     # 챗봇 질문셋 (실제 모델로)
```

| 테스트 파일 | 내용 |
|---|---|
| `test_api.py` | 인증, 워크플로우·지식베이스 권한, 근거·스텝 응답, 개인정보 마스킹, SSE, 대화 메모리, 관리자 API, /readyz·/metrics |
| `test_core.py` | 비식별·마스킹, 지식베이스 권한, 도구 권한·허용목록, 워크플로우 조건 |
| `test_chatbot.py` | 챗봇: 문서 6종 검색 정확도, 잡담·건강·자료 없음 분기, 이어지는 질문, 호출 측 이력, 권한 |
| `test_drafts.py` | 판매글 초안: 권한, 이미지 검사, 개인정보 마스킹, 모델 출력 재검사, 장애 폴백 |
| `test_platform.py` | 입출력 정책 차단·가림·덧붙임, 규칙 저장·버전·숨김·복귀·검증, 판단 규칙, 중고장터 ML(결과 수집·개인정보 가림·학습·검증 비교·초안 보강·실제값 연결·끄기), ML 예측·검증·권한·허용목록, JWT(역할 매핑·만료·발급자·위조·none), 저장 암호화, 사용량 제한, 보관 기간, 보안 헤더, 알림·지표 |
| `test_schema.py` | DB 이름 표준(TB_AI_*·대문자·주석·타입·인덱스), 응답 키 유지, 예전 테이블 이관(시각·Y/N 변환·1회성), 날짜 필터 |
| `test_admin.py` | 관리자 권한, 프롬프트 생성·비교·시험·적용·유지, 평가 시 버전 고정, 모델 라우팅, 이력 검색·CSV·수식 주입 방지, 학습 데이터(👍만) |
| `conftest.py` | 테스트용 고정 토큰 · mock 모드 · 매번 새 임시 DB |

---

## 9. 연동 현황

| 상대 | 방식 | 상태 |
|---|---|---|
| 댕댕이월드(Spring) 중고장터 | `POST /v1/drafts/listing`, `service` 계정 | 연동 완료 · Spring `MARKET_AI_ENABLED` 로 켜고 끔 |
| 댕댕이월드(Spring) 챗봇 | `POST /v1/chat/stream` + `dangdang_chat`, 이력은 브라우저가 보냄 | 연동 완료 · Spring `CHATBOT_PROVIDER=aicore` |
| LLM 서빙 (vLLM · Ollama · ai-serving) | OpenAI 호환 API | 로컬은 Ollama + gemma3:4b 사용 중 |
| 외부 RAG 제품 | REST 어댑터 | `RAG_MODE=http` 로 전환 (현재 내장 BM25) |
| 모니터링 (Prometheus) | `/metrics` | 수집기만 붙이면 됨 |
