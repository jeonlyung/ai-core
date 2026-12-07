# AI Core — LLM 게이트웨이 & 워크플로우 엔진

RFP 의 **AI SW** 영역 중 "제품을 사서 해결되지 않는 부분"만 골라 담은 공통 플랫폼입니다.
특정 업무 도메인에 묶여 있지 않아, 어느 사업에 가져가든 그대로 쓰고 워크플로우 YAML 과
문서만 갈아끼우면 됩니다.

```
                 ┌──────────── 이 프로젝트가 맡는 영역 ────────────┐
업무 화면 ──▶ 게이트웨이 ──▶ 워크플로우 엔진 ──▶ 도구(통합) ──┬─▶ RAG 제품  (외부, 어댑터)
            인증·권한        분류/검색/생성       검색·계산     └─▶ LLM 서빙 (vLLM 등, OpenAI 호환)
            마스킹·이력       조건·병렬·에이전트    업무 API 호출
```

**사는 것**(RAG 제품, LLM 모델·서빙 엔진)과 **만드는 것**(게이트웨이, 오케스트레이션,
프롬프트·권한·이력·품질 관리)의 경계를 코드로 그어 둔 것이 핵심입니다.
RAG 제품은 `app/rag.py` 어댑터 한 장으로, LLM 서버는 `app/llm.py` 설정값으로만 붙습니다.

## 바로 실행

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --reload --port 8000
# 브라우저에서 http://localhost:8000/admin  (상단에 value.env 의 AICORE_TOKEN_ADMIN 값을 붙여 넣기)
```

### 비밀값(토큰·API 키)은 저장소 밖에

토큰과 키는 저장소에 없습니다. 저장소 바깥의 `../value.env`(여러 프로젝트가 같이 쓰는 비밀 파일)에
적어 두면 시작할 때 `AICORE_*` · `AI_CORE_*` 키만 읽어 옵니다. 다른 키(DB 비밀번호 등)는 읽지 않습니다.
위치를 바꾸려면 `AICORE_SECRETS_FILE=/경로/파일`. 서버·컨테이너에서 환경변수로 직접 넣으면 그 값이 우선입니다.

```ini
# ../value.env
AICORE_TOKEN_VIEWER=...      # openssl rand -hex 24
AICORE_TOKEN_MEMBER=...
AICORE_TOKEN_ANALYST=...
AICORE_TOKEN_ADMIN=...
AI_CORE_API_KEY=...          # 업무시스템(댕댕이월드) 서비스 계정. Spring 도 같은 값을 읽는다
AICORE_LLM_API_KEY=...       # LLM 서버 키 (있을 때만)
AICORE_RAG_API_KEY=...       # RAG 제품 키 (있을 때만)
```

`data/users.yaml` 에는 `token_env: AICORE_TOKEN_ADMIN` 처럼 **어느 환경변수를 볼지**만 적습니다.
값이 비어 있는 계정은 로그인할 수 없습니다. 테스트는 `tests/conftest.py` 의 테스트용 값을 쓰고 value.env 는 읽지 않습니다.

기본값이 `LLM_MODE=mock`, `RAG_MODE=mock` 이라 **GPU도 외부 제품도 없이 전체 흐름이
끝까지 돕니다.** 검색은 내장 BM25 엔진이, 생성은 템플릿 생성기가 대신합니다.

```bash
.venv/bin/python -m pytest -q          # 37개 테스트
.venv/bin/python -m scripts.eval       # 골든 질문셋 13케이스 품질 측정
.venv/bin/python -m scripts.eval -v --prompt answer=v1   # 프롬프트 버전 바꿔 비교
```

## 실제 모델·제품 붙이기

기본값은 모두 `app/config.py` 에 있습니다. 바꿀 값만 `../value.env` 에 `AICORE_<설정 이름>` 으로 적습니다.

```ini
# ../value.env — vLLM 을 띄웠다면 (OpenAI 호환 포트)
AICORE_LLM_MODE=openai
AICORE_LLM_BASE_URL=http://gpu-server:8000/v1
AICORE_MODEL_ANSWER=google/gemma-3-27b-it     # 답변용 큰 모델
AICORE_MODEL_CLASSIFY=google/gemma-3-4b-it    # 분류용 작은 모델 (GPU 절약)

# RAG 제품
AICORE_RAG_MODE=http
AICORE_RAG_BASE_URL=http://rag-server:9000
```

제품 API 스펙이 다르면 `app/rag.py` 의 `HttpRag.search()` 안 필드명만 고칩니다.
나머지 코드는 손대지 않습니다.

## 구조

```
app/
  main.py        게이트웨이 — 인증·권한·마스킹·이력·SSE·관리 API·/metrics
  workflow.py    워크플로우 엔진 — YAML 로 적은 AI 처리 순서를 실행
  tools.py       도구 레지스트리 — 에이전트를 쪼개지 않고 함수로 모았다
  llm.py         LLM 서빙 연동 — 모델 라우팅·재시도·폴백·서킷브레이커·토큰 집계
  rag.py         RAG 어댑터 — 내장 엔진 / 외부 제품
  security.py    권한(지식베이스·도구·워크플로우) + 개인정보 두 겹 처리
  prompts.py     프롬프트 버전관리
  store.py       사용 이력 · 대화 메모리 · 피드백 (SQLite)
  prompts/*.yaml   answer · summarize · report
  workflows/*.yaml rag_qa · summarize · agent_qa · doc_report
  static/admin.html 운영 콘솔
data/docs/*.md   샘플 문서 (가상 사내 규정 6건, 지식베이스 4종)
data/users.yaml  mock 사용자·역할 (SSO 자리)
eval/golden.yaml 품질 측정 질문셋
```

에이전트는 **하나로 합쳤습니다.** 프로세스를 4개 띄우는 대신 도구를 함수로 등록하고
워크플로우가 필요한 것만 고릅니다. 도구 추가는 `app/tools.py` 에 `@register(...)` 한 블록이면 됩니다.

## 워크플로우 — 처리 순서를 YAML 로

흐름을 바꾸는 데 배포가 필요 없고, 흐름 자체가 설계 문서가 됩니다.

```yaml
name: rag_qa
inputs: [question]
steps:
  - id: route                       # 1) 유형 분류: 룰로 먼저 걸러 모델 호출을 줄인다
    type: classify
    input: ${inputs.question}
    labels: [qa, summarize, chitchat]
    rules: { chitchat: ["안녕", "고마워"] }

  - id: search                      # 2) 잡담이면 검색 자체를 건너뛴다
    type: retrieve
    when: "${route.label} != chitchat"
    query: ${inputs.question}

  - id: answer                      # 3) 근거를 붙여 생성, 모델이 죽으면 search 결과로 폴백
    type: llm
    prompt: answer
    fallback_from: search
    vars: { question: ${inputs.question}, documents: ${search.text} }

output: ${answer.text}
```

| 스텝 타입 | 하는 일 |
|---|---|
| `retrieve` | RAG 검색 (허용 지식베이스만 지정 호출) |
| `llm` | 프롬프트 렌더 + 생성 (마지막 스텝이면 토큰 스트리밍) |
| `classify` | 라벨 분류 — 룰 우선, 애매하면 작은 모델 |
| `tool` | 도구 호출 |
| `agent` | 모델이 도구를 골라 가며 도는 루프 (횟수 상한) |
| `parallel` | 하위 스텝 동시 실행 |
| `transform` | 값 가공 (join/truncate/json) |

## RFP 요건과 구현 위치

| RFP(AI SW) 항목 | 어디서 |
|---|---|
| 멀티모델 지원 / LLM 버전관리 | `llm.py` 용도별 모델 라우팅 — 설정값만 바꾸면 교체 |
| 프롬프트 관리 / 프롬프트 버전관리 | `prompts/*.yaml` + 관리 화면에서 활성 버전 전환 |
| 대화 메모리 유지 | `store.py` 세션별 보관, `use_history: true` 스텝에 주입 |
| 요약 및 판단 근거 제공 | `summarize` 워크플로우, 답변에 `[문서ID 조항]` 출처 |
| 사용 이력 관리 | `audit_log` — 질문·답변·출처·토큰·지연·폴백 여부 |
| 응답 품질 관리 | `eval/golden.yaml` + `scripts/eval.py` + 👍👎 피드백 |
| AI 프로세스 관리 / 다중 AI 연계 | 워크플로우 엔진 (분기·병렬·에이전트) |
| 업무시스템 연계 / API Gateway | `/v1/chat`, `/v1/workflows/{name}/run`, 도구 `http_call` |
| 권한 기반 검색 | 제품에 권한 필터가 없다는 전제 — 지식베이스 지정 호출 + 결과 재검사 |
| 개인정보 비식별화 | 입력 토큰 치환 + 출력 마스킹 두 겹 (`security.py`) |
| AI 성능 모니터링 / 장애 대응 | `/metrics`(Prometheus), 재시도·폴백 모델·서킷브레이커·검색 결과 폴백 |
| 신규 문서 자동 반영 | 관리 콘솔 "재색인" (외부 제품이면 제품이 담당) |

## 권한이 실제로 걸리는 모습

같은 질문이라도 역할에 따라 근거가 달라집니다.

```bash
curl -s localhost:8000/v1/chat -H "Authorization: Bearer $AICORE_TOKEN_VIEWER" \
  -H 'Content-Type: application/json' -d '{"question":"모의 침투 점검 주기는?"}'
# citations → POL-001, AI-001   (대외비 문서는 애초에 검색되지 않음)

curl -s localhost:8000/v1/chat -H "Authorization: Bearer $AICORE_TOKEN_ADMIN" ...
# citations → SEC-001, OPS-001
```

mock 사용자: viewer / member / analyst / admin / service(업무시스템 연계). 토큰은 value.env 의 `AICORE_TOKEN_*`, `AI_CORE_API_KEY`
(`data/users.yaml` 에서 역할별 지식베이스·도구·워크플로우를 조정)

## API

| 메서드 | 경로 | 설명 |
|---|---|---|
| POST | `/v1/chat` | 질의응답 (업무 화면이 쓰는 기본 길목) |
| POST | `/v1/chat/stream` | 같은 요청, SSE 로 스텝과 토큰을 실시간 전송 |
| POST | `/v1/workflows/{name}/run` | 워크플로우 직접 실행 (배치·연계) |
| POST | `/v1/drafts/listing` | 사진 → 중고거래 판매글 초안 (제목·설명·카테고리·추천가) |
| GET | `/v1/workflows`, `/v1/tools`, `/v1/me` | 내 권한으로 쓸 수 있는 것 조회 |
| POST | `/v1/feedback` | 응답 평가 |
| DELETE | `/v1/sessions/{id}/memory` | 대화 메모리 초기화 |
| GET | `/healthz`, `/readyz`, `/metrics` | 운영 |
| — | `/admin` | 운영 콘솔 (질의·이력·프롬프트·워크플로우·지식베이스) |

### 사진 → 판매글 초안

```bash
curl -s localhost:8000/v1/drafts/listing -H "Authorization: Bearer $AI_CORE_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"images":["data:image/jpeg;base64,..."], "categories":{"WALK":"산책용품","ETC":"기타"}, "hint":"리드줄"}'
# → {"title":"...","content":"...","category":"WALK","price":15000,"mock":false,...}
```

- 사진은 data URL(base64)로 최대 4장. 형식·크기·실제 이미지 여부를 검사하고, 원본은 저장하지 않는다.
- `AICORE_LLM_MODE=mock` 이면 메모·카테고리로 고정 초안을 준다(`mock: true`). 연동 개발은 이걸로 끝낸다.
- `openai` 로 바꾸면 `AICORE_MODEL_VISION` 모델에 사진을 같이 보낸다. 모델이 죽으면 기본 틀을 주고 `degraded: true`.
- 모델 출력은 다시 검사한다: JSON 추출, 제목 40자·설명 1000자, 카테고리는 받은 코드 중 하나, 가격은 0~1억.
- 권한은 `listing_draft` 실행 권한(`data/users.yaml` 의 `service` 역할). 프롬프트는 `app/prompts/listing.yaml`.

## 참고

- 문서 추가: `data/docs/*.md` 에 넣고 콘솔에서 "재색인". 헤더의 `kb:` 가 권한 단위,
  `related:` 가 관계 확장(그래프 흉내)에 쓰입니다.
- `data/docs` 의 규정 문서는 **전부 가상 샘플**입니다.
- 이력 테이블에는 마스킹된 값만 저장됩니다. 운영에서는 보존기간 정책을 추가로 거세요.
