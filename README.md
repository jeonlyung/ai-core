# AI Core — LLM 게이트웨이 & 워크플로우 엔진
```
                 ┌──────────── 이 프로젝트가 맡는 영역 ────────────┐
업무 화면 ──▶ 게이트웨이 ──▶ 워크플로우 엔진 ──▶ 도구(통합) ──┬─▶ RAG 제품  (외부, 어댑터)
            인증·권한        분류/검색/생성       검색·계산     └─▶ LLM 서빙 (vLLM 등, OpenAI 호환)
            마스킹·이력       조건·병렬·에이전트    업무 API 호출
```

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

