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
