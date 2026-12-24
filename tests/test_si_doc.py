"""SI 문서 작성(si_doc): 문서 종류로 프롬프트 선택, 자료·이번 양식 전달, 개인정보 가림, Excel 내려받기."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app import mdxlsx
from app.main import app
from app.workflow import Engine, get_workflows
from tests.test_core import ctx

client = TestClient(app)
ADMIN = {"Authorization": "Bearer admin-token"}
ANALYST = {"Authorization": "Bearer analyst-token"}


@pytest.mark.asyncio
async def test_doc_type_picks_prompt_and_passes_materials_and_template(monkeypatch):
    eng = Engine(ctx())
    seen = {}
    orig = eng.llm.chat

    async def spy(msgs, **kw):
        seen["msgs"], seen["kw"] = msgs, kw
        return await orig(msgs, **kw)

    monkeypatch.setattr(eng.llm, "chat", spy)
    res = await eng.run(get_workflows().get("si_doc"), {
        "question": "주문 테이블 정의서 초안", "doc_type": "table",
        "materials": "| 필드 | 타입 |\n| --- | --- |\n| ORDER_NO | VARCHAR(20) |", "template": "# 우리 회사 양식\n## 가. 목록"})
    assert res.prompt_versions == ["doc_table/v1"] and res.answer
    user = seen["msgs"][1]["content"]
    assert "ORDER_NO" in user and "우리 회사 양식" in user and "주문 테이블 정의서 초안" in user
    assert seen["kw"]["max_tokens"] == 6000
    assert all(c.kb == "kb_design" for c in res.citations)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["../answer", "x; drop", "nope"])
async def test_doc_type_cannot_call_other_prompts(bad):
    # 입력값으로 doc_ 문서 양식이 아닌 프롬프트(answer 등)를 부를 수 없다
    res = await Engine(ctx()).run(get_workflows().get("si_doc"), {"question": "q", "doc_type": bad, "materials": "", "template": ""})
    draft = next(s for s in res.steps if s.id == "draft")
    assert draft.status == "error" and "없는 문서 종류" in draft.detail and not res.prompt_versions


def test_api_masks_pii_in_materials_and_needs_permission():
    body = {"inputs": {"question": "회원 테이블 정의서", "doc_type": "table",
                       "materials": "담당자 연락처 010-1234-5678", "template": ""}}
    r = client.post("/v1/workflows/si_doc/run", json=body, headers=ANALYST)
    assert r.status_code == 200, r.text
    assert "010-1234-5678" not in r.text and r.json()["masked"]   # 입력 자료의 전화번호도 가려진다
    assert client.post("/v1/workflows/si_doc/run", json=body, headers={"Authorization": "Bearer viewer-token"}).status_code == 403


def test_markdown_tables_become_sheets_and_formulas_stay_text():
    md = ("# 주문 테이블 정의서\n## 2. 테이블 목록\n| No | 테이블ID | 테이블명 |\n| --- | --- | --- |\n| 1 | TB_ORD | 주문 |\n"
          "### TB_ORD 주문\n| 컬럼ID | 타입 | 설명 |\n|---|---|---|\n| ORD_NO | VARCHAR(20) | 주문번호 \\| 키 |\n| X | =1+1 | 수식 아님 |\n")
    wb = load_workbook(io.BytesIO(mdxlsx.to_xlsx(md)))
    assert wb.sheetnames == ["문서", "2. 테이블 목록", "TB_ORD 주문"]
    ws = wb["TB_ORD 주문"]
    assert [c.value for c in ws[2]] == ["컬럼ID", "타입", "설명"]
    assert ws["C3"].value == "주문번호 | 키"
    assert ws["B4"].value == "=1+1" and ws["B4"].data_type == "s"   # 수식으로 실행되지 않는다
    # 앞의 | 를 빼먹은 표도 시트가 된다
    wb = load_workbook(io.BytesIO(mdxlsx.to_xlsx("### 인덱스\n인덱스명 | 컬럼 |\n|---|---|\n| IDX_1 | ORD_NO |\n\n끝")))
    assert wb.sheetnames == ["문서", "인덱스"] and wb["인덱스"]["A3"].value == "IDX_1"

    r = client.post("/admin/api/export/xlsx", json={"markdown": md, "filename": "주문/정의서"}, headers=ADMIN)
    assert r.status_code == 200 and r.content[:2] == b"PK"
    assert "filename*=UTF-8''" in r.headers["content-disposition"] and "/" not in r.headers["content-disposition"].split("''")[1]
    assert client.post("/admin/api/export/xlsx", json={"markdown": md}, headers=ANALYST).status_code == 403


def test_doc_table_template_can_be_replaced_from_console():
    r = client.post("/admin/api/prompts/doc_table/template", json={"template": "# 회사 테이블 정의서\n## 1. 목록", "note": "t"}, headers=ADMIN)
    assert r.status_code == 200, r.text
