"""RFP 분석: 조각 나누기·쪽 표시, 모델 답(JSON) 읽기, 합치기·번호, 추출 실행, 관리자 API, 설계서 작성 연결."""

from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app import docconv, rfp, store
from app.llm import LLMError, LLMResult, get_llm
from app.main import app
from app.workflow import Engine, get_workflows
from tests.test_core import ctx

client = TestClient(app)
ADMIN = {"Authorization": "Bearer admin-token"}
ANALYST = {"Authorization": "Bearer analyst-token"}

RFP_TEXT = "\n".join(
    f"<!-- p.{p} -->\n## {p}. 요구사항\n" + "\n\n".join(f"SFR-{p}{i:02d} 기능 요구 {p}-{i} " + "내용 " * 60 for i in range(5))
    for p in range(1, 7)) + "\n담당자 연락처 010-9876-5432"


def fake_llm(monkeypatch, seen: list | None = None, fail_all: bool = False):
    """조각에 있는 SFR 번호를 요구사항으로 돌려주는 가짜 모델"""
    import re

    async def chat(msgs, **kw):
        chunk = msgs[1]["content"]
        if seen is not None:
            seen.append(chunk)
        if fail_all:
            raise LLMError("down")
        pages = re.findall(r"<!-- p\.(\d+) -->", chunk)
        items = [{"src_id": m, "cat": "기능", "name": f"요구 {m}", "detail": "상세", "page": pages[0] if pages else ""}
                 for m in dict.fromkeys(re.findall(r"SFR-\d{3}", chunk))]
        items.append({"cat": "보안", "name": "접근 통제", "detail": "모든 조각에 나오는 중복"})
        return LLMResult(text="```json\n" + json.dumps(items, ensure_ascii=False) + "\n```", model="fake")

    monkeypatch.setattr(get_llm(), "chat", chat)


def test_windows_keep_size_and_page_marks():
    ws = rfp.windows(RFP_TEXT, 1500)
    assert len(ws) > 3 and all(len(w) <= 1500 + 40 for w in ws)
    assert all(w.startswith("<!-- p.") for w in ws)                  # 어느 조각이든 출처 쪽을 안다
    assert "".join(ws).count("SFR-") == RFP_TEXT.count("SFR-")        # 빠진 글이 없다


def test_parse_items_and_merge():
    assert rfp.parse_items("요구사항 없음") == []
    items = rfp.parse_items('설명\n[{"src_id":"SFR-001","cat":"기능","name":"로그인","detail":"SSO","page":"p.12"},'
                            '{"cat":"이상한구분","name":"백업"}, {"name":""}]')
    assert [i["cat"] for i in items] == ["기능", "기타"] and items[0]["page"] == "12"
    broken = rfp.parse_items('[{"cat":"보안","name":"암호화"}, {"cat":"기능","name":"검색"')  # 잘린 배열도 객체는 건진다
    assert [i["name"] for i in broken] == ["암호화"]
    merged = rfp.merge(rfp.parse_items(
        '[{"src_id":"SFR-001","cat":"기능","name":"로그인","detail":"짧게"},{"src_id":"sfr-001","cat":"기능","name":"로그인","detail":"더 긴 상세"},'
        '{"cat":"기능","name":"검색"},{"cat":"보안","name":"암호화"},{"cat":"보안","name":"암 호화"}]'))
    assert [(m["id"], m["detail"] or m["name"]) for m in merged] == [("SFR-001", "더 긴 상세"), ("SFR-002", "검색"), ("SER-001", "암호화")]
    assert all(m["accept"] == "수용" for m in merged)


@pytest.mark.asyncio
async def test_extract_merges_windows_masks_pii_and_records(monkeypatch):
    seen: list = []
    fake_llm(monkeypatch, seen)
    monkeypatch.setattr(rfp, "WINDOW", 1500)
    rid = store.add_rfp("테스트 RFP", RFP_TEXT, "U9001")
    await rfp.extract(rid, "U9001")
    r = store.rfp(rid)
    assert r["status"] == "DONE" and "요구사항" in r["progress"]
    ids = [x["id"] for x in r["reqs"]]
    assert ids.count("SER-001") == 1 and len([i for i in ids if i.startswith("SFR-")]) == 30   # 중복은 한 번만
    assert r["reqs"][0]["page"] == "1"
    assert not any("010-9876-5432" in c for c in seen)                 # 모델에는 가린 글만 간다
    assert not rfp.is_running(rid)


@pytest.mark.asyncio
async def test_extract_all_windows_failing_marks_failed(monkeypatch):
    fake_llm(monkeypatch, fail_all=True)
    rid = store.add_rfp("실패 RFP", RFP_TEXT, "U9001")
    await rfp.extract(rid, "U9001")
    r = store.rfp(rid)
    assert r["status"] == "FAILED" and "모델 호출 실패" in r["progress"] and r["reqs"] == []


def test_api_lifecycle_validation_and_excel(monkeypatch):
    fake_llm(monkeypatch)
    r = client.post("/admin/api/rfp", json={"title": "API RFP", "file_name": "a.pdf", "content": RFP_TEXT}, headers=ADMIN)
    assert r.status_code == 200, r.text
    rid = r.json()["id"]
    d = client.get(f"/admin/api/rfp/{rid}", headers=ADMIN).json()   # 테스트 클라이언트는 뒤 작업이 끝난 뒤 돌아온다
    assert d["status"] == "DONE" and d["reqs"] and "content" not in d and d["chars"] == len(RFP_TEXT)
    assert any(x["id"] == rid and x["req_count"] for x in client.get("/admin/api/rfp", headers=ADMIN).json())

    reqs = d["reqs"]
    dup = client.put(f"/admin/api/rfp/{rid}", json={"reqs": reqs + [reqs[0]]}, headers=ADMIN)
    assert dup.status_code == 400 and "겹칩니다" in dup.json()["detail"]
    bad = client.put(f"/admin/api/rfp/{rid}", json={"reqs": [{**reqs[0], "cat": "없음"}]}, headers=ADMIN)
    assert bad.status_code == 400
    edited = [{**reqs[0], "accept": "불수용", "note": "범위 밖"}] + reqs[1:3]
    assert client.put(f"/admin/api/rfp/{rid}", json={"title": "고친 제목", "reqs": edited}, headers=ADMIN).status_code == 200
    d = client.get(f"/admin/api/rfp/{rid}", headers=ADMIN).json()
    assert d["title"] == "고친 제목" and len(d["reqs"]) == 3 and d["reqs"][0]["note"] == "범위 밖"

    x = client.get(f"/admin/api/rfp/{rid}/xlsx", headers=ADMIN)
    assert x.status_code == 200
    wb = load_workbook(io.BytesIO(x.content))
    ws = wb["요구사항 목록"]
    assert [c.value for c in ws[2]][:3] == ["요구사항ID", "구분", "요구사항명"] and ws.max_row == 2 + 3

    assert client.get("/admin/api/rfp", headers=ANALYST).status_code == 403
    assert client.delete(f"/admin/api/rfp/{rid}", headers=ADMIN).status_code == 200
    assert client.get(f"/admin/api/rfp/{rid}", headers=ADMIN).status_code == 404


@pytest.mark.asyncio
async def test_si_doc_passes_requirements_to_every_doc_type(monkeypatch):
    for doc_type in ("table", "function", "screen", "interface"):
        eng = Engine(ctx())
        seen = {}
        orig = eng.llm.chat

        async def spy(msgs, **kw):
            seen["user"] = msgs[1]["content"]
            return await orig(msgs, **kw)

        monkeypatch.setattr(eng.llm, "chat", spy)
        req_md = "| 요구사항ID | 구분 | 요구사항명 | 상세 내용 |\n| --- | --- | --- | --- |\n| SFR-007 | 기능 | 회원 가입 | 본인 인증 |"
        res = await eng.run(get_workflows().get("si_doc"), {"question": "회원 설계", "doc_type": doc_type,
                                                            "materials": "", "template": "", "requirements": req_md})
        assert res.prompt_versions == [f"doc_{doc_type}/v1"], doc_type
        assert "[요구사항]" in seen["user"] and "SFR-007" in seen["user"]


def test_pdf_page_breaks_become_page_marks(monkeypatch):
    class Fake:
        def convert_stream(self, *_a, **_k):
            return type("R", (), {"text_content": "첫 쪽 글\f둘째 쪽 SFR-001\f\f넷째 쪽"})()

    import markitdown
    monkeypatch.setattr(markitdown, "MarkItDown", Fake)
    md = docconv.to_markdown("rfp.pdf", b"%PDF-fake")
    assert "<!-- p.1 -->" in md and "<!-- p.2 -->\n둘째 쪽" in md and "<!-- p.4 -->\n넷째 쪽" in md and "p.3" not in md
