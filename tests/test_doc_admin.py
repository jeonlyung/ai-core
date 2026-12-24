"""관리자 콘솔: 파일 변환 · 지식베이스 문서(DB) · 양식 교체 · 문서 학습 데이터."""

from __future__ import annotations

import base64
import io
import json

from fastapi.testclient import TestClient

from app import docconv
from app.main import app
from app.prompts import get_prompts
from app.rag import get_rag

client = TestClient(app)
ADMIN = {"Authorization": "Bearer admin-token"}
ANALYST = {"Authorization": "Bearer analyst-token"}


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# --- 파일 변환 ---------------------------------------------------------------


def test_convert_text_and_excel():
    r = client.post("/admin/api/convert", json={"filename": "a.md", "content_b64": b64("## 화면\n내용\n".encode())},
                    headers=ADMIN)
    assert r.status_code == 200 and "## 화면" in r.json()["markdown"]

    from openpyxl import Workbook  # markitdown[xlsx] 가 함께 설치한다
    wb = Workbook()
    wb.active.append(["테이블명", "설명"])
    wb.active.append(["TB_MKT_ITEM", "판매글"])
    buf = io.BytesIO()
    wb.save(buf)
    r = client.post("/admin/api/convert", json={"filename": "테이블정의서.xlsx", "content_b64": b64(buf.getvalue())},
                    headers=ADMIN)
    assert r.status_code == 200, r.text
    assert "TB_MKT_ITEM" in r.json()["markdown"]


def test_convert_rejects_hwp_and_unknown_and_non_admin():
    for name in ("설계서.hwp", "a.exe"):
        r = client.post("/admin/api/convert", json={"filename": name, "content_b64": b64(b"x")}, headers=ADMIN)
        assert r.status_code == 400
    assert "Word" in client.post("/admin/api/convert", json={"filename": "a.hwp", "content_b64": b64(b"x")},
                                 headers=ADMIN).json()["detail"]
    assert client.post("/admin/api/convert", json={"filename": "a.md", "content_b64": b64(b"x")},
                       headers=ANALYST).status_code == 403


def test_text_decoding_falls_back_to_cp949():
    assert "설계" in docconv.to_markdown("메모.txt", "설계 표준".encode("cp949"))


# --- 지식베이스 문서 ------------------------------------------------------------


def test_kb_doc_upload_is_searchable_right_away_and_kb_scoped():
    body = {"kb": "kb_design", "title": "과거 설계서", "file_name": "old.docx",
            "content": "## 데이터 설계\n산책메이트 매칭 테이블은 TB_WALK_MATCH 로 둔다\n"}
    r = client.put("/admin/api/kb/docs/DSN-T01", json=body, headers=ADMIN)
    assert r.status_code == 200 and r.json()["sections"] == 1
    try:
        # 재빌드 없이 바로 검색된다
        hits = [c for c in get_rag().chunks if c.doc_id == "DSN-T01"]
        assert hits and hits[0].kb == "kb_design" and hits[0].section == "데이터 설계"
        # 설계서 워크플로우가 이 문서를 찾는다 (analyst 는 kb_design 권한이 있다)
        res = client.post("/v1/workflows/design_doc/run", json={"inputs": {"question": "산책메이트 매칭 테이블"}},
                          headers=ANALYST).json()
        assert any(c["doc_id"] == "DSN-T01" for c in res["citations"])
        # 목록·상세
        assert any(d["doc_id"] == "DSN-T01" for d in client.get("/admin/api/kb/docs", headers=ADMIN).json()["docs"])
        assert "TB_WALK_MATCH" in client.get("/admin/api/kb/docs/DSN-T01", headers=ADMIN).json()["content"]
    finally:
        assert client.delete("/admin/api/kb/docs/DSN-T01", headers=ADMIN).status_code == 200
    assert not [c for c in get_rag().chunks if c.doc_id == "DSN-T01"]
    assert client.get("/admin/api/kb/docs/DSN-T01", headers=ADMIN).status_code == 404


def test_kb_doc_front_matter_cannot_change_kb():
    """본문에 머리말을 넣어도 권한 구분(KB)은 화면에서 고른 값이 기준이다."""
    content = "---\ndoc_id: X\nkb: kb_public\n---\n## 본문\n비밀\n"
    client.put("/admin/api/kb/docs/DSN-T02", json={"kb": "kb_design", "title": "t", "content": content}, headers=ADMIN)
    try:
        hits = [c for c in get_rag().chunks if c.doc_id == "DSN-T02"]
        assert hits and all(c.kb == "kb_design" for c in hits)
    finally:
        client.delete("/admin/api/kb/docs/DSN-T02", headers=ADMIN)


def test_kb_doc_rejects_file_doc_id_and_bad_names():
    # 테스트의 파일 문서(샘플)에 있는 ID 는 쓸 수 없다
    file_id = client.get("/admin/api/kb/docs", headers=ADMIN).json()["file_docs"][0]
    ok = {"kb": "kb_design", "title": "t", "content": "x"}
    assert client.put(f"/admin/api/kb/docs/{file_id}", json=ok, headers=ADMIN).status_code == 409
    assert client.put("/admin/api/kb/docs/a%20b", json=ok, headers=ADMIN).status_code == 422
    assert client.put("/admin/api/kb/docs/DSN-T03", json={**ok, "kb": "공개"}, headers=ADMIN).status_code == 422
    # 형식은 맞지만 users.yaml 에 없는 지식베이스: 아무도 검색 못 하니 막는다
    assert client.put("/admin/api/kb/docs/DSN-T03", json={**ok, "kb": "kb_nobody"}, headers=ADMIN).status_code == 400


def test_kb_catalog_lists_registered_kbs_with_desc_roles_and_counts():
    client.put("/admin/api/kb/docs/DSN-T10", json={"kb": "kb_design", "title": "t", "content": "## 화면\n목록\n"}, headers=ADMIN)
    cat = {c["kb"]: c for c in client.get("/admin/api/kb/catalog", headers=ADMIN).json()}
    assert {"kb_public", "kb_restricted", "kb_dangdang", "kb_design"} <= set(cat)
    assert cat["kb_design"]["desc"] and cat["kb_design"]["uploaded"] >= 1 and cat["kb_design"]["chunks"] >= 1
    assert "analyst" in cat["kb_design"]["roles"] and "admin" in cat["kb_design"]["roles"]
    assert "viewer" not in cat["kb_restricted"]["roles"]
    assert client.get("/admin/api/kb/catalog", headers=ANALYST).status_code == 403
    client.delete("/admin/api/kb/docs/DSN-T10", headers=ADMIN)


# --- 양식 교체 ----------------------------------------------------------------


def test_template_replaces_only_form_section():
    before = get_prompts().get("design_doc")
    r = client.post("/admin/api/prompts/design_doc/template",
                    json={"template": "# 회사 양식\n## 가. 개요\n## 나. 상세", "note": "테스트"}, headers=ADMIN)
    assert r.status_code == 200, r.text
    v = r.json()["version"]
    p = get_prompts().get("design_doc", v)
    assert "## 가. 개요" in p.system and "## 9. 확인 필요 사항" not in p.system   # 양식만 바뀌고
    assert "[작성 규칙]" in p.system and p.user.strip() == before.user.strip()                    # 나머지는 그대로
    assert get_prompts().active("design_doc") == before.version                    # activate 안 했으니 그대로
    # [양식] 구역이 없는 프롬프트는 거절
    assert client.post("/admin/api/prompts/answer/template", json={"template": "x"}, headers=ADMIN).status_code == 400


# --- 문서 학습 데이터 -----------------------------------------------------------


def test_train_pair_lifecycle_and_export_only_approved():
    add = {"title": "회원관리", "src": "REQ-001 회원 가입. 연락처 010-1234-5678", "tgt": "# 설계서\n## 1. 개요\n..."}
    pid = client.post("/admin/api/train/pairs", json=add, headers=ADMIN).json()["id"]
    pid2 = client.post("/admin/api/train/pairs", json={**add, "title": "평가용", "split": "EVAL"}, headers=ADMIN).json()["id"]
    try:
        d = client.get(f"/admin/api/train/pairs/{pid}", headers=ADMIN).json()
        assert d["status"] == "DRAFT" and "PHONE" in d["pii"]["src"]   # 개인정보 의심 표시
        lst = client.get("/admin/api/train/pairs?task=design_doc", headers=ADMIN).json()
        assert "src" not in lst["items"][0]                              # 목록에는 본문이 없다
        # 검토 전에는 내보내지 않는다
        assert client.get("/admin/api/train/export.jsonl", headers=ADMIN).text == ""
        assert client.put(f"/admin/api/train/pairs/{pid}", json={"status": "APPROVED", "tgt": "# 고친 설계서"},
                          headers=ADMIN).json()["ok"]
        client.put(f"/admin/api/train/pairs/{pid2}", json={"status": "APPROVED"}, headers=ADMIN)
        lines = client.get("/admin/api/train/export.jsonl?split=TRAIN", headers=ADMIN).text.strip().splitlines()
        assert len(lines) == 1
        row = json.loads(lines[0])
        roles = [m["role"] for m in row["messages"]]
        assert roles == ["system", "user", "assistant"]                 # 서비스와 같은 프롬프트로 감싼다
        assert "[양식]" in row["messages"][0]["content"]
        assert "REQ-001" in row["messages"][1]["content"] and row["messages"][2]["content"] == "# 고친 설계서"
        assert len(client.get("/admin/api/train/export.jsonl?split=EVAL", headers=ADMIN).text.strip().splitlines()) == 1
    finally:
        for p in (pid, pid2):
            assert client.delete(f"/admin/api/train/pairs/{p}", headers=ADMIN).status_code == 200
    assert client.get(f"/admin/api/train/pairs/{pid}", headers=ADMIN).status_code == 404
    assert client.put(f"/admin/api/train/pairs/{pid}", json={"status": "DRAFT"}, headers=ADMIN).status_code == 404


def test_admin_star_covers_kb_design():
    """관리자(*)는 all_kbs 로 풀린다. 설계 문서 KB 가 빠지면 관리자 콘솔의 'AI 초안 만들기'가 참고 문서 없이 돈다."""
    client.put("/admin/api/kb/docs/DSN-T09", json={"kb": "kb_design", "title": "t", "content": "## 화면\n공지사항 목록 화면 표준\n"},
               headers=ADMIN)
    try:
        res = client.post("/v1/workflows/design_doc/run", json={"inputs": {"question": "공지사항 목록 화면"}},
                          headers=ADMIN).json()
        assert any(c["doc_id"] == "DSN-T09" for c in res["citations"])
    finally:
        client.delete("/admin/api/kb/docs/DSN-T09", headers=ADMIN)
