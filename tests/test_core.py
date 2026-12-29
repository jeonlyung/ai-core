from __future__ import annotations

import pytest

from app import tools
from app.prompts import PromptRegistry
from app.rag import MockRag
from app.security import _user_table, deidentify, mask_output
from app.workflow import Engine, check_when, get_workflows, resolve


def user(token: str):
    return _user_table()[token]


def ctx(token="analyst-token"):
    u = user(token)
    return tools.ToolContext(user=u, kbs=u.kbs)


# --- 개인정보 두 겹 --------------------------------------------------------


def test_deidentify_then_mask():
    text = "주민번호 780101-1234567, 연락처 010-1234-5678 로 안내함"
    de = deidentify(text)
    assert "780101-1234567" not in de.text  # 모델에 원문이 가지 않는다
    assert set(de.kinds) == {"RRN", "PHONE"}
    out, kinds = mask_output(de.text)
    assert "******-*******" in out and "010-****-****" in out
    assert set(kinds) == {"RRN", "PHONE"}


def test_mask_output_catches_newly_leaked_pii():
    """모델이 새로 뱉은 개인정보도 출력 단계에서 걸러야 한다."""
    out, kinds = mask_output("확인된 계좌는 110-123-456789 입니다")
    assert "110-123-456789" not in out and "ACCOUNT" in kinds


# --- 권한 -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_restricted_kb_is_invisible_to_normal_role():
    rag = MockRag()
    q = "모의 침투 점검 주기"
    assert all(c.doc_id != "SEC-001" for c in await rag.search(q, user("analyst-token").kbs, 6))
    assert any(c.doc_id == "SEC-001" for c in await rag.search(q, user("admin-token").kbs, 6))


@pytest.mark.asyncio
async def test_tool_permission_is_enforced_in_call_tool():
    r = await tools.call_tool(ctx("viewer-token"), "http_call", {"url": "http://localhost/x"})
    assert not r.ok and "권한" in r.error


@pytest.mark.asyncio
async def test_post_filter_drops_out_of_scope_chunks():
    """제품이 권한 밖 조각을 섞어 보내도 게이트웨이에서 떨어져야 한다."""
    r = await tools.call_tool(ctx("viewer-token"), "search_documents", {"query": "휴가"})
    assert r.ok
    assert all(h["kb"] == "kb_public" for h in r.data["hits"])


# --- 도구 -----------------------------------------------------------------


def test_url_allowlist_compares_host_not_prefix():
    from app.security import url_allowed

    allow = ["http://localhost", "https://api.example.com/v1", "http://10.0.0.5:8080"]
    ok = ["http://localhost/x", "http://localhost:9/predict", "HTTP://LOCALHOST./a", "https://api.example.com/v1",
          "https://api.example.com/v1/items?q=1", "http://10.0.0.5:8080/p"]
    bad = ["http://localhost.evil.com/x", "http://localhost@evil.com/x", "https://api.example.com/v10",
           "https://api.example.com/", "http://api.example.com/v1/x", "http://10.0.0.5:9090/p", "file:///etc/passwd",
           "http://localhost:abc/", "https://api.example.com/v1/../admin", "https://api.example.com/v1/%2e%2e/admin", ""]
    assert all(url_allowed(u, allow) for u in ok)
    assert not any(url_allowed(u, allow) for u in bad)


@pytest.mark.asyncio
async def test_http_call_blocks_lookalike_host():
    r = await tools.call_tool(ctx("admin-token"), "http_call", {"url": "http://localhost.evil.example.net/x"})
    assert not r.ok and "허용되지 않은 주소" in r.error


@pytest.mark.asyncio
async def test_http_call_blocks_non_allowlisted_host():
    r = await tools.call_tool(ctx("admin-token"), "http_call", {"url": "https://evil.example.net/x"})
    assert not r.ok and "허용되지 않은" in r.error


@pytest.mark.asyncio
async def test_calculator_rejects_code_execution():
    ok = await tools.call_tool(ctx(), "calculator", {"expression": "(1200000*3)/12"})
    assert ok.data["value"] == 300000
    bad = await tools.call_tool(ctx(), "calculator", {"expression": "__import__('os').system('ls')"})
    assert not bad.ok


@pytest.mark.asyncio
async def test_unknown_tool_is_reported_not_raised():
    r = await tools.call_tool(ctx(), "nope", {})
    assert not r.ok and "없는 도구" in r.error


# --- 표현식 / 조건 ---------------------------------------------------------


def test_resolve_keeps_type_for_whole_expression():
    scope = {"search": {"count": 3, "hits": [{"doc_id": "A"}]}}
    assert resolve("${search.count}", scope) == 3
    assert resolve("총 ${search.count}건", scope) == "총 3건"
    assert resolve("${search.hits.0.doc_id}", scope) == "A"
    assert resolve("${nope.x}", scope) is None


def test_check_when():
    scope = {"route": {"label": "qa"}, "search": {"count": 0}}
    assert check_when("${route.label} != chitchat", scope)
    assert not check_when("${route.label} == chitchat", scope)
    assert check_when("${search.count} < 1", scope)
    assert check_when(None, scope)


# --- 프롬프트 버전 ---------------------------------------------------------


def test_prompt_versions_and_rendering():
    reg = PromptRegistry()
    p, msgs = reg.render("answer", "v1", question="질문입니다", documents="문서")
    assert p.version == "v1"
    assert "질문입니다" in msgs[1]["content"]
    assert "{{" not in msgs[1]["content"]  # 미치환 변수가 남지 않는다
    assert reg.get("answer").version == "v2"  # active


# --- 워크플로우 -------------------------------------------------------------


@pytest.mark.asyncio
async def test_rag_qa_runs_all_steps_and_cites():
    wf = get_workflows().get("rag_qa")
    res = await Engine(ctx()).run(wf, {"question": "비밀번호 규칙이 어떻게 되나요"})
    assert [s.id for s in res.steps] == ["route", "search", "answer"]
    assert all(s.status == "ok" for s in res.steps)
    assert any(c.doc_id == "POL-001" for c in res.citations)
    assert res.answer


@pytest.mark.asyncio
async def test_when_condition_skips_search_for_chitchat():
    wf = get_workflows().get("rag_qa")
    res = await Engine(ctx()).run(wf, {"question": "안녕 반가워"})
    by_id = {s.id: s for s in res.steps}
    assert by_id["route"].status == "ok"
    assert by_id["search"].status == "skipped"


@pytest.mark.asyncio
async def test_parallel_step_runs_children():
    wf = get_workflows().get("doc_report")
    res = await Engine(ctx()).run(wf, {"question": "정보보안 지침 검토"})
    assert "search" in res.outputs and "today" in res.outputs
    assert res.outputs["today"]["ok"]


@pytest.mark.asyncio
async def test_design_doc_limits_search_kb_and_raises_max_tokens(monkeypatch):
    """설계서: 검색은 kb_design 만, 긴 글이라 단계의 max_tokens 가 모델 호출까지 전달된다."""
    eng = Engine(ctx())
    seen = {}
    orig = eng.llm.chat

    async def spy(msgs, **kw):
        seen.update(kw)
        return await orig(msgs, **kw)

    monkeypatch.setattr(eng.llm, "chat", spy)
    res = await eng.run(get_workflows().get("design_doc"), {"question": "회원 가입 화면과 회원 테이블이 필요하다"})
    assert seen["max_tokens"] == 6000
    assert all(c.kb == "kb_design" for c in res.citations)
    assert res.outputs["search"]["hits"] is not None and res.answer


@pytest.mark.asyncio
async def test_step_kbs_never_widens_user_scope():
    """단계의 kbs 는 좁히기만 한다: 권한 없는 사용자가 kb_design 을 지정해도 검색되지 않는다."""
    wf = get_workflows().get("design_doc")
    res = await Engine(ctx("viewer-token")).run(wf, {"question": "화면 설계"})
    assert res.outputs["search"]["count"] == 0


@pytest.mark.asyncio
async def test_agent_workflow_records_tool_calls():
    wf = get_workflows().get("agent_qa")
    res = await Engine(ctx()).run(wf, {"question": "보안 사고 신고 기한"})
    assert res.outputs["act"]["calls"][0]["tool"] == "search_documents"
    assert res.citations


# --- 토큰은 환경변수(value.env)에서 -----------------------------------------


def test_account_without_token_env_cannot_login(monkeypatch):
    from app import security
    monkeypatch.delenv("AICORE_TOKEN_MEMBER")
    security._all_users.cache_clear()
    security._user_table.cache_clear()
    try:
        table = security._user_table()
        assert "member-token" not in table
        assert all(t for t in table)                      # 빈 토큰은 표에 없다
        assert "U2001" in security.users_by_id()           # 계정 정보는 남아 있다 (eval 용)
        with pytest.raises(security.AuthError):
            security.authenticate("Bearer ")
    finally:
        monkeypatch.undo()
        security._all_users.cache_clear()
        security._user_table.cache_clear()


@pytest.mark.asyncio
async def test_long_output_is_received_by_streaming(monkeypatch):
    """출력 한도가 기본값보다 크면 스트리밍으로 받아 모은다 (프록시 100초 끊김 방지). 짧은 호출은 그대로."""
    from app.config import settings
    from app.llm import LLMClient

    calls = []

    async def fake_stream(self, messages, model, temperature, max_tokens=None, usage=None):
        calls.append(max_tokens)
        if usage is not None:
            usage.update(prompt_tokens=11, completion_tokens=3, model="m")
        for p in ["설계", "서 ", "초안"]:
            yield p

    monkeypatch.setattr(LLMClient, "_post_stream", fake_stream)
    res = await LLMClient()._post([{"role": "user", "content": "x"}], "m", 0.2, settings.llm_max_tokens + 1)
    assert res.text == "설계서 초안" and res.completion_tokens == 3 and calls
