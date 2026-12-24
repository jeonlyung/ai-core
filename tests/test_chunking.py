"""검색 조각 나누기: 제목 단계, 긴 구역 다시 자르기, 파일 형식별 제목 보정."""

from __future__ import annotations

import io

from app import docconv
from app.rag import CHUNK_MAX, parse_document


def sections(md: str) -> list[str]:
    return [c.section for c in parse_document(md, doc_id="T", title="t")]


def test_every_heading_level_splits_and_keeps_path():
    md = "# 회원관리\n개요\n## 화면 설계\n목록\n### 목록 화면\n검색조건\n## 기능 설계\n조회\n"
    assert sections(md) == ["회원관리", "회원관리 > 화면 설계", "회원관리 > 화면 설계 > 목록 화면", "회원관리 > 기능 설계"]
    assert sections("앞글\n## 가\n본문\n") == ["서두", "가"]


def test_long_section_is_resplit_and_table_header_repeats():
    rows = "\n".join(f"| SCR-{i:03d} | 화면 {i} | 회원 정보를 조회하고 수정하는 화면입니다 |" for i in range(80))
    cs = parse_document("## 화면목록\n| 화면ID | 화면명 | 설명 |\n| --- | --- | --- |\n" + rows, doc_id="T", title="t")
    assert len(cs) > 1 and all(len(c.text) <= CHUNK_MAX for c in cs)
    assert all(c.text.startswith("| 화면ID") for c in cs)          # 조각마다 표 머리가 있다
    assert cs[0].section == f"화면목록 (1/{len(cs)})"
    joined = "\n".join(c.text for c in cs)
    assert all(f"SCR-{i:03d}" in joined for i in range(80))       # 빠진 행이 없다

    cs = parse_document("가나다라마바사 아자차카타파하. " * 400, doc_id="T", title="t")  # 제목·줄바꿈 없는 PDF 글
    assert len(cs) > 1 and all(len(c.text) <= CHUNK_MAX for c in cs)


def test_short_section_stays_one_chunk():
    assert len(parse_document("## 가\n" + "짧은 글 " * 50, doc_id="T", title="t")) == 1


def test_pdf_and_plain_word_get_headings_from_title_like_lines():
    text = "1. 개요\n본 지침은 기준을 정한다.\n제1조(목적) 이 규정은 보호를 목적으로 한다.\n**2. 데이터 설계**\n1. 회원은 로그인한다.\n"
    md = docconv._infer_headings(text)
    assert sections(md) == ["1. 개요", "제1조(목적)", "2. 데이터 설계"]
    assert "이 규정은 보호를 목적으로 한다." in md and "1. 회원은 로그인한다." in md  # 문장 줄은 제목이 아니다


def test_pptx_each_slide_is_a_chunk_even_without_title():
    from pptx import Presentation

    p = Presentation()
    s = p.slides.add_slide(p.slide_layouts[1]); s.shapes.title.text = "화면 설계"; s.placeholders[1].text = "목록"
    s = p.slides.add_slide(p.slide_layouts[6]); s.shapes.add_textbox(0, 0, 100, 100).text_frame.text = "제목 없음"
    s = p.slides.add_slide(p.slide_layouts[1]); s.shapes.title.text = "기능 설계"; s.placeholders[1].text = "조회"
    b = io.BytesIO(); p.save(b)
    md = docconv.to_markdown("a.pptx", b.getvalue())
    assert "Slide number" not in md
    assert sections(md) == ["화면 설계", "슬라이드 2", "기능 설계"]
