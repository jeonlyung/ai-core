"""올린 파일 → Markdown 변환 (지식베이스 문서·양식·학습 데이터 공통).

Word·PDF·Excel·PowerPoint 는 markitdown 으로, Markdown·텍스트는 그대로 읽는다.
HWP 는 변환기가 없어 한글에서 Word/PDF 로 저장해 올리도록 안내한다.
관리자만 부르는 기능이지만 파일은 밖에서 온 것이라 크기와 형식을 먼저 막는다.
"""

from __future__ import annotations

import io
import re
from pathlib import PurePath

MAX_BYTES = 20 * 1024 * 1024
TEXT_EXT = {".md", ".markdown", ".txt"}
OFFICE_EXT = {".docx", ".pdf", ".xlsx", ".pptx"}
SUPPORTED = sorted(TEXT_EXT | OFFICE_EXT)


class DocConvError(ValueError):
    pass


def to_markdown(filename: str, data: bytes) -> str:
    ext = PurePath(filename or "").suffix.lower()
    if len(data) > MAX_BYTES:
        raise DocConvError(f"파일이 너무 큽니다 ({len(data) // 1024 // 1024}MB). {MAX_BYTES // 1024 // 1024}MB 까지 올릴 수 있습니다")
    if ext in (".hwp", ".hwpx"):
        raise DocConvError("HWP 는 바로 변환할 수 없습니다. 한글에서 Word(.docx) 나 PDF 로 저장한 뒤 올려 주세요")
    if ext in (".doc", ".xls", ".ppt"):
        raise DocConvError(f"예전 형식({ext})은 변환할 수 없습니다. 새 형식(.docx/.xlsx/.pptx)으로 저장한 뒤 올려 주세요")
    if ext in TEXT_EXT:
        for enc in ("utf-8-sig", "cp949"):  # 윈도에서 만든 메모장 파일은 cp949 가 많다
            try:
                return _tidy(data.decode(enc))
            except UnicodeDecodeError:
                continue
        raise DocConvError("글자 인코딩을 알 수 없습니다. UTF-8 로 저장해 주세요")
    if ext not in OFFICE_EXT:
        raise DocConvError(f"지원하지 않는 형식입니다 ({ext or '확장자 없음'}). 가능: {', '.join(SUPPORTED)}")
    try:
        from markitdown import MarkItDown
    except ImportError as e:  # 이미지에 변환기가 빠졌을 때
        raise DocConvError("서버에 문서 변환기(markitdown)가 설치되어 있지 않습니다") from e
    try:
        text = MarkItDown().convert_stream(io.BytesIO(data), file_extension=ext).text_content
    except Exception as e:  # noqa: BLE001 - 깨진 파일·암호 걸린 파일 등
        raise DocConvError(f"파일을 읽지 못했습니다 ({type(e).__name__}). 파일이 열리는지, 암호가 걸려 있지 않은지 확인해 주세요") from e
    text = text or ""
    if ext == ".pdf" and "\f" in text:
        # 쪽 나눔(\f)을 쪽 표시로 남긴다. RFP 요구사항의 출처 쪽을 적을 때 쓴다
        pages = text.split("\f")
        text = "\n".join(f"<!-- p.{i} -->\n{pg}" for i, pg in enumerate(pages, 1) if pg.strip())
    # 변환기가 표 안 밑줄을 \_ 로 바꾼다 (TB\_MKT\_ITEM). 모델·검색에는 잡음이라 되돌린다
    text = _tidy(text.replace("\\_", "_"))
    if not text.strip():
        raise DocConvError("변환 결과가 비어 있습니다. 스캔한 이미지 PDF 는 글자를 읽을 수 없습니다")
    # 검색 조각은 제목(#) 단위로 잘린다. 형식마다 제목이 빠지는 경우를 메워 준다
    if ext == ".pptx":
        text = _pptx_slides(text)
    elif ext in (".docx", ".pdf") and not _HEADING.search(text):
        text = _infer_headings(text)
    return text


_HEADING = re.compile(r"^#{1,6} ", re.M)
_SLIDE = re.compile(r"^<!-- Slide number: (\d+) -->$")


def _pptx_slides(text: str) -> str:
    """슬라이드 번호 주석을 지우고, 제목 없는 슬라이드에는 '# 슬라이드 N' 을 넣는다 (슬라이드 제목과 같은 단계) (슬라이드 = 조각)."""
    out: list[str] = []
    pending: str | None = None
    for ln in text.split("\n"):
        m = _SLIDE.match(ln.strip())
        if m:
            pending = m.group(1)
            continue
        if pending and ln.strip():
            if not _HEADING.match(ln):
                out.append(f"# 슬라이드 {pending}")
            pending = None
        out.append(ln)
    return _tidy("\n".join(out))


# 제목 스타일 없이 만든 Word·PDF 에서 제목처럼 생긴 짧은 줄 (문장으로 끝나지 않는 것만)
_LIKE_TITLE = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVX]{1,5}\.|[가-하]\.|제\s*\d+\s*[장절])\s+\S.{0,48}$")
_ARTICLE = re.compile(r"^(제\s*\d+\s*조(?:의\s*\d+)?\s*\([^)]{1,30}\))\s*(.*)$")  # 제1조(목적) 본문...
_BOLD_LINE = re.compile(r"^\*\*([^*]{1,60})\*\*$")


def _infer_headings(text: str) -> str:
    """제목 정보가 없는 문서에서 '1. 개요', '제1조(목적)', 굵은 글씨 한 줄을 ## 제목으로 올린다.
    shortcut: 모양으로만 판단해 번호 붙은 짧은 목록 줄도 제목이 될 수 있다. 저장 전에 변환 결과를 사람이 고친다."""
    out: list[str] = []
    for ln in text.split("\n"):
        t = ln.strip()
        m = _ARTICLE.match(t)
        if m:
            out.append(f"## {m.group(1)}")
            if m.group(2):
                out.append(m.group(2))
            continue
        b = _BOLD_LINE.match(t)
        if b:
            out.append(f"## {b.group(1).strip()}")
        elif _LIKE_TITLE.match(t) and "|" not in t and not re.search(r"(다|[.。!?:;,])$", t):
            out.append(f"## {t}")
        else:
            out.append(ln)
    return "\n".join(out)


def _tidy(text: str) -> str:
    """줄 끝 공백과 3줄 이상 빈 줄 정리."""
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").split("\n")]
    out: list[str] = []
    for ln in lines:
        if ln == "" and len(out) >= 2 and out[-1] == "" and out[-2] == "":
            continue
        out.append(ln)
    return "\n".join(out).strip() + "\n"
