"""AI 가 쓴 Markdown 문서 → Excel (.xlsx).

표마다 시트 하나 (시트 이름 = 표 바로 위 제목), 맨 앞 '문서' 시트에는 표가 아닌 글을 줄마다 넣는다.
테이블 정의서처럼 표가 중심인 문서를 바로 회사 양식 엑셀로 옮겨 쓰기 위한 것이다.
"""

from __future__ import annotations

import io
import re

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

_HEAD = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_BAD_SHEET = re.compile(r"[\[\]:*?/\\]")


def _cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    parts = re.split(r"(?<!\\)\|", s)
    return [p.strip().replace("\\|", "|").replace("**", "").replace("<br>", "\n") for p in parts]


def parse(md: str) -> tuple[list[str], list[tuple[str, list[list[str]]]]]:
    """(표가 아닌 줄들, [(표 제목, 행들)]) 로 나눈다. 행의 첫 줄이 머리다."""
    text_lines: list[str] = []
    tables: list[tuple[str, list[list[str]]]] = []
    heading = "표"
    lines = md.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        h = _HEAD.match(ln)
        if h:
            heading = h.group(2).strip()
            text_lines.append(ln)
            i += 1
            continue
        # 표: | 머리 | 다음 줄이 |---| 구분선. 모델이 앞의 | 를 빼먹는 경우도 표로 본다
        if "|" in ln and i + 1 < len(lines) and _SEP.match(lines[i + 1]):
            rows = [_cells(ln)]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_cells(lines[i]))
                i += 1
            tables.append((heading, rows))
            text_lines.append(f"(표: {heading} → 시트)")
            continue
        text_lines.append(ln)
        i += 1
    return text_lines, tables


def _sheet_name(name: str, used: set[str]) -> str:
    base = _BAD_SHEET.sub(" ", name).strip()[:28] or "표"
    cand, n = base, 2
    while cand.lower() in used:
        cand = f"{base[:25]}_{n}"
        n += 1
    used.add(cand.lower())
    return cand


def _append(ws, values: list[str]) -> None:
    """한 줄 추가. '=' 로 시작하는 값은 수식이 아니라 글자로 넣는다 (AI 출력·입력 자료로 수식이 심어지지 않게)."""
    ws.append(values)
    for cell in ws[ws.max_row]:
        if isinstance(cell.value, str) and cell.value.startswith("="):
            cell.data_type = "s"


def to_xlsx(md: str) -> bytes:
    text_lines, tables = parse(md)
    wb = Workbook()
    doc = wb.active
    doc.title = "문서"
    doc.column_dimensions["A"].width = 120
    for ln in text_lines:
        h = _HEAD.match(ln)
        _append(doc, [h.group(2) if h else ln])
        if h:
            doc.cell(doc.max_row, 1).font = Font(bold=True, size=14 if len(h.group(1)) == 1 else 12)

    thin = Side(style="thin", color="BFC5D2")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill("solid", fgColor="E8EBF7")
    used = {"문서"}
    for title, rows in tables:
        ws = wb.create_sheet(_sheet_name(title, used))
        _append(ws, [title])
        ws.cell(1, 1).font = Font(bold=True, size=12)
        width = max(len(r) for r in rows)
        for r in rows:
            _append(ws, r + [""] * (width - len(r)))
        for c in range(1, width + 1):
            cell = ws.cell(2, c)
            cell.font, cell.fill = Font(bold=True), head_fill
            longest = max(len(str(ws.cell(r, c).value or "")) for r in range(2, ws.max_row + 1))
            ws.column_dimensions[get_column_letter(c)].width = min(60, max(8, longest * 1.6 + 2))
            for r in range(2, ws.max_row + 1):
                ws.cell(r, c).border = border
                ws.cell(r, c).alignment = Alignment(vertical="top", wrap_text=True)
        ws.freeze_panes = "A3"
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
