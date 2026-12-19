"""PDF parser: PyMuPDF blocks with page + bbox, pdfplumber table grids, optional OCR / GROBID (doctor-checked)."""
from __future__ import annotations

import re
import shutil
import urllib.request
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import pdfplumber

from ..corpus.model import Block, Document
from ..util import sha256_file

HEAD_RE = re.compile(r"^(?:(?P<num>\d{1,2}(?:\.\d{1,2})?)\.?\s+(?P<t1>[A-Z][^\n]{2,80})|(?P<app>Appendix\s+[A-Z]\b[^\n]{0,60})|(?P<al>[A-Z])\.?\s+(?P<t2>[A-Z][a-z][^\n]{2,80}))$")


def doctor() -> dict:
    """Which optional components are usable on this machine."""
    d = {"pymupdf": True, "pdfplumber": True, "tesseract": bool(shutil.which("tesseract")), "grobid": False}
    try:
        with urllib.request.urlopen("http://localhost:8070/api/isalive", timeout=1.5) as r:
            d["grobid"] = r.status == 200
    except Exception:
        pass
    return d


def _ocr_page(page) -> str:
    try:
        tp = page.get_textpage_ocr(full=True)
        return page.get_text("text", textpage=tp)
    except Exception:
        return ""


def _title_from_fonts(page) -> str:
    """Title = the text set in the largest font on page 1 (consecutive lines of that size)."""
    best, lines = 0.0, []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for sp in ln["spans"]:
                t = sp["text"].strip()
                if len(t) > 2:
                    lines.append((sp["size"], ln["bbox"][1], t))
                    best = max(best, sp["size"])
    parts = [t for sz, y, t in sorted(lines, key=lambda x: x[1]) if abs(sz - best) < 0.6]
    return " ".join(parts)[:200]


def parse_pdf(path: str | Path, paper_id: str, source: dict, use_ocr: bool = True) -> Document:
    path = Path(path)
    pdf = fitz.open(path)
    can_ocr = use_ocr and bool(shutil.which("tesseract"))
    plumber = pdfplumber.open(path)
    blocks: list[Block] = []
    sections: dict[str, str] = {}
    st = {"sec": 0, "sub": 0, "p": 0, "anchor": f"{paper_id}.S0", "title": "", "in_app": False, "app_n": 0}
    counters = {"T": 0, "F": 0, "FN": 0}
    pages_with_text = 0
    title = (pdf.metadata or {}).get("title", "") or ""

    for pno, page in enumerate(pdf, start=1):
        ocr = False
        raw_blocks = page.get_text("blocks")
        text_chars = sum(len(b[4]) for b in raw_blocks if b[6] == 0)
        if text_chars < 20 and can_ocr:
            ocr_txt = _ocr_page(page)
            if len(ocr_txt) >= 20:
                raw_blocks = [(0, 0, page.rect.width, page.rect.height, ocr_txt, 0, 0)]
                ocr, text_chars = True, len(ocr_txt)
        if text_chars >= 20:
            pages_with_text += 1
        # tables
        table_boxes = []
        try:
            tables = plumber.pages[pno - 1].find_tables()
        except Exception:
            tables = []
        for tb in tables:
            grid = tb.extract()
            rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in grid if r and any(c for c in r)]
            if len(rows) < 2 or max(len(r) for r in rows) < 2:
                continue
            counters["T"] += 1
            table_boxes.append(tb.bbox)
            blocks.append(Block(anchor=f"{st['anchor']}.T{counters['T']}", kind="table", text="", page=pno,
                                bbox=[round(x, 1) for x in tb.bbox], section=st["title"], ocr=ocr,
                                table={"label": f"Table {counters['T']}", "caption": "", "rows": rows, "header_rows": 1}))
        for b in raw_blocks:
            if b[6] != 0:
                continue
            x0, y0, x1, y1, txt = b[:5]
            if any(x0 >= t[0] - 2 and x1 <= t[2] + 2 and y0 >= t[1] - 2 and y1 <= t[3] + 2 for t in table_boxes):
                continue
            t = re.sub(r"\s*\n\s*", "\n", txt).strip()
            flat = t.replace("\n", " ")
            if len(flat) < 3:
                continue
            m = HEAD_RE.match(flat) if len(flat) < 90 else None
            if m and not title and pno == 1:
                pass
            if m:
                if m.group("app") or (st["in_app"] and m.group("al")):
                    st["in_app"] = True
                    st["app_n"] += 1
                    letter = (re.search(r"Appendix\s+([A-Z])", flat) or re.match(r"([A-Z])", flat)).group(1)
                    st.update(anchor=f"{paper_id}.APP.{letter}", p=0, title=flat)
                    sections[st["anchor"]] = flat
                    continue
                if m.group("num") and not st["in_app"]:
                    num = m.group("num")
                    if "." in num:
                        a, bb = num.split(".")[:2]
                        st.update(anchor=f"{paper_id}.S{int(a)}.{int(bb)}", p=0, title=flat)
                    else:
                        st.update(anchor=f"{paper_id}.S{int(num)}", p=0, title=flat)
                    sections[st["anchor"]] = flat
                    continue
            cap = re.match(r"^(Table|Figure|Fig\.)\s*(\d+)[.:]\s*(.*)", flat)
            if cap:
                if cap.group(1) == "Table":
                    # attach to nearest table on this page lacking a caption
                    for bl in reversed(blocks):
                        if bl.kind == "table" and bl.page == pno and not bl.table["caption"]:
                            bl.table["caption"] = flat
                            bl.text = flat
                            break
                    else:
                        pass
                else:
                    counters["F"] += 1
                    blocks.append(Block(anchor=f"{paper_id}.F{counters['F']}.cap", kind="caption", text=flat, page=pno,
                                        bbox=[round(v, 1) for v in (x0, y0, x1, y1)], section=st["title"], ocr=ocr))
                continue
            if len(flat) < 40:
                continue
            st["p"] += 1
            blocks.append(Block(anchor=f"{st['anchor']}.p{st['p']}", kind="para", text=t, page=pno,
                                bbox=[round(v, 1) for v in (x0, y0, x1, y1)], section=st["title"], ocr=ocr))
        if pno == 1 and not (pdf.metadata or {}).get("title"):
            title = _title_from_fonts(page) or title
    seen: dict[str, int] = {}
    for b in blocks:
        if b.anchor in seen:
            seen[b.anchor] += 1
            b.anchor += f"d{seen[b.anchor]}"
        else:
            seen[b.anchor] = 0
    doc = Document(paper_id=paper_id, title=title, source=source, raw_sha256=sha256_file(path), raw_path=str(path),
                   blocks=blocks, parser="pymupdf+pdfplumber" + ("+ocr" if can_ocr else ""),
                   pages=len(pdf), pages_with_text=pages_with_text)
    doc.meta["sections"] = sections
    doc.meta["ocr_available"] = can_ocr
    return doc
