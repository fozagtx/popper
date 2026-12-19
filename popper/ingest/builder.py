"""Corpus builder: fetch -> hash -> parse -> anchors -> pack -> manifest. Also the G1 parse-integrity numbers."""
from __future__ import annotations

import os
from pathlib import Path

from ..corpus.model import Corpus
from ..corpus.packer import pack
from .latex_parser import parse_latex_dir
from .pdf_parser import parse_pdf
from .sources import SourceRecord, fetch


def ingest_record(corpus: Corpus, rec: SourceRecord, paper_id: str | None = None, planted: bool = False):
    pid = paper_id or corpus.next_paper_id()
    src = {"type": rec.type, "id": rec.id, "url": rec.url, "kind": rec.kind}
    if rec.kind == "latex":
        doc = parse_latex_dir(Path(rec.extract_dir), pid, src, rec.raw_path)
    else:
        doc = parse_pdf(rec.raw_path, pid, src)
    doc.planted = planted
    doc.raw_path = os.path.relpath(os.path.abspath(rec.raw_path), os.path.abspath(corpus.root))
    doc.meta["source_sha256"] = rec.sha256
    corpus.add_doc(doc)
    corpus.save_doc(doc)
    return doc


def build_corpus(root: str | Path, specs: list[str], reuse_raw: str | Path | None = None) -> Corpus:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(root)
    raw = Path(reuse_raw) if reuse_raw else root / "raw"
    for spec in specs:
        rec = fetch(spec, raw)
        ingest_record(corpus, rec)
    pack(corpus, root)
    return corpus


def parse_integrity(corpus: Corpus) -> dict:
    """G1 numbers: every doc hashed; >=95% of pages with text (PDF) / blocks (LaTeX); tables have cell grids."""
    rows, ok = [], True
    for pid, d in corpus.docs.items():
        hashed = bool(d.raw_sha256) and len(d.raw_sha256) == 64
        if d.pages:
            frac = (d.pages_with_text or 0) / d.pages
        else:
            frac = 1.0 if any(b.kind in ("para", "abstract") for b in d.blocks) else 0.0
        tables_ok = all(b.table and b.table.get("rows") and all(len(r) == len(b.table["rows"][0]) for r in b.table["rows"])
                        for b in d.blocks if b.kind == "table")
        good = hashed and frac >= 0.95 and tables_ok
        ok &= good
        rows.append({"paper_id": pid, "hashed": hashed, "text_fraction": round(frac, 3), "tables_have_cells": tables_ok, "pass": good})
    return {"pass": ok, "papers": rows}
