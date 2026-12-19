"""Corpus data model: documents, blocks, anchors, resolution."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

CELL_RE = re.compile(r"^(?P<table>.+\.T\d+)\.r(?P<r>\d+)\.c(?P<c>\d+)$")
ANCHOR_RE = re.compile(r"^P\d{3}(\.[A-Za-z0-9]+)+$")
PAPER_RE = re.compile(r"^(P\d{3})(?:\.|$)")


def paper_of(anchor: str) -> str | None:
    m = PAPER_RE.match(anchor)
    return m.group(1) if m else None


@dataclass
class Block:
    anchor: str
    kind: str  # para heading abstract caption footnote table erratum bib ack
    text: str = ""
    page: int | None = None
    bbox: list[float] | None = None
    section: str = ""
    ocr: bool = False
    table: dict | None = None  # {label, caption, rows, header_rows}

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class Document:
    paper_id: str
    title: str
    source: dict  # {type, id, url}
    raw_sha256: str
    raw_path: str
    blocks: list[Block] = field(default_factory=list)
    cites: list[dict] = field(default_factory=list)  # [{key,title}]
    parser: str = ""
    pages: int | None = None
    pages_with_text: int | None = None
    year: int | None = None
    planted: bool = False
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = asdict(self)
        return d

    @staticmethod
    def from_json(d: dict) -> "Document":
        blocks = [Block(**b) for b in d.pop("blocks")]
        return Document(blocks=blocks, **d)


@dataclass
class Resolved:
    anchor: str
    paper_id: str
    block: Block
    kind: str  # block kind, or 'table_cell'
    text: str
    page: int | None
    cell: tuple[int, int] | None = None
    header_path: list[str] = field(default_factory=list)
    caption: str = ""
    row_label: str = ""


class Corpus:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.docs: dict[str, Document] = {}
        self.index: dict[str, tuple[str, Block]] = {}
        self.manifest: dict = {}

    @classmethod
    def load(cls, root: str | Path) -> "Corpus":
        c = cls(root)
        mp = c.root / "manifest.json"
        if mp.exists():
            c.manifest = json.loads(mp.read_text())
        for p in sorted((c.root / "docs").glob("P*.json")):
            c.add_doc(Document.from_json(json.loads(p.read_text())))
        return c

    def add_doc(self, doc: Document) -> None:
        self.docs[doc.paper_id] = doc
        for b in doc.blocks:
            if b.anchor in self.index:
                raise ValueError(f"duplicate anchor {b.anchor}")
            self.index[b.anchor] = (doc.paper_id, b)

    def save_doc(self, doc: Document) -> None:
        d = self.root / "docs"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{doc.paper_id}.json").write_text(json.dumps(doc.to_json(), indent=1, ensure_ascii=False))

    def next_paper_id(self) -> str:
        n = max([int(p[1:]) for p in self.docs] + [0]) + 1
        return f"P{n:03d}"

    # ---- resolution ----
    def resolve(self, anchor: str) -> Resolved | None:
        hit = self.index.get(anchor)
        if hit:
            pid, b = hit
            return Resolved(anchor, pid, b, b.kind, b.text, b.page,
                            caption=(b.table or {}).get("caption", "") if b.kind == "table" else "")
        m = CELL_RE.match(anchor)
        if not m:
            return None
        th = self.index.get(m.group("table"))
        if not th or th[1].kind != "table" or not th[1].table:
            return None
        pid, b = th
        r, c = int(m.group("r")), int(m.group("c"))
        rows = b.table["rows"]
        if r >= len(rows) or c >= len(rows[r]):
            return None
        hdr_n = b.table.get("header_rows", 1)
        header_path = [rows[i][c] for i in range(min(hdr_n, len(rows))) if c < len(rows[i]) and rows[i][c]]
        return Resolved(anchor, pid, b, "table_cell", rows[r][c], b.page, cell=(r, c),
                        header_path=header_path, caption=b.table.get("caption", ""),
                        row_label=rows[r][0] if rows[r] else "")

    def neighbours(self, anchor: str, k: int = 2) -> list[Block]:
        pid = paper_of(anchor)
        if pid not in self.docs:
            return []
        base = anchor
        m = CELL_RE.match(anchor)
        if m:
            base = m.group("table")
        bl = self.docs[pid].blocks
        for i, b in enumerate(bl):
            if b.anchor == base:
                return bl[max(0, i - k): i + k + 1]
        return []

    def all_anchors(self) -> list[str]:
        return list(self.index)
