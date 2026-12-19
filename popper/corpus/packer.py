"""Packer: citation-graph order, token budget manager, drop log, manifest. One function counts tokens."""
from __future__ import annotations

import json
from pathlib import Path

from ..util import WINDOW, estimate_tokens, sha256_text
from .graph import build_citation_graph, citation_order
from .model import Block, Corpus, Document

BUDGET = {"system_phase": 20_000, "manifest_legend": 10_000, "phase_inputs": 150_000, "output_reserve": 300_000,
          "packed_min": 2_500_000, "packed_max": 3_600_000}
G2_MAX_TOKENS = 3_800_000

LEGEND = """ANCHOR LEGEND
P### paper | P###.S<n>[.<m>] section | P###.S<n>.p<k> paragraph | P###.APP.<L> appendix | P###.APP.<L>.S<m> appendix subsection
P###.<container>.T<n> table; cell = ...T<n>.r<r>.c<c> (rows 0-based, r0 = header row, columns 0-based)
P###.F<n>.cap figure caption | P###.FN<n> footnote | P###.ERR<n> erratum | P###.BIB bibliography | P###.ABS.p<k> abstract
Quote only text that appears verbatim after the bracketed anchor. Cite the narrowest anchor that contains the quote.
"""


def render_block(b: Block) -> str:
    if b.kind == "table":
        t = b.table
        lines = [f"[{b.anchor}] {t['label']}: {t['caption'] or '(no caption)'}"]
        rows = t["rows"]
        hdr = t.get("header_rows", 1)
        lines.append("cols: " + " | ".join(rows[0]) if rows else "cols:")
        for i, r in enumerate(rows):
            if i == 0 and hdr >= 1:
                continue
            lines.append(f"r{i}: " + " | ".join(r))
        return "\n".join(lines)
    return f"[{b.anchor}] {b.text}"


def render_doc(doc: Document, skip_kinds: set[str] = frozenset(), skip_anchors: set[str] = frozenset()) -> str:
    src = doc.source
    head = f'=== PAPER {doc.paper_id} | {src.get("type")}:{src.get("id")} | "{doc.title}" | SHA-256 {doc.raw_sha256[:12]}… ==='
    sections = doc.meta.get("sections", {})
    out, seen_sec = [head], set()
    for b in doc.blocks:
        if b.kind in skip_kinds or b.anchor in skip_anchors:
            continue
        sec = b.anchor.rsplit(".p", 1)[0] if ".p" in b.anchor else None
        if sec in sections and sec not in seen_sec:
            out.append(f"## {sec} {sections[sec]}")
            seen_sec.add(sec)
        out.append(render_block(b))
    return "\n".join(out)


def pack(corpus: Corpus, out_dir: Path | None = None, max_tokens: int = BUDGET["packed_max"]) -> dict:
    """Pack in citation order. Over budget: drop bibliographies, then acknowledgements, then least-cited
    papers; every drop is recorded. Returns the manifest dict (also written if out_dir given)."""
    graph = build_citation_graph(corpus)
    order = citation_order(corpus, graph)
    drops: list[dict] = []
    skip_kinds: set[str] = set()
    dropped_papers: set[str] = set()

    def text_for(order_):
        parts = [render_doc(corpus.docs[p], skip_kinds) for p in order_ if p not in dropped_papers]
        return "\n\n".join(parts)

    def total(order_):
        return estimate_tokens(text_for(order_))

    full = total(order)
    cur = full
    if cur > max_tokens:
        skip_kinds.add("bib")
        new = total(order)
        drops.append({"what": "bibliographies", "tokens_saved": cur - new, "note": "citation graph kept separately in manifest"})
        cur = new
    if cur > max_tokens:
        skip_kinds.add("ack")
        new = total(order)
        drops.append({"what": "acknowledgements", "tokens_saved": cur - new})
        cur = new
    if cur > max_tokens:
        by_cites = sorted(corpus.docs, key=lambda p: (len(graph["cited_by"][p]), p))
        for p in by_cites:
            if cur <= max_tokens:
                break
            dropped_papers.add(p)
            new = total(order)
            drops.append({"what": "paper", "paper_id": p, "title": corpus.docs[p].title, "cited_by": len(graph["cited_by"][p]),
                          "tokens_saved": cur - new})
            cur = new
    kept = [p for p in order if p not in dropped_papers]
    papers_meta = []
    for p in order:
        d = corpus.docs[p]
        papers_meta.append({"paper_id": p, "title": d.title, "source": d.source, "raw_sha256": d.raw_sha256,
                            "parser": d.parser, "blocks": len(d.blocks), "planted": d.planted, "in_pack": p in kept,
                            "tokens_estimated": estimate_tokens(render_doc(d, skip_kinds))})
    manifest_head = {"papers": papers_meta, "citation_graph": graph["cites"], "drops": drops, "order": kept}
    head_txt = "CORPUS MANIFEST\n" + "\n".join(
        f'{m["paper_id"]} {m["source"].get("type")}:{m["source"].get("id")} "{m["title"]}" cited_by={len(graph["cited_by"][m["paper_id"]])}'
        for m in papers_meta if m["in_pack"]) + "\n\n" + LEGEND
    packed = head_txt + "\n\n" + text_for(order)
    packed_tokens = estimate_tokens(packed)
    anchors = [b.anchor for p in kept for b in corpus.docs[p].blocks if b.kind not in skip_kinds]
    manifest = {
        **manifest_head,
        "tokens_estimated": packed_tokens, "token_label": "estimated (chars/3.5); Savant tokenizer unavailable offline",
        "window": WINDOW, "budget": BUDGET, "anchor_count": len(anchors),
        "packed_sha256": sha256_text(packed),
        "lossless": not drops,
        "disclosure": "no context was dropped" if not drops else "context reduced; see drops",
        "budget_report": {"system_phase": BUDGET["system_phase"], "manifest_legend": estimate_tokens(head_txt),
                          "packed_corpus": packed_tokens, "phase_inputs_reserve": BUDGET["phase_inputs"],
                          "output_reserve": BUDGET["output_reserve"],
                          "total_planned": BUDGET["system_phase"] + packed_tokens + BUDGET["phase_inputs"] + BUDGET["output_reserve"],
                          "fits_window": BUDGET["system_phase"] + packed_tokens + BUDGET["phase_inputs"] + BUDGET["output_reserve"] <= WINDOW},
    }
    manifest["manifest_sha256"] = sha256_text(json.dumps({k: v for k, v in manifest.items() if k != "manifest_sha256"}, sort_keys=True))
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "packed.txt").write_text(packed)
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    corpus.manifest = manifest
    return manifest
