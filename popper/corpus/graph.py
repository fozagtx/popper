"""Citation graph between corpus papers, from bibliography titles and arXiv ids."""
from __future__ import annotations

import re

from ..verify.normalize import normalize
from .model import Corpus


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", normalize(s).lower()).strip()


def build_citation_graph(corpus: Corpus) -> dict:
    """edges[A] = list of corpus papers cited BY A. A title matches if the normalized title appears in
    one of A's bibliography entries (or A's text mentions the arXiv id)."""
    titles = {pid: _key(d.title) for pid, d in corpus.docs.items() if len(_key(d.title)) > 12}
    edges: dict[str, list[str]] = {pid: [] for pid in corpus.docs}
    for pid, d in corpus.docs.items():
        bib_blob = _key(" ".join(c.get("title", "") for c in d.cites))
        bib_block = next((b for b in d.blocks if b.kind == "bib"), None)
        if bib_block:
            bib_blob += " " + _key(bib_block.text)
        else:  # PDF without a parsed bibliography: search the whole text for cited titles
            bib_blob += " " + _key(" ".join(b.text for b in d.blocks if b.kind in ("para", "footnote")))
        for qid, t in titles.items():
            if qid == pid:
                continue
            aid = corpus.docs[qid].source.get("id", "")
            if t in bib_blob or (aid and re.search(re.escape(aid) + r"(?!\d)", bib_blob)):
                edges[pid].append(qid)
    cited_by: dict[str, list[str]] = {pid: [] for pid in corpus.docs}
    for a, outs in edges.items():
        for b in outs:
            cited_by[b].append(a)
    return {"cites": edges, "cited_by": cited_by}


def citation_order(corpus: Corpus, graph: dict) -> list[str]:
    """Earlier work first: topological order where a cited paper precedes its citers (Kahn, ties by id)."""
    cites = graph["cites"]
    indeg = {p: len([q for q in cites[p]]) for p in corpus.docs}  # number of unplaced dependencies
    done: list[str] = []
    ready = sorted(p for p, n in indeg.items() if n == 0)
    placed = set()
    while ready:
        p = ready.pop(0)
        done.append(p)
        placed.add(p)
        for r in sorted(graph["cited_by"][p]):
            if r in placed:
                continue
            indeg[r] -= 1
            if indeg[r] == 0:
                ready.append(r)
        ready.sort()
    rest = sorted(p for p in corpus.docs if p not in placed)  # cycles (mutual citation across versions): by id
    return done + rest
