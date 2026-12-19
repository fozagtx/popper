"""Errata and retractions: linked as ERR blocks of the host paper (anchor P###.ERR<n>)."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

from ..corpus.model import Block, Corpus
from ..util import sha256_text
from .sources import UA


def crossref_notices(doi: str) -> list[dict]:
    """Crossref update/correction relations for a DOI (network call)."""
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        msg = json.load(r)["message"]
    out = []
    for rel in ("is-corrected-by", "is-retracted-by", "is-updated-by"):
        for item in msg.get("relation", {}).get(rel, []):
            out.append({"relation": rel, "id": item.get("id"), "id-type": item.get("id-type")})
    for u in msg.get("updated-by", []) or []:
        out.append({"relation": u.get("type", "update"), "id": u.get("DOI"), "id-type": "doi"})
    return out


def add_erratum(corpus: Corpus, host_paper_id: str, text: str, source: str = "local") -> Block:
    """Attach an erratum text to a paper as P###.ERR<n>; returns the block."""
    doc = corpus.docs[host_paper_id]
    n = 1 + sum(1 for b in doc.blocks if b.kind == "erratum")
    b = Block(anchor=f"{host_paper_id}.ERR{n}", kind="erratum", text=text.strip(), section="Erratum")
    doc.blocks.append(b)
    corpus.index[b.anchor] = (host_paper_id, b)
    doc.meta.setdefault("errata", []).append({"anchor": b.anchor, "source": source, "sha256": sha256_text(text)})
    corpus.save_doc(doc)
    return b


def add_erratum_file(corpus: Corpus, host_paper_id: str, path: str | Path) -> Block:
    p = Path(path)
    return add_erratum(corpus, host_paper_id, p.read_text(errors="replace"), source=str(p))
