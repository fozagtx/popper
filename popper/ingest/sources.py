"""Source fetchers (arXiv, PMC, bioRxiv/medRxiv, OpenReview, local PDF). Every fetch records a SHA-256."""
from __future__ import annotations

import re
import shutil
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from ..util import sha256_file

UA = "popper-research/0.1 (open-access literature tool)"
_last = {"t": 0.0}


def http_get(url: str, dest: Path, timeout: int = 90, min_gap: float = 3.0) -> Path:
    """Polite download (rate limited, descriptive UA). Skips if dest exists (idempotent)."""
    if dest.exists() and dest.stat().st_size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    wait = min_gap - (time.time() - _last["t"])
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    _last["t"] = time.time()
    return dest


@dataclass
class SourceRecord:
    type: str  # arxiv | pmc | biorxiv | openreview | local_pdf
    id: str
    url: str
    kind: str  # latex | pdf
    raw_path: str  # archive or pdf
    sha256: str
    extract_dir: str | None = None
    meta: dict = field(default_factory=dict)


def _safe_extract(tgz: Path, dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tgz) as t:
            t.extractall(dest, filter="data")
        return True
    except (tarfile.TarError, OSError):
        return False


def fetch_arxiv(arxiv_id: str, raw_dir: Path, prefer_latex: bool = True) -> SourceRecord:
    arxiv_id = re.sub(r"^arxiv:", "", arxiv_id.strip(), flags=re.I)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if prefer_latex:
        tgz = raw_dir / f"{arxiv_id.replace('/', '_')}.tgz"
        try:
            http_get(f"https://arxiv.org/e-print/{arxiv_id}", tgz)
            ex = raw_dir / "x" / tgz.stem
            if not ex.exists():
                if not _safe_extract(tgz, ex):  # single gzipped .tex
                    import gzip
                    ex.mkdir(parents=True, exist_ok=True)
                    (ex / "main.tex").write_bytes(gzip.open(tgz).read())
            if any("begin{document}" in p.read_text(errors="ignore") for p in ex.rglob("*.tex")):
                return SourceRecord("arxiv", arxiv_id, f"https://arxiv.org/abs/{arxiv_id}", "latex", str(tgz),
                                    sha256_file(tgz), str(ex))
        except Exception:
            pass
    pdf = http_get(f"https://arxiv.org/pdf/{arxiv_id}", raw_dir / "pdf" / f"{arxiv_id.replace('/', '_')}.pdf")
    return SourceRecord("arxiv", arxiv_id, f"https://arxiv.org/abs/{arxiv_id}", "pdf", str(pdf), sha256_file(pdf))


def fetch_pmc(pmcid: str, raw_dir: Path) -> SourceRecord:
    pmcid = pmcid.upper() if pmcid.upper().startswith("PMC") else "PMC" + pmcid
    url = f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf"
    pdf = http_get(url, raw_dir / "pdf" / f"{pmcid}.pdf")
    return SourceRecord("pmc", pmcid, f"https://europepmc.org/article/PMC/{pmcid}", "pdf", str(pdf), sha256_file(pdf))


def fetch_biorxiv(doi: str, raw_dir: Path, server: str = "biorxiv") -> SourceRecord:
    url = f"https://www.{server}.org/content/{doi}v1.full.pdf"
    pdf = http_get(url, raw_dir / "pdf" / (doi.replace("/", "_") + ".pdf"))
    return SourceRecord(server, doi, f"https://doi.org/{doi}", "pdf", str(pdf), sha256_file(pdf))


def fetch_openreview(forum_id: str, raw_dir: Path) -> SourceRecord:
    pdf = http_get(f"https://openreview.net/pdf?id={forum_id}", raw_dir / "pdf" / f"or_{forum_id}.pdf")
    return SourceRecord("openreview", forum_id, f"https://openreview.net/forum?id={forum_id}", "pdf", str(pdf), sha256_file(pdf))


def add_local_pdf(path: str | Path, raw_dir: Path) -> SourceRecord:
    src = Path(path)
    dst = raw_dir / "pdf" / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return SourceRecord("local_pdf", src.stem, str(src), "pdf", str(dst), sha256_file(dst))


def arxiv_search(query: str, max_results: int = 20) -> list[str]:
    """arXiv Atom API search; returns arXiv ids."""
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": f"all:{query}", "start": 0, "max_results": max_results, "sortBy": "relevance"})
    tmp = Path("/tmp") / f"popper_arxiv_{abs(hash(url))}.xml"
    tmp.unlink(missing_ok=True)
    http_get(url, tmp)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    ids = [re.sub(r"v\d+$", "", e.find("a:id", ns).text.split("/abs/")[-1]) for e in ET.parse(tmp).getroot().findall("a:entry", ns)]
    tmp.unlink(missing_ok=True)
    return ids


def resolve_spec(spec: str) -> tuple[str, str]:
    """'arxiv:2110.04181' | 'pmc:PMC123' | 'biorxiv:10.1101/..' | 'medrxiv:..' | 'openreview:ID' | path.pdf"""
    if spec.lower().endswith(".pdf") and Path(spec).exists():
        return "local_pdf", spec
    if ":" in spec:
        k, v = spec.split(":", 1)
        return k.lower(), v
    if re.match(r"^\d{4}\.\d{4,5}(v\d+)?$", spec) or re.match(r"^[a-z\-]+/\d{7}$", spec):
        return "arxiv", spec
    raise ValueError(f"cannot interpret source spec {spec!r}")


def fetch(spec: str, raw_dir: Path) -> SourceRecord:
    kind, val = resolve_spec(spec)
    if kind == "arxiv":
        return fetch_arxiv(val, raw_dir)
    if kind == "arxivpdf":  # force the PDF path (exercises the PDF parser)
        return fetch_arxiv(val, raw_dir, prefer_latex=False)
    if kind == "pmc":
        return fetch_pmc(val, raw_dir)
    if kind in ("biorxiv", "medrxiv"):
        return fetch_biorxiv(val, raw_dir, kind)
    if kind == "openreview":
        return fetch_openreview(val, raw_dir)
    if kind == "local_pdf":
        return add_local_pdf(val, raw_dir)
    raise ValueError(f"unsupported source type {kind}")
