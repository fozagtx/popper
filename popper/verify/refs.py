"""Evidence-ref verification with the shared error vocabulary."""
from __future__ import annotations

from pydantic import BaseModel, Field

from ..corpus.model import Corpus, paper_of
from .normalize import normalize
from .numbers import numbers_match, parse_number, unit_from_header
from .quote_match import cell_text_equal, match_quote

KINDS = {"quote", "table_cell", "number"}


class NormalizedValue(BaseModel):
    value: float
    uncertainty: float | None = None
    unit: str = ""
    metric: str = ""


class EvidenceRef(BaseModel):
    paper_id: str
    anchor_id: str
    kind: str = "quote"  # quote | table_cell | number
    quote: str
    page: int | None = None
    header_path: list[str] | None = None
    normalized_value: NormalizedValue | None = None
    third_party: bool = False
    ref_id: str | None = None


class RefError(BaseModel):
    code: str
    detail: str
    ref: dict = Field(default_factory=dict)


def verify_ref(ref: EvidenceRef, corpus: Corpus, claim_paper: str | None = None) -> tuple[list[RefError], dict]:
    """Return (errors, info). info carries match mode and resolved passage."""
    errs: list[RefError] = []
    info: dict = {}
    rd = ref.model_dump()

    def err(code, detail):
        errs.append(RefError(code=code, detail=detail, ref=rd))

    if ref.kind not in KINDS:
        err("KIND_MISMATCH", f"unknown kind {ref.kind}")
        return errs, info
    # 1. anchor resolution
    res = corpus.resolve(ref.anchor_id)
    if res is None:
        err("REF_NOT_FOUND", f"anchor {ref.anchor_id} does not exist")
        return errs, info
    if res.paper_id != ref.paper_id or paper_of(ref.anchor_id) != ref.paper_id:
        err("LOCATION_INVALID", f"anchor {ref.anchor_id} belongs to {res.paper_id}, not {ref.paper_id}")
        return errs, info
    if ref.page is not None and res.page is not None and ref.page != res.page:
        err("LOCATION_INVALID", f"page {ref.page} != anchor page {res.page}")
    # 5. cross-ref consistency
    if claim_paper and ref.paper_id != claim_paper and not ref.third_party:
        err("LOCATION_INVALID", f"ref paper {ref.paper_id} differs from claim paper {claim_paper} (not marked third_party)")
    info.update(page=res.page, resolved_kind=res.kind, passage=res.text)

    if ref.kind == "table_cell":
        if res.kind != "table_cell":
            err("KIND_MISMATCH", f"anchor {ref.anchor_id} is not a table cell")
            return errs, info
        if not cell_text_equal(ref.quote, res.text):  # 3. table-cell match
            err("QUOTE_MISMATCH", f"cell holds '{res.text}', ref quotes '{ref.quote}'")
        if ref.header_path is not None:
            want = [normalize(h).lower() for h in ref.header_path]
            have = [normalize(h).lower() for h in res.header_path]
            if want != have:
                err("LOCATION_INVALID", f"header path {ref.header_path} != {res.header_path}")
        hay = res.text
        unit_hint = unit_from_header(" ".join(res.header_path), res.caption)
    else:
        if res.kind == "table_cell":
            err("KIND_MISMATCH", f"anchor {ref.anchor_id} is a table cell; use kind=table_cell")
            return errs, info
        qm = match_quote(ref.quote, res.text)  # 2. quote match
        info["match_mode"] = qm.mode
        info["match_score"] = qm.score
        if not qm.ok:
            err("QUOTE_MISMATCH", f"quote not found in {ref.anchor_id} (best similarity {qm.score})")
            return errs, info
        hay = ref.quote
        unit_hint = unit_from_header(res.text if res.kind == "table" else "", res.caption)
    # 4. number match
    nv = ref.normalized_value
    if nv is not None:
        p = parse_number(hay)
        if p is None:
            err("FACT_MISMATCH", f"no number parseable in '{hay}'")
        else:
            reported_unit = "percent" if p.pct else (unit_hint or nv.unit)
            ok, why = numbers_match(p.value, p.decimals, reported_unit, nv.value, nv.unit or reported_unit)
            if not ok:
                err("FACT_MISMATCH", f"value: {why}")
            if nv.uncertainty is not None:
                if p.uncertainty is None:
                    err("FACT_MISMATCH", "uncertainty claimed but none reported in cited text")
                else:
                    ok2, why2 = numbers_match(p.uncertainty, p.decimals, reported_unit, nv.uncertainty, nv.unit or reported_unit)
                    if not ok2:
                        err("FACT_MISMATCH", f"uncertainty: {why2}")
    return errs, info
