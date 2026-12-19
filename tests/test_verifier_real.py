import pytest

from popper.verify.refs import EvidenceRef, verify_ref
from tests.conftest import real_cell, real_para


def upd(ref, **kw):
    return EvidenceRef(**{**ref.model_dump(), **kw})


def codes(errs):
    return {e.code for e in errs}


def test_real_quote_verifies_exact(corpus):
    a, q = real_para(corpus, "P004")
    errs, info = verify_ref(EvidenceRef(paper_id="P004", anchor_id=a, kind="quote", quote=q), corpus)
    assert not errs and info["match_mode"] == "exact"


def test_anchor_errors(corpus):
    a, q = real_para(corpus, "P004")
    assert codes(verify_ref(EvidenceRef(paper_id="P004", anchor_id="P004.S98.p1", quote=q), corpus)[0]) == {"REF_NOT_FOUND"}
    assert "LOCATION_INVALID" in codes(verify_ref(EvidenceRef(paper_id="P001", anchor_id=a, quote=q), corpus)[0])


def test_quote_altered_rejected(corpus):
    a, q = real_para(corpus, "P004")
    bad = q.replace(" the ", " never the ", 1) if " the " in q else q + " not"
    assert "QUOTE_MISMATCH" in codes(verify_ref(EvidenceRef(paper_id="P004", anchor_id=a, quote=bad), corpus)[0])


def test_table_cell_value_header_and_unit(corpus):
    anchor, text, p = real_cell(corpus, "P004")
    pid = anchor.split(".")[0]
    res = corpus.resolve(anchor)
    good = EvidenceRef(paper_id=pid, anchor_id=anchor, kind="table_cell", quote=text, header_path=res.header_path,
                       normalized_value={"value": p.value, "uncertainty": p.uncertainty, "unit": "percent"})
    assert not verify_ref(good, corpus)[0]
    # wrong header path
    wrong_hdr = upd(good, header_path=["Nonexistent column"])
    assert "LOCATION_INVALID" in codes(verify_ref(wrong_hdr, corpus)[0])
    # wrong value
    wrong_val = upd(good, normalized_value={"value": p.value + 1, "uncertainty": p.uncertainty, "unit": "percent"})
    assert "FACT_MISMATCH" in codes(verify_ref(wrong_val, corpus)[0])
    # fraction expressed correctly is accepted, mis-scaled is not
    frac = upd(good, normalized_value={"value": round(p.value / 100, 4), "uncertainty": round(p.uncertainty / 100, 4), "unit": "fraction"})
    assert not verify_ref(frac, corpus)[0]
    wrong_unit = upd(good, normalized_value={"value": round(p.value / 100, 4), "uncertainty": p.uncertainty, "unit": "percent"})
    assert verify_ref(wrong_unit, corpus)[0]
    # cell anchor used as plain quote
    assert "KIND_MISMATCH" in codes(verify_ref(upd(good, kind="quote"), corpus)[0])


def test_cross_ref_consistency_and_third_party(corpus):
    a, q = real_para(corpus, "P004")
    r = EvidenceRef(paper_id="P004", anchor_id=a, quote=q)
    assert "LOCATION_INVALID" in codes(verify_ref(r, corpus, claim_paper="P001")[0])
    assert not verify_ref(upd(r, third_party=True), corpus, claim_paper="P001")[0]


def test_whitespace_and_hyphenation_variants_still_verify(corpus):
    a, q = real_para(corpus, "P005")
    messy = q.replace(" ", "  ", 3).replace("'", "’")
    errs, info = verify_ref(EvidenceRef(paper_id="P005", anchor_id=a, quote=messy), corpus)
    assert not errs
