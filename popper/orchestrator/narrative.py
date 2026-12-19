"""Alternative Narrative: labels are assigned by code from the decision table, never by the model.

| Reconciliation                     | Counter-evidence | Final label                       |
| Verified, explains conflict        | None verified    | apparent_reconciled               |
| Verified                           | Verified         | contested                         |
| None found, all categories checked | n/a              | genuine_candidate                 |
| One side corrected by erratum      | n/a              | resolved_by_erratum               |
"""
from __future__ import annotations

from .schemas import CATEGORIES

LABELS = ("apparent_reconciled", "contested", "genuine_candidate", "resolved_by_erratum", "incomplete")
SURVIVING = ("genuine_candidate", "contested")  # conflicts an experiment may target


def coverage(reconciliations: list[dict]) -> dict:
    """category -> 'reconciliation' | 'no_evidence' | missing, for the mandatory categories."""
    out = {c: "missing" for c in CATEGORIES}
    for r in reconciliations:
        c = r["category"]
        if c not in out:
            continue
        if r["holds"] and r["verified_refs"]:
            out[c] = "reconciliation"
        elif r["no_evidence_found"] and out[c] != "reconciliation":
            out[c] = "no_evidence"
        elif out[c] == "missing":
            out[c] = "no_evidence" if r["no_evidence_found"] else "missing"
    return out


def label_contradiction(reconciliations: list[dict], counters: list[dict]) -> dict:
    """reconciliations: [{reconciliation_id, category, holds, no_evidence_found, verified_refs: [..], erratum_ref: bool}]
    counters: [{reconciliation_id, verified_refs: [..]}]. Returns {label, why, coverage}."""
    cov = coverage(reconciliations)
    holding = [r for r in reconciliations if r["holds"] and r["verified_refs"]]
    countered_ids = {c["reconciliation_id"] for c in counters if c["verified_refs"]}
    erratum = [r for r in holding if r["category"] == "erratum" and r.get("erratum_ref")]
    if erratum and not all(r["reconciliation_id"] in countered_ids for r in erratum):
        return {"label": "resolved_by_erratum", "why": "one side corrected by a cited erratum", "coverage": cov}
    surviving = [r for r in holding if r["reconciliation_id"] not in countered_ids]
    if surviving:
        return {"label": "apparent_reconciled", "why": f"verified reconciliation(s) {[r['reconciliation_id'] for r in surviving]} with no verified counter-evidence", "coverage": cov}
    if holding:
        return {"label": "contested", "why": "every verified reconciliation has verified counter-evidence", "coverage": cov}
    if all(v != "missing" for v in cov.values()):
        return {"label": "genuine_candidate", "why": "no reconciling evidence found in any mandatory category", "coverage": cov}
    return {"label": "incomplete", "why": "categories without attempt: " + ", ".join(c for c, v in cov.items() if v == "missing"), "coverage": cov}
