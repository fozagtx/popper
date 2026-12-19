"""Experiment synthesis helpers computed by code: leverage score, cost class, ranking."""
from __future__ import annotations


def downstream_papers(paper_ids: set[str], cited_by: dict[str, list[str]]) -> set[str]:
    out: set[str] = set()
    for p in paper_ids:
        out.update(cited_by.get(p, []))
    return out - paper_ids


def leverage(settles: list[str], claim_papers: dict[str, str], cited_by: dict[str, list[str]]) -> dict:
    """Leverage = number of claims settled + number of corpus papers citing the conflicting papers."""
    papers = {claim_papers[c] for c in settles if c in claim_papers}
    ds = downstream_papers(papers, cited_by)
    return {"claims_settled": len(settles), "downstream_papers": len(ds), "score": len(settles) + len(ds),
            "downstream": sorted(ds)}


def cost_class(data_public: bool, code_public: bool) -> str:
    return "low" if data_public and code_public else "medium" if data_public or code_public else "high"


def rank(experiments: list[dict]) -> list[dict]:
    return sorted(experiments, key=lambda e: (-e["leverage"]["score"], e["experiment_id"]))
