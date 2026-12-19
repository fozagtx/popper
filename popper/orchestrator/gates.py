"""Quality gates G1-G6. All conditions are checked by code; each returns {gate, pass, details}."""
from __future__ import annotations

from ..corpus.model import Corpus
from ..corpus.packer import G2_MAX_TOKENS
from ..ingest.builder import parse_integrity
from ..mcp_server.session import Session
from ..verify.refs import EvidenceRef, verify_ref
from . import narrative
from .schemas import CATEGORIES


def g1_parse_integrity(corpus: Corpus) -> dict:
    r = parse_integrity(corpus)
    return {"gate": "G1", "pass": r["pass"], "details": r}


def g2_corpus_readiness(corpus: Corpus) -> dict:
    m = corpus.manifest
    anchors = [b.anchor for d in corpus.docs.values() for b in d.blocks]
    unique = len(anchors) == len(set(anchors))
    resolvable = all(corpus.resolve(a) is not None for a in anchors)
    dropped = {d.get("paper_id") for d in m.get("drops", []) if d.get("what") == "paper"}
    ok = unique and resolvable and m.get("tokens_estimated", 10**9) <= G2_MAX_TOKENS and bool(m.get("manifest_sha256"))
    return {"gate": "G2", "pass": ok, "details": {"anchors": len(anchors), "unique": unique, "resolvable": resolvable,
            "tokens_estimated": m.get("tokens_estimated"), "limit": G2_MAX_TOKENS, "token_label": "estimated",
            "manifest_sha256": m.get("manifest_sha256"), "dropped_papers": sorted(x for x in dropped if x)}}


def rejection_rate(s: Session) -> dict:
    accepted = set(s.claims) | set(s.contradictions) | set(s.method_diffs) | set(s.reconciliations) | set(s.counters) | set(s.experiments)
    submitted = set(s.attempts)
    final_rejected = submitted - accepted
    rate = len(final_rejected) / len(submitted) if submitted else 0.0
    return {"submitted_items": len(submitted), "final_rejected": sorted(final_rejected), "rate": round(rate, 4),
            "raw_rejections": s.stats["rejected"]}


def g3_evidence_validity(s: Session) -> dict:
    rr = rejection_rate(s)
    problems = []
    for cid, c in s.contradictions.items():
        have = {s.refs[r]["paper_id"] for r in c["evidence_refs"]}
        for cl in c["claim_ids"]:
            if s.claims[cl]["paper_id"] not in have:
                problems.append(f"{cid}: no verified ref for side {cl}")
    for cid, c in s.claims.items():
        if not c["evidence_refs"]:
            problems.append(f"{cid}: no refs")
    re = s.reverify_refs()
    ok = not problems and rr["rate"] <= 0.20 and re["failed"] == 0
    return {"gate": "G3", "pass": ok, "details": {"rejection": rr, "problems": problems, "refs_reverified": re}}


def g4_adversarial_coverage(s: Session, only: set[str] | None = None) -> dict:
    gaps = {}
    for cid in s.contradictions:
        if only is not None and cid not in only:
            continue
        recs = [r for r in s.reconciliations.values() if r["contradiction_id"] == cid]
        cov = narrative.coverage(recs)
        miss = [c for c, v in cov.items() if v == "missing"]
        if miss:
            gaps[cid] = miss
    return {"gate": "G4", "pass": not gaps, "details": {"gaps": gaps}}


def g5_experiment_grounding(s: Session) -> dict:
    problems = []
    for eid, e in s.experiments.items():
        for cid in e["contradiction_ids"]:
            lab = s.label_of(cid)["label"] if cid in s.contradictions else "unknown"
            if lab not in narrative.SURVIVING:
                problems.append(f"{eid}: {cid} is {lab}")
        for h in e["held_fixed"]:
            if not h["evidence_refs"] or any(r not in s.refs for r in h["evidence_refs"]):
                problems.append(f"{eid}: held-fixed '{h['condition']}' does not cite where it was set")
    return {"gate": "G5", "pass": not problems, "details": {"problems": problems}}


def g6_seal(run_dir, corpus: Corpus, s: Session) -> dict:
    from ..ledger.verify import verify_ledger
    lr = verify_ledger(run_dir / "ledger.jsonl", run_dir)
    re = s.reverify_refs()
    ok = lr.ok and re["failed"] == 0
    return {"gate": "G6", "pass": ok, "details": {"ledger": lr.__dict__, "refs_reverified": re}}
