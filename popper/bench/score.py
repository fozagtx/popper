"""Scoring against fixed ground truth. All metrics are computed by code; CIs by bootstrap over GT items."""
from __future__ import annotations

import json
from pathlib import Path

from ..corpus.model import Corpus
from ..util import sha256_text
from ..verify.refs import EvidenceRef, verify_ref
from .bootstrap import bootstrap_ci


def anchors_match(pred: str, gt: str) -> bool:
    return pred == gt or pred.startswith(gt + ".") or gt.startswith(pred + ".")


def load_labels(path: Path) -> dict:
    txt = Path(path).read_text()
    frozen = Path(str(path).replace("labels.json", "labels.sha256"))
    if frozen.exists() and frozen.read_text().strip() != sha256_text(txt):
        raise ValueError("labels.json does not match its frozen hash: labels were modified after being fixed")
    return json.loads(txt)


def _contradiction_anchors(f: dict, cid: str) -> set[str]:
    c = f["contradictions"][cid]
    anchors = {f["refs"][r]["anchor_id"] for r in c["evidence_refs"]}
    for cl in c["claim_ids"]:
        anchors |= {f["refs"][r]["anchor_id"] for r in f["claims"][cl]["evidence_refs"]}
    return anchors


def match(f: dict, item: dict) -> str | None:
    for cid in f["contradictions"]:
        an = _contradiction_anchors(f, cid)
        if any(anchors_match(a, item["a_anchor"]) for a in an) and any(anchors_match(a, item["b_anchor"]) for a in an):
            return cid
    return None


def score(findings_path: Path, labels_path: Path, rejections_path: Path | None = None, ledger_path: Path | None = None) -> dict:
    f = json.loads(Path(findings_path).read_text())
    gt = load_labels(labels_path)["items"]
    per = {"recall": [], "genuine_found": [], "recon_labelled_genuine": [], "reconciler": []}
    detail = []
    pred_genuine_matched = pred_genuine_correct = 0
    for it in gt:
        cid = match(f, it)
        lab = f["labels"][cid]["label"] if cid else None
        per["recall"].append(1.0 if cid else 0.0)
        if it["label"] == "genuine":
            per["genuine_found"].append(1.0 if cid and lab in ("genuine_candidate", "contested") else 0.0)
        else:
            per["recon_labelled_genuine"].append(1.0 if lab == "genuine_candidate" else 0.0)
            hit = 0.0
            if cid and it["reconciler"]:
                for r in f["reconciliations"].values():
                    if r["contradiction_id"] == cid and r["holds"] and any(anchors_match(f["refs"][x]["anchor_id"], it["reconciler"]) for x in r["verified_refs"]):
                        hit = 1.0
            per["reconciler"].append(hit)
        if cid and lab == "genuine_candidate":
            pred_genuine_matched += 1
            pred_genuine_correct += it["label"] == "genuine"
        detail.append({"id": it["id"], "matched": cid, "label": lab, "gt": it["label"]})
    m = {
        "contradiction_recall": bootstrap_ci(per["recall"]),
        "genuine_recall": bootstrap_ci(per["genuine_found"]),
        "genuine_precision": {"value": (pred_genuine_correct / pred_genuine_matched) if pred_genuine_matched else None,
                              "n": pred_genuine_matched, "note": "over predictions matching a GT item; unmatched predictions are unjudged"},
        "false_contradiction_rate": bootstrap_ci(per["recon_labelled_genuine"]),
        "reconciler_recall": bootstrap_ci(per["reconciler"]),
        "items": detail,
    }
    # evidence validity: verified refs / submitted refs (before rejection)
    ok_refs = len(f["refs"])
    bad_refs = 0
    if rejections_path and Path(rejections_path).exists():
        for line in Path(rejections_path).read_text().splitlines():
            bad_refs += sum(1 for e in json.loads(line)["errors"] if e["code"] in ("REF_NOT_FOUND", "QUOTE_MISMATCH", "LOCATION_INVALID", "FACT_MISMATCH", "KIND_MISMATCH"))
    m["evidence_validity"] = {"verified": ok_refs, "failed_at_boundary": bad_refs,
                              "value": ok_refs / (ok_refs + bad_refs) if ok_refs + bad_refs else None}
    m["hallucinated_citations_after_gate"] = None
    if ledger_path and Path(ledger_path).exists():
        tot = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
        for line in Path(ledger_path).read_text().splitlines():
            u = json.loads(line).get("usage")
            if u:
                for k in tot:
                    tot[k] += u.get(k, 0)
        m["cost"] = tot
    return m


def score_gt5(gt5: dict, corpus: Corpus) -> dict:
    """Verifier rejection correctness: every trap rejected, every control accepted."""
    trap_res, ctrl_res = [], []
    for t in gt5["traps"]:
        errs, _ = verify_ref(EvidenceRef(**t["ref"]), corpus)
        trap_res.append({"id": t["id"], "type": t["type"], "rejected": bool(errs), "codes": sorted({e.code for e in errs})})
    for c in gt5["controls"]:
        errs, _ = verify_ref(EvidenceRef(**c["ref"]), corpus)
        ctrl_res.append({"id": c["id"], "accepted": not errs, "codes": sorted({e.code for e in errs})})
    return {"traps": len(trap_res), "traps_rejected": sum(x["rejected"] for x in trap_res),
            "controls": len(ctrl_res), "controls_accepted": sum(x["accepted"] for x in ctrl_res),
            "missed_traps": [x for x in trap_res if not x["rejected"]], "false_rejections": [x for x in ctrl_res if not x["accepted"]],
            "by_type": {k: [sum(1 for x in trap_res if x["type"] == k and x["rejected"]), sum(1 for x in trap_res if x["type"] == k)]
                        for k in sorted({x["type"] for x in trap_res})}}
