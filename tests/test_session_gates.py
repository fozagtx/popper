"""The integrity boundary and gates, exercised on the real corpus (submissions are authored by the test, not by a model)."""
import json

import pytest

from popper.corpus.model import Corpus
from popper.ingest.errata import add_erratum
from popper.ledger.chain import Ledger
from popper.ledger.verify import verify_ledger
from popper.mcp_server.session import Session, allowed_tools
from popper.orchestrator import gates
from popper.orchestrator.schemas import CATEGORIES
from tests.conftest import real_cell, real_para


@pytest.fixture()
def sess(corpus_copy, tmp_path):
    c = Corpus.load(corpus_copy)
    L = Ledger(tmp_path / "run")
    L.append("run_started", state_to="INIT")
    for s in ("INGEST", "INDEX", "CONTRADICTION"):
        L.transition(s)
    return Session(c, tmp_path / "run", L, "CONTRADICTION")


def ref(corpus, pid, skip=0):
    a, q = real_para(corpus, pid, skip)
    return {"paper_id": pid, "anchor_id": a, "kind": "quote", "quote": q}


def claim(s, cid, pid, skip=0, **kw):
    return s.call("submit_claim", {"claim_id": cid, "paper_id": pid, "statement": f"claim {cid}",
                                   "conditions": {"dataset": "CIFAR-10"}, "evidence_refs": [ref(s.corpus, pid, skip)], **kw})


def two_claims_and_conflict(s, cid="X-1"):
    assert claim(s, "C-1", "P004")["status"] == "accepted"
    assert claim(s, "C-2", "P005")["status"] == "accepted"
    out = s.call("submit_contradiction", {"contradiction_id": cid, "claim_ids": ["C-1", "C-2"], "conflict_type": "direction",
                                          "rationale": "test", "model_confidence": 0.5,
                                          "evidence_refs": [ref(s.corpus, "P004", 1), ref(s.corpus, "P005", 1)]})
    assert out["status"] == "accepted", out
    return out


def test_allowlists_match_prd_table():
    assert allowed_tools("INGEST") == ["corpus_add_source", "corpus_create"]
    assert allowed_tools("INDEX") == ["anchor_lookup", "corpus_status"]
    assert allowed_tools("CONTRADICTION") == ["read_anchor", "submit_claim", "submit_contradiction", "submit_method_difference"]
    # PRD phase 4 plus the documented back-edge (adversarial pass may propose a missed contradiction)
    assert allowed_tools("ALT_NARRATIVE") == ["read_anchor", "submit_contradiction", "submit_counter_evidence", "submit_reconciliation"]
    assert allowed_tools("EXPERIMENT") == ["read_anchor", "submit_experiment"]
    assert allowed_tools("SEAL") == ["ledger_verify", "report_build"]


def test_tool_outside_phase_is_refused(sess):
    out = sess.call("submit_experiment", {})
    assert out["status"] == "error" and out["errors"][0]["code"] == "TOOL_NOT_ALLOWED"
    assert sess.call("no_such_tool", {})["errors"][0]["code"] == "UNKNOWN_TOOL"


def test_claim_accept_reject_repair_once(sess):
    good = ref(sess.corpus, "P004")
    bad = dict(good, quote=good["quote"].replace(" the ", " never ", 1) + " (sic)")
    args = lambda r: {"claim_id": "C-9", "paper_id": "P004", "statement": "s", "evidence_refs": [r]}
    r1 = sess.call("submit_claim", args(bad))
    assert r1["status"] == "rejected" and r1["errors"][0]["code"] == "QUOTE_MISMATCH"
    assert sess.rejections_path.exists() and json.loads(sess.rejections_path.read_text().splitlines()[0])["item_id"] == "C-9"
    assert sess.call("submit_claim", args(bad))["status"] == "rejected"  # the single resubmission, still wrong
    third = sess.call("submit_claim", args(good))
    assert third["status"] == "rejected" and third["errors"][0]["code"] == "REPAIR_EXHAUSTED"
    # a different id with a correct ref is fine; and a corrected resubmission succeeds when it is the one repair
    assert sess.call("submit_claim", {**args(bad), "claim_id": "C-10"})["status"] == "rejected"
    assert sess.call("submit_claim", {**args(good), "claim_id": "C-10"})["status"] == "accepted"


def test_whole_submission_rejected_if_any_ref_fails(sess):
    good = ref(sess.corpus, "P004")
    bad = dict(good, anchor_id="P004.S77.p1")
    out = sess.call("submit_claim", {"claim_id": "C-5", "paper_id": "P004", "statement": "s", "evidence_refs": [good, bad]})
    assert out["status"] == "rejected" and "C-5" not in sess.claims


def test_contradiction_needs_verified_ref_per_side(sess):
    claim(sess, "C-1", "P004")
    claim(sess, "C-2", "P005")
    out = sess.call("submit_contradiction", {"contradiction_id": "X-1", "claim_ids": ["C-1", "C-2"], "conflict_type": "magnitude",
                                             "rationale": "r", "model_confidence": 0.4, "evidence_refs": [ref(sess.corpus, "P004", 1)]})
    assert out["status"] == "rejected" and out["errors"][0]["code"] == "LOCATION_INVALID"
    out = sess.call("submit_contradiction", {"contradiction_id": "X-2", "claim_ids": ["C-1", "C-404"], "conflict_type": "magnitude",
                                             "rationale": "r", "model_confidence": 0.4, "evidence_refs": [ref(sess.corpus, "P004", 1)]})
    assert out["status"] == "rejected"


def test_evidence_ids_are_reusable_and_unknown_ids_fail(sess):
    out = claim(sess, "C-1", "P004")
    eid = out["ref_ids"][0]
    again = sess.call("submit_claim", {"claim_id": "C-2", "paper_id": "P004", "statement": "s", "evidence_refs": [eid]})
    assert again["status"] == "accepted" and again["ref_ids"] == [eid]
    bad = sess.call("submit_claim", {"claim_id": "C-3", "paper_id": "P004", "statement": "s", "evidence_refs": ["E-9999"]})
    assert bad["status"] == "rejected" and bad["errors"][0]["code"] == "REF_NOT_FOUND"


def test_claim_third_party_ref_rule(sess):
    r = ref(sess.corpus, "P005")
    out = sess.call("submit_claim", {"claim_id": "C-7", "paper_id": "P004", "statement": "s", "evidence_refs": [r]})
    assert out["status"] == "rejected" and out["errors"][0]["code"] == "LOCATION_INVALID"
    out = sess.call("submit_claim", {"claim_id": "C-8", "paper_id": "P004", "statement": "s", "evidence_refs": [dict(r, third_party=True)]})
    assert out["status"] == "accepted"


def test_stats_computed_in_code_when_results_given(sess):
    r1 = {"value": 71.4, "uncertainty": 0.6, "unit": "percent", "n": 5, "sd": 1.0}
    r2 = {"value": 68.9, "uncertainty": 0.7, "unit": "percent", "n": 5, "sd": 1.0}
    claim(sess, "C-1", "P004", result=r1)
    claim(sess, "C-2", "P005", result=r2)
    out = sess.call("submit_contradiction", {"contradiction_id": "X-1", "claim_ids": ["C-1", "C-2"], "conflict_type": "direction",
                                             "rationale": "r", "model_confidence": 0.7,
                                             "evidence_refs": [ref(sess.corpus, "P004", 1), ref(sess.corpus, "P005", 1)]})
    assert out["status"] == "accepted" and out["stats"]["overlap"] is False and out["stats"]["direction"] == 1


def reconcile_all(sess, cid, holds_cat=None, holds_refs=None, inspected="P004.S1.p1"):
    for i, cat in enumerate(CATEGORIES):
        if cat == holds_cat:
            args = {"holds": True, "evidence_refs": holds_refs}
        else:
            args = {"no_evidence_found": True, "inspected_anchors": [inspected]}
        out = sess.call("submit_reconciliation", {"reconciliation_id": f"R-{cid}-{cat}", "contradiction_id": cid, "category": cat,
                                                  "explanation": f"{cat} check", **args})
        assert out["status"] == "accepted", out


def test_full_pipeline_labels_gates_experiment(sess):
    two_claims_and_conflict(sess, "X-1")
    gates_g3 = gates.g3_evidence_validity(sess)
    assert gates_g3["pass"], gates_g3
    sess.phase = "ALT_NARRATIVE"
    assert not gates.g4_adversarial_coverage(sess)["pass"]  # no attempts yet
    # category missing -> incomplete
    sess.call("submit_reconciliation", {"reconciliation_id": "R-a", "contradiction_id": "X-1", "category": "population",
                                        "no_evidence_found": True, "inspected_anchors": ["P004.S1.p1"], "explanation": "none"})
    assert sess.label_of("X-1")["label"] == "incomplete"
    # holds without refs, and no_evidence without anchors, are rejected
    assert sess.call("submit_reconciliation", {"reconciliation_id": "R-b", "contradiction_id": "X-1", "category": "baseline", "holds": True,
                                               "explanation": "x"})["status"] == "rejected"
    assert sess.call("submit_reconciliation", {"reconciliation_id": "R-c", "contradiction_id": "X-1", "category": "baseline",
                                               "no_evidence_found": True, "explanation": "x"})["status"] == "rejected"
    for cat in CATEGORIES:
        if cat != "population":
            assert sess.call("submit_reconciliation", {"reconciliation_id": f"R-n-{cat}", "contradiction_id": "X-1", "category": cat,
                                                       "no_evidence_found": True, "inspected_anchors": ["P004.S1.p1", "P005.S1.p1"],
                                                       "explanation": "none"})["status"] == "accepted"
    assert gates.g4_adversarial_coverage(sess)["pass"]
    assert sess.label_of("X-1")["label"] == "genuine_candidate"
    # experiment: needs surviving label + cited held-fixed
    sess.phase = "EXPERIMENT"
    held = [{"condition": "dataset", "value": "CIFAR-10", "evidence_refs": [ref(sess.corpus, "P004", 2)]}]
    exp = {"experiment_id": "EXP-1", "contradiction_ids": ["X-1"], "question": "q", "held_fixed": held, "varied": "augmentation",
           "predicted_outcomes": [{"hypothesis": "H1", "prediction": "a"}, {"hypothesis": "H2", "prediction": "b"}],
           "settles": ["C-1", "C-2"], "data_public": True, "code_public": True}
    out = sess.call("submit_experiment", exp)
    assert out["status"] == "accepted" and out["leverage"]["claims_settled"] == 2 and out["leverage"]["score"] >= 2
    assert gates.g5_experiment_grounding(sess)["pass"]
    # held-fixed with a bad ref is rejected
    bad = dict(exp, experiment_id="EXP-2", held_fixed=[{"condition": "d", "evidence_refs": [dict(ref(sess.corpus, "P004", 2), quote="fabricated sentence not in the paper at all")]}])
    assert sess.call("submit_experiment", bad)["status"] == "rejected"


def test_erratum_reconciliation_needs_erratum_anchor_and_blocks_experiment(sess):
    two_claims_and_conflict(sess, "X-1")
    err = add_erratum(sess.corpus, "P005", "Erratum (test input): Table 2 row 3 of this paper was evaluated on the wrong split and has been corrected.", "test")
    sess.phase = "ALT_NARRATIVE"
    notaerr = sess.call("submit_reconciliation", {"reconciliation_id": "R-e1", "contradiction_id": "X-1", "category": "erratum", "holds": True,
                                                  "explanation": "x", "evidence_refs": [ref(sess.corpus, "P005", 2)]})
    assert notaerr["status"] == "rejected" and notaerr["errors"][0]["code"] == "KIND_MISMATCH"
    good = {"paper_id": "P005", "anchor_id": err.anchor, "kind": "quote", "quote": "Table 2 row 3 of this paper was evaluated on the wrong split"}
    ok = sess.call("submit_reconciliation", {"reconciliation_id": "R-e2", "contradiction_id": "X-1", "category": "erratum", "holds": True,
                                             "explanation": "x", "evidence_refs": [good]})
    assert ok["status"] == "accepted"
    assert sess.label_of("X-1")["label"] == "resolved_by_erratum"
    sess.phase = "EXPERIMENT"
    held = [{"condition": "d", "evidence_refs": [ref(sess.corpus, "P004", 2)]}]
    out = sess.call("submit_experiment", {"experiment_id": "E", "contradiction_ids": ["X-1"], "question": "q", "held_fixed": held, "varied": "v",
                                          "predicted_outcomes": [{"hypothesis": "a", "prediction": "b"}, {"hypothesis": "c", "prediction": "d"}], "settles": ["C-1"]})
    assert out["status"] == "rejected"  # only surviving conflicts get experiments


def test_counter_evidence_turns_reconciled_into_contested(sess):
    two_claims_and_conflict(sess, "X-1")
    sess.phase = "ALT_NARRATIVE"
    reconcile_all(sess, "X-1", holds_cat="dataset_version", holds_refs=[ref(sess.corpus, "P005", 3)])
    assert sess.label_of("X-1")["label"] == "apparent_reconciled"
    out = sess.call("submit_counter_evidence", {"counter_id": "K-1", "reconciliation_id": "R-X-1-dataset_version", "argument": "same version",
                                                "evidence_refs": [ref(sess.corpus, "P004", 3)]})
    assert out["status"] == "accepted" and sess.label_of("X-1")["label"] == "contested"


def test_g3_fails_on_high_rejection_rate(sess):
    claim(sess, "C-1", "P004")
    for i in range(4):  # four items that end rejected
        for _ in range(2):
            sess.call("submit_claim", {"claim_id": f"B-{i}", "paper_id": "P004", "statement": "s",
                                       "evidence_refs": [dict(ref(sess.corpus, "P004"), quote="not a real sentence in this paper whatsoever")]})
    g = gates.g3_evidence_validity(sess)
    assert not g["pass"] and g["details"]["rejection"]["rate"] > 0.2


def test_findings_roundtrip_and_ledger_valid(sess, tmp_path):
    two_claims_and_conflict(sess, "X-1")
    p = sess.save()
    s2 = Session(sess.corpus, tmp_path / "other", None, "SEAL")
    Session.load_findings(s2, p)
    assert s2.reverify_refs()["failed"] == 0 and set(s2.claims) == {"C-1", "C-2"}
    assert verify_ledger(sess.ledger.path, sess.run_dir).ok
