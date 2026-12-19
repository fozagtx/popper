from popper.orchestrator import experiments as xp
from popper.orchestrator.gates import g4_adversarial_coverage
from popper.orchestrator.narrative import SURVIVING, label_contradiction
from popper.orchestrator.schemas import CATEGORIES


def rec(rid, cat, holds=False, none=False, refs=("E-1",), erratum=False):
    return {"reconciliation_id": rid, "category": cat, "holds": holds, "no_evidence_found": none,
            "verified_refs": list(refs) if holds else [], "erratum_ref": erratum}


def all_none(except_cat=None):
    return [rec(f"R-{c}", c, none=True) for c in CATEGORIES if c != except_cat]


def test_row1_verified_reconciliation_no_counter_is_apparent():
    r = all_none("dataset_version") + [rec("R-ds", "dataset_version", holds=True)]
    assert label_contradiction(r, [])["label"] == "apparent_reconciled"


def test_row2_verified_with_verified_counter_is_contested():
    r = all_none("dataset_version") + [rec("R-ds", "dataset_version", holds=True)]
    out = label_contradiction(r, [{"reconciliation_id": "R-ds", "verified_refs": ["E-9"]}])
    assert out["label"] == "contested" and out["label"] in SURVIVING


def test_counter_without_verified_refs_does_not_count():
    r = all_none("dataset_version") + [rec("R-ds", "dataset_version", holds=True)]
    assert label_contradiction(r, [{"reconciliation_id": "R-ds", "verified_refs": []}])["label"] == "apparent_reconciled"


def test_row3_none_found_all_categories_is_genuine_candidate():
    assert label_contradiction(all_none(), [])["label"] == "genuine_candidate"


def test_row4_erratum_resolves():
    r = all_none("erratum") + [rec("R-err", "erratum", holds=True, erratum=True)]
    assert label_contradiction(r, [])["label"] == "resolved_by_erratum"


def test_missing_category_is_incomplete_not_genuine():
    r = all_none("population")
    out = label_contradiction(r, [])
    assert out["label"] == "incomplete" and "population" in out["why"]


def test_second_surviving_reconciliation_keeps_apparent():
    r = all_none("dataset_version") + [rec("R-a", "dataset_version", holds=True), rec("R-b", "preprocessing", holds=True, refs=("E-2",))]
    out = label_contradiction([x for x in r if not (x["category"] == "preprocessing" and x["no_evidence_found"])],
                              [{"reconciliation_id": "R-a", "verified_refs": ["E-9"]}])
    assert out["label"] == "apparent_reconciled"


def test_leverage_and_cost():
    cited_by = {"P1": ["P3", "P4"], "P2": ["P4", "P5"]}
    lev = xp.leverage(["C1", "C2"], {"C1": "P1", "C2": "P2"}, cited_by)
    assert lev["claims_settled"] == 2 and lev["downstream_papers"] == 3 and lev["score"] == 5
    assert xp.cost_class(True, True) == "low" and xp.cost_class(True, False) == "medium" and xp.cost_class(False, False) == "high"
    ranked = xp.rank([{"experiment_id": "b", "leverage": {"score": 2}}, {"experiment_id": "a", "leverage": {"score": 7}}])
    assert [e["experiment_id"] for e in ranked] == ["a", "b"]
