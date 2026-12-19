"""GT-5 citation-trap set: wrong anchors and altered quotes injected into refs drawn from the REAL corpus."""
import json

from popper.bench.ground_truth import make_gt5
from popper.bench.score import score_gt5


def test_all_injected_bad_refs_rejected_and_all_controls_accepted(corpus):
    gt5 = make_gt5(corpus.root)
    assert len(gt5["traps"]) == 50 and len(gt5["controls"]) == 50
    res = score_gt5(gt5, corpus)
    assert res["missed_traps"] == [], res["missed_traps"]
    assert res["traps_rejected"] == 50
    assert res["false_rejections"] == [], res["false_rejections"]
    assert res["controls_accepted"] == 50
    # every trap type was exercised
    assert set(res["by_type"]) == {"nonexistent_anchor", "wrong_paper", "altered_number", "altered_word", "wrong_cell", "wrong_unit", "fabricated_quote"}


def test_gt5_is_deterministic(corpus):
    assert json.dumps(make_gt5(corpus.root), sort_keys=True) == json.dumps(make_gt5(corpus.root), sort_keys=True)
