import json

import pytest

from popper.bench.bootstrap import bootstrap_ci
from popper.bench.ground_truth import plant
from popper.bench.score import anchors_match, load_labels
from popper.corpus.model import Corpus
from tests.conftest import CORPUS_DIR


def test_bootstrap_ci_properties():
    r = bootstrap_ci([1.0] * 10 + [0.0] * 10)
    assert r["mean"] == 0.5 and r["lo"] < 0.5 < r["hi"] and r["n"] == 20
    assert bootstrap_ci([1.0] * 5) == {"mean": 1.0, "lo": 1.0, "hi": 1.0, "n": 5}
    assert bootstrap_ci([])["n"] == 0
    assert bootstrap_ci([1, 0, 1, 1, 0], seed=3) == bootstrap_ci([1, 0, 1, 1, 0], seed=3)


def test_anchor_matching():
    assert anchors_match("P1.S2.T3.r4.c2", "P1.S2.T3") and anchors_match("P1.S2.T3", "P1.S2.T3.r4.c2")
    assert not anchors_match("P1.S2.T3", "P1.S2.T30") and not anchors_match("P1.S2.p1", "P1.S2.p2")


def test_planted_corpus_labelled_frozen_and_resolvable(corpus, tmp_path):
    out = tmp_path / "planted"
    labels = plant(CORPUS_DIR, out, n_each=2)
    c = Corpus.load(out)
    assert all(i["planted"] for i in labels["items"]) and {i["set"] for i in labels["items"]} == {"GT-2", "GT-3", "GT-4"}
    planted_docs = [d for d in c.docs.values() if d.planted]
    assert planted_docs and all(d.title.startswith("[PLANTED]") for d in planted_docs)
    assert not any(d.planted for pid, d in corpus.docs.items())  # real corpus untouched
    for it in labels["items"]:
        assert c.resolve(it["a_anchor"]) and c.resolve(it["b_anchor"])  # a: real cell, b: planted paragraph
        assert not c.docs[c.resolve(it["a_anchor"]).paper_id].planted and c.docs[c.resolve(it["b_anchor"]).paper_id].planted
        if it["label"] == "reconcilable":
            assert c.resolve(it["reconciler"]) is not None
    # GT-4: reconciler lives in a different (third) paper than either claim
    gt4 = [i for i in labels["items"] if i["set"] == "GT-4"][0]
    assert gt4["reconciler"].split(".")[0] not in (gt4["a_anchor"].split(".")[0], gt4["b_anchor"].split(".")[0])
    # labels are hash-frozen: modifying them is detected
    assert load_labels(out / "labels.json")
    lab = json.loads((out / "labels.json").read_text())
    lab["items"][0]["label"] = "reconcilable"
    (out / "labels.json").write_text(json.dumps(lab, indent=1))
    with pytest.raises(ValueError):
        load_labels(out / "labels.json")


def test_planted_corpus_passes_run_verify(corpus, tmp_path):
    from popper.orchestrator.runner import Runner
    from popper.verify.run_verify import verify_run
    out = tmp_path / "planted"
    plant(CORPUS_DIR, out, n_each=1)
    Runner(out, tmp_path / "run").run(stop_after="index")
    assert verify_run(tmp_path / "run")["pass"]
