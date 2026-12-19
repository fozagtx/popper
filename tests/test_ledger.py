import json

import pytest

from popper.ledger.chain import Ledger
from popper.ledger.verify import verify_ledger


def make(tmp_path):
    art = tmp_path / "a.txt"
    art.write_text("artifact v1")
    L = Ledger(tmp_path)
    L.append("run_started", state_to="INIT", payload={"x": 1}, artifacts=[art])
    L.transition("INGEST")
    L.transition("INDEX", payload={"g": 1})
    L.transition("CONTRADICTION")
    L.append("model_call", payload={"n": 1}, usage={"prompt_tokens": 10, "cached_tokens": 0, "completion_tokens": 2})
    L.transition("ALT_NARRATIVE")
    return L


def lines(p):
    return p.read_text().splitlines()


def test_clean_chain_verifies(tmp_path):
    L = make(tmp_path)
    r = verify_ledger(L.path)
    assert r.ok and r.entries == 6


def test_edit_detected_first_bad(tmp_path):
    L = make(tmp_path)
    ls = lines(L.path)
    e = json.loads(ls[2])
    e["payload_sha256"] = "0" * 64
    ls[2] = json.dumps(e, sort_keys=True)
    L.path.write_text("\n".join(ls) + "\n")
    r = verify_ledger(L.path)
    assert not r.ok and r.first_bad_seq == 2 and "edited" in r.reason


def test_deletion_detected(tmp_path):
    L = make(tmp_path)
    ls = lines(L.path)
    del ls[3]
    L.path.write_text("\n".join(ls) + "\n")
    r = verify_ledger(L.path)
    assert not r.ok and r.first_bad_seq == 3  # sequence discontinuity at the record that took its place


def test_reorder_detected(tmp_path):
    L = make(tmp_path)
    ls = lines(L.path)
    ls[2], ls[3] = ls[3], ls[2]
    L.path.write_text("\n".join(ls) + "\n")
    r = verify_ledger(L.path)
    assert not r.ok and r.first_bad_seq == 2


def test_tail_truncation_is_chain_valid_but_head_changes(tmp_path):
    L = make(tmp_path)
    head = verify_ledger(L.path).head
    ls = lines(L.path)[:-1]
    L.path.write_text("\n".join(ls) + "\n")
    r = verify_ledger(L.path)
    assert r.ok and r.head != head  # detection relies on the recorded head hash (printed by verify / report)


def test_artifact_modified_detected(tmp_path):
    L = make(tmp_path)
    (tmp_path / "a.txt").write_text("artifact v2")
    r = verify_ledger(L.path)
    assert not r.ok and r.first_bad_seq == 0 and "artifact hash mismatch" in r.reason


def test_illegal_transition_rejected_on_write_and_on_replay(tmp_path):
    L = make(tmp_path)
    with pytest.raises(ValueError):
        L.transition("SEAL")
    # forge a self-consistent but illegal record: recompute hashes so only the transition table catches it
    from popper.ledger.chain import entry_hash
    ls = lines(L.path)
    e = json.loads(ls[-1])
    e2 = {**e, "seq": e["seq"] + 1, "prev_hash": e["entry_hash"], "state_from": e["state_to"], "state_to": "DONE", "event": "forged"}
    e2["entry_hash"] = entry_hash(e2)
    L.path.write_text("\n".join(ls + [json.dumps(e2, sort_keys=True)]) + "\n")
    r = verify_ledger(L.path)
    assert not r.ok and "illegal transition" in r.reason


def test_resume_appends_to_existing_chain(tmp_path):
    L = make(tmp_path)
    L2 = Ledger(tmp_path)
    L2.transition("EXPERIMENT")
    assert verify_ledger(L.path).ok
