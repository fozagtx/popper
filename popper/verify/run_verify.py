"""`popper verify`: recompute everything checkable offline. Exit non-zero on any failure."""
from __future__ import annotations

import json
from pathlib import Path

from ..corpus.model import Corpus
from ..ledger.verify import verify_ledger
from ..mcp_server.session import Session
from ..orchestrator import experiments as xp
from ..orchestrator import narrative
from ..util import sha256_file, sha256_text
from ..verify import stats as st
from ..verify.refs import EvidenceRef, verify_ref


def verify_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    checks: list[dict] = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    lr = verify_ledger(run_dir / "ledger.jsonl", run_dir)
    add("ledger hash chain, sequence, transitions, artifact hashes", lr.ok,
        f"{lr.entries} entries, head {lr.head[:16]}" if lr.ok else f"first bad record seq={lr.first_bad_seq}: {lr.reason}")
    meta = json.loads((run_dir / "run.json").read_text())
    corpus_dir = (run_dir / meta["corpus_dir"]).resolve()
    corpus = Corpus.load(corpus_dir)
    # raw documents re-hash
    bad_raw = []
    for pid, d in corpus.docs.items():
        p = (corpus_dir / d.raw_path)
        if not p.exists() or sha256_file(p) != d.raw_sha256:
            bad_raw.append(pid)
    add("raw documents re-hash", not bad_raw, f"{len(corpus.docs)} documents" if not bad_raw else f"mismatch: {bad_raw}")
    # manifest vs packed
    packed = (corpus_dir / "packed.txt").read_text()
    m = json.loads((corpus_dir / "manifest.json").read_text())
    add("packed.txt hash equals manifest", sha256_text(packed) == m["packed_sha256"])
    body = {k: v for k, v in m.items() if k != "manifest_sha256"}
    add("manifest hash recomputes", sha256_text(json.dumps(body, sort_keys=True)) == m["manifest_sha256"])
    fpath = run_dir / "findings.json"
    if fpath.exists():
        sess = Session(corpus, run_dir, None, "SEAL")
        Session.load_findings(sess, fpath)
        rr = sess.reverify_refs()
        add("all evidence refs re-verify against raw corpus", rr["failed"] == 0, f"{rr['checked']} refs, {rr['failed']} failed")
        saved = json.loads(fpath.read_text())
        add("labels recompute from decision table", {k: v["label"] for k, v in sess.labels().items()} ==
            {k: v["label"] for k, v in saved["labels"].items()})
        lev_ok = all(xp.leverage(e["settles"], {c: sess.claims[c]["paper_id"] for c in sess.claims}, sess.graph["cited_by"])["score"]
                     == e["leverage"]["score"] for e in sess.experiments.values())
        add("experiment leverage recomputes", lev_ok)
        stats_ok = True
        for cid, c in sess.contradictions.items():
            r = [sess.claims[x].get("result") for x in c["claim_ids"][:2]]
            if all(r) and r[0].get("unit") == r[1].get("unit"):
                a_, b_ = [{k: v for k, v in x.items() if v is not None and k != "unit"} for x in r]
                stats_ok &= st.compare_results(a_, b_) == c["stats"]
        add("contradiction statistics recompute", stats_ok)
    else:
        add("findings present", True, "no findings.json (run stopped before model phases)")
    ok = all(c["pass"] for c in checks)
    return {"pass": ok, "checks": checks, "ledger_head": lr.head, "ledger_entries": lr.entries}
