"""Ingest, anchors, packer/budget, retrievers, staged run + verify, report, CLI: all on the real corpus."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from popper.corpus.graph import build_citation_graph, citation_order
from popper.corpus.model import CELL_RE, Corpus
from popper.corpus.packer import pack
from popper.ingest.builder import parse_integrity
from popper.ingest.latex_parser import parse_latex_dir
from popper.ingest.pdf_parser import parse_pdf
from popper.orchestrator import gates
from tests.conftest import CORPUS_DIR


def test_latex_parse_tables_appendix_anchors(corpus):
    d = corpus.docs["P004"]  # Dataset Condensation with Distribution Matching (real LaTeX source)
    kinds = {b.kind for b in d.blocks}
    assert {"para", "table", "caption", "bib"} <= kinds
    tables = [b for b in d.blocks if b.kind == "table"]
    assert tables and all(len({len(r) for r in t.table["rows"]}) == 1 for t in tables)  # rectangular cell grids
    assert any(".APP." in b.anchor for b in d.blocks)  # appendix anchors
    cell = next(b for b in tables if any("±" in c for r in b.table["rows"] for c in r))
    r = corpus.resolve(cell.anchor + ".r2.c3")
    assert r.kind == "table_cell" and r.header_path and CELL_RE.match(r.anchor)


def test_anchors_unique_resolvable_and_papers_hashed(corpus):
    anchors = corpus.all_anchors()
    assert len(anchors) == len(set(anchors)) > 1000
    assert all(corpus.resolve(a) for a in anchors[:400])
    assert parse_integrity(corpus)["pass"]
    for d in corpus.docs.values():
        assert len(d.raw_sha256) == 64 and (CORPUS_DIR / d.raw_path).exists()


def test_pdf_parser_real_pdf_pages_bbox_tables():
    pdf = CORPUS_DIR / "raw" / "pdf" / "2301.07014.pdf"
    d = parse_pdf(pdf, "P900", {"type": "arxiv", "id": "2301.07014"})
    assert d.pages and d.pages_with_text / d.pages >= 0.95
    paras = [b for b in d.blocks if b.kind == "para"]
    assert paras and all(b.page and b.bbox and len(b.bbox) == 4 for b in paras)
    assert re.search(r"(?i)dataset distillation", d.title)


def test_citation_graph_order_earlier_work_first(corpus):
    g = build_citation_graph(corpus)
    assert "P001" in g["cites"]["P002"]  # DC (2020) cites Dataset Distillation (2018)
    order = citation_order(corpus, g)
    assert order.index("P001") < order.index("P002") < order.index("P006")
    assert sorted(order) == sorted(corpus.docs)


def test_packer_budget_manager_logs_every_drop(corpus_copy):
    c = Corpus.load(corpus_copy)
    full = pack(c)
    assert full["drops"] == [] and full["lossless"] is True and full["tokens_estimated"] <= 3_800_000
    small = pack(c, max_tokens=int(full["tokens_estimated"] * 0.95))
    assert [d["what"] for d in small["drops"]][0] == "bibliographies" and small["lossless"] is False
    tiny = pack(c, max_tokens=int(full["tokens_estimated"] * 0.5))
    whats = [d["what"] for d in tiny["drops"]]
    assert whats[:2] == ["bibliographies", "acknowledgements"] and "paper" in whats
    assert tiny["tokens_estimated"] <= int(full["tokens_estimated"] * 0.5)
    assert all("tokens_saved" in d for d in tiny["drops"])
    assert set(tiny["order"]) < set(full["order"]) and "context reduced" in tiny["disclosure"]


def test_packed_format_and_manifest_hash(corpus):
    packed = (CORPUS_DIR / "packed.txt").read_text()
    assert re.search(r'=== PAPER P004 \| arxiv:2110\.04181 \| "Dataset Condensation with Distribution Matching" \| SHA-256 [0-9a-f]{12}', packed)
    assert re.search(r"^\[P004\.S\d[^\]]*\.p\d+\] ", packed, re.M) and re.search(r"^r1: ", packed, re.M) and "cols: " in packed
    m = corpus.manifest
    from popper.util import sha256_text
    assert sha256_text(packed) == m["packed_sha256"] and m["token_label"].startswith("estimated")


def test_g1_g2_pass_on_real_corpus(corpus):
    assert gates.g1_parse_integrity(corpus)["pass"] and gates.g2_corpus_readiness(corpus)["pass"]


def test_retrievers_find_right_paper_for_known_phrase(corpus):
    from popper.baselines.retrievers import Fts5Retriever, VectorRetriever
    q = "distribution matching maximum mean discrepancy random embedding spaces condensed synthetic set"
    for r in (Fts5Retriever(corpus), VectorRetriever(corpus)):
        hits = r.search(q, 5)
        assert hits and any(h.paper_id == "P004" for h in hits)
    f = Fts5Retriever(corpus)
    assert all(len(c.text) <= 4096 + 10 for c in f.chunks)


def test_staged_run_verify_and_tamper(corpus_copy, tmp_path):
    from popper.orchestrator.runner import Runner
    from popper.verify.run_verify import verify_run
    run = tmp_path / "run"
    out = Runner(corpus_copy, run).run(stop_after="index")
    assert out["state"] == "INDEX" and out["model_calls"] == 0
    assert verify_run(run)["pass"]
    # tamper: edit the packed corpus after the run
    p = corpus_copy / "packed.txt"
    p.write_text(p.read_text().replace("Dataset", "Dataxet", 1))
    res = verify_run(run)
    assert not res["pass"] and any(not c["pass"] for c in res["checks"])


def test_run_without_key_fails_fast_before_any_work(tmp_path, monkeypatch):
    monkeypatch.delenv("SUBQ_API_KEY", raising=False)
    env = {k: v for k, v in os.environ.items() if k != "SUBQ_API_KEY"}
    r = subprocess.run([sys.executable, "-m", "popper.cli", "run", "--backend", "api", "--corpus", str(CORPUS_DIR), "--run", str(tmp_path / "r")],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 3 and "SUBQ_API_KEY not set" in r.stdout
    assert not (tmp_path / "r" / "ledger.jsonl").exists()


def test_live_client_refuses_without_key(monkeypatch):
    from popper.savant.client import LiveSavantClient, SavantKeyMissing
    monkeypatch.delenv("SUBQ_API_KEY", raising=False)
    with pytest.raises(SavantKeyMissing):
        LiveSavantClient()


def test_report_is_self_contained(corpus_copy, tmp_path):
    from popper.orchestrator.runner import Runner
    from popper.report.build import build_report
    run = tmp_path / "run"
    Runner(corpus_copy, run).run(stop_after="index")
    html = build_report(run).read_text()
    assert "cytoscape" in html.lower() and "BLOCKED" in html and "verify" in html
    assert not re.search(r'<script[^>]+src=|<link[^>]+href=["\']http', html)  # no external resources
