"""popper CLI."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .savant.client import SavantKeyMissing
from .savant.opencode_backend import OpenCodeError


def _p(s: str):
    print(s, flush=True)


def cmd_doctor(a) -> int:
    from .ingest.pdf_parser import doctor
    d = doctor()
    os_ = __import__("os")
    d["savant_backend"] = os_.environ.get("SAVANT_BACKEND") or ("api" if os_.environ.get("SUBQ_API_KEY") else "opencode")
    d["opencode"] = bool(__import__("shutil").which("opencode"))
    _p(json.dumps(d, indent=1))
    return 0


def cmd_corpus_build(a) -> int:
    from .ingest.builder import build_corpus
    from .ingest.sources import arxiv_search
    specs = list(a.source or [])
    if a.query:
        specs += ["arxiv:" + i for i in arxiv_search(a.query, a.max_papers)]
    if a.local:
        specs += [str(p) for p in sorted(Path(a.local).glob("*.pdf"))]
    if not specs:
        _p("no sources: give --source, --query or --local")
        return 2
    c = build_corpus(a.out, specs[: a.max_papers], reuse_raw=a.reuse_raw)
    m = c.manifest
    _p(f"corpus {a.out}: {len(c.docs)} papers, {m['anchor_count']} anchors, {m['tokens_estimated']} tokens (estimated), drops={len(m['drops'])}")
    return 0


def cmd_run(a) -> int:
    from .orchestrator.runner import Runner
    try:
        r = Runner(a.corpus, a.run, max_turns=a.max_turns, backend=a.backend).run(stop_after=a.stop_after)
    except (SavantKeyMissing, OpenCodeError) as e:
        _p(f"BLOCKED: {e}")
        return 3
    _p(json.dumps(r, indent=1))
    return 0 if r["state"] in ("DONE", "INDEX") else 1


def cmd_baseline(a) -> int:
    from .baselines.arms import BaselineRunner
    try:
        r = BaselineRunner(a.strategy, a.corpus, a.run).run()
    except SavantKeyMissing as e:
        _p(f"BLOCKED: {e}")
        return 3
    _p(json.dumps(r, indent=1))
    return 0 if r["state"] == "DONE" else 1


def cmd_verify(a) -> int:
    from .verify.run_verify import verify_run
    r = verify_run(a.run)
    for c in r["checks"]:
        _p(f"[{'PASS' if c['pass'] else 'FAIL'}] {c['check']} {c['detail']}")
    _p("VERIFY " + ("PASS" if r["pass"] else "FAIL"))
    return 0 if r["pass"] else 1


def cmd_report(a) -> int:
    from .report.build import build_report
    _p(str(build_report(a.run, a.out)))
    return 0


def cmd_mcp(a) -> int:
    from .mcp_server.server import serve_stdio
    serve_stdio(a.corpus, a.run, a.phase)
    return 0


def cmd_bench(a) -> int:
    from .bench import ground_truth as gt
    from .bench.score import score, score_gt5
    from .corpus.model import Corpus
    if a.what == "plant":
        labels = gt.plant(a.corpus, a.out, a.n)
        _p(f"planted corpus {a.out}: {len(labels['items'])} planted items (all labelled planted); labels frozen")
    elif a.what == "gt5":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        g = gt.make_gt5(a.corpus)
        (out / "gt5.json").write_text(json.dumps(g, indent=1))
        gt.freeze(out / "gt5.json")
        res = score_gt5(g, Corpus.load(a.corpus))
        (out / "gt5_results.json").write_text(json.dumps(res, indent=1))
        _p(f"GT-5: {res['traps_rejected']}/{res['traps']} traps rejected, {res['controls_accepted']}/{res['controls']} valid controls accepted")
        if a.run:
            (Path(a.run) / "benchmark.json").write_text(json.dumps({"GT-5_verifier": res, "conditions_A_to_E": "[measured] not run: SUBQ_API_KEY not set"}, indent=1))
        return 0 if res["traps_rejected"] == res["traps"] and res["controls_accepted"] == res["controls"] else 1
    elif a.what == "score":
        r = score(Path(a.run) / "findings.json", a.labels, Path(a.run) / "rejections.jsonl", Path(a.run) / "ledger.jsonl")
        _p(json.dumps(r, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="popper")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("doctor").set_defaults(fn=cmd_doctor)
    c = sp.add_parser("corpus")
    cs = c.add_subparsers(dest="sub", required=True)
    b = cs.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--source", action="append", help="arxiv:ID | arxivpdf:ID | pmc:ID | biorxiv:DOI | medrxiv:DOI | openreview:ID | file.pdf")
    b.add_argument("--query")
    b.add_argument("--local")
    b.add_argument("--max-papers", type=int, default=140)
    b.add_argument("--reuse-raw")
    b.set_defaults(fn=cmd_corpus_build)
    r = sp.add_parser("run")
    r.add_argument("--corpus", required=True)
    r.add_argument("--run", required=True)
    r.add_argument("--stop-after", choices=["index"])
    r.add_argument("--max-turns", type=int, default=40)
    r.add_argument("--backend", choices=["opencode", "api"], help="default: opencode (keyless) unless SUBQ_API_KEY is set; env SAVANT_BACKEND also works")
    r.set_defaults(fn=cmd_run)
    bl = sp.add_parser("baseline")
    bl.add_argument("--corpus", required=True)
    bl.add_argument("--run", required=True)
    bl.add_argument("--strategy", required=True, choices=["fts5-4k", "vector", "mapreduce", "pairwise"])
    bl.set_defaults(fn=cmd_baseline)
    v = sp.add_parser("verify")
    v.add_argument("--run", required=True)
    v.set_defaults(fn=cmd_verify)
    rp = sp.add_parser("report")
    rp.add_argument("--run", required=True)
    rp.add_argument("--out")
    rp.set_defaults(fn=cmd_report)
    m = sp.add_parser("mcp")
    m.add_argument("--stdio", action="store_true", required=True)
    m.add_argument("--corpus")
    m.add_argument("--run")
    m.add_argument("--phase", default="auto", choices=["auto", "INGEST", "INDEX", "CONTRADICTION", "ALT_NARRATIVE", "EXPERIMENT", "SEAL"])
    m.set_defaults(fn=cmd_mcp)
    be = sp.add_parser("bench")
    be.add_argument("what", choices=["plant", "gt5", "score"])
    be.add_argument("--corpus")
    be.add_argument("--out")
    be.add_argument("--run")
    be.add_argument("--labels")
    be.add_argument("-n", type=int, default=3)
    be.set_defaults(fn=cmd_bench)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
