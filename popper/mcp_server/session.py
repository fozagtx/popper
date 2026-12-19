"""Session: the integrity boundary. Holds corpus, accepted findings, rejection log and the ledger.

Every proposal passes through here; a failing ref rejects the whole submission with a structured error.
Tool access per phase is built from the @tool_access decorator, so the allowlist cannot drift from the code.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, ValidationError

from ..corpus.graph import build_citation_graph
from ..corpus.model import Corpus, paper_of
from ..ledger.chain import Ledger
from ..orchestrator import experiments as xp
from ..orchestrator import narrative
from ..orchestrator.schemas import (CATEGORIES, AnchorIn, ClaimIn, ContradictionIn, CorpusAddSourceIn, CorpusCreateIn,
                                    CounterEvidenceIn, EmptyIn, ExperimentIn, MethodDifferenceIn, ReconciliationIn,
                                    ReportIn)
from ..util import sha256_text
from ..verify import stats as st
from ..verify.refs import EvidenceRef, verify_ref

TOOLS: dict[str, dict] = {}  # name -> {phases, model, doc}


def tool_access(*phases: str, model: type[BaseModel], doc: str):
    def deco(fn: Callable):
        TOOLS[fn.__name__.removeprefix("tool_")] = {"phases": set(phases), "model": model, "doc": doc, "fn": fn.__name__}
        return fn
    return deco


def allowed_tools(phase: str) -> list[str]:
    return sorted(n for n, t in TOOLS.items() if phase in t["phases"])


class Session:
    def __init__(self, corpus: Corpus, run_dir: str | Path, ledger: Ledger | None = None, phase: str = "CONTRADICTION"):
        self.corpus = corpus
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = ledger
        self.phase = phase
        self.refs: dict[str, dict] = {}
        self._ref_index: dict[tuple, str] = {}
        self.claims: dict[str, dict] = {}
        self.contradictions: dict[str, dict] = {}
        self.method_diffs: dict[str, dict] = {}
        self.reconciliations: dict[str, dict] = {}
        self.counters: dict[str, dict] = {}
        self.experiments: dict[str, dict] = {}
        self.attempts: dict[str, int] = {}
        self.stats = {"submitted": 0, "accepted": 0, "rejected": 0}
        self.rejections_path = self.run_dir / "rejections.jsonl"
        self.graph = build_citation_graph(corpus)
        self.executor_hooks: dict[str, Callable] = {}

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict | None = None) -> dict:
        spec = TOOLS.get(name)
        if spec is None:
            return {"status": "error", "errors": [{"code": "UNKNOWN_TOOL", "detail": name}]}
        if self.phase not in spec["phases"]:
            return {"status": "error", "errors": [{"code": "TOOL_NOT_ALLOWED",
                    "detail": f"{name} is not available in phase {self.phase}; allowed: {allowed_tools(self.phase)}"}]}
        try:
            parsed = spec["model"].model_validate(args or {})
        except ValidationError as e:
            return self._reject(name, args or {}, [{"code": "SCHEMA", "detail": str(e)[:1500]}], item_id=None)
        return getattr(self, spec["fn"])(parsed)

    # ------------------------------------------------------------------ helpers
    def _log(self, event: str, payload: dict):
        if self.ledger:
            self.ledger.append(event, phase=self.phase, actor="mcp", payload=payload)

    def _reject(self, tool: str, submission: dict, errors: list[dict], item_id: str | None) -> dict:
        self.stats["rejected"] += 1
        rec = {"tool": tool, "phase": self.phase, "item_id": item_id, "errors": errors, "submission": submission}
        with open(self.rejections_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        self._log("submission_rejected", {"tool": tool, "item_id": item_id, "errors": errors, "submission_sha256": sha256_text(json.dumps(submission, sort_keys=True, default=str))})
        return {"status": "rejected", "item_id": item_id, "errors": errors,
                "hint": "Fix every listed ref and resubmit once with the same id; a second rejection is final."}

    def _begin(self, item_id: str, tool: str, submission: dict):
        n = self.attempts.get(item_id, 0)
        if n >= 2:
            return self._reject(tool, submission, [{"code": "REPAIR_EXHAUSTED", "detail": f"{item_id} was already resubmitted once"}], item_id)
        self.attempts[item_id] = n + 1
        self.stats["submitted"] += 1 if n == 0 else 0
        return None

    def _accept(self, tool: str, item_id: str, record: dict) -> dict:
        self.stats["accepted"] += 1
        self._log("submission_accepted", {"tool": tool, "item_id": item_id, "record_sha256": sha256_text(json.dumps(record, sort_keys=True, default=str))})
        return {"status": "accepted", "item_id": item_id, **{k: v for k, v in record.items() if k in ("ref_ids", "label", "stats", "warnings", "leverage")}}

    def _resolve_refs(self, items: list, claim_paper: str | None = None) -> tuple[list[str], list[dict]]:
        ids, errors = [], []
        for it in items:
            if isinstance(it, str):
                if it in self.refs:
                    ids.append(it)
                else:
                    errors.append({"code": "REF_NOT_FOUND", "detail": f"evidence id {it} has not been registered", "ref": it})
                continue
            ref: EvidenceRef = it
            errs, info = verify_ref(ref, self.corpus, claim_paper)
            if errs:
                errors.extend(e.model_dump() for e in errs)
                continue
            key = (ref.anchor_id, " ".join(ref.quote.split()))
            if key not in self._ref_index:
                rid = f"E-{len(self.refs) + 1:04d}"
                d = ref.model_dump()
                d.update(ref_id=rid, match_mode=info.get("match_mode", "exact"), verified=True)
                self.refs[rid] = d
                self._ref_index[key] = rid
            ids.append(self._ref_index[key])
        return ids, errors

    def _ref_papers(self, ref_ids: list[str]) -> set[str]:
        return {self.refs[r]["paper_id"] for r in ref_ids}

    # ------------------------------------------------------------------ INGEST / INDEX tools
    @tool_access("INGEST", model=CorpusCreateIn, doc="Create a corpus from a query, seed paper, or local folder.")
    def tool_corpus_create(self, a: CorpusCreateIn) -> dict:
        from ..ingest.builder import build_corpus
        from ..ingest.sources import arxiv_search
        specs: list[str] = []
        if a.query:
            specs += ["arxiv:" + i for i in arxiv_search(a.query, a.max_papers)]
        if a.seed:
            specs.append(a.seed)
        if a.local_folder:
            specs += [str(p) for p in sorted(Path(a.local_folder).glob("*.pdf"))]
        if not specs:
            return {"status": "error", "errors": [{"code": "NO_SOURCES", "detail": "give query, seed or local_folder"}]}
        c = build_corpus(a.corpus_dir, specs[: a.max_papers])
        self.corpus = c
        self._log("corpus_created", {"dir": a.corpus_dir, "papers": len(c.docs)})
        return {"status": "ok", "papers": len(c.docs), "tokens_estimated": c.manifest["tokens_estimated"]}

    @tool_access("INGEST", model=CorpusAddSourceIn, doc="Add a PDF, arXiv ID, PMC/bioRxiv/OpenReview id and record its hash.")
    def tool_corpus_add_source(self, a: CorpusAddSourceIn) -> dict:
        from ..corpus.packer import pack
        from ..ingest.builder import ingest_record
        from ..ingest.sources import fetch
        rec = fetch(a.spec, self.corpus.root / "raw")
        doc = ingest_record(self.corpus, rec)
        pack(self.corpus, self.corpus.root)
        self._log("source_added", {"spec": a.spec, "paper_id": doc.paper_id, "sha256": rec.sha256})
        return {"status": "ok", "paper_id": doc.paper_id, "sha256": rec.sha256, "title": doc.title}

    @tool_access("INDEX", model=EmptyIn, doc="Document counts, parse failures, token count, budget.")
    def tool_corpus_status(self, a: EmptyIn) -> dict:
        from ..ingest.builder import parse_integrity
        m = self.corpus.manifest
        return {"status": "ok", "papers": len(self.corpus.docs), "tokens_estimated": m.get("tokens_estimated"),
                "token_label": m.get("token_label"), "window": m.get("window"), "drops": m.get("drops", []),
                "parse": parse_integrity(self.corpus), "anchor_count": m.get("anchor_count")}

    @tool_access("INDEX", model=AnchorIn, doc="Resolve an anchor to exact text, page and bounding box (read-only).")
    def tool_anchor_lookup(self, a: AnchorIn) -> dict:
        r = self.corpus.resolve(a.anchor_id)
        if r is None:
            return {"status": "error", "errors": [{"code": "REF_NOT_FOUND", "detail": a.anchor_id}]}
        return {"status": "ok", "anchor_id": a.anchor_id, "paper_id": r.paper_id, "kind": r.kind, "text": r.text,
                "page": r.page, "bbox": r.block.bbox, "header_path": r.header_path, "caption": r.caption}

    @tool_access("CONTRADICTION", "ALT_NARRATIVE", "EXPERIMENT", model=AnchorIn,
                 doc="Return an anchor with neighbouring blocks for context inspection (read-only).")
    def tool_read_anchor(self, a: AnchorIn) -> dict:
        r = self.corpus.resolve(a.anchor_id)
        if r is None:
            return {"status": "error", "errors": [{"code": "REF_NOT_FOUND", "detail": a.anchor_id}]}
        nb = self.corpus.neighbours(a.anchor_id, a.neighbours)
        from ..corpus.packer import render_block
        return {"status": "ok", "anchor_id": a.anchor_id, "text": r.text, "page": r.page, "header_path": r.header_path,
                "context": [render_block(b)[:1500] for b in nb]}

    # ------------------------------------------------------------------ CONTRADICTION tools
    @tool_access("CONTRADICTION", model=ClaimIn, doc="Propose an empirical claim with conditions and evidence refs.")
    def tool_submit_claim(self, a: ClaimIn) -> dict:
        sub = a.model_dump()
        if (rej := self._begin(a.claim_id, "submit_claim", sub)):
            return rej
        errors = []
        if a.paper_id not in self.corpus.docs:
            errors.append({"code": "UNKNOWN_CORPUS", "detail": f"paper {a.paper_id} not in corpus"})
        if a.claim_id in self.claims:
            errors.append({"code": "DUPLICATE_ID", "detail": a.claim_id})
        ref_ids, ref_errs = self._resolve_refs(a.evidence_refs, a.paper_id)
        errors += ref_errs
        if errors:
            return self._reject("submit_claim", sub, errors, a.claim_id)
        rec = {**sub, "evidence_refs": ref_ids, "ref_ids": ref_ids, "phase": self.phase}
        self.claims[a.claim_id] = rec
        return self._accept("submit_claim", a.claim_id, rec)

    def _sides(self, claim_ids: list[str]):
        missing = [c for c in claim_ids if c not in self.claims]
        return missing

    @tool_access("CONTRADICTION", "ALT_NARRATIVE", model=ContradictionIn,
                 doc="Propose a conflict between accepted claims with evidence refs (adversarial origin allowed in ALT_NARRATIVE).")
    def tool_submit_contradiction(self, a: ContradictionIn) -> dict:
        sub = a.model_dump()
        if (rej := self._begin(a.contradiction_id, "submit_contradiction", sub)):
            return rej
        errors = []
        if a.contradiction_id in self.contradictions:
            errors.append({"code": "DUPLICATE_ID", "detail": a.contradiction_id})
        miss = self._sides(a.claim_ids)
        if miss:
            errors.append({"code": "REF_NOT_FOUND", "detail": f"unknown claim ids {miss}"})
        ref_ids, ref_errs = self._resolve_refs(a.evidence_refs)
        errors += ref_errs
        if not miss and not ref_errs:
            have = self._ref_papers(ref_ids)
            for cid in a.claim_ids:  # at least one verified ref per side
                if self.claims[cid]["paper_id"] not in have:
                    errors.append({"code": "LOCATION_INVALID", "detail": f"no verified evidence ref from {self.claims[cid]['paper_id']} (claim {cid})"})
        if errors:
            return self._reject("submit_contradiction", sub, errors, a.contradiction_id)
        stats_out, warnings = self._stats(a)
        rec = {**sub, "evidence_refs": ref_ids, "ref_ids": ref_ids, "stats": stats_out, "warnings": warnings,
               "origin": "adversarial" if self.phase == "ALT_NARRATIVE" else "contradiction_phase", "phase": self.phase}
        self.contradictions[a.contradiction_id] = rec
        if self.phase == "ALT_NARRATIVE":
            self._log("backedge_proposal", {"contradiction_id": a.contradiction_id})
        return self._accept("submit_contradiction", a.contradiction_id, rec)

    def _stats(self, a: ContradictionIn) -> tuple[dict, list[str]]:
        """Code-computed comparison of the first two claims' numeric results (interval overlap, effect size, power)."""
        r = [self.claims[c].get("result") for c in a.claim_ids[:2]]
        if not all(r):
            return {}, []
        a_, b_ = [{k: v for k, v in x.items() if v is not None and k != "unit"} for x in r]
        if r[0].get("unit") != r[1].get("unit"):
            return {}, ["result units differ; stats not computed"]
        out = st.compare_results(a_, b_)
        warn = []
        if a.conflict_type == "direction" and out["overlap"]:
            warn.append("direction conflict claimed but reported intervals overlap")
        if a.conflict_type == "significance" and out.get("power", {}).get("status") == "underpowered":
            warn.append("underpowered comparison: significance conflict may be a power artefact")
        return out, warn

    @tool_access("CONTRADICTION", model=MethodDifferenceIn, doc="Record a methodological difference between claims with refs.")
    def tool_submit_method_difference(self, a: MethodDifferenceIn) -> dict:
        sub = a.model_dump()
        if (rej := self._begin(a.diff_id, "submit_method_difference", sub)):
            return rej
        errors = []
        miss = self._sides(a.claim_ids)
        if miss:
            errors.append({"code": "REF_NOT_FOUND", "detail": f"unknown claim ids {miss}"})
        ref_ids, ref_errs = self._resolve_refs(a.evidence_refs)
        errors += ref_errs
        if not miss and not ref_errs:
            have = self._ref_papers(ref_ids)
            for cid in a.claim_ids:
                if self.claims[cid]["paper_id"] not in have:
                    errors.append({"code": "LOCATION_INVALID", "detail": f"no verified ref from {self.claims[cid]['paper_id']}"})
        if errors:
            return self._reject("submit_method_difference", sub, errors, a.diff_id)
        rec = {**sub, "evidence_refs": ref_ids, "ref_ids": ref_ids}
        self.method_diffs[a.diff_id] = rec
        return self._accept("submit_method_difference", a.diff_id, rec)

    # ------------------------------------------------------------------ ALT_NARRATIVE tools
    @tool_access("ALT_NARRATIVE", model=ReconciliationIn, doc="Propose a benign explanation (or record that none was found) for a candidate.")
    def tool_submit_reconciliation(self, a: ReconciliationIn) -> dict:
        sub = a.model_dump()
        if (rej := self._begin(a.reconciliation_id, "submit_reconciliation", sub)):
            return rej
        errors = []
        if a.contradiction_id not in self.contradictions:
            errors.append({"code": "REF_NOT_FOUND", "detail": f"unknown contradiction {a.contradiction_id}"})
        if a.reconciliation_id in self.reconciliations:
            errors.append({"code": "DUPLICATE_ID", "detail": a.reconciliation_id})
        ref_ids, ref_errs = self._resolve_refs(a.evidence_refs)
        errors += ref_errs
        if a.holds and not ref_ids and not ref_errs:
            errors.append({"code": "REF_NOT_FOUND", "detail": "holds=true requires at least one verified evidence ref"})
        if a.holds and a.no_evidence_found:
            errors.append({"code": "RANGE", "detail": "holds and no_evidence_found are mutually exclusive"})
        if not a.holds and not a.no_evidence_found:
            errors.append({"code": "RANGE", "detail": "set holds=true with refs, or no_evidence_found=true with inspected_anchors"})
        if a.no_evidence_found:
            if not a.inspected_anchors:
                errors.append({"code": "REF_NOT_FOUND", "detail": "no_evidence_found requires inspected_anchors"})
            for an in a.inspected_anchors:
                if self.corpus.resolve(an) is None:
                    errors.append({"code": "REF_NOT_FOUND", "detail": f"inspected anchor {an} does not exist"})
        erratum_ref = False
        if a.category == "erratum" and a.holds and ref_ids:
            erratum_ref = any((self.corpus.resolve(self.refs[r]["anchor_id"]) or None) and
                              self.corpus.resolve(self.refs[r]["anchor_id"]).kind == "erratum" for r in ref_ids)
            if not erratum_ref:
                errors.append({"code": "KIND_MISMATCH", "detail": "an erratum reconciliation must cite a P###.ERR<n> anchor"})
        if errors:
            return self._reject("submit_reconciliation", sub, errors, a.reconciliation_id)
        rec = {**sub, "evidence_refs": ref_ids, "verified_refs": ref_ids, "erratum_ref": erratum_ref, "ref_ids": ref_ids}
        self.reconciliations[a.reconciliation_id] = rec
        return self._accept("submit_reconciliation", a.reconciliation_id, rec)

    @tool_access("ALT_NARRATIVE", model=CounterEvidenceIn, doc="Argue that a reconciliation does not hold, with refs.")
    def tool_submit_counter_evidence(self, a: CounterEvidenceIn) -> dict:
        sub = a.model_dump()
        if (rej := self._begin(a.counter_id, "submit_counter_evidence", sub)):
            return rej
        errors = []
        r = self.reconciliations.get(a.reconciliation_id)
        if r is None or not r["holds"]:
            errors.append({"code": "REF_NOT_FOUND", "detail": f"{a.reconciliation_id} is not an accepted holding reconciliation"})
        ref_ids, ref_errs = self._resolve_refs(a.evidence_refs)
        errors += ref_errs
        if errors:
            return self._reject("submit_counter_evidence", sub, errors, a.counter_id)
        rec = {**sub, "evidence_refs": ref_ids, "verified_refs": ref_ids, "ref_ids": ref_ids}
        self.counters[a.counter_id] = rec
        return self._accept("submit_counter_evidence", a.counter_id, rec)

    # ------------------------------------------------------------------ labels
    def label_of(self, cid: str) -> dict:
        recs = [r for r in self.reconciliations.values() if r["contradiction_id"] == cid]
        rids = {r["reconciliation_id"] for r in recs}
        cs = [c for c in self.counters.values() if c["reconciliation_id"] in rids]
        return narrative.label_contradiction(recs, cs)

    def labels(self) -> dict[str, dict]:
        return {cid: self.label_of(cid) for cid in self.contradictions}

    # ------------------------------------------------------------------ EXPERIMENT tool
    @tool_access("EXPERIMENT", model=ExperimentIn, doc="Propose a next experiment for a surviving contradiction.")
    def tool_submit_experiment(self, a: ExperimentIn) -> dict:
        sub = a.model_dump()
        if (rej := self._begin(a.experiment_id, "submit_experiment", sub)):
            return rej
        errors = []
        for cid in a.contradiction_ids:
            if cid not in self.contradictions:
                errors.append({"code": "REF_NOT_FOUND", "detail": f"unknown contradiction {cid}"})
            elif self.label_of(cid)["label"] not in narrative.SURVIVING:
                errors.append({"code": "FACT_MISMATCH", "detail": f"{cid} is labelled {self.label_of(cid)['label']}; only surviving conflicts get experiments"})
        for s in a.settles:
            if s not in self.claims:
                errors.append({"code": "REF_NOT_FOUND", "detail": f"unknown claim {s}"})
        held = []
        for h in a.held_fixed:
            ids, errs = self._resolve_refs(h.evidence_refs)
            errors += errs
            held.append({"condition": h.condition, "value": h.value, "evidence_refs": ids})
        if errors:
            return self._reject("submit_experiment", sub, errors, a.experiment_id)
        claim_papers = {c: self.claims[c]["paper_id"] for c in self.claims}
        lev = xp.leverage(a.settles, claim_papers, self.graph["cited_by"])
        rec = {**sub, "held_fixed": held, "leverage": lev, "cost": xp.cost_class(a.data_public, a.code_public)}
        self.experiments[a.experiment_id] = rec
        return self._accept("submit_experiment", a.experiment_id, rec)

    # ------------------------------------------------------------------ SEAL tools
    @tool_access("SEAL", model=EmptyIn, doc="Recompute the hash chain and re-verify all refs.")
    def tool_ledger_verify(self, a: EmptyIn) -> dict:
        from ..ledger.verify import verify_ledger
        rep = verify_ledger(self.run_dir / "ledger.jsonl", self.run_dir)
        return {"status": "ok" if rep.ok else "failed", "entries": rep.entries, "head": rep.head,
                "first_bad_seq": rep.first_bad_seq, "reason": rep.reason, "refs_reverified": self.reverify_refs()}

    @tool_access("SEAL", model=ReportIn, doc="Produce the HTML report and manifest.")
    def tool_report_build(self, a: ReportIn) -> dict:
        from ..report.build import build_report
        out = build_report(self.run_dir, a.out)
        return {"status": "ok", "path": str(out)}

    def reverify_refs(self) -> dict:
        bad = []
        for rid, d in self.refs.items():
            ref = EvidenceRef(**{k: v for k, v in d.items() if k in EvidenceRef.model_fields})
            errs, _ = verify_ref(ref, self.corpus)
            if errs:
                bad.append({"ref_id": rid, "errors": [e.model_dump() for e in errs]})
        return {"checked": len(self.refs), "failed": len(bad), "details": bad}

    # ------------------------------------------------------------------ persistence
    def findings(self) -> dict:
        labels = self.labels()
        exps = xp.rank(list(self.experiments.values()))
        return {"refs": self.refs, "claims": self.claims, "contradictions": self.contradictions,
                "method_differences": self.method_diffs, "reconciliations": self.reconciliations,
                "counter_evidence": self.counters, "labels": labels, "experiments": exps, "stats": self.stats,
                "attempts": self.attempts}

    def save(self) -> Path:
        p = self.run_dir / "findings.json"
        p.write_text(json.dumps(self.findings(), indent=1, ensure_ascii=False, sort_keys=True, default=str))
        return p

    @classmethod
    def load_findings(cls, session: "Session", path: Path) -> None:
        d = json.loads(path.read_text())
        session.refs = d["refs"]
        session._ref_index = {(r["anchor_id"], " ".join(r["quote"].split())): rid for rid, r in d["refs"].items()}
        session.claims, session.contradictions = d["claims"], d["contradictions"]
        session.method_diffs, session.reconciliations = d["method_differences"], d["reconciliations"]
        session.counters = d["counter_evidence"]
        session.experiments = {e["experiment_id"]: e for e in d["experiments"]}
        session.stats = d["stats"]
        session.attempts = d.get("attempts", {})

    def refresh(self) -> None:
        """Re-read persisted state (used by the stateless-per-call MCP server and after an external agent run)."""
        f = self.run_dir / "findings.json"
        if f.exists():
            Session.load_findings(self, f)
        ph = self.run_dir / "phase.json"
        if ph.exists():
            self.phase = json.loads(ph.read_text())["phase"]

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        (self.run_dir / "phase.json").write_text(json.dumps({"phase": phase}))
