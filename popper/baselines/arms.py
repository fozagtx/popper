"""Baselines B-E. Every arm submits through the same typed boundary and verifier as Popper (condition A).

All arms need live Savant calls; without SUBQ_API_KEY they fail fast (BLOCKED). Retrieval itself (B, C) is
real and runnable offline (see retrievers.py). Contexts differ per arm, nothing else:
  B fts5-4k   per-paper claim extraction, then per claim: BM25 top-k 4,096-char chunks from OTHER papers
  C vector    same, with ~1,000-token overlapping chunks and embedding top-k
  D mapreduce per-paper summaries (Savant), then one request over the summaries
  E pairwise  one request per paper pair containing only those two papers
"""
from __future__ import annotations

import itertools
import json

from ..corpus.packer import render_doc
from ..orchestrator import gates
from ..orchestrator.runner import PipelineHalt, Runner
from ..savant import prompts
from ..savant.client import get_client
from .retrievers import Chunk, Fts5Retriever, VectorRetriever

STRATEGIES = ("fts5-4k", "vector", "mapreduce", "pairwise")

PER_PAPER = prompts.CONTRADICTION.split("\n")[0] + "\nExtract the paper's key empirical claims (with conditions and refs) using submit_claim. Do not look for contradictions yet; only this paper is shown."
PER_CLAIM = ("Candidate claim {cid} ({pid}): {stmt}\nThe passages below were RETRIEVED from the other papers by similarity to this claim. "
             "If a retrieved passage conflicts with this claim, first submit that claim with submit_claim (id from the passage's paper), "
             "then submit_contradiction and submit_method_difference, citing verbatim refs. If nothing conflicts, say so without tool calls.")


def _ctx(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"--- retrieved chunk {c.chunk_id} ({c.paper_id}) ---\n{c.text}" for c in chunks)


class BaselineRunner(Runner):
    def __init__(self, strategy: str, corpus_dir, run_dir, client=None, k: int = 8, **kw):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        super().__init__(corpus_dir, run_dir, client, **kw)
        self.strategy, self.k = strategy, k

    def run(self, stop_after: str | None = None) -> dict:
        self.client = self.client or get_client()  # fail fast, SUBQ_API_KEY not set
        m = self.corpus.manifest
        self.ledger.append("run_started", state_to="INIT", payload={"arm": self.strategy, "corpus_manifest_sha256": m.get("manifest_sha256")},
                           artifacts=[self.corpus_dir / "manifest.json", self.corpus_dir / "packed.txt"])
        try:
            self.goto("INGEST")
            self.gate(gates.g1_parse_integrity(self.corpus))
            self.goto("INDEX")
            self.gate(gates.g2_corpus_readiness(self.corpus))
            self.goto("CONTRADICTION")
            getattr(self, "_arm_" + self.strategy.replace("-", "_"))()
            self.session.save()
            self.goto("ALT_NARRATIVE")
            self._alt_arm()
            self.session.save()
            self.goto("EXPERIMENT")
            self.goto("SEAL")
            findings = self.session.save()
            rej = self.run_dir / "rejections.jsonl"
            rej.touch()
            self.ledger.append("sealed_artifacts", artifacts=[findings, rej, self.corpus_dir / "manifest.json", self.corpus_dir / "packed.txt"])
            self.gate(gates.g6_seal(self.run_dir, self.corpus, self.session))
            self.ledger.transition("DONE", "run_complete", payload={"usage": self.usage_total, "arm": self.strategy})
            return self.summary("DONE")
        except PipelineHalt as e:
            return self.summary("HALTED", str(e))

    # ---- B / C
    def _retriever(self):
        return Fts5Retriever(self.corpus) if self.strategy == "fts5-4k" else VectorRetriever(self.corpus)

    def _arm_fts5_4k(self):
        self._retrieval_arm()

    def _arm_vector(self):
        self._retrieval_arm()

    def _retrieval_arm(self):
        r = self._retriever()
        for pid, d in self.corpus.docs.items():
            self._drive("CONTRADICTION", PER_PAPER, turns=15, context=render_doc(d, {"bib"}))
        for cid, c in list(self.session.claims.items()):
            chunks = r.search(c["statement"], self.k, exclude_paper=c["paper_id"])
            if chunks:
                self._drive("CONTRADICTION", PER_CLAIM.format(cid=cid, pid=c["paper_id"], stmt=c["statement"]) + "\n\n" + _ctx(chunks), turns=8)
        self._retr = r

    # ---- D
    def _arm_mapreduce(self):
        sums = []
        self._sums = {}
        for pid, d in self.corpus.docs.items():
            resp = self.client.complete([{"role": "system", "content": prompts.COMMON_SYSTEM},
                                         {"role": "user", "content": render_doc(d, {"bib"})},
                                         {"role": "user", "content": "Summarise this paper: its claims, conditions, and key numbers, keeping the bracketed anchors of every number or claim you mention."}])
            self.n_calls += 1
            self._sums[pid] = f"=== SUMMARY OF {pid} ===\n{resp.content}"
            sums.append(self._sums[pid])
            self.ledger.append("model_call", actor="savant", payload={"arm": "mapreduce", "paper": pid}, usage=resp.usage)
        self._drive("CONTRADICTION", prompts.CONTRADICTION, context="\n\n".join(sums))

    # ---- E
    def _arm_pairwise(self):
        for a, b in itertools.combinations(self.corpus.docs, 2):
            ctx = render_doc(self.corpus.docs[a], {"bib"}) + "\n\n" + render_doc(self.corpus.docs[b], {"bib"})
            self._drive("CONTRADICTION", prompts.CONTRADICTION + f"\nOnly papers {a} and {b} are shown. Find conflicts between them.", turns=12, context=ctx)

    # ---- ALT (same boundary, arm-specific context)
    def _alt_arm(self):
        for cid in list(self.session.contradictions):
            c = self.session.contradictions[cid]
            claims = [self.session.claims[x] for x in c["claim_ids"]]
            if self.strategy in ("fts5-4k", "vector"):
                q = " ".join(x["statement"] for x in claims) + " dataset version appendix erratum corrigendum evaluation protocol"
                ctx = _ctx(self._retr.search(q, self.k))
            elif self.strategy == "pairwise":
                ps = sorted({x["paper_id"] for x in claims})
                ctx = "\n\n".join(render_doc(self.corpus.docs[p], {"bib"}) for p in ps)
            else:  # mapreduce: summaries only
                ctx = "\n\n".join(self._sums[p] for p in sorted({x["paper_id"] for x in claims}))
            self._drive("ALT_NARRATIVE", prompts.ALT_NARRATIVE + "\n\nCANDIDATES:\n" + self._cand_json({cid}), context=ctx)
