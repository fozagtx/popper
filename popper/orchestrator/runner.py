"""Governed state machine: INGEST -> INDEX -> CONTRADICTION -> ALT_NARRATIVE -> EXPERIMENT -> SEAL.

The orchestrator owns state. Each phase exposes only its allowed tools, advances only when its gate passes,
and writes every transition to the hash-chained ledger. Back-edges: one repair round inside CONTRADICTION;
the adversarial phase may propose a missed contradiction that then goes through the same gates.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from ..corpus.model import Corpus
from ..ledger.chain import Ledger
from ..mcp_server.session import Session, allowed_tools
from ..savant import prompts
from ..savant.client import SavantClient, SavantKeyMissing, get_client, tool_schemas
from ..savant.opencode_backend import OC_MODEL, ROOT, OpenCodeError, run_opencode
from ..util import cost_usd, sha256_text
from . import gates
from .schemas import CATEGORIES


class PipelineHalt(RuntimeError):
    pass


PHASE_OF = {"CONTRADICTION": prompts.CONTRADICTION, "ALT_NARRATIVE": prompts.ALT_NARRATIVE, "EXPERIMENT": prompts.EXPERIMENT}


class Runner:
    def __init__(self, corpus_dir: str | Path, run_dir: str | Path, client: SavantClient | None = None, max_turns: int = 40,
                 backend: str | None = None):
        self.corpus = Corpus.load(corpus_dir)
        self.corpus_dir = Path(corpus_dir)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.client = client
        self.max_turns = max_turns
        # backend: "opencode" (keyless, default when SUBQ_API_KEY is unset) or "api" (direct api.subq.ai)
        self.backend = backend or os.environ.get("SAVANT_BACKEND") or ("api" if os.environ.get("SUBQ_API_KEY") else "opencode")
        if self.backend not in ("api", "opencode"):
            raise ValueError("SAVANT_BACKEND must be 'opencode' or 'api'")
        self.oc_timeout = int(os.environ.get("POPPER_OC_TIMEOUT", "3600"))
        self.ledger = Ledger(self.run_dir)
        self.session = Session(self.corpus, self.run_dir, self.ledger, phase="INGEST")
        self.n_calls = 0
        self.usage_total = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
        self.packed = (self.corpus_dir / "packed.txt").read_text()
        (self.run_dir / "run.json").write_text(json.dumps({"corpus_dir": os.path.relpath(self.corpus_dir.resolve(), self.run_dir.resolve())}))

    # ----------------------------------------------------------------- helpers
    def halt(self, reason: str, detail: dict | None = None):
        self.ledger.append("halt", state_to="HALTED", payload={"reason": reason, **(detail or {})})
        raise PipelineHalt(reason)

    def gate(self, result: dict):
        self.ledger.append("gate", payload=result)
        if not result["pass"]:
            self.halt(f"gate {result['gate']} failed", {"gate": result})
        return result

    def goto(self, state: str, event: str = "transition", **kw):
        self.ledger.transition(state, event, **kw)
        self.session.set_phase(state)

    def _model_call(self, messages: list[dict], tools: list[dict]):
        self.n_calls += 1
        n = self.n_calls
        req_dir, resp_dir = self.run_dir / "requests", self.run_dir / "responses"
        req_dir.mkdir(exist_ok=True)
        resp_dir.mkdir(exist_ok=True)
        stored = [m if m.get("content") != self.packed else
                  {"role": m["role"], "content": f"<packed corpus: corpus/packed.txt sha256={sha256_text(self.packed)}>"} for m in messages]
        rq = req_dir / f"{n:04d}.json"
        rq.write_text(json.dumps({"messages": stored, "tools": [t["function"]["name"] for t in tools]}, indent=1, ensure_ascii=False))
        resp = self.client.complete(messages, tools=tools)
        rs = resp_dir / f"{n:04d}.json"
        rs.write_text(json.dumps({"content": resp.content, "tool_calls": [c.__dict__ for c in resp.tool_calls], "usage": resp.usage,
                                  "response_id": resp.response_id}, indent=1, ensure_ascii=False))
        for k in self.usage_total:
            self.usage_total[k] += resp.usage.get(k, 0)
        self.ledger.append("model_call", actor="savant", payload={"n": n}, artifacts=[rq, rs], usage=resp.usage)
        return resp

    def _drive_opencode(self, phase: str, instruction: str, context: str | None = None):
        """One OpenCode agent run: packed corpus attached with -f, popper-mcp tools do the submitting."""
        self.session.set_phase(phase)
        attach = self.corpus_dir / "packed.txt"
        if context is not None:
            attach = self.run_dir / "context.txt"
            attach.write_text(context)
        msg = (prompts.COMMON_SYSTEM + "\n\nThe attached file is the anchored corpus. Record every finding ONLY by calling the popper-mcp tools "
               "(each takes one object argument named `args`). Current phase: " + phase + ". Do not use any other tool, do not edit files.\n\n" + instruction)
        self.n_calls += 1
        n = self.n_calls
        for d in ("requests", "responses"):
            (self.run_dir / d).mkdir(exist_ok=True)
        rq = self.run_dir / "requests" / f"{n:04d}.json"
        rq.write_text(json.dumps({"backend": "opencode", "model": OC_MODEL, "attached": str(attach.name), "attached_sha256": sha256_text(attach.read_text()),
                                  "message": msg}, indent=1, ensure_ascii=False))
        res = run_opencode(msg, [attach], timeout=self.oc_timeout)
        rs = self.run_dir / "responses" / f"{n:04d}.json"
        rs.write_text(json.dumps({"text": res.text, "usage": res.usage, "tool_events": res.tool_events, "errors": res.errors,
                                  "returncode": res.returncode, "session": res.session_id, "events": res.events}, indent=1, ensure_ascii=False))
        for k in self.usage_total:
            self.usage_total[k] += res.usage.get(k, 0)
        self.ledger.append("model_call", actor="savant-opencode", payload={"n": n, "tool_events": res.tool_events, "returncode": res.returncode},
                           artifacts=[rq, rs], usage={k: res.usage[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens")})
        self.session.refresh()
        if res.errors and not res.tool_events:
            self.halt("opencode run failed", {"errors": res.errors[:2]})
        return res

    def _drive(self, phase: str, instruction: str, turns: int | None = None, context: str | None = None):
        """One tool-use loop for a phase; returns when the model stops calling tools."""
        if self.backend == "opencode":
            return self._drive_opencode(phase, instruction, context)
        names = allowed_tools(phase)
        tools = tool_schemas(names)
        messages = [{"role": "system", "content": prompts.COMMON_SYSTEM},
                    {"role": "user", "content": context if context is not None else self.packed},
                    {"role": "user", "content": instruction}]
        for _ in range(turns or self.max_turns):
            resp = self._model_call(messages, tools)
            messages.append(resp.raw_message)
            if not resp.tool_calls:
                break
            for c in resp.tool_calls:
                out = self.session.call(c.name, c.arguments)
                messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(out, ensure_ascii=False, default=str)[:20000]})
        return messages

    def _unresolved_rejections(self) -> list[dict]:
        accepted = set(self.session.claims) | set(self.session.contradictions) | set(self.session.method_diffs)
        out, seen = [], set()
        if self.session.rejections_path.exists():
            for line in self.session.rejections_path.read_text().splitlines():
                r = json.loads(line)
                if r["item_id"] and r["item_id"] not in accepted and r["item_id"] not in seen and self.session.attempts.get(r["item_id"], 0) < 2 \
                        and r["phase"] == "CONTRADICTION":
                    seen.add(r["item_id"])
                    out.append({"id": r["item_id"], "tool": r["tool"], "errors": r["errors"]})
        return out

    # ----------------------------------------------------------------- run
    def run(self, stop_after: str | None = None) -> dict:
        if stop_after != "index" and self.backend == "api" and self.client is None:
            self.client = get_client()  # raises SavantKeyMissing before any work is done
        if stop_after != "index" and self.backend == "opencode":
            import shutil
            if not shutil.which("opencode"):
                raise OpenCodeError("opencode CLI not found on PATH (backend=opencode)")
            (ROOT / ".popper_active.json").write_text(json.dumps({"corpus": str(self.corpus_dir.resolve()), "run": str(self.run_dir.resolve())}))
        m = self.corpus.manifest
        self.ledger.append("run_started", state_to="INIT", payload={"corpus_manifest_sha256": m.get("manifest_sha256"),
                           "packed_sha256": m.get("packed_sha256"), "tokens_estimated": m.get("tokens_estimated"),
                           "backend": self.backend, "model": OC_MODEL if self.backend == "opencode" else getattr(self.client, "model", None)},
                           artifacts=[self.corpus_dir / "manifest.json", self.corpus_dir / "packed.txt"])
        try:
            self.goto("INGEST")
            self.gate(gates.g1_parse_integrity(self.corpus))
            self.goto("INDEX")
            self.gate(gates.g2_corpus_readiness(self.corpus))
            if stop_after == "index":
                self.ledger.append("stopped", payload={"reason": "stop_after=index (model phases not run)"})
                return self.summary("INDEX")
            # --- phase 3
            self.goto("CONTRADICTION")
            self._drive("CONTRADICTION", prompts.CONTRADICTION)
            pending = self._unresolved_rejections()
            if pending:
                self.ledger.transition("CONTRADICTION", "repair_round", payload={"items": [p["id"] for p in pending]})
                self._drive("CONTRADICTION", prompts.REPAIR.format(rejections=json.dumps(pending, indent=1)), turns=15)
            self.session.save()
            self.gate(gates.g3_evidence_validity(self.session))
            # --- phase 4
            self.goto("ALT_NARRATIVE")
            self._alt_pass(set(self.session.contradictions))
            new = {c for c, r in self.session.contradictions.items() if r["origin"] == "adversarial"}
            if new:  # back-edge: adversarial proposals pass the same gates, then get defended once
                self.goto("CONTRADICTION", "backedge_adversarial_proposal", payload={"ids": sorted(new)})
                self.gate(gates.g3_evidence_validity(self.session))
                self.goto("ALT_NARRATIVE")
                self._alt_pass(new)
            self.session.save()
            self.gate(gates.g4_adversarial_coverage(self.session))
            # --- phase 5
            self.goto("EXPERIMENT")
            surv = {c: l for c, l in self.session.labels().items() if l["label"] in ("genuine_candidate", "contested")}
            if surv:
                self._drive("EXPERIMENT", prompts.EXPERIMENT + "\n\nSURVIVING CONTRADICTIONS:\n" + self._cand_json(surv))
            self.session.save()
            self.gate(gates.g5_experiment_grounding(self.session))
            # --- seal
            self.goto("SEAL")
            findings = self.session.save()
            rej = self.run_dir / "rejections.jsonl"
            rej.touch()
            self.ledger.append("sealed_artifacts", payload={"labels": {k: v["label"] for k, v in self.session.labels().items()}},
                               artifacts=[findings, rej, self.corpus_dir / "manifest.json", self.corpus_dir / "packed.txt"])
            self.gate(gates.g6_seal(self.run_dir, self.corpus, self.session))
            self.ledger.transition("DONE", "run_complete", payload={"usage": self.usage_total, "cost_usd": cost_usd(**{
                "prompt_tokens": self.usage_total["prompt_tokens"], "completion_tokens": self.usage_total["completion_tokens"],
                "cached_tokens": self.usage_total["cached_tokens"]})})
            return self.summary("DONE")
        except PipelineHalt as e:
            return self.summary("HALTED", str(e))

    def _cand_json(self, ids) -> str:
        s = self.session
        items = ids.items() if isinstance(ids, dict) else [(i, None) for i in sorted(ids)]
        out = []
        for cid, lab in items:
            c = s.contradictions[cid]
            out.append({"contradiction_id": cid, "conflict_type": c["conflict_type"], "rationale": c["rationale"], "label": lab and lab["label"],
                        "claims": [{"claim_id": x, "paper_id": s.claims[x]["paper_id"], "statement": s.claims[x]["statement"],
                                    "conditions": s.claims[x]["conditions"]} for x in c["claim_ids"]],
                        "reconciliations": [{"id": r["reconciliation_id"], "category": r["category"], "holds": r["holds"], "explanation": r["explanation"]}
                                            for r in s.reconciliations.values() if r["contradiction_id"] == cid]})
        return json.dumps(out, indent=1, ensure_ascii=False)

    def _alt_pass(self, ids: set[str]):
        instr = prompts.ALT_NARRATIVE + "\n\nCANDIDATES:\n" + self._cand_json(ids)
        self._drive("ALT_NARRATIVE", instr)

    def summary(self, state: str, note: str = "") -> dict:
        return {"state": state, "note": note, "ledger_entries": self.ledger.seq, "model_calls": self.n_calls,
                "usage": self.usage_total, "run_dir": str(self.run_dir)}
