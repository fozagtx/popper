"""Append-only hash-chained ledger (JSONL)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from ..util import ZERO_HASH, canonical_json, sha256_file, sha256_text

# legal state transitions (state_from -> allowed state_to)
TRANSITIONS: dict[str, set[str]] = {
    "INIT": {"INGEST", "HALTED"},
    "INGEST": {"INDEX", "HALTED"},
    "INDEX": {"CONTRADICTION", "HALTED"},
    "CONTRADICTION": {"CONTRADICTION", "ALT_NARRATIVE", "HALTED"},  # self-loop = the single repair round
    "ALT_NARRATIVE": {"EXPERIMENT", "CONTRADICTION", "HALTED"},  # back-edge: adversarial pass proposes a missed conflict
    "EXPERIMENT": {"SEAL", "HALTED"},
    "SEAL": {"DONE", "HALTED"},
    "DONE": set(),
    "HALTED": set(),
}


def entry_hash(entry: dict) -> str:
    e = {k: v for k, v in entry.items() if k != "entry_hash"}
    return sha256_text(canonical_json(e))


class Ledger:
    def __init__(self, run_dir: str | Path, run_id: str | None = None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "ledger.jsonl"
        self.run_id = run_id or self.run_dir.name
        self.seq = 0
        self.prev = ZERO_HASH
        self.state = "INIT"
        if self.path.exists() and self.path.stat().st_size:
            last = [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()][-1]
            self.seq, self.prev, self.state = last["seq"] + 1, last["entry_hash"], last.get("state_to", self.state)

    def _sync(self) -> None:
        """Another process (the MCP server) may have appended since we last wrote: re-read the tail."""
        if self.path.exists() and self.path.stat().st_size:
            with open(self.path, "rb") as f:
                last = json.loads(f.read().splitlines()[-1])
            if last["seq"] + 1 != self.seq or last["entry_hash"] != self.prev:
                self.seq, self.prev, self.state = last["seq"] + 1, last["entry_hash"], last["state_to"]

    def _artifact(self, path: str | Path) -> dict:
        p = Path(path).resolve()
        return {"path": os.path.relpath(p, self.run_dir.resolve()), "sha256": sha256_file(p)}

    def append(self, event: str, *, phase: str | None = None, state_to: str | None = None, actor: str = "code",
               payload=None, artifacts: list[str | Path] | None = None, usage: dict | None = None) -> dict:
        self._sync()
        state_from = self.state
        entry = {
            "seq": self.seq, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run_id": self.run_id,
            "phase": phase or state_from, "state_from": state_from, "state_to": state_to or state_from,
            "event": event, "actor": actor,
            "payload_sha256": sha256_text(canonical_json(payload if payload is not None else {})),
            "artifacts": [self._artifact(a) for a in (artifacts or [])],
            "prev_hash": self.prev,
        }
        if usage:
            entry["usage"] = usage
        entry["entry_hash"] = entry_hash(entry)
        with open(self.path, "a") as f:
            f.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
        self.seq += 1
        self.prev = entry["entry_hash"]
        self.state = entry["state_to"]
        return entry

    def transition(self, state_to: str, event: str = "transition", **kw) -> dict:
        self._sync()
        if state_to not in TRANSITIONS.get(self.state, set()):
            raise ValueError(f"illegal transition {self.state} -> {state_to}")
        return self.append(event, state_to=state_to, **kw)
