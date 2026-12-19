"""Ledger verification: hashes, sequence, artifacts, transitions. Reports the FIRST bad record."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..util import ZERO_HASH, sha256_file
from .chain import TRANSITIONS, entry_hash


@dataclass
class LedgerReport:
    ok: bool
    entries: int
    head: str
    first_bad_seq: int | None = None
    reason: str = ""


def verify_ledger(path: str | Path, run_dir: str | Path | None = None, check_artifacts: bool = True) -> LedgerReport:
    path = Path(path)
    run_dir = Path(run_dir) if run_dir else path.parent
    lines = [l for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
    prev, state, head = ZERO_HASH, "INIT", ZERO_HASH
    for idx, line in enumerate(lines):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            return LedgerReport(False, len(lines), head, idx, "unparseable JSON line")

        def bad(reason):
            return LedgerReport(False, len(lines), head, idx, reason)

        if e.get("seq") != idx:
            return bad(f"sequence discontinuity: expected {idx}, found {e.get('seq')}")
        if e.get("prev_hash") != prev:
            return bad("prev_hash does not match preceding entry (deleted or reordered record)")
        if entry_hash(e) != e.get("entry_hash"):
            return bad("entry_hash mismatch (record edited)")
        if e.get("state_from") != state:
            return bad(f"state_from {e.get('state_from')} != replayed state {state}")
        if e["state_to"] != state and e["state_to"] not in TRANSITIONS.get(state, set()):
            return bad(f"illegal transition {state} -> {e['state_to']}")
        if check_artifacts:
            for a in e.get("artifacts", []):
                p = (run_dir / a["path"]).resolve()
                if not p.exists():
                    return bad(f"artifact missing: {a['path']}")
                if sha256_file(p) != a["sha256"]:
                    return bad(f"artifact hash mismatch: {a['path']}")
        prev, state, head = e["entry_hash"], e["state_to"], e["entry_hash"]
    return LedgerReport(True, len(lines), head)
