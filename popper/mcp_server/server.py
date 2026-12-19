"""Typed MCP server (official MCP Python SDK, stdio).

phase=<NAME>: exposes exactly that phase's tools.
phase=auto  : exposes all tools; the phase is read from <run>/phase.json on every call (the orchestrator owns
              state and writes that file), and tools outside the current phase are refused. State is reloaded
              from <run>/findings.json before, and saved after, each call, so the server is safe to be spawned by
              OpenCode while the orchestrator runs in another process.
corpus/run default to $POPPER_CORPUS/$POPPER_RUN, else ./.popper_active.json (written by `popper run`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from ..corpus.model import Corpus
from ..ledger.chain import Ledger
from .session import TOOLS, Session, allowed_tools

ACTIVE = ".popper_active.json"


def resolve_active(corpus: str | None, run: str | None) -> tuple[str, str]:
    corpus = corpus or os.environ.get("POPPER_CORPUS")
    run = run or os.environ.get("POPPER_RUN")
    if not (corpus and run):
        for base in (Path.cwd(), Path(__file__).resolve().parents[2]):
            f = base / ACTIVE
            if f.exists():
                d = json.loads(f.read_text())
                corpus, run = corpus or d["corpus"], run or d["run"]
                break
    if not (corpus and run):
        # Standalone use from OpenCode with no active run: fall back to the bundled default corpus.
        root = Path(__file__).resolve().parents[2]
        default = root / "corpora" / "dd-real"
        if (default / "manifest.json").exists():
            corpus, run = corpus or str(default), run or str(root / "runs" / "opencode")
    if not (corpus and run):
        raise SystemExit("popper mcp: give --corpus/--run, set POPPER_CORPUS/POPPER_RUN, run `popper run` first (.popper_active.json), or build corpora/dd-real")
    return corpus, run


def build_server(corpus_dir: str | None, run_dir: str | None, phase: str = "CONTRADICTION") -> tuple[MCPServer, Session]:
    corpus_dir, run_dir = resolve_active(corpus_dir, run_dir)
    corpus = Corpus.load(corpus_dir)
    run = Path(run_dir)
    ledger = Ledger(run)
    auto = phase.lower() == "auto"
    session = Session(corpus, run, ledger, phase="CONTRADICTION" if auto else phase)
    server = MCPServer("popper-mcp", instructions=f"Popper integrity boundary ({'phase from run state' if auto else 'phase ' + phase}). Every ref is verified against the raw corpus.")

    def make(name: str, model):
        def fn(args: model) -> dict:  # type: ignore[valid-type]
            if auto:
                session.refresh()
            out = session.call(name, args.model_dump())
            if session.phase in ("CONTRADICTION", "ALT_NARRATIVE", "EXPERIMENT"):
                session.save()
            return out
        fn.__name__ = name
        fn.__annotations__ = {"args": model, "return": dict}
        return fn

    for name in (sorted(TOOLS) if auto else allowed_tools(phase)):
        server.add_tool(make(name, TOOLS[name]["model"]), name=name, description=TOOLS[name]["doc"])
    return server, session


def serve_stdio(corpus_dir: str | None, run_dir: str | None, phase: str = "CONTRADICTION") -> None:
    server, _ = build_server(corpus_dir, run_dir, phase)
    server.run("stdio")
