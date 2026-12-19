"""Keyless Savant backend: `opencode run -m opencode/subq-savant-1.4-free` (Savant is free inside OpenCode).

The orchestrator attaches the packed corpus with -f and tells the OpenCode agent to report ONLY through the
popper-mcp tools, which are the same typed, evidence-verifying submit_* tools used everywhere else. Nothing a
model says is trusted: the MCP boundary verifies every ref and the orchestrator reads accepted state back from
the run directory.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

OC_MODEL = "opencode/subq-savant-1.4-free"
ROOT = Path(__file__).resolve().parents[2]  # popper/ (holds opencode.json)


class OpenCodeError(RuntimeError):
    pass


@dataclass
class OcResult:
    text: str
    events: list[dict]
    usage: dict  # prompt_tokens (input + cache read), cached_tokens, completion_tokens, reasoning_tokens
    tool_events: int
    errors: list[str]
    returncode: int
    session_id: str


def parse_events(stdout: str) -> tuple[list[dict], str, dict, int, list[str], str]:
    events, text, errors, tools, sid = [], [], [], 0, ""
    usage = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        events.append(e)
        sid = e.get("sessionID", sid)
        t = e.get("type", "")
        part = e.get("part", {})
        if t == "text":
            text.append(part.get("text", ""))
        elif t == "step_finish":
            tk = part.get("tokens", {})
            c = tk.get("cache", {})
            usage["prompt_tokens"] += tk.get("input", 0) + c.get("read", 0)
            usage["cached_tokens"] += c.get("read", 0)
            usage["completion_tokens"] += tk.get("output", 0)
            usage["reasoning_tokens"] += tk.get("reasoning", 0)
        elif t.startswith("tool") or part.get("type") == "tool":
            tools += 1
        elif t == "error":
            errors.append(json.dumps(e)[:600])
    return events, "".join(text), usage, tools, errors, sid


def run_opencode(message: str, attach: list[Path] | None = None, model: str = OC_MODEL, cwd: Path = ROOT,
                 timeout: int = 3600, session: str | None = None) -> OcResult:
    cmd = ["opencode", "run", "-m", model, "--format", "json", "--auto"]
    if session:
        cmd += ["--session", session]
    for a in attach or []:
        cmd += ["-f", str(a)]
    cmd.append(message)
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    events, text, usage, tools, errors, sid = parse_events(p.stdout)
    if p.returncode != 0 and not errors:
        errors.append(p.stderr[-600:])
    return OcResult(text, events, usage, tools, errors, p.returncode, sid)
