"""Savant client. Only the live implementation exists: OpenAI SDK against the SubQ endpoint.

There is deliberately no mock, fixture or scripted implementation. Without SUBQ_API_KEY the client
refuses to construct, and callers must treat anything needing it as BLOCKED. The key is read from the
environment only and is never printed, logged or stored.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Protocol

MODEL = "subq-savant-1.4"
BASE_URL = "https://api.subq.ai/v1"


class SavantKeyMissing(RuntimeError):
    """Raised when SUBQ_API_KEY is not set."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Response:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)  # prompt_tokens, cached_tokens, completion_tokens
    response_id: str = ""
    raw_message: dict = field(default_factory=dict)  # assistant message to append to the transcript


class SavantClient(Protocol):
    def complete(self, messages: list[dict], schema: dict | None = None, tools: list[dict] | None = None) -> Response: ...


class LiveSavantClient:
    def __init__(self, model: str = MODEL, base_url: str = BASE_URL, api_key: str | None = None, timeout: float = 3600.0):
        key = api_key or os.environ.get("SUBQ_API_KEY")
        if not key:
            raise SavantKeyMissing("SUBQ_API_KEY not set (live Savant calls are BLOCKED until it is exported)")
        from openai import OpenAI  # imported lazily so the rest of the package works without a key
        self._c = OpenAI(api_key=key, base_url=base_url, timeout=timeout)
        self.model = model

    def complete(self, messages, schema=None, tools=None) -> Response:
        kw: dict = {"model": self.model, "messages": messages, "temperature": 1}
        if tools:
            kw["tools"] = tools
        if schema:
            kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "result", "schema": schema, "strict": False}}
        r = self._c.chat.completions.create(**kw)
        msg = r.choices[0].message
        u = r.usage
        det = getattr(u, "prompt_tokens_details", None)
        usage = {"prompt_tokens": getattr(u, "prompt_tokens", 0), "completion_tokens": getattr(u, "completion_tokens", 0),
                 "cached_tokens": getattr(det, "cached_tokens", 0) if det else 0}
        calls = [ToolCall(tc.id, tc.function.name, json.loads(tc.function.arguments or "{}")) for tc in (msg.tool_calls or [])]
        raw = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            raw["tool_calls"] = [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                 for tc in msg.tool_calls]
        return Response(msg.content or "", calls, usage, getattr(r, "id", ""), raw)


def get_client(**kw) -> LiveSavantClient:
    return LiveSavantClient(**kw)


def tool_schemas(names: list[str]) -> list[dict]:
    from ..mcp_server.session import TOOLS
    return [{"type": "function", "function": {"name": n, "description": TOOLS[n]["doc"],
                                              "parameters": TOOLS[n]["model"].model_json_schema()}} for n in names]
