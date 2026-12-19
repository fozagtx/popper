"""Real MCP client talking to the real `popper mcp --stdio` server over a subprocess."""
import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from tests.conftest import CORPUS_DIR, real_para


def test_mcp_stdio_tools_and_boundary(corpus, tmp_path):
    a, q = real_para(corpus, "P004")

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "popper.cli", "mcp", "--stdio", "--corpus", str(CORPUS_DIR),
                                                                      "--run", str(tmp_path / "run"), "--phase", "CONTRADICTION"])
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = sorted(t.name for t in (await s.list_tools()).tools)
                assert names == ["read_anchor", "submit_claim", "submit_contradiction", "submit_method_difference"]
                ref = {"paper_id": "P004", "anchor_id": a, "kind": "quote", "quote": q}
                ok = await s.call_tool("submit_claim", {"args": {"claim_id": "C-1", "paper_id": "P004", "statement": "s", "evidence_refs": [ref]}})
                bad = await s.call_tool("submit_claim", {"args": {"claim_id": "C-2", "paper_id": "P004", "statement": "s",
                                                                 "evidence_refs": [dict(ref, quote="a sentence the paper never wrote")]}})
                return (json.loads(ok.content[0].text), json.loads(bad.content[0].text))

    ok, bad = asyncio.run(go())
    assert ok["status"] == "accepted" and bad["status"] == "rejected" and bad["errors"][0]["code"] == "QUOTE_MISMATCH"
    from popper.ledger.verify import verify_ledger
    assert (tmp_path / "run" / "rejections.jsonl").exists()
