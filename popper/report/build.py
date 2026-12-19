"""Self-contained HTML report (Cytoscape.js inlined from vendor/, no network needed)."""
from __future__ import annotations

import html
import json
from pathlib import Path

from ..corpus.model import Corpus
from ..verify.run_verify import verify_run

VENDOR = Path(__file__).parent / "vendor" / "cytoscape.min.js"
LABEL_COLORS = {"genuine_candidate": "#c0392b", "contested": "#e67e22", "apparent_reconciled": "#2980b9", "resolved_by_erratum": "#27ae60", "incomplete": "#7f8c8d"}


def _passage(corpus: Corpus, anchor: str) -> dict:
    r = corpus.resolve(anchor)
    if not r:
        return {"anchor": anchor, "text": "(missing)"}
    txt = r.text
    if r.kind == "table_cell":
        txt = f"{r.row_label} | {' / '.join(r.header_path)} = {r.text}   [{r.caption[:160]}]"
    return {"anchor": anchor, "paper": r.paper_id, "page": r.page, "text": txt[:1800], "kind": r.kind}


def collect(run_dir: Path) -> dict:
    meta = json.loads((run_dir / "run.json").read_text())
    corpus = Corpus.load((run_dir / meta["corpus_dir"]).resolve())
    m = corpus.manifest
    ver = verify_run(run_dir)
    f = json.loads((run_dir / "findings.json").read_text()) if (run_dir / "findings.json").exists() else None
    rej = []
    if (run_dir / "rejections.jsonl").exists():
        rej = [json.loads(l) for l in (run_dir / "rejections.jsonl").read_text().splitlines() if l.strip()]
    bench = json.loads((run_dir / "benchmark.json").read_text()) if (run_dir / "benchmark.json").exists() else None
    ledger = [json.loads(l) for l in (run_dir / "ledger.jsonl").read_text().splitlines() if l.strip()]
    data = {
        "header": {"corpus": str(Path(meta["corpus_dir"]).name), "papers": len(corpus.docs), "tokens_estimated": m.get("tokens_estimated"),
                   "token_label": m.get("token_label"), "lossless": m.get("lossless"), "drops": m.get("drops", []),
                   "verify_pass": ver["pass"], "ledger_head": ver["ledger_head"], "ledger_entries": ver["ledger_entries"],
                   "final_state": ledger[-1]["state_to"] if ledger else "?",
                   "model_calls": sum(1 for e in ledger if e["event"] == "model_call"),
                   "one_request": "Each reasoning phase sends the full packed corpus in one request (A)" if f else "[not run: SUBQ_API_KEY not set]"},
        "papers": [{"id": p["paper_id"], "title": p["title"], "planted": p["planted"], "src": f'{p["source"].get("type")}:{p["source"].get("id")}'}
                   for p in m.get("papers", [])],
        "findings": f, "rejections": rej, "benchmark": bench, "verify": ver, "colors": LABEL_COLORS, "passages": {},
        "ledger": [{"seq": e["seq"], "event": e["event"], "state_to": e["state_to"], "hash": e["entry_hash"][:16]} for e in ledger],
    }
    if f:
        anchors = {r["anchor_id"] for r in f["refs"].values()}
        for r in f["reconciliations"].values():
            anchors |= set(r["inspected_anchors"])
        data["passages"] = {a: _passage(corpus, a) for a in sorted(anchors)}
    return data


TEMPLATE = """<!doctype html><html><head><meta charset="utf-8"><title>Popper report</title>
<style>
body{font:14px/1.45 -apple-system,Segoe UI,sans-serif;margin:0;color:#1b1b1f;background:#fafafa}
header{background:#14161c;color:#f3f3f3;padding:18px 28px}header h1{margin:0 0 6px;font-size:22px}
.pill{display:inline-block;padding:2px 9px;border-radius:10px;font-size:12px;margin-right:6px;background:#2b2f3a}
.pass{background:#1e8e4e}.fail{background:#c0392b}.warn{background:#a67c00}
main{padding:18px 28px;max-width:1280px}section{margin:0 0 28px}h2{border-bottom:1px solid #ddd;padding-bottom:4px}
#cy{height:420px;border:1px solid #ccc;background:#fff}table{border-collapse:collapse;width:100%;font-size:12.5px}
td,th{border:1px solid #ddd;padding:4px 7px;vertical-align:top;text-align:left}th{background:#eee}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:12px}.card{background:#fff;border:1px solid #ddd;padding:10px;border-radius:6px}
mark{background:#ffe58a}.small{color:#666;font-size:12px}code{font-size:12px}.placeholder{color:#a67c00}
details{margin:4px 0}pre{white-space:pre-wrap;word-break:break-word;font-size:12px}
</style></head><body>
<header><h1>Popper: cross-paper contradiction report</h1><div id="hdr"></div></header><main>
<section><h2>Graph</h2><label><input type="checkbox" id="tg"> show conflicts removed by the adversarial pass</label>
<div id="cy"></div><div id="edge" class="small">Click an edge to open the conflict.</div></section>
<section><h2>Claims</h2><div id="claims"></div></section>
<section><h2>Adversarial log</h2><div id="adv"></div></section>
<section><h2>Experiments (ranked by leverage)</h2><div id="exps"></div></section>
<section><h2>Rejected at the MCP boundary</h2><div id="rej"></div></section>
<section><h2>Benchmark</h2><div id="bench"></div></section>
<section><h2>Provenance</h2><div id="prov"></div></section></main>
<script>__CY__</script>
<script>const D=__DATA__;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const H=D.header,F=D.findings;
document.getElementById('hdr').innerHTML=
 `<span class=pill>${esc(H.corpus)}</span><span class=pill>${H.papers} papers</span><span class=pill>${H.tokens_estimated} tokens (${esc(H.token_label)})</span>`+
 `<span class="pill ${H.verify_pass?'pass':'fail'}">verify ${H.verify_pass?'PASS':'FAIL'}</span><span class=pill>state ${esc(H.final_state)}</span>`+
 `<span class=pill>ledger head ${esc(H.ledger_head.slice(0,16))} (${H.ledger_entries})</span><span class=pill>${esc(H.one_request)}</span>`+
 `<span class="pill ${H.lossless?'pass':'warn'}">${H.lossless?'nothing dropped':'context reduced: '+H.drops.length+' drop(s)'}</span>`;
function passage(a){const p=D.passages[a];return p?`<div class=card><b>${esc(a)}</b> <span class=small>p.${p.page??'-'} ${esc(p.kind)}</span><br>${esc(p.text)}</div>`:`<code>${esc(a)}</code>`}
function refs(ids){return ids.map(i=>{const r=F.refs[i];return `<details><summary>${esc(i)} ${esc(r.anchor_id)} <span class=small>${esc(r.match_mode)}</span></summary>${passage(r.anchor_id).replace(esc(r.quote),'<mark>'+esc(r.quote)+'</mark>')}<div class=small>quote: ${esc(r.quote)}</div></details>`}).join('')}
const nodes=D.papers.map(p=>({data:{id:p.id,label:p.id+(p.planted?' (planted)':'')}}));
let edges=[];
if(F){for(const [cid,c] of Object.entries(F.contradictions)){const ps=[...new Set(c.claim_ids.map(x=>F.claims[x].paper_id))];
 const lab=F.labels[cid].label;edges.push({data:{id:cid,source:ps[0],target:ps[ps.length>1?1:0],lab:lab,color:D.colors[lab]||'#999',dashed:lab!=='genuine_candidate'&&lab!=='contested'}})}}
let cy=cytoscape({container:document.getElementById('cy'),elements:{nodes,edges:[]},layout:{name:'circle'},
 style:[{selector:'node',style:{label:'data(label)','background-color':'#34495e',color:'#222','font-size':10,'text-valign':'bottom'}},
        {selector:'edge',style:{'line-color':'data(color)',width:3,'curve-style':'bezier','target-arrow-shape':'none'}},
        {selector:'edge[?dashed]',style:{'line-style':'dashed'}}]});
function setEdges(showAll){cy.edges().remove();cy.add(edges.filter(e=>showAll||['genuine_candidate','contested'].includes(e.data.lab)));}
setEdges(false);document.getElementById('tg').onchange=e=>setEdges(e.target.checked);
cy.on('tap','edge',ev=>{const cid=ev.target.id(),c=F.contradictions[cid],L=F.labels[cid];
 let h=`<h3>${esc(cid)}: ${esc(L.label)}</h3><p>${esc(c.conflict_type)} - ${esc(c.rationale)}<br><span class=small>${esc(L.why)} (label assigned by code)</span></p><div class=cols>`;
 for(const x of c.claim_ids){const cl=F.claims[x];h+=`<div class=card><b>${esc(x)}</b> ${esc(cl.paper_id)}<br>${esc(cl.statement)}<br><span class=small>${esc(JSON.stringify(cl.conditions))}</span>${refs(cl.evidence_refs)}</div>`}
 h+='</div>';
 const rs=Object.values(F.reconciliations).filter(r=>r.contradiction_id===cid);
 h+='<h4>Reconciliation attempts</h4><table><tr><th>category</th><th>holds</th><th>explanation</th><th>evidence</th></tr>'+rs.map(r=>`<tr><td>${esc(r.category)}</td><td>${r.holds?'yes':(r.no_evidence_found?'none found':'no')}</td><td>${esc(r.explanation)}</td><td>${refs(r.verified_refs)}${(r.inspected_anchors||[]).map(esc).join(', ')}</td></tr>`).join('')+'</table>';
 const ex=Object.values(F.experiments).filter(e=>e.contradiction_ids.includes(cid));
 h+=ex.map(e=>`<h4>Experiment ${esc(e.experiment_id)}</h4><p>${esc(e.question)}<br>varied: ${esc(e.varied)}</p>`).join('');
 document.getElementById('edge').innerHTML=h});
const $=id=>document.getElementById(id);
if(!F){$('claims').innerHTML=$('adv').innerHTML=$('exps').innerHTML='<p class=placeholder>No model phases were run (BLOCKED: SUBQ_API_KEY not set). Nothing here is simulated.</p>'}
else{
 $('claims').innerHTML='<table><tr><th>id</th><th>paper</th><th>statement</th><th>dataset</th><th>metric</th><th>refs</th></tr>'+Object.entries(F.claims).map(([i,c])=>`<tr><td>${esc(i)}</td><td>${esc(c.paper_id)}</td><td>${esc(c.statement)}</td><td>${esc(c.conditions.dataset)} ${esc(c.conditions.dataset_version)}</td><td>${esc(c.conditions.metric)}</td><td>${c.evidence_refs.length}</td></tr>`).join('')+'</table>';
 $('adv').innerHTML='<table><tr><th>candidate</th><th>label</th><th>why</th><th>coverage</th></tr>'+Object.entries(F.labels).map(([i,l])=>`<tr><td>${esc(i)}</td><td>${esc(l.label)}</td><td>${esc(l.why)}</td><td>${esc(JSON.stringify(l.coverage))}</td></tr>`).join('')+'</table>';
 $('exps').innerHTML=F.experiments.length?'<table><tr><th>id</th><th>question</th><th>varied</th><th>leverage</th><th>cost</th></tr>'+F.experiments.map(e=>`<tr><td>${esc(e.experiment_id)}</td><td>${esc(e.question)}</td><td>${esc(e.varied)}</td><td>${e.leverage.score} (${e.leverage.claims_settled} claims + ${e.leverage.downstream_papers} downstream)</td><td>${esc(e.cost)}</td></tr>`).join('')+'</table>':'<p class=small>No surviving conflicts, no experiments.</p>';
}
$('rej').innerHTML=D.rejections.length?'<table><tr><th>tool</th><th>item</th><th>errors</th></tr>'+D.rejections.map(r=>`<tr><td>${esc(r.tool)}</td><td>${esc(r.item_id)}</td><td>${r.errors.map(e=>esc(e.code+': '+e.detail)).join('<br>')}</td></tr>`).join('')+'</table>':'<p class=small>None logged in this run.</p>';
const B=D.benchmark;
$('bench').innerHTML=B?'<pre>'+esc(JSON.stringify(B,null,1))+'</pre>':'<p class=placeholder>[measured] conditions A-E have not been run (needs SUBQ_API_KEY).</p>';
$('prov').innerHTML='<table><tr><th>check</th><th>result</th><th>detail</th></tr>'+D.verify.checks.map(c=>`<tr><td>${esc(c.check)}</td><td>${c.pass?'PASS':'FAIL'}</td><td>${esc(c.detail)}</td></tr>`).join('')+'</table><details><summary>ledger ('+D.ledger.length+' entries)</summary><pre>'+D.ledger.map(e=>e.seq+' '+e.event+' -> '+e.state_to+' '+e.hash).join('\\n')+'</pre></details>';
</script></body></html>"""


def build_report(run_dir: str | Path, out: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    data = collect(run_dir)
    page = TEMPLATE.replace("__CY__", VENDOR.read_text()).replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    out = Path(out) if out else run_dir / "report.html"
    out.write_text(page)
    return out
