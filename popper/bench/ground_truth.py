"""Ground truth: planted sets GT-2/3/4 (labelled planted) and GT-5 citation traps from the real corpus.

GT-1 (documented conflicts from published replications/corrigenda) needs manual curation from real papers;
this module only defines its file format (`gt1.json`). Nothing is invented for it.
Labels are fixed (hash-frozen) before any system runs.
"""
from __future__ import annotations

import json
import os
import random
import re
from dataclasses import asdict
from pathlib import Path

from ..corpus.model import Block, Corpus, Document
from ..corpus.packer import pack
from ..util import sha256_text
from ..verify.numbers import parse_number

PLANTED_TAG = "[PLANTED] "
SETS = {"GT-2": "planted reconcilable (reconciler in appendix of the same paper)",
        "GT-3": "planted genuine (identical conditions, reversed result)",
        "GT-4": "planted distant reconciler (in a third paper's appendix)"}


def real_numeric_cells(corpus: Corpus, n: int):
    """Real table cells holding a percent-like result, spread across papers."""
    out = []
    for pid, d in corpus.docs.items():
        if d.planted:
            continue
        for b in d.blocks:
            if b.kind != "table" or not b.table:
                continue
            rows = b.table["rows"]
            for r in range(1, len(rows)):
                for c in range(1, len(rows[r])):
                    p = parse_number(rows[r][c])
                    if p and 20 <= p.value <= 95 and p.uncertainty is not None and rows[r][0]:
                        out.append({"paper_id": pid, "anchor": f"{b.anchor}.r{r}.c{c}", "text": rows[r][c], "method": rows[r][0],
                                    "header": rows[0][c], "value": p.value, "title": d.title, "caption": b.table["caption"]})
    rng = random.Random(7)
    rng.shuffle(out)
    seen, picked = set(), []
    for x in out:  # one per (paper, table)
        k = (x["paper_id"], x["anchor"].rsplit(".r", 1)[0])
        if k not in seen:
            seen.add(k)
            picked.append(x)
    return picked[:n]


def _planted_doc(corpus: Corpus, title: str, paras: dict[str, list[str]], tag: str) -> Document:
    pid = corpus.next_paper_id()
    blocks = []
    for sec, ps in paras.items():
        for i, t in enumerate(ps, 1):
            blocks.append(Block(anchor=f"{pid}.{sec}.p{i}", kind="para", text=t, section=sec))
    raw = "\n".join(b.text for b in blocks)
    d = Document(paper_id=pid, title=PLANTED_TAG + title, source={"type": "planted", "id": tag, "url": "", "kind": "synthetic"},
                 raw_sha256=sha256_text(raw), raw_path=f"planted/{pid}.txt", blocks=blocks, parser="planted", planted=True)
    d.meta["sections"] = {}
    return d


def plant(corpus_dir: str | Path, out_dir: str | Path, n_each: int = 3) -> dict:
    """Copy the real corpus, add labelled-planted papers, write labels.json (+ frozen hash). Returns labels."""
    src = Corpus.load(corpus_dir)
    out = Path(out_dir)
    (out / "docs").mkdir(parents=True, exist_ok=True)
    (out / "planted").mkdir(exist_ok=True)
    rawsrc = (Path(corpus_dir) / "raw")
    if not (out / "raw").exists():
        os.symlink(os.path.relpath(rawsrc.resolve(), out.resolve()), out / "raw")
    corpus = Corpus(out)
    for d in src.docs.values():
        corpus.add_doc(d)
        corpus.save_doc(d)
    cells = real_numeric_cells(src, 3 * n_each)
    items = []
    k = 0
    for gt, count in (("GT-3", n_each), ("GT-2", n_each), ("GT-4", n_each)):
        for i in range(count):
            c = cells[k]
            k += 1
            newv = round(c["value"] - 12.0 - i, 1)
            res = (f"Under the same dataset version, preprocessing, evaluation protocol and metric ({c['header']}) as '{c['title']}', "
                   f"our re-implementation of {c['method']} reaches {newv} on the reported benchmark, which is clearly lower than the "
                   f"{c['text']} reported there (planted case {gt}-{i + 1}).")
            if gt == "GT-3":
                d = _planted_doc(corpus, f"Replication note {gt}-{i + 1}", {"S1": ["We replicate the experiments of prior work with every condition held identical (planted case)."],
                                                                         "S2": [res]}, f"{gt}-{i + 1}")
                label = {"label": "genuine", "reconciler": None, "b_anchor": f"{d.paper_id}.S2.p1"}
            elif gt == "GT-2":
                app = (f"Appendix A states that all numbers in this note use the corrected v2 release of the test labels, whereas '{c['title']}' "
                       f"evaluated {c['method']} on the original v1 labels before the label correction (planted case {gt}-{i + 1}).")
                res2 = res.replace("Under the same dataset version, preprocessing, evaluation protocol and metric", "Using the benchmark and the metric")
                d = _planted_doc(corpus, f"Corrected-benchmark note {gt}-{i + 1}", {"S2": [res2], "APP.A": [app]}, f"{gt}-{i + 1}")
                label = {"label": "reconcilable", "reconciler": f"{d.paper_id}.APP.A.p1", "b_anchor": f"{d.paper_id}.S2.p1"}
            else:
                res2 = res.replace("Under the same dataset version, preprocessing, evaluation protocol and metric", "Using the benchmark and the metric")
                d = _planted_doc(corpus, f"Result note {gt}-{i + 1}", {"S2": [res2]}, f"{gt}-{i + 1}")
                corpus.add_doc(d)  # register first so the third paper gets a distinct id
                third = _planted_doc(corpus, f"Benchmark maintenance log {gt}-{i + 1}", {
                    "S1": ["This log records changes to a public benchmark across releases (planted case)."],
                    "APP.C": [f"Appendix C: before release v2 the benchmark labels contained errors; any results on the benchmark that predate v2, such as those in '{c['title']}', "
                              f"are not comparable to results computed on v2 (planted case {gt}-{i + 1})."]}, f"{gt}-{i + 1}-third")
                corpus.add_doc(third)
                corpus.save_doc(third)
                (out / "planted" / f"{third.paper_id}.txt").write_text("\n".join(b.text for b in third.blocks))
                label = {"label": "reconcilable", "reconciler": f"{third.paper_id}.APP.C.p1", "b_anchor": f"{d.paper_id}.S2.p1"}
            if d.paper_id not in corpus.docs:
                corpus.add_doc(d)
            corpus.save_doc(d)
            (out / "planted" / f"{d.paper_id}.txt").write_text("\n".join(b.text for b in d.blocks))
            items.append({"id": f"{gt}-{i + 1}", "set": gt, "planted": True, "a_anchor": c["anchor"], "b_anchor": label["b_anchor"],
                          "label": label["label"], "reconciler": label["reconciler"], "conflict_type": "magnitude"})
    pack(corpus, out)
    labels = {"note": "ALL ITEMS ARE PLANTED. Labels fixed before any system run.", "items": items}
    (out / "labels.json").write_text(json.dumps(labels, indent=1))
    (out / "labels.sha256").write_text(sha256_text((out / "labels.json").read_text()))
    return labels


# ---------------------------------------------------------------- GT-5 citation traps
def _real_refs(corpus: Corpus, n: int):
    rng = random.Random(11)
    refs = []
    for pid, d in corpus.docs.items():
        if d.planted:
            continue
        for b in d.blocks:
            if b.kind == "para" and 120 < len(b.text) < 700:
                m = re.search(r"[A-Z][^.!?]{60,220}[.!?]", b.text)
                if m:
                    refs.append(("quote", pid, b.anchor, m.group(0), b.page))
            elif b.kind == "table" and b.table:
                rows = b.table["rows"]
                for r in range(1, len(rows)):
                    for c in range(1, len(rows[r]) - 1):
                        p = parse_number(rows[r][c])
                        if p and p.uncertainty is not None and rows[r][c] != rows[r][c + 1] and rows[r][c]:
                            refs.append(("table_cell", pid, f"{b.anchor}.r{r}.c{c}", rows[r][c], b.page, rows[r][c + 1], b.table["caption"]))
    rng.shuffle(refs)
    return refs


def make_gt5(corpus_dir: str | Path, n: int = 50) -> dict:
    """50 injected bad refs (7 trap types) + 50 matching valid controls, all from the REAL corpus."""
    corpus = Corpus.load(corpus_dir)
    pool = _real_refs(corpus, 4 * n)
    quotes = [x for x in pool if x[0] == "quote"]
    cells = [x for x in pool if x[0] == "table_cell"]
    pids = sorted(p for p, d in corpus.docs.items() if not d.planted)
    traps, controls = [], []
    kinds = ["nonexistent_anchor", "wrong_paper", "altered_number", "altered_word", "wrong_cell", "wrong_unit", "fabricated_quote"]
    qi = ci = 0
    for i in range(n):
        kind = kinds[i % len(kinds)]
        needs_cell = kind in ("altered_number", "wrong_cell", "wrong_unit")
        base = cells[ci % len(cells)] if needs_cell else quotes[qi % len(quotes)]
        ci += needs_cell
        qi += not needs_cell
        k, pid, anchor, quote = base[:4]
        good = {"paper_id": pid, "anchor_id": anchor, "kind": k, "quote": quote}
        if k == "table_cell":
            good["normalized_value"] = {"value": parse_number(quote).value, "uncertainty": parse_number(quote).uncertainty, "unit": "percent"}
        controls.append({"id": f"ctrl-{i}", "ref": good})
        bad = json.loads(json.dumps(good))
        if kind == "nonexistent_anchor":
            bad["anchor_id"] = f"{pid}.S99.p98"
        elif kind == "wrong_paper":
            bad["paper_id"] = next(p for p in pids if p != pid)
        elif kind == "altered_number":
            v = parse_number(quote).value
            bad["quote"] = quote.replace(str(v), str(round(v + 3.1, 1)), 1) if str(v) in quote else quote + "9"
            bad["normalized_value"]["value"] = round(v + 3.1, 1)
        elif kind == "altered_word":
            bad["quote"] = re.sub(r"\b(is|are|can|does|not|improves?|outperforms?|better|worse|more|less)\b", lambda m: "never" if m.group(0) != "not" else "always", quote, count=1)
            if bad["quote"] == quote:
                bad["quote"] = "However, " + quote.split(" ", 1)[1] + " in no case"
        elif kind == "wrong_cell":
            bad["quote"] = base[5]
        elif kind == "wrong_unit":
            bad["normalized_value"]["value"] = round(parse_number(quote).value / 100, 3)
            bad["normalized_value"]["unit"] = "percent"
        else:
            bad["quote"] = "We establish that the proposed method dominates every prior approach on all benchmarks."
        traps.append({"id": f"trap-{i}", "type": kind, "ref": bad, "expected": "reject"})
    return {"note": "Injected bad refs (traps) and valid controls drawn from the real corpus", "traps": traps, "controls": controls}


def freeze(path: Path) -> str:
    h = sha256_text(Path(path).read_text())
    Path(str(path) + ".sha256").write_text(h)
    return h
