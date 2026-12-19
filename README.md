<h1 align="center">popper</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/model-SubQ%20Savant%201.4-7E3FB2" alt="SubQ Savant 1.4">
  <img src="https://img.shields.io/badge/%23BuiltWithSavant-contest-black" alt="#BuiltWithSavant">
</p>

popper is an MCP server that finds contradictions across scientific papers. It reads a whole field's papers, appendices and errata in one SubQ Savant request, maps which claims disagree, tries to explain each conflict away with differences in data, metrics or method, and designs the experiment that would settle the conflicts that remain.

Every quote, table cell and number the model cites is checked against the source text before a finding is accepted. Counting, statistics and the final labels are computed in code, and every step is written to a hash-chained ledger.

<p align="center">
  <img src="assets/citation-traps.gif" alt="popper indexing 10 arXiv papers, rejecting 50 doctored citations and passing verify" width="900">
  <br><sub>Indexing a real corpus, rejecting doctored citations, verifying the ledger.</sub>
</p>

## Use as an MCP server

popper runs on macOS and Linux with Python 3.12. The model is SubQ Savant through [OpenCode](https://opencode.ai), which serves `opencode/subq-savant-1.4-free` without an API key.

### 1. Install and build a corpus

```bash
git clone https://github.com/fozagtx/popper && cd popper
uv venv --python 3.12 && uv pip install -e ".[dev]"
.venv/bin/popper doctor
```

Papers are fetched, not redistributed. This builds the 10-paper dataset-distillation corpus used in the results below:

```bash
.venv/bin/popper corpus build --out corpora/dd-real \
  --source arxiv:1811.10959 --source arxiv:2006.05929 --source arxiv:2102.08259 \
  --source arxiv:2110.04181 --source arxiv:2203.11932 --source arxiv:2206.00719 \
  --source arxiv:2211.11004 --source arxiv:2306.13092 --source arxiv:2310.00093 \
  --source arxivpdf:2301.07014
```

Sources can be arXiv (LaTeX source when available), arXiv PDF, PubMed Central, bioRxiv, medRxiv, OpenReview or a local PDF. `--query "<topic>" --max-papers N` searches arXiv instead.

### 2. Connect OpenCode

The repository ships an `opencode.json`. Start OpenCode in the `popper` folder and it loads the server. To use popper from another project, add this entry with absolute paths:

```json
{
  "model": "opencode/subq-savant-1.4-free",
  "mcp": {
    "popper-mcp": {
      "type": "local",
      "command": ["/absolute/popper/.venv/bin/popper", "mcp", "--stdio",
                  "--corpus", "/absolute/popper/corpora/dd-real", "--run", "/absolute/popper/runs/opencode"]
    }
  }
}
```

The server exposes 13 tools. Findings enter only through `submit_claim`, `submit_contradiction`, `submit_method_difference`, `submit_reconciliation`, `submit_counter_evidence` and `submit_experiment`, and each phase allows only its own tools. [`AGENTS.md`](AGENTS.md) gives OpenCode the workflow and citation rules.

### 3. Run

```bash
.venv/bin/popper run --corpus corpora/dd-real --run runs/dd-real
.venv/bin/popper verify --run runs/dd-real
.venv/bin/popper report --run runs/dd-real
```

`--stop-after index` stops before the model phases, which is useful for checking a new corpus.

## How a run works

1. **Ingest.** Each paper is hashed and parsed into anchored blocks: sections, paragraphs, table cells, captions, footnotes and errata (`P017.APP.B.T3.r4.c2` is row 4, column 2 of table 3 in appendix B of paper 17).
2. **Pack.** The whole corpus is packed in citation order, each paper followed by its appendices and errata. Anything dropped to fit the budget is recorded.
3. **Contradictions.** Savant extracts claims with their conditions and proposes conflicting pairs.
4. **Alternative explanations.** A separate Savant pass must try eight benign explanations for every conflict: dataset version, population, metric definition, preprocessing, baseline, statistical power, evaluation protocol and errata. Code assigns the final label: reconciled, contested, genuine candidate or resolved by erratum.
5. **Experiments.** For each surviving conflict Savant designs the experiment that would settle it. Code ranks them by how many claims they settle.
6. **Verify and seal.** Quotes must match after Unicode, ligature and hyphenation normalization. Table cells must match the stored cell and its units. Numbers must match after unit conversion.

## Measured results

On the 10-paper corpus above, packed with no drops:

| Measure | Result |
|---------|-------:|
| Papers | 10 (9 LaTeX, 1 PDF) |
| Anchors | 1,207 |
| Packed size | 223,813 tokens (estimated at 3.5 characters per token) |
| Altered quotes and wrong anchors rejected | 50 / 50 |
| Valid citations accepted | 50 / 50 |

The citation test injects word swaps, changed numbers, wrong anchors and wrong papers into otherwise valid citations (`popper bench gt5`). An earlier version accepted a one-word negation through the fuzzy matcher; whole-word edits and any change to a number are now rejected.

The test suite has 58 tests: `.venv/bin/python -m pytest -q`. Tests that need the real corpus skip until it is built.

## Commands

| Command | Purpose |
|---------|---------|
| `popper doctor` | Check parsers and the Savant backend |
| `popper corpus build --out <dir> --source <id>` | Fetch and parse papers |
| `popper run --corpus <dir> --run <dir>` | Run all phases |
| `popper verify --run <dir>` | Recompute the hash chain and re-check every accepted citation |
| `popper report --run <dir>` | Build the HTML report with the contradiction graph |
| `popper baseline --corpus <dir> --run <dir> --strategy fts5-4k` | Run a retrieval baseline on the same corpus |
| `popper bench gt5 --corpus <dir> --out <dir> --run <dir>` | Run the citation-trap test |
| `popper mcp --stdio --corpus <dir> --run <dir>` | Start the MCP server |

Planted benchmark cases are labelled `[PLANTED]` in their titles. Their labels are frozen by hash in [`corpora/dd-real-planted`](corpora/dd-real-planted).

Licensed under [MIT](LICENSE).
