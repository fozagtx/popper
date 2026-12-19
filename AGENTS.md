# Popper for OpenCode agents

Popper finds contradictions across a corpus of scientific papers. You (the model) do the cross-paper reasoning.
Code does counting, quote and number verification, labelling and sealing. You never assign labels and never count.

## How the tools are wired
The `popper-mcp` MCP server (see `opencode.json`) is the only way to record findings. It reads the active corpus and
run from `.popper_active.json` (written by `popper run`) or from `POPPER_CORPUS` / `POPPER_RUN`, and the current phase from
`<run>/phase.json`. Tools outside the current phase are refused. The tool names appear to you prefixed with `popper-mcp_`.
Every tool takes one object argument named `args`.

## Evidence rules (any violation rejects the WHOLE submission)
- Cite `paper_id`, `anchor_id` exactly as in square brackets in the corpus (`[P004.S3.2.T1]`, cells are `<table anchor>.r<row>.c<col>`, 0-based, row 0 = header).
- `quote` must be verbatim text of that anchor (table cells: the exact cell text, kind `table_cell`). Numbers must match.
- A claim's refs must belong to the claim's paper unless `third_party: true`.
- A rejected id may be resubmitted once, corrected. A second rejection is final.

## Workflow (one phase at a time; the orchestrator advances the phase)
1. CONTRADICTION: `submit_claim` for each comparable empirical claim (with conditions and a numeric `result` when applicable), then `submit_contradiction` (needs a verified ref from each side) and `submit_method_difference`. `read_anchor` to inspect context.
2. ALT_NARRATIVE: for each candidate, for each of the 8 categories (dataset_version, population, metric_definition, preprocessing, baseline, statistical_power, evaluation_protocol, erratum) call `submit_reconciliation` with `holds: true` plus refs, or `no_evidence_found: true` plus `inspected_anchors`. Use `submit_counter_evidence` to attack a reconciliation that does not hold. You may propose a missed conflict with `submit_contradiction`.
3. EXPERIMENT: `submit_experiment` only for contradictions labelled genuine_candidate or contested (labels come from code).
4. SEAL (code): `ledger_verify`, `report_build`.

Run the whole pipeline with `.venv/bin/popper run --corpus corpora/dd-real --run runs/<name>` (default backend `opencode`).
