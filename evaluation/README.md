# Evaluation

This directory contains release-candidate aggregate metrics, parsing
statistics, dataset integrity results, and the selected-run audit.

`baseline_metrics.csv`, `stage_metrics.csv`, and `parsing_metrics.csv` are
computed from the cleaned 27-run archive under `model_outputs/selected/`.
Step 5 still requires rerunning the public scoring workflow and comparing its
results byte-for-value with these archived outputs in
`scoring_reproducibility.json`.

`scoring_reproducibility.json` records rescoring of archived responses with the
public parser and scorer; it does not rerun model API calls. CoT parsing follows
the historical run topology: local vLLM runs do not use direct-answer fallback,
while hosted thinking-mode runs do.
`security_audit.json` records secret, absolute-path, table-markup, large-file,
and source-fragment scans.
