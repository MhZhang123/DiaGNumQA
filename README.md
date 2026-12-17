# DiaGNumQA

DiaGNumQA (Diabetes Guideline Numerical Question Answering) is a clinician-authored, English-language numerical question-answering
dataset derived from diabetes care guidelines. This checkout contains the
release-candidate public dataset, metadata, prompts, cleaned evaluation code,
selected model outputs, and archived baseline metrics.

## Status

- Dataset v1 release candidate contains 1,232 records.
- All questions are clinician-authored; no AI-generated questions are included
  in the provenance model.
- The public question schema intentionally omits the internal `content` field.
- Public `context` is reduced to the source-registry title and an opaque
  in-document locator code such as `T001P01` or `F002`; it excludes guideline
  text, table titles, and figure legends.
- Public labels and repository-facing content use English where practical.
- `stage` values are standardized as `Diagnosis`, `Treatment`, and
  `Follow-up`.
- `source_registry.csv` is identical to Supplementary Table 1. It intentionally excludes source locator and license-status
  fields.
- The primary evaluation baseline is fixed to nine models with three prompt
  protocols; the selected local and hosted configurations are recorded in
  `docs/baseline_configuration.md`.
- The derived dataset is released as CC BY 4.0; repository code is released
  as MIT.
- All 54 source records were manually reviewed for derived-only redistribution.
- Third-party source documents are not redistributed. The public release will
  receive a Figshare DOI.

## Layout

```text
data/              Public dataset files, dictionary, source registry, checksums
prompts/           Prompt templates and one-shot example
code/              Dataset checks, evaluation, parsing, scoring, and analysis
model_outputs/     Selected per-question outputs and run metadata
evaluation/        Archived metrics and reproducibility reports
docs/              Release, source-selection, and reproducibility notes
tests/             Structural and behavioral checks for release assets
```

## Deposit

The public release snapshot will be deposited to Figshare and assigned a DOI.
The deposit will contain the complete reviewed repository snapshot. The dataset
files are licensed CC BY 4.0; code is licensed MIT.

The source code and release assets are hosted at
<https://github.com/MhZhang123/DiaGNumQA>.

## Requirements

Python 3.11 is the target runtime for the released core workflow. Install the
core dependencies with:

```bash
python -m pip install -r requirements.txt
```

Reproducing local open-weight model inference additionally requires GPU
software and the optional pinned vLLM environment described in
`requirements-vllm.txt`.

## Security

API credentials must be supplied through a local `.env` file or process
environment variables. Use `.env.example` as the variable-name reference. Do
not commit credentials, private endpoints, model weights, source PDFs, or raw
server logs.
