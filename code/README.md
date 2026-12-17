# Code

The released code will include only workflows used to prepare, validate,
evaluate, parse, score, or summarize the published dataset.

Planned structure:

```text
data/          Public dataset cleaning, dictionary/registry building, checksums, and validation
evaluation/    Prompting, parsing, scoring, and run orchestration
commercial/    Hosted-model orchestration entry points
analysis/      Archived supplementary analyses
```

## Core evaluator

```bash
python code/evaluation/evaluate_openai_compatible.py \
  --input data/DiaGNumQA_diabetes_guideline_questions_v1.json \
  --model MODEL_NAME --served-model SERVED_MODEL_ID \
  --base-url "$MODEL_BASE_URL" --provider openai-compatible \
  --mode zero-shot-direct --output-dir runs/example --validate-only
```

Hosted wrappers read credentials from `.env` or the process environment. The
local orchestrator requires a private server map with `display_name` and
`base_url` columns; model weights and deployment paths are deliberately not
part of this repository.

## Selected configurations

`code/model_registry.csv` records the nine selected model configurations and
environment-variable names. No endpoint URL, credential, GPU allocation, or
model weight path is stored.

## Selected-output archiving

```bash
python code/evaluation/archive_selected_outputs.py \
  --dataset data/DiaGNumQA_diabetes_guideline_questions_v1.json \
  --source-results SOURCE_RESULTS_ROOT \
  --output-root model_outputs \
  --metrics-dir evaluation
```

The script removes endpoint and server-path metadata, strips obsolete internal
source fields, verifies each archived score against the public reference
answer, and emits standardized per-run JSON/CSV plus aggregate metric tables.
