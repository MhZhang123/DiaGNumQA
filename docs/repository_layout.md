# Repository layout

This is a release skeleton. The public release is organized into four main
asset groups:

1. `data/` contains the public question files, field dictionary, source
   registry, and checksums.
2. `prompts/` contains the exact prompt templates and one-shot example used by
   the archived evaluations.
3. `code/` contains dataset validation, model calls, parsing, scoring, and
   supplementary analysis workflows.
4. `model_outputs/` and `evaluation/` contain selected outputs and archived
   aggregate metrics supporting technical validation.

The public records do not include the internal `content` field. Their
`context` values are reduced to a source-registry title and an opaque locator
code. The source registry uses the same fields as Supplementary Table 1, without locator or license-status fields.
