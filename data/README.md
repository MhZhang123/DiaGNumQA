# Data

This directory contains the pre-release public dataset candidate and metadata.
Publication is withheld until the remaining licensing, evaluation, and
security audits pass.

Current release-candidate files:

```text
DiaGNumQA_diabetes_guideline_questions_v1.json
DiaGNumQA_diabetes_guideline_questions_v1.jsonl
data_dictionary.csv
source_registry.csv
dataset_checksums.sha256
```

The public records omit the internal source `content` field. The public
`context` values contain only a source-registry title and opaque locator code.
The public
`stage` vocabulary is `Diagnosis`, `Treatment`, and `Follow-up`.
The `country/region` values in the question file are `China`, `United States`,
and `Europe`; `source_registry.csv` uses the same six columns and values as Supplementary Table 1.

`source_identifier_aliases.csv` maps the ten original source URLs to the DOIs used in Supplementary Table 1 for reproducing the public export.
