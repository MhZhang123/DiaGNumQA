# Data dictionary notes

`data_dictionary.csv` describes every field in the public JSON and JSONL files
and every column in `source_registry.csv`.

The public question schema intentionally omits the internal source `content`
field. The public `stage` vocabulary is `Diagnosis`, `Treatment`, and
`Follow-up`.
`context` contains only the source-registry title and an opaque in-document
locator code such as `T001P01` or `F002`. It does not contain guideline text,
table title text, figure legends, or an original source table.
