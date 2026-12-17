# Changelog

All notable changes to the DiaGNumQA repository are documented here.

## Unreleased

- Standardized the dataset name to DiaGNumQA and updated the question filenames.
- Aligned the source registry with Supplementary Table 1 and updated linked question and evaluation metadata.

### Added

- Release skeleton for the DiaGNumQA repository.
- Repository-level MIT license and dataset-level CC BY 4.0 notice.
- Initial README, citation metadata, dependency manifests, documentation
  placeholders, and test skeletons.
- The selected local and hosted configurations for the nine-model baseline.
- Release-candidate public JSON/JSONL records with the internal `content`
  field removed.
- Public `context` values reduced to a source-registry title and an opaque
  locator code.
- Exact archived prompt templates for zero-shot direct, zero-shot
  chain-of-thought, and one-shot chain-of-thought.
- Cleaned OpenAI-compatible evaluator, scoring, orchestration, hosted wrappers,
  and supplementary analysis scripts with environment-based credentials.
- Model registry for the nine selected baseline configurations.
- Cleaned 27-run selected-output archive, run manifest, configuration-comparison
  auxiliary files, and baseline/stage/parsing metric tables.
- End-to-end archived-response rescoring and repository security/copyright audit
  scripts.
- Provider-aware CoT parser topology matching the original local and hosted
  evaluation workflows.
- Manual review of all 54 source records for derived-only redistribution.
- Publication target changed to a complete Figshare repository-snapshot DOI.
- `data_dictionary.csv`, the 54-row Supplementary Table 1 source registry, and
  dataset checksums.
- Automated schema, source-linkage, content-removal, and JSON/JSONL consistency
  checks.

### Planned for v1.0.0

- A 1,232-record public question dataset in JSON and JSONL.
- Public schema without the internal source `content` field.
- English `stage` values: `Diagnosis`, `Treatment`, and `Follow-up`.
- A source registry whose public columns match the Supplementary Table 1 contract;
  locator and license-status columns will not be included.
- Selected evaluation outputs for the nine-model, three-prompt baseline.
- Automated schema, source-registry, scoring, and cross-file consistency
  checks.
