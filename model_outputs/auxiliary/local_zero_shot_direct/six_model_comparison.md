# Six-model Zero-shot Direct Prompting comparison

Generated: 2026-11-20T17:07:54.027278+08:00
Dataset: `[SOURCE_PROJECT]/dataset/2026年11月15日专注糖尿病.json`; 1232 matched questions.
Primary source: each model's original `EXP_NORAG_*_results.csv`, before any post-run format repair.
Same numerical direct prompt and TS_CEM value-only exact-match score; no retrieval and no demonstration.

## Overall results

| Model | Correct / 1,232 | Accuracy | 95% Wilson CI | Parse failures |
|---|---:|---:|---:|---:|
| MedGemma-27B-Text-IT | 612/1232 | 49.68% | 46.89%–52.46% | 1 |
| Gemma-3-27B-IT | 603/1232 | 48.94% | 46.16%–51.74% | 0 |
| HuatuoGPT-3-32B | 583/1232 | 47.32% | 44.55%–50.11% | 0 |
| Qwen3-32B-AWQ | 581/1232 | 47.16% | 44.38%–49.95% | 0 |
| Lingshu-7B | 459/1232 | 37.26% | 34.60%–39.99% | 2 |
| Qwen2.5-VL-7B-Instruct | 457/1232 | 37.09% | 34.44%–39.83% | 1 |

## By clinical task

| Model | Diagnosis (n=449) | Treatment (n=400) | Follow-up (n=383) |
|---|---:|---:|---:|
| Qwen3-32B-AWQ | 225/449 (50.11%) | 178/400 (44.50%) | 178/383 (46.48%) |
| HuatuoGPT-3-32B | 232/449 (51.67%) | 185/400 (46.25%) | 166/383 (43.34%) |
| Lingshu-7B | 185/449 (41.20%) | 132/400 (33.00%) | 142/383 (37.08%) |
| Qwen2.5-VL-7B-Instruct | 187/449 (41.65%) | 126/400 (31.50%) | 144/383 (37.60%) |
| Gemma-3-27B-IT | 221/449 (49.22%) | 185/400 (46.25%) | 197/383 (51.44%) |
| MedGemma-27B-Text-IT | 232/449 (51.67%) | 172/400 (43.00%) | 208/383 (54.31%) |

## Stage-specific differences within matched pairs

| First model | Second model | Diagnosis | Treatment | Follow-up |
|---|---|---:|---:|---:|
| Qwen3-32B-AWQ | HuatuoGPT-3-32B | +1.56 pp | +1.75 pp | -3.13 pp |
| Qwen2.5-VL-7B-Instruct | Lingshu-7B | -0.45 pp | +1.50 pp | -0.52 pp |
| Gemma-3-27B-IT | MedGemma-27B-Text-IT | +2.45 pp | -3.25 pp | +2.87 pp |

Positive values favor the second model. These stage-specific differences are descriptive.

## Matched model pairs

| First model | Second model | First only | Second only | Both correct | Both wrong | Second minus first | Source-cluster bootstrap 95% CI | Exact McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-32B-AWQ | HuatuoGPT-3-32B | 85 | 87 | 496 | 564 | +0.16 pp | [-2.13, +2.72] pp | 0.9393 |
| Qwen2.5-VL-7B-Instruct | Lingshu-7B | 75 | 77 | 382 | 698 | +0.16 pp | [-1.99, +2.08] pp | 0.9354 |
| Gemma-3-27B-IT | MedGemma-27B-Text-IT | 87 | 96 | 516 | 533 | +0.73 pp | [-1.56, +2.86] pp | 0.5544 |

The bootstrap resamples 53 source documents with replacement (10,000 draws, seed 260829) and preserves all questions within each sampled document. The p values are exploratory and unadjusted; questions share source documents, so the independence assumption for a conventional McNemar test may be violated. The 32B comparison also mixes AWQ and online FP8 quantization, preventing a clean attribution to medical fine-tuning.
All three source-cluster bootstrap CIs include zero; the small overall pairwise advantages are not robust evidence of superiority.

## Cross-model overlap

- Correct for all six models: 240 questions.
- Wrong for all six models: 362 questions.
- Correct for at least one model: 870 questions.
- Questions wrong for all six by task: Diagnosis 131/449 (29.18%), Treatment 137/400 (34.25%), Follow-up 94/383 (24.54%).
- These counts describe complementarity on this dataset; they do not imply an available combined system.

## Format-repair sensitivity

| Model | Original correct | Post-run repaired correct | Changed answers |
|---|---:|---:|---:|
| Lingshu-7B | 459 | 461 | 2 |
| Qwen2.5-VL-7B-Instruct | 457 | 458 | 1 |

Post-run repair was a separate model call on malformed responses. It is excluded from the primary table.

## Interpretation and limits

The six configurations range from 37.09% to 49.68% exact match. The table shows observed performance on this predominantly English, closed-book, numerical question set (two questions contain Chinese drug-name parentheticals); it does not establish clinical safety or general medical ability. The questions include 2026 source material that may postdate model training. This evaluator compares the numeric `value` only, using a small floating-point tolerance; it does not score units, inequality direction, or reasoning quality. The evaluation script can make format-only retries after malformed responses, and the separate 7B repair pass adds further calls. Prompt condition, serving settings, and quantization should be recorded in any paper table.

## Files

Each model's subdirectory contains `zero_shot_direct_analysis.md`, `zero_shot_direct_summary.json`, and `zero_shot_direct_errors.csv`. This directory contains the combined CSV/JSON summary and paired-comparison CSV.
