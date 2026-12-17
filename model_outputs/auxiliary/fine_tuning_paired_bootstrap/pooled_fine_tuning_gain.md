# Pooled Gain From Medical Fine-Tuning

The primary estimand is the equally weighted medical-minus-base accuracy difference
across three predefined model pairs and three prompt modes on the same questions.
Each question contributes nine paired binary comparisons. Diagnosis, treatment,
and follow-up are secondary descriptive analyses; no model-pair or prompt-mode
contrasts are tested.

| Task | Questions | Medical models | Base models | Difference (percentage points) | Question-paired bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|
| Overall | 1,232 | 5,098/11,088 (45.98%) | 4,986/11,088 (44.97%) | +1.01 | [+0.11, +1.90] |
| Diagnosis | 449 | 1,974/4,041 (48.85%) | 1,927/4,041 (47.69%) | +1.16 | [-0.32, +2.62] |
| Treatment | 400 | 1,500/3,600 (41.67%) | 1,474/3,600 (40.94%) | +0.72 | [-0.92, +2.33] |
| Follow-up | 383 | 1,624/3,447 (47.11%) | 1,585/3,447 (45.98%) | +1.13 | [-0.46, +2.76] |

## Results Interpretation

The pooled accuracy was 45.98% for the medical models and 44.97% for their base models, a difference of +1.01 percentage points (question-paired bootstrap 95% CI +0.11 to +1.90). Among 11,088 matched comparisons, the medical model alone was correct in 992, versus 880 for the base model alone. The overall interval excludes zero, supporting a positive pooled gain for similar questions under question-level resampling. All three secondary task-specific intervals include zero; they do not establish a positive gain within any individual task.

Percentile limits use 20,000 bootstrap resamples with seed 260829.
Questions are sampled with replacement; their nine paired comparisons remain
together. The 11,088 comparisons in the overall row are not 11,088 independent
questions. The interval describes uncertainty for similar questions, conditional
on these three model pairs and prompt modes. The observed difference on this fixed
1,232-question benchmark is exact and needs no sampling interval.

The accompanying per-question CSV contains the nine-comparison score totals
needed to reproduce the paired bootstrap without model-specific contrasts.
