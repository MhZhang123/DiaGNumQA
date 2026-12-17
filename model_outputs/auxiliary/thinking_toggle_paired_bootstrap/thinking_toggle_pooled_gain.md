# Pooled Gain From Thinking Mode

The primary comparison pools two models and three English prompting modes with
equal weight. Each question contributes six matched on-minus-off score differences.
Both conditions use the same dataset, prompt text, 4,096-token output cap,
temperature, answer parser, direct-prompt retry rule, and TS-CEM scoring.
Only the thinking flag differs. Diagnosis, treatment, and follow-up are
secondary descriptive subsets; no model or prompt-mode contrasts are tested.

| Task | Questions | Thinking on | Thinking off | Delta (percentage points) | Paired bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|
| Overall | 1,232 | 3,920/7,392 (53.03%) | 3,725/7,392 (50.39%) | +2.64 | [+1.26, +4.02] |
| Diagnosis | 449 | 1,524/2,694 (56.57%) | 1,426/2,694 (52.93%) | +3.64 | [+1.22, +6.05] |
| Treatment | 400 | 1,169/2,400 (48.71%) | 1,125/2,400 (46.88%) | +1.83 | [-0.29, +3.96] |
| Follow-up | 383 | 1,227/2,298 (53.39%) | 1,174/2,298 (51.09%) | +2.31 | [-0.22, +4.87] |

Among 7,392 matched comparisons, thinking on alone was correct in 824 and thinking off alone in 629.
Answer parsing failed 30 times with thinking on and 2 times with thinking off. Output was truncated 38 versus 0 times, respectively.
An unparseable final answer is scored incorrect in both conditions.

The 95% percentile limits use 20,000 question-level resamples with seed 260829. The six comparisons for each sampled question stay together.
The interval addresses variation across similar questions, conditional on these
two models and three prompt modes. The observed difference on the fixed dataset
is exact. The 7,392 comparisons are not independent questions.
