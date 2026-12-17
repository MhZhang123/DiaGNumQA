# Thinking Enabled Versus Disabled

Each row compares the same 1,232 questions with the same model and English prompt mode.
The only intended condition change is the thinking flag.
Positive delta means that enabling thinking produced more correct answers.

| Model | Prompt mode | Thinking on | Thinking off | Delta (pp) | Paired bootstrap 95% CI | On-only / off-only |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-32B-AWQ | zero-shot-direct | 640/1,232 (51.95%) | 588/1,232 (47.73%) | +4.22 | [+1.54, +6.90] | 174 / 122 |
| Qwen3-32B-AWQ | zero-shot-cot | 667/1,232 (54.14%) | 632/1,232 (51.30%) | +2.84 | [+0.41, +5.28] | 135 / 100 |
| Qwen3-32B-AWQ | one-shot-cot | 671/1,232 (54.46%) | 625/1,232 (50.73%) | +3.73 | [+1.30, +6.25] | 145 / 99 |
| HuatuoGPT-3-32B | zero-shot-direct | 653/1,232 (53.00%) | 585/1,232 (47.48%) | +5.52 | [+2.92, +8.12] | 169 / 101 |
| HuatuoGPT-3-32B | zero-shot-cot | 661/1,232 (53.65%) | 645/1,232 (52.35%) | +1.30 | [-1.06, +3.65] | 118 / 102 |
| HuatuoGPT-3-32B | one-shot-cot | 628/1,232 (50.97%) | 650/1,232 (52.76%) | -1.79 | [-3.98, +0.41] | 83 / 105 |

## Task-level changes

The task columns below are descriptive within each matched run; their intervals are not adjusted for multiple testing.

| Model | Prompt mode | Diagnosis delta (pp) | Treatment delta (pp) | Follow-up delta (pp) |
|---|---|---:|---:|---:|
| Qwen3-32B-AWQ | zero-shot-direct | +4.23 [+0.00, +8.46] | +1.75 [-3.00, +6.50] | +6.79 [+1.83, +12.01] |
| Qwen3-32B-AWQ | zero-shot-cot | +3.79 [+0.00, +7.57] | -0.25 [-4.25, +3.75] | +4.96 [+0.26, +9.66] |
| Qwen3-32B-AWQ | one-shot-cot | +4.23 [+0.22, +8.24] | +5.00 [+1.00, +9.00] | +1.83 [-2.87, +6.53] |
| HuatuoGPT-3-32B | zero-shot-direct | +5.35 [+1.11, +9.35] | +5.25 [+0.75, +9.75] | +6.01 [+1.04, +11.23] |
| HuatuoGPT-3-32B | zero-shot-cot | +4.45 [+0.45, +8.69] | +2.00 [-2.00, +6.00] | -3.13 [-7.31, +1.04] |
| HuatuoGPT-3-32B | one-shot-cot | -0.22 [-3.79, +3.34] | -2.75 [-6.00, +0.50] | -2.61 [-7.05, +1.83] |

## Pooled comparison

Across the six matched runs (7,392 question-run pairs), thinking on was correct 3,920 times and thinking off was correct 3,725 times.
The pooled gain was +2.64 percentage points, with a question-level percentile bootstrap 95% CI of [+1.26, +4.02].
Thinking on alone was correct 824 times; thinking off alone was correct 629 times.
The pooled interval treats the six comparisons for each question as a unit when resampling.
It describes variation across questions in this fixed model/prompt set; it does not establish that every individual model or prompt mode improves.

Enabled runs had 30 parse failures and 38 truncated completions; disabled runs had 2 parse failures and no truncation.
An unparseable final answer is scored incorrect under TS-CEM.
