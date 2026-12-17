# Zero-shot and One-shot CoT Evaluation: Six Models

All 12 full-dataset runs passed the result audit. Each run contains 1,232 unique questions
with saved model response, visible reasoning, final answer, and TS-CEM score.
The only task strata are diagnosis (n=449), treatment (n=400), and follow-up (n=383).
Thinking mode was disabled for HuatuoGPT-3-32B and Qwen3-32B-AWQ.

| Model | Prompt | Correct / 1,232 | Accuracy | Diagnosis | Treatment | Follow-up | Parse success |
|---|---|---:|---:|---:|---:|---:|---:|
| MedGemma-27B-Text-IT | zero-shot-cot | 617 | 50.1% | 227/449 | 187/400 | 203/383 | 1212/1,232 |
| MedGemma-27B-Text-IT | one-shot-cot | 636 | 51.6% | 239/449 | 186/400 | 211/383 | 1203/1,232 |
| HuatuoGPT-3-32B | zero-shot-cot | 631 | 51.2% | 232/449 | 193/400 | 206/383 | 1223/1,232 |
| HuatuoGPT-3-32B | one-shot-cot | 654 | 53.1% | 251/449 | 194/400 | 209/383 | 1232/1,232 |
| Lingshu-7B | zero-shot-cot | 458 | 37.2% | 189/449 | 126/400 | 143/383 | 1202/1,232 |
| Lingshu-7B | one-shot-cot | 448 | 36.4% | 187/449 | 125/400 | 136/383 | 1210/1,232 |
| Gemma-3-27B-IT | zero-shot-cot | 628 | 51.0% | 230/449 | 197/400 | 201/383 | 1219/1,232 |
| Gemma-3-27B-IT | one-shot-cot | 620 | 50.3% | 232/449 | 187/400 | 201/383 | 1226/1,232 |
| Qwen2.5-VL-7B-Instruct | zero-shot-cot | 416 | 33.8% | 170/449 | 113/400 | 133/383 | 1056/1,232 |
| Qwen2.5-VL-7B-Instruct | one-shot-cot | 425 | 34.5% | 180/449 | 113/400 | 132/383 | 1172/1,232 |
| Qwen3-32B-AWQ | zero-shot-cot | 631 | 51.2% | 238/449 | 194/400 | 199/383 | 1230/1,232 |
| Qwen3-32B-AWQ | one-shot-cot | 625 | 50.7% | 244/449 | 181/400 | 200/383 | 1232/1,232 |

Detailed per-question JSON, CSV, checkpoint, and experiment manifest are in
`<prompt_mode>/<model>/` beneath this directory. The CSV includes the visible CoT
text in `cot_reasoning` and the raw response in `response`.
