# Qwen4-Max Batch Evaluation

The six full-dataset Batch File runs use the same 1,232 English questions, established prompts,
temperature=0, max_completion_tokens=4,096 and TS-CEM scoring.
Thinking content availability: Batch output omits hidden reasoning_content. Visible reasoning
written into the answer body by CoT prompts is retained in the detailed result files.

| Thinking | Prompt mode | Correct / 1,232 | Accuracy | Diagnosis / 449 | Treatment / 400 | Follow-up / 383 | Parsed | Truncated |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| enabled | zero-shot-direct | 914/1,232 | 74.19% | 335/449 | 291/400 | 288/383 | 1232/1,232 | 0 |
| enabled | zero-shot-cot | 902/1,232 | 73.21% | 329/449 | 284/400 | 289/383 | 1232/1,232 | 0 |
| enabled | one-shot-cot | 916/1,232 | 74.35% | 338/449 | 284/400 | 294/383 | 1232/1,232 | 0 |
| disabled | zero-shot-direct | 871/1,232 | 70.70% | 330/449 | 274/400 | 267/383 | 1232/1,232 | 0 |
| disabled | zero-shot-cot | 875/1,232 | 71.02% | 321/449 | 274/400 | 280/383 | 1232/1,232 | 0 |
| disabled | one-shot-cot | 888/1,232 | 72.08% | 321/449 | 283/400 | 284/383 | 1232/1,232 | 0 |
