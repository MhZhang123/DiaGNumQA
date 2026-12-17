# DeepSeek-V4.1-Flash-1017: Six Full-Dataset Runs

All runs use the same 1,232-question dataset, established English prompts,
4,096-token cap, answer parser, and TS-CEM scoring. The thinking flag is explicit.
Thinking responses retain the API's reasoning_content separately from the final answer.

| Thinking | Prompt mode | Correct / 1,232 | Accuracy | Diagnosis / 449 | Treatment / 400 | Follow-up / 383 | Parsed | Reasoning saved | Truncated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| enabled | zero-shot-direct | 861/1,232 | 69.89% | 317/449 | 273/400 | 271/383 | 1167/1,232 | 1232/1,232 | 268 |
| enabled | zero-shot-cot | 837/1,232 | 67.94% | 304/449 | 267/400 | 266/383 | 1065/1,232 | 1232/1,232 | 167 |
| enabled | one-shot-cot | 839/1,232 | 68.10% | 309/449 | 271/400 | 259/383 | 1091/1,232 | 1232/1,232 | 141 |
| disabled | zero-shot-direct | 806/1,232 | 65.42% | 307/449 | 252/400 | 247/383 | 1232/1,232 | 0/1,232 | 0 |
| disabled | zero-shot-cot | 810/1,232 | 65.75% | 310/449 | 246/400 | 254/383 | 1232/1,232 | 0/1,232 | 0 |
| disabled | one-shot-cot | 828/1,232 | 67.21% | 318/449 | 246/400 | 264/383 | 1230/1,232 | 0/1,232 | 2 |

Thinking mode ignores temperature according to DeepSeek's API documentation;
non-thinking mode receives temperature=0. The reported API model ID is saved per answer.
The token totals reflect each question's final API attempt; direct-prompt retries can add usage.
