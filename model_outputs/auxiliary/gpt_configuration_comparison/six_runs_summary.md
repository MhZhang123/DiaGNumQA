# GPT-6.1 Sol Evaluation: Thinking On vs Off

Dataset: 1,232 English-language clinical questions. All six runs used the same questions, temperature=0, a 4,096-token output limit, and the existing TS-CEM exact-match scoring.

Condition mapping: ON used `reasoning_effort=high`; OFF used `reasoning_effort=low`, as specified for this experiment because the gateway rejects `reasoning_effort=none`. The condition labels follow the study instruction; the API parameter is retained for auditability.
The gateway did not return a separate hidden reasoning field. For CoT prompts, the saved reasoning is the explanation visible in the model response; it is not a provider-supplied private reasoning trace.
All 1,232 question IDs are present in each run and there were no API request errors. Two OFF / One-shot CoT responses contained an empty numeric value and failed answer parsing; they remain recorded and score as incorrect.

| Condition | Prompt mode | Overall correct | Diagnosis (449) | Treatment (400) | Follow-up (383) | Parsed | API errors | Truncated |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ON | zero-shot-direct | 986/1,232 (80.03%) | 367/449 (81.74%) | 309/400 (77.25%) | 310/383 (80.94%) | 1232/1,232 | 0 | 0 |
| ON | zero-shot-cot | 981/1,232 (79.63%) | 364/449 (81.07%) | 308/400 (77.00%) | 309/383 (80.68%) | 1232/1,232 | 0 | 0 |
| ON | one-shot-cot | 969/1,232 (78.65%) | 360/449 (80.18%) | 302/400 (75.50%) | 307/383 (80.16%) | 1232/1,232 | 0 | 0 |
| OFF | zero-shot-direct | 977/1,232 (79.30%) | 361/449 (80.40%) | 310/400 (77.50%) | 306/383 (79.90%) | 1232/1,232 | 0 | 0 |
| OFF | zero-shot-cot | 964/1,232 (78.25%) | 365/449 (81.29%) | 296/400 (74.00%) | 303/383 (79.11%) | 1232/1,232 | 0 | 0 |
| OFF | one-shot-cot | 955/1,232 (77.52%) | 356/449 (79.29%) | 292/400 (73.00%) | 307/383 (80.16%) | 1230/1,232 | 0 | 0 |
