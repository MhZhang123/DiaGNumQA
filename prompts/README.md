# Prompts

The `.system.txt` files contain the exact system prompts. The `.user.txt`
files are templates; `{question}`, `{task}`, and `{demonstration}` are filled
at runtime. The one-shot demonstration is synthetic and task-specific; it is
not drawn from DiaGNumQA.

`code/evaluation/prompts.py` is the executable implementation. Tests compare
these archived templates with the runtime constants and functions.
