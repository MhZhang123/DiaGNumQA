# Baseline configuration

The released technical-validation baseline uses nine models and three prompt
protocols:

1. Zero-shot direct
2. Zero-shot chain-of-thought
3. One-shot chain-of-thought

Each model has exactly one selected configuration for the primary baseline.
The selected local open-weight runs are:

| Model | Selected configuration |
|---|---|
| Gemma-3-27B-IT | Standard full run |
| MedGemma-27B-Text-IT | Standard full run |
| HuatuoGPT-3-32B | Thinking-disabled matched run |
| Qwen3-32B-AWQ | Thinking-disabled matched run |
| Lingshu-7B | Standard full run |
| Qwen2.5-VL-7B-Instruct | Standard full run |

The selected hosted-model configurations are:

| Model | Selected configuration |
|---|---|
| DeepSeek | Thinking disabled |
| GPT | Reasoning effort low |
| Qwen | Thinking disabled |

Alternative hosted configurations and duplicate local runs are not part of the
primary baseline. If retained, they will be restricted to auxiliary
comparison files and will not be mixed into the nine-by-three primary metrics.
