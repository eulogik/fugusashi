---
language: en
license: mit
tags:
  - model-router
  - llm
  - fugusashi
  - preference-data
  - cma-es
  - routing
  - open-source
  - nlp
  - text-classification
  - prompt-engineering
task_categories:
  - text-classification
size_categories:
  - n<1K
library_name: datasets
pretty_name: Fugusashi Model Router Preferences
---

# Fugusashi Preferences — Model Router Training Dataset

<div align="center">

[![PyPI](https://img.shields.io/pypi/v/fugusashi?color=ef4444&logo=pypi)](https://pypi.org/project/fugusashi/)
[![GitHub](https://img.shields.io/github/stars/eulogik/fugusashi?style=social)](https://github.com/eulogik/fugusashi)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/eulogik/fugusashi/blob/main/LICENSE)
[![Model](https://img.shields.io/badge/model-fugusashi--router-red.svg)](https://huggingface.co/eulogik/fugusashi-router)

</div>

## What is This?

Community-curated prompt → model preference dataset for **Fugusashi** router training. Each entry maps a prompt to the optimal model, used to train the CMA-ES evolved routing weights.

**Part of the [Fugusashi](https://github.com/eulogik/fugusashi) project — Like Sakana Fugu. But Free.**

> Note: this release contains the full training and evaluation data used for
> Fugusashi v1.3.0/v1.3.1: 90 hand-curated seed pairs, 134 programmatic
> variants, a 30-prompt held-out benchmark, the exact seed-42 split, and the
> per-prompt routing log. The benchmark is small (30 prompts); it is released
> for reproducibility, not as a large-scale leaderboard.

## Dataset Format

JSONL with fields:

| Field | Type | Description |
|---|---|---|
| `prompt` | string | The user prompt |
| `preferred_model` | string | Optimal model for this prompt |
| `source` | string | Data source (e.g., `eulogik-seed`) |
| `category` | string | Prompt category (e.g., `code`, `creative`, `reasoning`) |
| `score` | float | Preference confidence (0-1) |

## Quick Load

```python
from datasets import load_dataset

dataset = load_dataset("eulogik/fugusashi-preferences")
for sample in dataset["train"]:
    print(f"{sample['prompt'][:50]}... → {sample['preferred_model']}")
```

## Data Sources

| File | Samples | Description |
|---|---|---|
| `preferences.jsonl` | 90 | Hand-curated seed pairs authored by eulogik |
| `expanded_preferences.jsonl` | 134 | Programmatic prompt variants generated from the seed set |
| `benchmark.jsonl` | 30 | Held-out benchmark (6 categories x 5) |
| `splits.json` | - | Exact seed-42 179/45 train/test split |
| `routing_log.jsonl` | 30 | Per-prompt predictions of the released model |

## How to Contribute

We welcome community contributions! To add your own preference samples:

1. Fork this dataset on HuggingFace
2. Add your entries in JSONL format
3. Submit a pull request

### Contribution Guidelines

- Prompts should be diverse (code, creative, reasoning, analysis)
- Training model classes: `openai/gpt-oss-120b:free`, `meta-llama/hermes-3-405b:free`, `liquid/lfm-2.5-1.2b-instruct:free` (the free OpenRouter roster rotates; these are the snapshot used for the release)
- Set `score` based on how confident you are in the preference (0.5-1.0)
- Include realistic prompts that users would actually send

## Project Links

| Resource | Link |
|---|---|
| Source Code | [github.com/eulogik/fugusashi](https://github.com/eulogik/fugusashi) |
| PyPI Package | [pypi.org/project/fugusashi](https://pypi.org/project/fugusashi/) |
| Live Demo | [huggingface.co/spaces/eulogik/fugusashi](https://huggingface.co/spaces/eulogik/fugusashi) |
| Router Model | [huggingface.co/eulogik/fugusashi-router](https://huggingface.co/eulogik/fugusashi-router) |
| Website | [eulogik.github.io/fugusashi](https://eulogik.github.io/fugusashi/) |
| eulogik | [eulogik.com](https://eulogik.com) |

## Citation

```bibtex
@dataset{fugusashi-preferences2026,
  title={Fugusashi Model Router Preferences},
  author={{eulogik}},
  year={2026},
  url={https://huggingface.co/datasets/eulogik/fugusashi-preferences}
}
```

## License

MIT — use it however you want.

---

<div align="center">

**Built with ❤️ by [eulogik](https://eulogik.com)**

*Fugu Sashi. Served Free.*

</div>
