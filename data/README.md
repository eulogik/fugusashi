# Fugusashi data release

This directory contains the exact data used in the v1.3.0/v1.3.1 paper and
model release.

| File | Rows | Description |
|---|---|---|
| `preferences.jsonl` | 90 | Hand-curated seed prompt -> model pairs. |
| `expanded_preferences.jsonl` | 134 | Programmatic prompt variants generated from the seed set. |
| `benchmark.jsonl` | 30 | Held-out benchmark: 6 categories x 5 prompts. |
| `splits.json` | - | Exact seed-42 179/45 train/test split (indexes into seed+expanded). |
| `routing_log.jsonl` | 30 | Per-prompt predictions of the released model (`router_model`, seed 42). |

## Fields

Training files: `prompt`, `preferred_model`, `source`, `category`, `score`,
plus optional `metadata` (seed file) or `model` (expanded file).

Benchmark file: `id`, `prompt`, `expected_model`, `category`.

Routing log: `id`, `prompt`, `category`, `expected_model`, `predicted_model`,
`confidence`, `correct`, and the full `scores` distribution over the three
model classes.

## Provenance

- The 90 seed pairs were authored by the Fugusashi maintainers.
- The 134 expanded pairs were generated programmatically from the seed data;
  every expanded row records its source and category.
- The 30 benchmark prompts were authored for the v1.3.0 release and are not
  present verbatim in training.
- All three model classes are free-tier OpenRouter variants that were
  available at collection time:
  - `openai/gpt-oss-120b:free`
  - `meta-llama/hermes-3-405b:free`
  - `liquid/lfm-2.5-1.2b-instruct:free`
  These endpoints have since left OpenRouter's free roster. The benchmark is a
  snapshot; the file is preserved so the reported numbers remain reproducible.

## Known limitations

- The benchmark contains 30 prompts. Confidence intervals are wide.
- Two benchmark prompts are close paraphrases of training prompts
  (cosine similarity 0.97 and 0.89 under `all-MiniLM-L6-v2`), not exact
  duplicates. Removing both leaves accuracy at 23/28 (82.1%).
- Labels are author-specified category policies, not measured answer quality.
  This is why the paper reports keyword, majority, TF-IDF and kNN baselines.

## Reproduction

From the repository root:

```bash
python experiments/reproduce_benchmark.py
```

This regenerates the routing log and the baseline table. The model checkpoint
is `eulogik/fugusashi-v1.3` on HuggingFace (or `.fugusashi_data/router_model`
locally).

## License

MIT. See the repository `LICENSE`.
