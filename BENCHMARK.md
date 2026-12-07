# Benchmark contribution guide

The goal is reproducible routing reports, not leaderboard placement.

## 1. Run the released 30-prompt benchmark

```bash
pip install fugusashi==1.3.1
python experiments/reproduce_benchmark.py
```

This writes `data/baseline_results.json` and `data/routing_log.jsonl`. The
script evaluates random, majority, TF-IDF, keyword, kNN, and the released
ModernBERT model on the same split.

To benchmark your own router:

```bash
python - <<'PY'
import json
from fugusashi.benchmark import DEFAULT_DATASET
# route each sample with your router, compare to sample.expected_model
PY
```

## 2. Submit a new prompt or model class

- Prompts: edit `data/benchmark.jsonl` or open a PR adding a JSONL file under
  `data/contrib/`. Required fields: `prompt`, `expected_model`, `category`.
- Model classes: add the model ID to `MODELS` in `experiments/reproduce_benchmark.py`
  and to the alias map (`model_aliases.json`) if you are retraining.
- Every new prompt must be checked against the training sets
  (`data/preferences.jsonl`, `data/expanded_preferences.jsonl`) for exact
  duplicates and semantic near-duplicates. Report the maximum cosine similarity
  in the PR.

## 3. Run the RouterBench harness

```bash
curl -L -o routerbench_0shot.pkl \
  https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl
python experiments/routerbench/prepare.py --pkl routerbench_0shot.pkl --device cpu
python experiments/routerbench/run.py --clients 10 --rounds 10
python experiments/routerbench/make_tables.py
```

To compare a new DP mechanism or router head, add it to `run.py` and return the
same metrics (`accuracy`, `quality`, `cost`, `quality_ratio`, `cost_ratio`).
Keep the split and client partition fixed (seed 42) so results are comparable.

## 4. PR checklist

- [ ] `pytest tests/ -q` passes.
- [ ] `ruff check src/ tests/ experiments/` passes.
- [ ] New prompts have no exact duplicates in training.
- [ ] Near-duplicate cosine similarities are reported.
- [ ] Results include the baseline table, not just the proposed method.
- [ ] Random seeds and package versions are stated.
- [ ] The PR links the raw `results.json` or routing log.

## 5. What we will and will not merge

We will merge:
- New prompts with provenance and no leakage.
- New model classes with reproducible labels.
- New baselines and DP mechanisms on the existing split.
- Corrections to our numbers, including negative results.

We will not merge:
- Claims that a method is “state of the art” without a standard benchmark.
- Results that omit a cost-only or simple baseline.
- Numbers that cannot be regenerated from the released data and code.
