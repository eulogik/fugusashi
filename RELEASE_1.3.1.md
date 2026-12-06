# v1.3.1 release notes (2026-12-07)

This release is an integrity and evidence pass, not a feature release.

## Corrections to v1.3.0

- **Mathematical-reasoning benchmark result corrected**: 0/5, not 2/5. The
  totals still sum to 24/30; the per-category claim was wrong.
- **Top-3 accuracy removed**: with three classes, top-3 is always 100%.
- **Near-duplicate disclosure**: two benchmark prompts are close paraphrases
  of training prompts (cosine 0.97 and 0.89), not exact duplicates. Removing
  both leaves 23/28 (82.1%).
- **Baselines added**: keyword 76.7%, kNN 80-83.3%, TF-IDF 63.3-73.3%,
  training majority 33.3%. The learned classifier is not significantly better
  than the keyword or kNN baselines on the 30-prompt benchmark.
- **Federated table withdrawn**: the old 70-91% convergence table predated the
  corrected clip-then-noise DP mechanism (sigma=6.2, S=1.0) and cannot be
  reproduced from the released code. The paper now reports the protocol and
  analytic epsilon only.
- **Latency corrected**: 22ms is the MPS forward pass; CPU is 34.5ms.
- **Citations fixed**: RouteLLM authors and venue (ICLR 2025); added Federate
  the Router (NeurIPS 2026), RouterArena (ICLR 2026), LLMRouterBench
  (Findings ACL 2026).
- **Serving fix**: the learned router now resolves short model names and
  aliases (`model_aliases.json`) instead of silently falling back to cost-only.

## Data release

`data/` now contains the exact 90 seed pairs, 134 expanded pairs, 30-prompt
held-out benchmark, seed-42 179/45 split, per-prompt routing log, and baseline
results. `tests/test_benchmark_data.py` guards the release against leakage and
drift.

## New: DP-FedRouter benchmark

`experiments/routerbench/` evaluates federated and differentially private
routing on RouterBench (35,189 prompts, 11 models, 86 tasks):

- Federation recovers 93% of centralized best-model accuracy (31.3% vs 33.6%)
  and beats the average local-only router (26.4%) under non-IID clients.
- Client-level DP at epsilon ~2 reaches 22.2% with 10 clients and 25.7% with
  20 clients, versus 31.3% / 30.5% without DP. At 10 clients, DP at epsilon ~2
  is below the cost-only baseline (29.1%).
- Weight-space DP retains more accuracy than class-mean statistic DP at
  comparable privacy budgets.

Paper: `paper/dp_fedrouter.pdf`; tables are generated from
`experiments/routerbench/results/results.json`.

## Verification

- `pytest tests/ -q`: 50 passed.
- `ruff check src/ tests/ experiments/`: clean.
- `paper/main.pdf` and `paper/dp_fedrouter.pdf` compile with tectonic.

## Pending (needs account access)

- **PyPI 1.3.1**: the tag-triggered trusted-publisher exchange failed
  (`invalid-publisher`; no matching publisher and no API token available).
  Configure the `eulogik/fugusashi` trusted publisher on PyPI (environment
  `pypi`, workflow `ci.yml`) and re-run the publish job / re-tag.
  Until then, `pip install fugusashi` still serves 1.3.0 with the old leaked
  benchmark.
- **HuggingFace**: the supplied token expired. The updated model card, data
  files, and `model_aliases.json` are staged locally; re-upload with a fresh
  token (`data/*.jsonl`, `hf-models/fugusashi-v1.3/README.md`).
