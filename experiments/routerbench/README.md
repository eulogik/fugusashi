# DP-FedRouter on RouterBench

Reproducible harness for differentially private federated LLM routing on
[RouterBench](https://huggingface.co/datasets/withmartian/routerbench)
(Hu et al., ICML 2024).

## Setup

```bash
# 1. Download the 0-shot RouterBench pickle (~95 MB)
curl -L -o routerbench_0shot.pkl \
  https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl

# 2. Cache frozen MiniLM embeddings and the label/score/cost matrices
python experiments/routerbench/prepare.py --pkl routerbench_0shot.pkl --device cpu

# 3. Run the baselines, federated training, and DP sweeps
python experiments/routerbench/run.py --clients 10 --rounds 10 --sigmas 0.5,1,2,4,8

# 4. Plot the utility-privacy frontier
python experiments/routerbench/plot.py
```

The cache and raw pickle are ignored by git; only the scripts and the small
`results/results.json` are committed.

## What is compared

| Family | Method |
|---|---|
| Non-learned | random, majority class, cost-only, best single model |
| Retrieval | kNN (k=10) over frozen embeddings |
| Centralized | linear router, class-centroid router |
| Local-only | one router per client, evaluated on the global test set |
| Federated weights | FedAvg of linear-router weights, with and without client-level DP |
| Federated statistics | FedAvg of class-mean sufficient statistics, with and without client-level DP |

## Client-level DP

Each client's contribution is clipped to L2 norm `S = 1.0`; Gaussian noise
`N(0, (sigma * S / N_c)^2)` is added, where `N_c` is the number of contributing
clients for a class (uniform client weights). Privacy is accounted with the
Renyi-DP accountant for the Gaussian mechanism at `delta = 1e-5`, full
participation. The script reports epsilon for each sigma.

The main finding is the contrast between **where** the noise is applied:
weight-space DP on a multi-class linear head adds noise in thousands of
dimensions and collapses utility at practical epsilon, while statistic-space DP
on class means adds noise in a bounded, averaged quantity and retains most of
the centralized accuracy.

## Data split

70/30 stratified by `eval_name`, seed 42. Tasks with fewer than four examples
are train-only. `no_model_correct` rows are dropped; the label is the model
chosen by RouterBench's oracle (best score, cheapest tie-break).

## Caveats

- RouterBench's model pool is a 2024 snapshot of paid and open models; it is
  not the free-tier pool used in the Fugusashi v1.3 paper.
- The harness uses frozen MiniLM embeddings, not ModernBERT, so the DP
  comparison is about the aggregation mechanism, not the encoder.
- RouterBench scores are precomputed; no model inference is performed.
