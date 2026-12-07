# We built an LLM router. Then we benchmarked it honestly.

*Published 2026-12-07 · eulogik · 8 min read*

Our 149M-parameter router scored **80.0%** on a 30-prompt held-out benchmark.
A 40-line keyword rule scored **76.7%**.
A kNN over frozen embeddings scored **83.3%**.

We are publishing all three numbers.

That is not the post we expected to write. Here is what happened, what we fixed, and why we think an honest router is more useful than a impressive one.

## The first benchmark was wrong

In v1.3.0 we reported 83.3% routing accuracy. The benchmark looked reasonable: 30 prompts, six categories, three free models. Then we checked whether any benchmark prompt appeared in the training data.

All 30 did. Exact string matches. The 83.3% was memorization, not routing.

We replaced the benchmark with 30 newly authored prompts, retrained the model with a fixed seed, and re-ran everything. The new held-out accuracy is 80.0% (24/30, Wilson 95% CI [62.7%, 90.5%]).

That is a less exciting number. It is also a real one.

## Then we added the baselines we should have run first

A held-out score only means something relative to the alternatives. So we ran the cheap ones:

| Method | Accuracy | 95% CI | Notes |
|---|---|---|---|
| Random (uniform) | 33.3% | — | 1 of 3 classes |
| Training majority | 33.3% | — | always gpt-oss |
| Cost-only | 36.7% | [21.9, 54.5] | all models are free, so the cost router picks one model for 29/30 prompts |
| TF-IDF + logistic regression | 73.3% | — | trained on the same 224 examples |
| **Keyword router** | **76.7%** | [59.1, 88.2] | zero training, ~0.4 ms |
| **ModernBERT (ours)** | **80.0%** | [62.7, 90.5] | 149M params, 22 ms MPS |
| **kNN, frozen MiniLM** | **83.3%** | [66.4, 92.7] | no fine-tuning, 12 ms |

The learned router is **not statistically distinguishable** from the keyword rule or the kNN (Fisher's exact test, p = 1.00 in both cases). It is significantly better than cost-only (p = 1.4 × 10⁻³), but cost-only is a weak baseline when every model costs $0.

We also found that two benchmark prompts are close paraphrases of training prompts (cosine 0.97 and 0.89). Removing both leaves 23/28 (82.1%), so they do not drive the result — but we disclose them in the released routing log rather than hide behind an exact-string check.

## What the benchmark actually measures

The labels are author-specified category policies: code and math go to gpt-oss, creative/factual/general go to LFM, explanations go to Hermes. That makes the task closer to six-way topic classification than to measuring which model writes the best answer.

A 30-prompt topic-classification benchmark cannot tell you whether a 149M encoder is necessary. It can tell you whether the system is wired correctly, and it can catch leakage. Ours did both.

We are keeping it because it is small, fast, reproducible, and now honestly reported. We are not pretending it is a leaderboard.

## The part that is actually interesting: federation

The more useful question is not “can a classifier learn six topics?” It is “can organizations improve a router together without sharing prompts?”

We built an open harness on [RouterBench](https://huggingface.co/datasets/withmartian/routerbench): 35,189 prompts, 11 models, 86 tasks, split 70/30 by task. We partitioned the tasks into 10 deliberately non-IID clients and compared centralized, local-only, and federated training.

| Method | Best-model accuracy | Quality | Cost vs. cheapest |
|---|---|---|---|
| Cost-only | 29.1% | 0.321 | 1.00× |
| Local-only (mean of client routers) | 26.4% | 0.428 | 1.82× |
| kNN (k=10) | 31.8% | 0.492 | 2.00× |
| Centralized linear | 33.6% | 0.493 | 2.00× |
| **FedAvg linear** | **31.3%** | **0.405** | **1.15×** |
| DP-FedAvg, ε ≈ 2.0 | 22.2% | 0.559 | 4.45× |

Federation recovers **93%** of centralized accuracy and beats the average local-only router by **4.9 points**. It also buys quality cheaply: FedAvg improves selected-model quality from 0.321 to 0.405 at only 1.15× the cheapest cost.

Then we added client-level differential privacy: clip each client's update to L2 norm 1.0 and add Gaussian noise calibrated to the clipping norm, with Rényi-DP accounting.

At ε ≈ 2, accuracy drops to 22.2% — **below the cost-only baseline**. With 20 clients it improves to 25.7%, on par with local-only but still below cost-only.

This is the result we most want people to see. At practical privacy budgets, the current generation of client-level DP erases most of the federation benefit on this benchmark. More clients help. Weight-space DP is more robust than class-mean statistic DP. But “federated + DP” is not free, and anyone claiming otherwise should show the curve.

## Why we are still shipping

Because the alternative is worse.

OpenRouter now ships `openrouter/auto` and `openrouter/free`: convenient, hosted, and opaque. You cannot see the routing policy, audit the training data, self-host it, or attach a privacy guarantee to it. That is a reasonable product for many people. It is not the only thing people need.

Fugusashi is for the cases where you need to know:

- **Open weights and open data.** The model, the 224 training examples, the 30-prompt benchmark, the split, and the per-prompt routing log are all in the repo and on HuggingFace.
- **A router you can run yourself.** OpenAI-compatible server, local models via Ollama, or any LiteLLM provider.
- **Explanations and overrides.** Every decision includes the prompt analysis, confidence, alternatives, and a feedback path.
- **A privacy story with a number.** The federated protocol has client-level DP and an analytic ε. The new DP-FedRouter paper reports where it helps and where it does not.
- **No “first” claims.** Federated routing was introduced concurrently by Askin et al. (NeurIPS 2026). We cite them and build on the setting.

## What we are asking for

If you run a router in production, run the baselines. A keyword rule and a kNN are cheap and embarrassingly strong on small prompt sets. If your learned router does not beat them, say so.

If you work on federated or private routing, use the harness. It is offline (RouterBench stores per-model outcomes), reproducible, and the DP curves are generated from a single `results.json`. Beat our numbers.

If you need an auditable router, try Fugusashi. If you need the best possible routing accuracy and do not care about auditability, use a hosted router. We would rather you pick the right tool than pick ours for the wrong reason.

## Reproduce it

```bash
pip install fugusashi==1.3.1
python experiments/reproduce_benchmark.py

# DP-FedRouter on RouterBench
python experiments/routerbench/prepare.py --pkl routerbench_0shot.pkl
python experiments/routerbench/run.py
python experiments/routerbench/plot.py
```

- Code: https://github.com/eulogik/fugusashi
- Data: https://huggingface.co/datasets/eulogik/fugusashi-preferences
- Model: https://huggingface.co/eulogik/fugusashi-v1.3
- Papers: `paper/main.pdf` (system) and `paper/dp_fedrouter.pdf` (federated + DP benchmark)

If the honest version is useful to you, star the repo or send us a benchmark you want us to run. That is the signal we are optimizing for now.
