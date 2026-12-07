# Fugusashi launch kit v2 — “The router you can audit”

**Status: ready (2026-12-07).** Every number below is verified against
`paper/main.pdf`, `paper/dp_fedrouter.pdf`, `data/`, and the released v1.3.1
package. Do not reuse numbers from the old launch kit; the 83.3% benchmark was
leaked and the 85% federated table was withdrawn.

---

## 1. The story in one paragraph

Fugusashi is an open-source LLM router you can audit: open weights, open data,
explanations for every decision, and a measured differential-privacy budget for
federated routing. We benchmarked it against the baselines most projects skip —
a keyword rule and a kNN — and we publish the results even when they don’t
flatter us. On a 30-prompt held-out set our 149M model scores 80.0%, a keyword
rule scores 76.7%, and a kNN scores 83.3%. On RouterBench, federation recovers
93% of centralized accuracy, but client-level DP at practical ε erases most of
that gain. The project is for teams that need routing they can inspect, run,
and reproduce — not another opaque “state of the art” claim.

**Positioning line:** *Open weights, open data, and a privacy budget you can
check.*

**Do not use:** “first”, “world’s first”, “better than Fugu”, “beats
OpenRouter”, “state of the art”, “production-ready”, “22ms CPU” (CPU is 35ms).

---

## 2. Verified numbers

### 30-prompt held-out benchmark (v1.3.1)

| Method | Accuracy | 95% CI | Latency |
|---|---|---|---|
| Random / training majority | 33.3% | — | <1ms |
| Cost-only | 36.7% | [21.9, 54.5] | <1ms |
| TF-IDF + logistic regression | 73.3% | — | 1ms |
| Keyword router | 76.7% | [59.1, 88.2] | 0.4ms |
| **ModernBERT (ours)** | **80.0%** | [62.7, 90.5] | 22ms MPS / 35ms CPU |
| kNN, frozen MiniLM | 83.3% | [66.4, 92.7] | 12ms |

- Learned vs keyword: Fisher p = 1.00. Learned vs kNN: p = 1.00. Learned vs
  cost-only: p = 1.4 × 10⁻³.
- Test split: 36/45 = 80.0% [66.2, 89.1], macro F1 0.83.
- Two benchmark prompts are close paraphrases of training prompts (cosine 0.97
  and 0.89); removing both leaves 23/28 = 82.1%.
- The three free model IDs used in the release have since left OpenRouter’s
  free roster. The benchmark is a snapshot, preserved in `data/`.

### DP-FedRouter on RouterBench (10 non-IID clients)

| Method | Accuracy | Quality | Cost vs. cheapest | Privacy |
|---|---|---|---|---|
| Cost-only | 29.1% | 0.321 | 1.00× | — |
| Local-only (mean) | 26.4% | 0.428 | 1.82× | — |
| kNN (k=10) | 31.8% | 0.492 | 2.00× | — |
| Centralized linear | 33.6% | 0.493 | 2.00× | — |
| **FedAvg linear** | **31.3%** | 0.405 | **1.15×** | none |
| DP-FedAvg, ε≈4.1 | 23.1% | 0.518 | 3.32× | ε≈4.1 |
| DP-FedAvg, ε≈2.0 | 22.2% | 0.559 | 4.45× | ε≈2.0 |
| DP-FedAvg, 20 clients, ε≈2.0 | 25.7% | — | — | ε≈2.0 |
| DP centroid, ε≈1.2 | 9.5% | 0.651 | 46.29× | ε≈1.2 |

- Federation recovers 93% of centralized accuracy and beats local-only by 4.9
  points.
- At ε≈2, DP is below cost-only at 10 clients; 20 clients improves to 25.7%,
  still below cost-only.
- Weight-space DP beats class-mean statistic DP at comparable budgets.
- Data: 35,189 prompts, 11 models, 86 tasks, 70/30 task split, frozen MiniLM
  embeddings. Offline evaluation (RouterBench stores per-model outcomes).

---

## 3. Who this is for

1. **Platform / infra engineers** who need a self-hosted OpenAI-compatible
   router and cannot send prompts to a hosted router.
2. **Privacy / compliance teams** who need a DP story with an actual ε and an
   honest utility curve.
3. **Researchers** working on routing, federated learning, or evaluation. The
   honest baselines and released harness are the hook.
4. **Open-source developers** who want to inspect and modify the routing policy.

Not the audience: people who just want the highest routing accuracy and do not
care where it runs. Tell them to use a hosted router; do not oversell.

---

## 4. Launch sequence

### T-7 to T-1 (prep)

- [ ] Publish the evidence page (`docs/results.html`) and blog post
  (`docs/blog.html`). Verify GitHub Pages deployment.
- [ ] Verify `pip install fugusashi==1.3.1` in a clean venv; run
  `fugusashi benchmark` and confirm “30 samples, held-out”.
- [ ] Verify the HF model card, dataset card, and Space load.
- [ ] Record a 60-second demo (script in §6). No edits that hide the fallback.
- [ ] Prepare a fresh OpenRouter key only if demoing live models; otherwise use
  the offline benchmark.

### T-0 (launch day, Tuesday or Wednesday)

- 08:00 ET — Hacker News “Show HN” (§5.1).
- 09:00 ET — Reddit r/LocalLLaMA (§5.2).
- 10:00 ET — X thread (§5.4) and LinkedIn (§5.5).
- 11:00 ET — HuggingFace community post / model card update (§5.6).
- 12:00 ET — reply to every technical comment for the first 4 hours. Link the
  evidence page, not the marketing page.

### T+1 to T+7

- Post a “what we learned from the launch” follow-up with real numbers
  (stars, installs, HF downloads, objections).
- Open issues for every reproducible bug report.
- Invite 3–5 routing researchers to run the RouterBench harness; offer to
  feature their results.

### T+30

- Publish a short retrospective: what the honest positioning attracted, what it
  did not, and the next benchmark.
- If the DP-FedRouter paper gets traction, submit it to a workshop (ICML 2027
  workshop / NeurIPS 2027 D&B). Do not wait for a “perfect” result.

---

## 5. Copy blocks

### 5.1 Hacker News (Show HN)

**Title:** Show HN: Fugusashi – an open LLM router you can audit

**Body:**
> We built an open-source LLM router with open weights, open data, and a
> client-level DP protocol for federated routing.
>
> The uncomfortable part: on our 30-prompt held-out benchmark, our 149M
> ModernBERT router scores 80.0%, a 40-line keyword rule scores 76.7%, and a
> kNN over frozen embeddings scores 83.3%. The differences are not significant.
> We published all three, plus the leaked-benchmark story that led us here.
>
> On RouterBench (35k prompts, 11 models, 10 non-IID clients), federation
> recovers 93% of centralized accuracy (31.3% vs 33.6%) and beats local-only
> (26.4%). Client-level DP at ε≈2 drops to 22.2% — below cost-only. With 20
> clients it reaches 25.7%, still below cost-only. The full utility-privacy
> curve is in the paper.
>
> Why ship it? Because hosted routers are opaque, and some teams need to
> inspect the policy, self-host, or attach a privacy budget. If you just want
> the best accuracy and don’t care about auditability, use a hosted router.
>
> Code: https://github.com/eulogik/fugusashi
> Evidence: https://eulogik.github.io/fugusashi/results.html

### 5.2 Reddit r/LocalLLaMA

**Title:** We benchmarked our LLM router against a keyword rule. It tied. Here’s the data.

**Body:**
> Short version: 149M ModernBERT 80.0%, keyword router 76.7%, kNN 83.3% on 30
> held-out prompts. Fisher p = 1.00 for both comparisons. We’re publishing the
> baselines and the routing log instead of claiming a win.
>
> The more interesting result is federated routing on RouterBench: FedAvg
> recovers 93% of centralized accuracy under non-IID clients, but client-level
> DP at ε≈2 falls below a cost-only baseline. More clients help (25.7% at 20
> clients). Weight-space DP beats centroid DP.
>
> Repo: https://github.com/eulogik/fugusashi
> Evidence: https://eulogik.github.io/fugusashi/results.html
> Happy to answer questions about the DP accounting or the RouterBench setup.

### 5.3 Reddit r/ML

**Title:** [P] An open benchmark for differentially private federated LLM routing

**Body:**
> We release an offline RouterBench harness (35,189 prompts, 11 models, 86
> tasks) for federated and DP routing. Main findings: federation recovers 93%
> of centralized best-model accuracy under non-IID clients; client-level DP at
> ε≈2 costs 9.1 points vs non-private FedAvg and falls below cost-only at 10
> clients; 20 clients recover 25.7% at the same ε; weight-space DP outperforms
> class-mean statistic DP at comparable budgets.
>
> Paper: https://github.com/eulogik/fugusashi/blob/main/paper/dp_fedrouter.pdf
> Code: https://github.com/eulogik/fugusashi/tree/main/experiments/routerbench
> We’d especially like comparisons with other DP-FL mechanisms on the same
> split. The harness is one command.

### 5.4 X / Twitter thread

1. We built an LLM router. Then we benchmarked it against a keyword rule.
   It tied.
2. 149M ModernBERT: 80.0%. Keyword rule: 76.7%. kNN over frozen embeddings:
   83.3%. Fisher p = 1.00. We published all three.
3. Why? Because the first version of our benchmark was 100% leaked — all 30
   prompts were in training. The 83.3% was memorization. We rebuilt it and
   retrained with a fixed seed.
4. The interesting part is federation. On RouterBench (35k prompts, 11 models),
   FedAvg recovers 93% of centralized accuracy under non-IID clients.
5. But client-level DP at ε≈2 drops below cost-only. 20 clients improve it to
   25.7%, still below cost-only. “Federated + DP” is not free. Show the curve.
6. Fugusashi is for teams that need routing they can audit: open weights, open
   data, explanations, self-hosting, a DP budget. If you just want accuracy,
   use a hosted router.
7. Code + data + both papers: https://github.com/eulogik/fugusashi
   Evidence: https://eulogik.github.io/fugusashi/results.html

### 5.5 LinkedIn

> Most LLM routing claims are impossible to check. We tried to make ours
> checkable.
>
> Our 149M router scores 80.0% on a 30-prompt held-out benchmark. A keyword
> rule scores 76.7%; a kNN over frozen embeddings scores 83.3%. The differences
> are not statistically significant, and we publish that.
>
> The deeper result is in federated routing: on RouterBench, federation
> recovers 93% of centralized accuracy, but client-level differential privacy
> at practical ε erases most of the gain. The full utility-privacy curve is in
> the paper.
>
> Open weights, open data, self-hosted, MIT. If your team needs a router it can
> inspect and reproduce, take a look:
> https://github.com/eulogik/fugusashi

### 5.6 HuggingFace post

> New: the v1.3.1 router and the full data release are up.
>
> - Model: https://huggingface.co/eulogik/fugusashi-v1.3
> - Dataset (224 training examples + 30-prompt benchmark + split + routing log):
>   https://huggingface.co/datasets/eulogik/fugusashi-preferences
> - Space: https://huggingface.co/spaces/eulogik/fugusashi
>
> We also release DP-FedRouter, an open RouterBench harness for federated and
> differentially private routing:
> https://github.com/eulogik/fugusashi/tree/main/experiments/routerbench

---

## 6. 60-second demo script

**0–5s:** “This is Fugusashi. It routes a prompt to one of several models and
shows you why.”

**5–15s:** Run `fugusashi benchmark --verbose`. Show the 30 held-out prompts and
the keyword/kNN baselines next to the learned model. Say: “80.0%, 76.7%, 83.3%.
We publish all three.”

**15–30s:** Open the evidence page. Show the RouterBench table and the DP curve.
Say: “Federation recovers 93% of centralized accuracy. DP at ε≈2 falls below
cost-only. More clients help. We show the curve.”

**30–45s:** Show `fugusashi serve` and a routed request with the explanation,
confidence, alternatives, and override. Say: “Every decision is inspectable and
overridable.”

**45–60s:** “Open weights, open data, self-hosted, MIT. If you need routing you
can audit, try it. If you need the best accuracy and don’t care, use a hosted
router.”

---

## 7. Objection handling

**“A keyword rule ties your model. Why use ModernBERT?”**
> Correct on this benchmark. The value of the learned router is in the system:
> it can be retrained on your traffic, it produces calibrated alternatives, and
> it is the component that participates in federated training. We do not claim
> a stand-alone accuracy advantage on 30 prompts.

**“OpenRouter already routes free models.”**
> It does, and it is convenient. It is also hosted and opaque. Fugusashi is for
> teams that need to inspect the policy, self-host, use any provider, or attach
> a DP budget. Different tradeoff.

**“DP at ε≈2 is worse than cost-only. Why ship it?”**
> Because the honest curve is the contribution. The paper shows where DP helps
> (more clients, weight-space rather than centroid statistics) and where it
> does not. We would rather publish that than claim privacy is free.

**“Is the 30-prompt benchmark meaningful?”**
> No, not as a leaderboard. It is a fast regression test and a leakage check.
> The serious evaluation is RouterBench in the DP-FedRouter paper.

**“Federated routing was already published.”**
> Yes — Askin et al., NeurIPS 2026. We cite them and add client-level DP, an
> open harness, and the privacy-utility measurement.

**“Why should I trust the numbers?”**
> Every number is generated from released data and code. The routing log, split,
> benchmark, and harness are in the repo; the papers state the seeds and
> hyperparameters. Reproduce it in one command.

---

## 8. Assets checklist

- [ ] `docs/results.html` deployed and linked from the nav.
- [ ] `docs/blog.html` deployed.
- [ ] `paper/main.pdf` and `paper/dp_fedrouter.pdf` reachable from the site.
- [ ] PyPI 1.3.1 install verified in a clean venv.
- [ ] HF model card, dataset card, and Space load.
- [ ] 60-second demo recorded at 1080p, captions, no fake model calls.
- [ ] GitHub social preview image (optional): use `assets/fig2_benchmark_results.png`.
- [ ] A pinned GitHub issue: “Run the baselines. Post your numbers.”

---

## 9. Metrics to watch (30 days)

| Metric | Target | Why |
|---|---|---|
| GitHub stars | +500 | distribution |
| PyPI downloads/week | +1,000 | actual use |
| HF model downloads | +500 | model adoption |
| HN front page | top 10 | reach |
| Inbound benchmark reports | 3 | community validation |
| Workshop submission | 1 | research credibility |

Do not optimize for “accuracy leaderboard” claims. Optimize for reproducible
reports and inbound “we ran your harness” messages.

---

## 10. What not to do

- Do not re-post the old 83.3% or 85% numbers. They are withdrawn.
- Do not claim “first federated router” or “better than Fugu.”
- Do not compare a 30-prompt benchmark to RouterBench or RouterArena.
- Do not hide the DP negative result; it is the most credible part of the story.
- Do not argue with hosted-router users. Point them to the tradeoff and move on.
