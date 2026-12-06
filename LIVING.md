# LIVING.md — Fugusashi Development Walkthrough

> This document is the complete story of how Fugusashi is built, why each decision was made, and where it's going. It is updated with every significant change. Anyone can read this to understand the project from any point in time.

---

## Table of Contents

1. [The Vision](#the-vision)
2. [Architecture Decisions](#architecture-decisions)
3. [Phase 1: The Router (Week 1)](#phase-1-the-router)
4. [Phase 2: Transparency & Observability (Week 1-2)](#phase-2-transparency--observability)
5. [Phase 3: Feedback Loop (Week 2)](#phase-3-feedback-loop)
6. [Phase 4: Benchmarking (Week 2)](#phase-4-benchmarking)
7. [Phase 5: Dashboard (Week 2)](#phase-5-dashboard)
8. [Phase 6: Multi-Agent Orchestrator (Week 3)](#phase-6-multi-agent-orchestrator)
9. [Phase 7: Learned Router with ModernBERT (v1.3.0)](#phase-7-learned-router-with-modernbert-v130)
10. [What's Next](#whats-next)
11. [Changelog](#changelog)

---

## The Vision

Fugu by Sakana AI is a two-mode system:
- **Fast mode**: A lightweight router picks the best single model for each prompt
- **Ultra mode**: A multi-agent orchestrator decomposes hard tasks and assigns them to specialist models

The problem: Fugu is a black box. You can't see why it routes to which model, you can't train it on your own data, you can't run it locally, and you pay $5-30 per million tokens.

**Fugusashi** (Japanese for "not bound / unrestrained") is the open alternative:
- Every routing decision is transparent
- Runs entirely on-premise with local models
- Learns from your traffic via a feedback loop
- Community-owned preference data
- Free. MIT licensed. Yours.

---

## Architecture Decisions

### Why two tiers?

Fugu's two modes map cleanly to two tiers:
- **Tier 1 (Router)**: Fast, single-model routing. Handles 90% of requests.
- **Tier 2 (Orchestrator)**: Slow, multi-agent planning. Only for complex tasks that need decomposition.

This separation keeps the common case fast while enabling complex workflows when needed.

### Why LiteLLM?

We don't want to write provider integrations. LiteLLM gives us 100+ providers (OpenAI, Anthropic, Ollama, etc.) with a unified API. We use it as the translation layer — our router picks a model, LiteLLM handles the actual call.

### Why sentence-transformers for similarity?

The similarity router needs to compare prompts to historical examples. Sentence-transformers gives us good embeddings fast on CPU. Alternatives considered:
- **OpenAI embeddings**: Requires API key, costs money
- **TF-IDF**: Doesn't capture semantics well
- **Fine-trained classifier**: Needs labeled data upfront

Sentence-transformers hits the sweet spot: free, fast, good enough.

### Why an ensemble with priority chain?

No single routing strategy is always right:
- Similarity is smart but needs training data
- Cost-based is always available but dumb
- Fallback ensures something always works

The priority chain (similarity → cost → fallback) means we use the smartest strategy that has enough confidence, and fall back gracefully.

---

## Phase 1.5: Federated Routing & Explanations (Paper Contributions)

### What we built

**`FederatedRouter`** — Collaborative routing without data sharing:

- Multiple organizations train locally on their own prompts
- Weight updates are shared with differential privacy noise (σ=6.2, S=1.0)
- Federated averaging combines updates from ≥3 clients
- Result: a global router smarter than any single deployment
- New endpoints: `/v1/federated/register`, `/v1/federated/submit`, `/v1/federated/aggregate`

**`RoutingExplainer`** — Natural language explanations for every routing decision:
```
Decision: Route to gpt-oss-120b (confidence: 87%)
Why: This prompt involves code generation. gpt-oss-120b is best suited for complex reasoning.
Alternatives:
  - lfm-2.5-1.2b (12%): better for fast responses
  - hermes-3-405b (1%): better for creative writing
Latency: 5.5ms | Strategy: cma-es
```

- Prompt analysis classifies into capability categories
- Explanation template includes decision, reasoning, and alternatives
- Users can override decisions → feedback becomes training data
- New endpoint: `/v1/explain`

### Key files
- `src/fugusashi/federated.py` — `FederatedRouter`, `RoutingExplainer`
- `src/fugusashi/api/routes.py` — `/v1/federated/*`, `/v1/explain` endpoints
- `paper/main.tex` — arXiv-ready research paper

### Research contributions
1. **Federated routing learning** — First system for collaborative LLM routing without data sharing
2. **Human-interpretable routing** — Natural language explanations for model selection
3. **CMA-ES adaptation** — Continuous evolution of routing weights from outcomes

---

## Phase 1: The Router

### What we built

The core routing engine with three strategies:

**`CostRouter`** — Routes based on capability matching + cost:
```
prompt → keyword analysis → capability need → score each model → pick best
```

- Detects code, math, creative, factual, general prompts via keyword matching
- Scores models by: capability match (0.5-0.9) minus cost fraction
- Respects `prefer_local` for air-gapped deployments
- Always available (no training data needed)

**`SimilarityRouter`** — Routes based on historical prompts:
```
prompt → embed → find K nearest neighbors → vote by model quality → pick best
```

- Uses `all-MiniLM-L6-v2` embeddings (fast, good quality)
- Only counts votes above similarity threshold (0.2) to avoid noise
- Uses max score (not mean) so strong matches aren't diluted
- Falls back to CostRouter when no good match exists

**`EnsembleRouter`** — Priority chain:
```
try similarity (if confidence ≥ threshold) → try cost → fallback to default
```

- First strategy with sufficient confidence wins
- Guaranteed to always return a result
- Tracks which strategy made each decision

### Key files
- `src/fugusashi/router/interface.py` — Abstract `BaseRouter` protocol
- `src/fugusashi/router/strategies.py` — `CostRouter`, `SimilarityRouter`, `FallbackRouter`
- `src/fugusashi/router/ensemble.py` — `EnsembleRouter`

### Design decisions

1. **Threshold = 0.4**: Below this, the router isn't confident enough and escalates. This is configurable.
2. **Max score, not mean**: When 5 neighbors vote but only 1 is relevant, the mean dilutes the signal. Max preserves strong matches.
3. **Min similarity = 0.2**: Neighbors below this similarity are noise. Ignored.

---

## Phase 2: Transparency & Observability

### What we built

**`TransparencyTracker`** — Records every routing decision and model call:
- `RoutingDecision`: which model, confidence, strategy, scores, explanation
- `ModelCallRecord`: tokens, cost, latency, status
- `RequestTrace`: full lifecycle of a request

**API endpoints**:
- `GET /v1/routing/decisions` — Recent routing decisions
- `GET /v1/stats` — Aggregated stats (cost, tokens, per-model)
- `GET /v1/trace/{request_id}` — Full trace for debugging

**Response embedding**: Every `/v1/chat/completions` response includes a `routing_decision` field so clients can see why a particular model was chosen.

### Why this matters

Fugu is a black box. You send a prompt, get a response, and have no idea which model handled it or why. Fugusashi exposes everything:
- Which model was picked and why
- Confidence score
- Alternative models considered
- Routing latency
- Token usage and cost

This enables debugging, cost optimization, and trust.

---

## Phase 3: Feedback Loop

### The missing piece

Fugu's router is static — it doesn't learn from outcomes. If it routes a coding prompt to a model that produces bad code, it won't remember that next time.

Fugusashi's feedback loop closes this gap:

```
Route → Execute → Evaluate → Learn
```

### What we built

**`FeedbackLoop`** in `src/fugusashi/feedback.py`:
- Records every outcome (success/failure, cost, latency, tokens)
- Accepts user ratings (1-5) via `POST /v1/feedback/rate`
- Builds similarity index from accumulated outcomes
- `POST /v1/feedback/retrain` — Rebuild the similarity router from feedback
- `GET /v1/feedback/stats` — Outcome statistics, model rankings
- `GET /v1/feedback/rankings` — Per-model win rates, costs, ratings

### How learning works

1. Every request is recorded with its outcome
2. User ratings (optional) override automatic scoring
3. When retrained, the similarity router rebuilds its index from all outcomes
4. Prompts that got high ratings reinforce their model choice
5. Prompts that failed are downweighted

### Data storage

Outcomes are stored in `.fugusashi_data/outcomes.jsonl` — append-only, easy to inspect, easy to share. The similarity index is rebuilt on demand.

### Key files
- `src/fugusashi/feedback.py` — `FeedbackLoop`, `OutcomeRecord`, `ModelScore`
- `src/fugusashi/api/routes.py` — `/v1/feedback/*` endpoints

---

## Phase 4: Benchmarking

### What we built

`fugusashi benchmark` — A CLI tool that measures routing quality:

```bash
fugusashi benchmark                      # Default 20-sample dataset
fugusashi benchmark --train              # With seeded training data
fugusashi benchmark --train --verbose    # Per-sample results
fugusashi benchmark --json               # Machine-readable output
fugusashi benchmark -d my_data.jsonl     # Custom dataset
```

### Metrics

- **Accuracy**: % of prompts routed to the expected model
- **Cost vs ideal**: How much you save compared to always using the best model
- **Avg routing latency**: Time to make the routing decision
- **Strategy distribution**: How often each strategy is used
- **Per-category breakdown**: Accuracy by task type (code, creative, factual, etc.)

### Default dataset

30 held-out prompts across 6 categories (code, mathematical, creative, factual, explanation, general) with author-specified model labels. It is the released benchmark; the old 20-prompt set was removed because it overlapped the training data.

### Results

| Metric | Cost-only | Learned |
|---|---|---|
| Accuracy | 36.7% | **80.0%** |
| Explanation accuracy | 0% | **80%** |
| Strategy | 100% cost | 100% ensemble(learned) |
| Routing latency | <1ms | 22ms MPS / 35ms CPU |

The learned router improves accuracy by 43.3 points over cost-only, but a zero-training keyword router reaches 76.7% and kNN over frozen embeddings 83.3% on the same 30 prompts. The benchmark is too small to establish a fine-tuning advantage over strong simple baselines; see the paper.

### Custom datasets

JSONL format:
```jsonl
{"prompt":"How do I center a div?","expected_model":"gpt-4o-mini","category":"code"}
{"prompt":"What is 2+2?","expected_model":"llama3.2-local","category":"factual"}
```

---

## Phase 5: Dashboard

### What we built

A live web dashboard at `GET /dashboard`:

- **Overview**: total requests, tokens, cost, avg routing latency
- **Model Usage**: bar chart of which models are being picked
- **Strategy Distribution**: cost vs similarity routing breakdown
- **Recent Decisions**: live table with confidence, strategy, model

Auto-refreshes every 3 seconds. Pure HTML/CSS/JS, no build step, no dependencies.

### Key files
- `src/fugusashi/static/dashboard.html` — Single-file dashboard
- `src/fugusashi/server.py` — Serves dashboard at `/dashboard`

---

## What's Next

### Tier 2: Multi-Agent Orchestrator — COMPLETED

Built and deployed:
- `MultiAgentOrchestrator`: rule-based + LLM decomposition, parallel execution, synthesis
- `GRPOTrainer`: team reward scoring (decomposition, routing, synthesis, latency, cost), policy updates, persistence
- 6 new API endpoints: `/v1/orchestrate`, `/v1/orchestration/trace`, history, GRPO stats/score
- Auto-escalation from Tier 1 when confidence < 0.3
- Tier2Config: planner_model, synthesizer_model, max_subtasks, grpo settings
- 17 new tests, all 22 tests passing

### Community Preference Sharing

Export/import routing datasets. Share what works for your use case. Build a community-curated dataset that makes the router better for everyone.

### Plugin System

Custom routing strategies. The interface is already defined (`BaseRouter`). Next step is a plugin registry that auto-discovers strategies.

---

## Changelog

### v1.2.0 — Tier 2 Multi-Agent Orchestrator

- MultiAgentOrchestrator with rule-based + LLM decomposition
- TaskType classification (code, reasoning, creative, factual, synthesis)
- Parallel subtask execution with dependency resolution
- GRPOTrainer for team reward scoring and policy learning
- 6 new API endpoints: /v1/orchestrate, /v1/orchestration/trace, history, grpo stats/score
- Auto-escalation from Tier 1 to Tier 2 when confidence < threshold
- Tier2Config expanded with planner_model, synthesizer_model, grpo settings
- 17 new tests (orchestrator, GRPO, classification, task plan)
- All 22 tests passing, lint clean

### v1.1.0 — CMA-ES Evolution, Docker, Community Dataset

- CMA-ES coordinator now supports real API validation with rate limiting
- RateLimiter class prevents 429 errors (20 RPM default)
- Model failure tracking auto-deprioritizes rate-limited models
- Two-phase evolution: fast embedding-based + API validation on top candidates
- Full evolution completes in ~27 seconds
- Docker image: `docker run -p 6060:6060 ghcr.io/eulogik/fugusashi:latest`
- GitHub Actions CI/CD pipeline (test, lint, publish, Docker build)
- Community preference dataset module with 20 seeded examples
- PreferenceDataset supports import/export, stats, training data generation
- Website updated with Docker section, Fugu Sashi tagline
- README updated with Docker instructions
- Published to PyPI as v1.1.0

### v1.0.0 — Initial Release

- Added `FeedbackLoop` class that records every routing outcome
- Added auto-retraining: similarity index rebuilds every N requests (default 10)
- Added `/v1/feedback/rate` — User ratings (1-5)
- Added `/v1/feedback/retrain` — Manual retrain trigger
- Added `/v1/feedback/stats` — Outcome statistics
- Added `/v1/feedback/rankings` — Per-model win rates
- Outcomes persisted to `.fugusashi_data/outcomes.jsonl`
- Feedback recording integrated into chat completion flow
- API routes pass router reference for auto-retrain
- Fixed SimilarityRouter scoring: use max instead of mean, filter by min similarity
- Accuracy improved: 36.7% → 80.0% on the 30-prompt held-out benchmark (keyword 76.7%, kNN 83.3%)
- Dashboard added at `/dashboard`
- Benchmark CLI added (`fugusashi benchmark`)

### v0.1.0 — Initial Release

- EnsembleRouter with CostRouter, SimilarityRouter, FallbackRouter
- OpenAI-compatible API (`/v1/chat/completions`)
- Transparency endpoints (`/v1/routing/decisions`, `/v1/stats`, `/v1/trace`)
- Training data ingestion (`/v1/routing/training`)
- Model fallback chain
- LiteLLM integration for 100+ providers
- Web dashboard at `/dashboard`
- Benchmark CLI tool
- Integration tests (5 passing)
- MIT licensed

---

## How to Contribute

1. Fork the repo
2. Add a routing strategy by implementing `BaseRouter`
3. Add benchmarks for your use case
4. Share your training data

---

*Last updated: 2026-07-03*

*Last updated: 2026-07-07*

---

## Links

- **Website**: [eulogik.com](https://eulogik.com)
- **GitHub**: [github.com/eulogik/fugusashi](https://github.com/eulogik/fugusashi)
- **PyPI**: [pypi.org/project/fugusashi](https://pypi.org/project/fugusashi/)
- **HuggingFace**: [Model](https://huggingface.co/eulogik/fugusashi-v1.3) · [Dataset](https://huggingface.co/datasets/eulogik/fugusashi-preferences) · [Live Demo](https://huggingface.co/spaces/eulogik/fugusashi)
- **Docs**: [eulogik.github.io/fugusashi](https://eulogik.github.io/fugusashi/)
- **Issues**: [github.com/eulogik/fugusashi/issues](https://github.com/eulogik/fugusashi/issues)

---

## Phase 7: Learned Router with ModernBERT (v1.3.0)

### Motivation

Fugu uses a trained 7B coordinator LLM (TRINITY/Conductor, ICLR 2026) to classify prompts and route them to the optimal model. This works well but requires running a 7B model for every routing decision — expensive and slow (~1-2s per call).

Our bet: a fine-tuned ModernBERT-base (149M params) can match or exceed Fugu's routing accuracy at a fraction of the cost. One forward pass → softmax → best model. No cross-encoder. No LLM overhead. ~22ms median on MPS (35ms CPU).

### Architecture

```
Prompt → ModernBERT Tokenizer → ModernBERT Encoder → [CLS] → Classifier Head → Softmax → Model Scores
```

Three model classes trained from seed data:
- **gpt-oss-120b:free** — code, complex reasoning (100 samples)
- **hermes-3-405b:free** — medium explanation (51 samples)
- **lfm-2.5-1.2b:free** — factual, creative, simple (73 samples)

### Training Pipeline

- `expand_dataset()` → 224 training examples from seed data + synthetic variants
- `train_modernbert()` → fine-tunes ModernBERT with cross-entropy + weighted samples + cosine scheduler
- 80% accuracy on held-out test (45 samples)
- Training time: ~2.3 minutes on MacBook Pro (MPS)

### Integration

- `LearnedRouter` class in `router/learned.py` — loads fine-tuned model, one forward pass
- `EnsembleRouter` includes LearnedRouter as first strategy (if trained)
- Falls back to CostRouter when confidence < threshold (0.3 default)
- `POST /v1/router/train` — add training data via API
- `POST /v1/router/train_and_update` — add data + retrain + hot-reload in one call
- `fugusashi expand-data` / `fugusashi train` CLI commands
- Feedback loop writes to `outcomes.jsonl`, `load_dataset()` reads it into training pipeline

### Benchmark Results (30 held-out samples)

| Strategy | Accuracy | Avg Latency |
|----------|----------|-------------|
| **Learned Router** | **80.0%** (24/30) | **22ms MPS / 35ms CPU median** |
| Cost-only baseline | 36.7% | 0.01ms |

By category with learned router: code 100%, creative 100%, factual 100%, general 100%, explanation 80%, mathematical 40%.

The 80% on explanation is an inherent ambiguity — gpt-oss-120b and hermes-3-405b are both capable explainers, and prompt text alone doesn't always distinguish "medium" from "complex" explanations. The confidence-based fallback handles this gracefully.

### Comparison to Fugu

| Capability | Fugu (Sakana AI) | Fugusashi |
|-----------|------------------|-----------|
| Routing mechanism | 7B coordinator LLM | ModernBERT classifier (149M) |
| Training data | Community preference data | Seed dataset + feedback loop |
| Latency per route | ~1-2s (LLM inference) | ~22ms MPS / 35ms CPU median (one forward pass) |
| Cost per route | $0.001+ (7B LLM) | Free (CPU inference) |
| Multi-agent orchestration | Via Conductor | GRPO-trained orchestrator |
| Federated learning | No | Yes (built-in) |
| Open source | No | MIT |
| EU availability | No | Yes |

---

## Changelog

### v1.3.1 (2026-12-07)
- Integrity pass: math category corrected to 0/5, vacuous top-3 claim removed, near-duplicate prompts disclosed
- Added keyword/kNN/TF-IDF/majority baselines; learned router is not significantly better than keyword/kNN on 30 prompts
- Withdrawn the stale federated 70-91% table; report protocol + analytic epsilon only
- Latency corrected: 22ms MPS / 34.5ms CPU
- Released `data/` (224 training examples, 30-prompt benchmark, split, routing log)
- Learned router alias resolution (`model_aliases.json`); serving test coverage
- Added DP-FedRouter RouterBench harness and paper (`paper/dp_fedrouter.pdf`)

### v1.3.0 (2026-07-07)
- Phase 3: Learned Router with ModernBERT classifier
  - `training.py` — fine-tuning pipeline, expand_dataset, weighted cross-entropy, cosine scheduler
  - `router/learned.py` — one-forward-pass inference, confidence-based fallback
  - `router/ensemble.py` — includes LearnedRouter as first strategy
  - 80.0% held-out routing accuracy (24/30, vs 36.7% cost-only baseline)
  - Training API endpoints (POST /v1/router/train, /v1/router/train_and_update)
  - CLI commands (expand-data, train)
  - Feedback loop wired to training pipeline
- Config: learned_router_enabled, confidence_threshold, model_dir, data_dir
- 37 tests passing, lint clean
- Updated benchmark dataset with 3-model-class ground truth
- Published trained model to HuggingFace
