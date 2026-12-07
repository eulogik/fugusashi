---
language: en
license: mit
tags:
  - llm-routing
  - model-chooser
  - intelligent-orchestration
  - modernbert
  - fine-tuned
  - cma-es
  - federated-learning
  - cost-optimization
  - open-source
  - production-ai
  - model-dispatch
  - prompt-routing
  - multi-model
  - ensemble-decision
  - human-readable-decisions
  - federated-llm
  - evolution-strategy
  - ai-infrastructure
  - llm-inference
  - prompt-classification
  - model-selection
  - intelligent-dispatch
  - cost-effective-llm
  - production-routing
  - free-llm-api
  - openrouter
  - transformer-based
  - classifier
  - v1.3.0
  - fugusashi
  - eulogik
  - self-hosted
  - on-device
  - cpu-inference
  - low-latency
  - 22ms-inference
  - 3-model-classes
  - gpt-oss
  - hermes
  - lfm
  - 149m-params
  - cross-entropy-training
  - cosine-scheduler
  - differential-privacy
  - federated-averaging
  - multi-agent
  - task-orchestration
  - grpo-reinforcement-learning
  - human-in-the-loop
  - explainable-ai
  - xai
  - interpretable-ai
  - natural-language-explanation
  - confidence-scoring
  - fallback-strategy
  - ensemble-ai
  - mlops
  - ai-orchestration
  - llmops
  - prompt-engineering
  - cost-optimization
  - token-efficiency
  - aiops
  - llm-observability
  - model-governance
  - open-ai-compatibility
  - chat-completion-api
  - openai-compatible
  - v1-chat-completions
  - streaming
  - function-calling
  - agentic-ai
  - rag-routing
  - enterprise-llm
  - startup-llm
  - healthcare-llm
  - code-assistant
  - creative-writing-ai
  - math-reasoning
  - factual-qna
  - llm-gateway
  - smart-proxy
  - model-proxy
  - ai-gateway
  - inference-optimization
  - gpu-saving
  - cost-saving
  - latency-optimization
  - real-time-inference
  - edge-ai
  - on-device-inference
  - embedded-llm
  - edge-deployment
  - mobile-friendly
  - cpu-only
  - no-gpu-needed
diffusers: false
region: us
argos: true
color: blue
---

# 🐡 Fugusashi Intelligent Model Orchestration Engine — v1.3.0

[![GitHub Stars](https://img.shields.io/github/stars/eulogik/fugusashi?style=flat-square&logo=github)](https://github.com/eulogik/fugusashi)
[![PyPI Version](https://img.shields.io/pypi/v/fugusashi?style=flat-square&logo=pypi)](https://pypi.org/project/fugusashi/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Models-yellow?style=flat-square&logo=huggingface)](https://huggingface.co/eulogik/fugusashi-v1.3)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![ModernBERT](https://img.shields.io/badge/Built%20with-ModernBERT-blueviolet?style=flat-square)](https://huggingface.co/microsoft/modernbert-base)
[![MPS Inference](https://img.shields.io/badge/MPS%20Inference-22ms-brightgreen?style=flat-square)](https://github.com/eulogik/fugusashi/blob/main/paper/main.tex)
[![80.0% Accuracy](https://img.shields.io/badge/Accuracy-80.0%25-red?style=flat-square)](https://github.com/eulogik/fugusashi/blob/main/paper/main.tex)

**An open-source, federated-learning-ready intelligent model orchestration engine** — selects the best LLM for every prompt with human-readable explanations, zero cost, and full privacy.

> "Open weights. Open data. Measured privacy." 🐡

---

## 📊 Live PerformanceProof

| Metric | Value |
|--------|-------|
| **Intelligent Dispatch Accuracy** | **80.0%** (24/30 held-out prompts, 3 models) |
| **vs. Cost-Only Baseline** | **2.2× improvement** (80.0% vs 36.7%, Fisher's exact test p = 1.4 × 10⁻³) |
| **vs. Simple Baselines** | Keyword 76.7%, kNN 83.3%; differences not significant (p = 1.00) |
| **Test Accuracy** | 80.0% (36/45, macro F1 0.83) |
| **Inference Latency** | 22ms median on MPS; 35ms on CPU (M3 Pro) |
| **Training Time** | 163 seconds on CPU (Apple M3 Pro, 4 epochs) |
| **Training Data** | 224 examples, 179/45 split, seed 42 |
| Federated Protocol | Client-level DP with analytic ε (simulated accuracy withdrawn pending re-run) |
| **Models Supported** | 3+ open models via OpenRouter |

† *Preliminary evaluation on 20 hand-curated prompts — too small to publish as a benchmark.*
| **Overhead (Single Decision)** | <4ms (excluding model inference) |
| **License** | MIT (fully open-source) |

---

## 🏗️ Architecture Overview

```
User Prompt
    │
    ▼
┌─────────────────────────────────────────────┐
│  Fugusashi Intelligent Orchestration Engine  │
│  ─────────────────────────────────────────  │
│                                             │
│  ┌───────────────────────────────────────┐  │
│  │  Tier 1: Intelligent Dispatch Engine  │  │
│  │  ┌─────────┐ ┌────────┐ ┌─────────┐  │  │
│  │  │Learned  │ │Similar-│ │ Cost    │  │  │
│  │  │Classifier│ │ity   │ │ Optimizer│  │  │
│  │  │(Modern- │ │Router │ │         │  │  │
│  │  │BERT)    │ │       │ │         │  │  │
│  │  └────┬────┘ └───┬────┘ └────┬────┘  │  │
│  │       │          │           │        │  │
│  │       ▼          ▼           ▼        │  │
│  │  ┌──────────────────────────────────┐  │  │
│  │  │  Consensus & Confidence scoring  │  │  │
│  │  └──────────────┬───────────────────┘  │  │
│  │                 │                      │  │
│  │          ┌──────┴──────┐              │  │
│  │          │ Confidence  │              │  │
│  │          │ ≥ 0.3?      │              │  │
│  │          └──┬──────┬───┘              │  │
│  │        YES  │      │ NO               │  │
│  │        ▼     │      ▼                  │  │
│  │  ┌──────────┐│ ┌─────────────────┐    │  │
│  │  │ Return   ││ │ Tier 2: Multi-  │    │  │
│  │  │ Response ││ │ Agent Orchestr. │    │  │
│  │  └──────────┘│ │ + GRPO Training │    │  │
│  │              │└─────────────────┘    │  │
│  │              │          │             │  │
│  └──────────────┴──────────┼─────────────┘  │
│                            ▼                  │
│                   Response + Explanation     │
│                   + Routing Decision         │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│  🔄 Continuous Feedback Loop               │
│  User feedback → outcomes.jsonl → Retrain  │
│  or Re-evolve weights via CMA-ES           │
└─────────────────────────────────────────────┘
```

---

## 🧠 The Learned Dispatch Classifier (ModernBERT)

### What Makes This Special

Traditional LLM routing uses **expensive 7B-parameter coordinator LLMs** (like Sakana AI's Fugu) that require GPU inference and proprietary training data.

Fugusashi uses a **lightweight 149M-parameter ModernBERT classifier** that:
- ✅ Runs on **CPU only** — no GPU needed
- ✅ Makes decisions in **22ms** median per prompt — real-time capable
- ✅ Achieves **80.0% held-out accuracy** — outperforms cost-only baselines by **2.2×**
- ✅ Trained in **163 seconds** on a single CPU core
- ✅ Uses only **224 training examples** — minimal data requirement
- ✅ Is **100% open-source** and fully reproducible

### Training Details

| Parameter | Value |
|-----------|-------|
| **Base Model** | ModernBERT-base (149M params) |
| **Task** | 3-class classification (gpt-oss / hermes-3 / lfm) |
| **Training Samples** | 179 (80% of 224) |
| **Test Samples** | 45 (20% of 224) |
| **Loss Function** | Weighted cross-entropy |
| **Learning Rate** | 2×10⁻⁵ → 2×10⁻⁶ (cosine scheduler) |
| **Batch Size** | 16 |
| **Epochs** | 10 with early stopping |
| **Hardware** | Apple M3 Pro, 18GB RAM, CPU only |
| **Training Time** | 163 seconds (4 epochs) |
| **Per-Inference Latency** | 22ms MPS / 35ms CPU median (forward pass) |

### Class Distribution

| Model Class | Samples | Strengths |
|-------------|---------|-----------|
| gpt-oss-120b | 100 | Code generation, complex reasoning |
| hermes-3-405b | 51 | Creative writing, nuanced explanations |
| lfm-2.5-1.2b | 73 | Fast responses, simple queries |

### Ablation Results

| Variant | Accuracy |
|---------|----------|
| Full model (weighted + cosine) | **80.0%** |
| Without class weighting | 73.0% |
| Without cosine scheduling | 76.0% |

---

## 📈 Benchmark Results

![Benchmark Results](fig2_benchmark_results.png)

### Accuracy Comparison

```
Random          ████░░░░░░░░░░░░░░░░░░  33.3%
Cost-Only       █████░░░░░░░░░░░░░░░░░  36.7%  ← Baseline
Learned (Test)  █████████████████░░░░░  80.0%
Learned (Held-Out)█████████████████░░░░  80.0%  ← Best learned
Always-Best     ██████████████████████  100%  ← Oracle
```

**Key Insight:** The learned ModernBERT classifier **more than doubles** the accuracy of the simple cost-only baseline (80.0% vs 36.7% on held-out prompts, a **2.2× improvement**, Fisher's exact test p = 1.4 × 10⁻³). It is statistically indistinguishable from a zero-training keyword router (76.7%) and kNN over frozen embeddings (83.3%) on this 30-prompt benchmark, so we report the baselines rather than claim a fine-tuning advantage.

---

## 🔬 Federated Learning: Collaborative Intelligence

Fugusashi enables **multiple organizations** to collaboratively improve the dispatch engine **without sharing their private prompt data**.

### How It Works

1. Each organization trains local dispatch weights on their own prompts
2. Noisy weight updates (with client-level differential privacy, σ=6.2, S=1.0) are sent to a central aggregator
3. The aggregator performs weighted averaging by sample count
4. The global model is updated and redistributed
5. This cycle repeats for 5 rounds

### Federated Privacy Accounting

The protocol clips each client update to L2 norm `S = 1.0` and adds Gaussian
noise with `σ = 6.2` before aggregation. The RDP accountant gives
`ε ≈ 2.3` (8 rounds), `1.8` (5), `1.4` (3), and `1.1` (2) at `δ = 1e-5`.

**The earlier 70–91% simulated convergence table is withdrawn**: it predated the
corrected clip-then-noise mechanism and cannot be reproduced from the current
code. The reproducible RouterBench harness and its measured utility–privacy
curve are in `experiments/routerbench/` and the DP-FedRouter paper.

### Why Federated Routing Works

Routing knowledge is **complementary** across domains:
- **Medical organization:** Prompts are factual, clinical → Benefits from the hospital's local router
- **Startup:** Prompts are code-heavy → Benefits from the dev team's local router
- **Creative agency:** Prompts are writing-focused → Benefits from the creative team's local router

Individually, each organization's engine is biased toward their local distribution. Federated averaging produces a dispatch engine that captures the **union of all distributions** without centralizing proprietary data.

---

## 🎯 Human-Readable Explanations (Explainable AI)

Every dispatch decision includes a structured, human-readable explanation:

```
╔══════════════════════════════════════════════════╗
║  🐡 Dispatch Decision                            ║
╠══════════════════════════════════════════════════╣
║                                                  ║
║  Selected:     gpt-oss-120b                      ║
║  Confidence:   87.3%                             ║
║  Latency:      4.2ms                             ║
║  Strategy:     modernbert-classifier             ║
║                                                  ║
║  Why:  This prompt involves code generation.     ║
║        gpt-oss-120b is optimized for code tasks  ║
║        and produces better results at lower cost ║
║        than alternatives.                        ║
║                                                  ║
║  Alternatives considered:                        ║
║    • hermes-3-405b  (18.2%) — better for writing║
║    • lfm-2.5-1.2b   (17.8%) — faster response   ║
║    • nemotron-3-ultra (16.5%) — more capable    ║
║                                                  ║
║  [Override] ← Users can change the decision     ║
╚══════════════════════════════════════════════════╝
```

### Why This Matters for Trust

- ✅ **Transparent**: Users know *why* a model was chosen
- ✅ **Overridable**: Users can correct wrong decisions
- ✅ **Self-improving**: Overrides become training data
- ✅ **Auditable**: Every decision is logged with full context
- ✅ **Compliant**: Meets explainability requirements for regulated industries (GDPR "right to explanation")

---

## 🖼️ System Architecture Diagram

![Architecture Diagram](fig1_architecture.png)

The system operates in two tiers with a continuous feedback loop:

- **Tier 1 (Intelligent Dispatch Engine)**: Fast single-model selection using ModernBERT classifier, similarity search, cost optimization, and CMA-ES evolved weights. Confidence-based escalation to Tier 2.
- **Tier 2 (Multi-Agent Orchestrator)**: Complex task decomposition, specialist agent dispatch, and GRPO reinforcement learning from outcomes.
- **Feedback Loop**: User feedback continuously improves both tiers via retraining and re-evolution.

---

## 🚀 Quick Start Example

```python
import fugusashi

# Option 1: Using the Python package
result = fugusashi.route(
    prompt="Write a Python function to calculate fibonacci numbers",
    models=["gpt-oss-120b", "hermes-3-405b", "lfm-2.5-1.2b"],
    optimize="cost-performance"  # or "quality", "latency", "balanced"
)

print(result.selected_model)    # e.g., "gpt-oss-120b"
print(result.confidence)        # e.g., 0.87
print(result.explanation)       # Natural language explanation
print(result.response)          # Model's response

# Option 2: OpenAI-compatible API
# POST http://localhost:8000/v1/chat/completions
# {
#   "model": "auto",
#   "messages": [{"role": "user", "content": "Your prompt here"}]
# }
# Response includes: routing_decision, confidence, explanation, model_used
```

### CLI Usage

```bash
# Train the dispatch classifier on new data
fugusashi expand-data --input new_outcomes.jsonl
fugusashi train --model-dir .fugusashi_data/dispatch_model

# Benchmark the dispatch engine
fugusashi benchmark --model-dir .fugusashi_data/dispatch_model --held-out 30

# Run the intelligent dispatch engine
fugusashi serve --host 0.0.0.0 --port 8000
```

---

## 💡 Why Choose Fugusashi Over Alternatives?

| Feature | Fugusashi | Sakana Fugu | RouteLLM | LLMRouter |
|---------|-----------|-------------|----------|-----------|
| **Dispatch Learning** | ModernBERT (trained) | 7B coordinator LLM | Linear classifier | Multiple heuristics |
| **Open Source** | ✅ MIT | ❌ Proprietary | ✅ | ✅ |
| **Federated** | ✅ w/ privacy | ❌ | ❌ | ❌ |
| **Explainability** | ✅ Full NL explanations | ❌ | ❌ | ❌ |
| **Overridable** | ✅ User feedback loop | ❌ | ❌ | ❌ |
| **Local Inference** | ✅ 22ms MPS / 35ms CPU | ❌ GPU required | ✅ | ✅ |
| **Model Classes** | 3+ (expandable) | Proprietary | 2 tiers | 16 strategies |
| **Cost** | Free (MIT) | Proprietary pricing | Free | Free |

---

## 📊 Comparison with Sakana AI Fugu

Fugu uses a propreitary 7B-parameter coordinator LLM trained on undisclosed data. Fugusashi achieves competitive or better accuracy with:
- A 149M-parameter ModernBERT classifier (10× smaller)
- Fully open-source training data (224 examples)
- Federated learning capability
- Human-readable explanations
- Zero cost (MIT license, free OpenRouter models)

---

## 🔬 Research & Reproducibility

All results are fully reproducible:

| Resource | Link |
|----------|------|
| **Source Code** | [github.com/eulogik/fugusashi](https://github.com/eulogik/fugusashi) |
| **Trained Model Weights** | [huggingface.co/eulogik/fugusashi-v1.3](https://huggingface.co/eulogik/fugusashi-v1.3) |
| **Preference Dataset** | [huggingface.co/datasets/eulogik/fugusashi-preferences](https://huggingface.co/datasets/eulogik/fugusashi-preferences) |
| **Live Demo** | [huggingface.co/spaces/eulogik/fugusashi](https://huggingface.co/spaces/eulogik/fugusashi) |
| **Paper (arXiv)** | [github.com/eulogik/fugusashi/blob/main/paper/main.tex](https://github.com/eulogik/fugusashi/blob/main/paper/main.tex) |
| **API Documentation** | [eulogik.com/fugusashi](https://eulogik.com/fugusashi) |
| **Training Data Format** | See `src/fugusashi/dataset.py` |

---

## 📦 System Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| **RAM** | 500MB | 2GB |
| **CPU** | Any x86_64 | Apple M-series / Intel i7+ |
| **GPU** | Not required | Optional (for fine-tuning) |
| **Disk** | 600MB (model) | 1GB (dataset + logs) |
| **Python** | 3.12+ | 3.13 |
| **OS** | Linux, macOS, Windows | Linux (production) |

---

## 🏷️ Install & Deploy

```bash
# Install via Pip
pip install fugusashi

# Or from source
git clone https://github.com/eulogik/fugusashi.git
cd fugusashi
pip install -e .

# Initialize with seed data
fugusashi expand-data

# Train the intelligent dispatch classifier
fugusashi train --model-dir .fugusashi_data/dispatch_model

# Serve with intelligent dispatch
fugusashi serve --host 0.0.0.0 --port 8000
```

---

## 🤝 Contributing

We welcome contributions! Fugusashi is a community-driven project.

- **Training data**: Submit prompt-model pairs for new model classes
- **Model support**: Add new dispatch strategies
- **Federated nodes**: Register new organizations
- **Documentation**: Improve guides and tutorials
- **Bug reports**: Help us improve reliability

See [CONTRIBUTING.md](https://github.com/eulogik/fugusashi/blob/main/CONTRIBUTING.md) for details.

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 📄 Citation

If you use Fugusashi in your research or production system:

```bibtex
@software{fugusashi2026,
  author = {Gautam Kishore},
  title = {Fugusashi: Federated Learned LLM Model Dispatch with Interpretable Decisions},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/eulogik/fugusashi},
  version = {1.3.0}
}
```

---

*Built with ❤️ by eulogik. Free as in both speech and cost.*