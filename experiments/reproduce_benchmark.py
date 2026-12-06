"""Reproduce the held-out benchmark table and routing log.

Usage:
    python experiments/reproduce_benchmark.py [--model-dir PATH]

The model directory defaults to .fugusashi_data/router_model. If it is not
present, the ModernBERT row is skipped and the remaining baselines still run.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = [
    "openai/gpt-oss-120b:free",
    "meta-llama/hermes-3-405b:free",
    "liquid/lfm-2.5-1.2b-instruct:free",
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def wilson(x: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = x / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def keyword_features(prompt: str) -> str:
    """Same keyword analyzer used by the product's explanation module."""
    lower = prompt.lower()
    code = ["function", "class", "code", "python", "javascript", "debug", "script", "implement", "algorithm"]
    math_kw = ["calculate", "equation", "math", "theorem", "proof", "derivative"]
    creative = ["poem", "story", "creative", "write", "imagine", "invent"]
    factual = ["what is", "who is", "capital", "meaning", "explain", "define"]
    features = []
    if any(k in lower for k in code):
        features.append("code generation")
    if any(k in lower for k in math_kw):
        features.append("mathematical reasoning")
    if any(k in lower for k in creative):
        features.append("creative writing")
    if any(k in lower for k in factual):
        features.append("factual knowledge")
    return " and ".join(features or ["general language understanding"])


def keyword_route(prompt: str) -> str:
    f = keyword_features(prompt)
    if "code generation" in f or "mathematical reasoning" in f:
        return MODELS[0]
    return MODELS[2]


def keyword_category(prompt: str) -> str:
    f = keyword_features(prompt)
    if "code generation" in f:
        return "code"
    if "mathematical reasoning" in f:
        return "mathematical"
    if "creative writing" in f:
        return "creative"
    if "factual knowledge" in f:
        return "factual"
    return "general"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(ROOT / ".fugusashi_data" / "router_model"))
    parser.add_argument("--write-log", action="store_true", default=True)
    args = parser.parse_args()

    train = load_jsonl(DATA / "preferences.jsonl") + load_jsonl(DATA / "expanded_preferences.jsonl")
    bench = load_jsonl(DATA / "benchmark.jsonl")
    x_train = [r["prompt"] for r in train]
    y_train = [r["preferred_model"] for r in train]
    x_test = [b["prompt"] for b in bench]
    y_test = [b["expected_model"] for b in bench]
    n = len(bench)

    results: dict[str, tuple[int, int]] = {}
    results["random (uniform expectation)"] = (round(n / 3), n)
    results["training majority"] = (sum(1 for y in y_test if y == Counter(y_train).most_common(1)[0][0]), n)

    # Keyword
    kw_pred = [keyword_route(p) for p in x_test]
    results["keyword router"] = (sum(p == y for p, y in zip(kw_pred, y_test)), n)

    # TF-IDF + logistic regression
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        a = vec.fit_transform(x_train)
        b = vec.transform(x_test)
        clf = LogisticRegression(max_iter=2000, C=10.0).fit(a, y_train)
        results["tf-idf + logreg"] = (int((clf.predict(b) == y_test).sum()), n)
    except Exception as exc:  # pragma: no cover
        print(f"skipping tf-idf baseline: {exc}")

    # kNN over frozen embeddings
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.neighbors import KNeighborsClassifier

        enc = SentenceTransformer("all-MiniLM-L6-v2")
        e_train = enc.encode(x_train, normalize_embeddings=True)
        e_test = enc.encode(x_test, normalize_embeddings=True)
        for k in (1, 3, 5, 10):
            knn = KNeighborsClassifier(n_neighbors=k, metric="cosine").fit(e_train, y_train)
            results[f"kNN (MiniLM, k={k})"] = (int((knn.predict(e_test) == y_test).sum()), n)
    except Exception as exc:  # pragma: no cover
        print(f"skipping kNN baseline: {exc}")

    # ModernBERT
    model_dir = Path(args.model_dir)
    log = []
    if (model_dir / "config.json").exists():
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        names = json.loads((model_dir / "model_names.json").read_text())
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.eval()
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model.to(device)
        correct = 0
        with torch.no_grad():
            for i, b in enumerate(bench):
                inputs = tok(b["prompt"], truncation=True, max_length=96, padding="max_length", return_tensors="pt").to(device)
                probs = torch.nn.functional.softmax(model(**inputs).logits, dim=-1)[0]
                pred = names[int(probs.argmax())]
                correct += pred == b["expected_model"]
                log.append(
                    {
                        "id": i,
                        "prompt": b["prompt"],
                        "category": b["category"],
                        "expected_model": b["expected_model"],
                        "predicted_model": pred,
                        "confidence": round(float(probs.max()), 4),
                        "correct": pred == b["expected_model"],
                        "scores": {names[j]: round(float(probs[j]), 4) for j in range(len(names))},
                    }
                )
        results["ModernBERT (released model)"] = (correct, n)
        if args.write_log:
            with open(DATA / "routing_log.jsonl", "w") as f:
                for row in log:
                    f.write(json.dumps(row) + "\n")
    else:
        print(f"model dir not found: {model_dir} (skipping ModernBERT row)")

    print(f"\nHeld-out benchmark (n={n})")
    print(f"{'method':34s} {'acc':>6s}  {'95% CI':>16s}")
    for name, (x, total) in results.items():
        lo, hi = wilson(x, total)
        print(f"{name:34s} {x/total:6.1%}  [{lo:5.1%}, {hi:5.1%}]  ({x}/{total})")

    out = {
        "n": n,
        "results": {k: {"correct": v[0], "total": v[1], "accuracy": v[0] / v[1]} for k, v in results.items()},
    }
    (DATA / "baseline_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {DATA / 'baseline_results.json'}")


if __name__ == "__main__":
    main()
