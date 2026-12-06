"""Guards for the released benchmark and training data."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from fugusashi.benchmark import DEFAULT_DATASET

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EXPECTED_MODELS = {
    "openai/gpt-oss-120b:free",
    "meta-llama/hermes-3-405b:free",
    "liquid/lfm-2.5-1.2b-instruct:free",
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_default_dataset_has_30_samples():
    assert len(DEFAULT_DATASET) == 30


def test_default_dataset_has_five_per_category():
    counts = Counter(s.category for s in DEFAULT_DATASET)
    assert set(counts) == {"code", "mathematical", "creative", "factual", "explanation", "general"}
    assert all(v == 5 for v in counts.values())


def test_default_dataset_labels_are_known_models():
    assert {s.expected_model for s in DEFAULT_DATASET} == EXPECTED_MODELS


def test_released_benchmark_matches_default_dataset():
    bench = load_jsonl(DATA / "benchmark.jsonl")
    assert len(bench) == 30
    assert [(b["prompt"], b["expected_model"]) for b in bench] == [
        (s.prompt, s.expected_model) for s in DEFAULT_DATASET
    ]


def test_no_exact_training_leakage():
    train = load_jsonl(DATA / "preferences.jsonl") + load_jsonl(DATA / "expanded_preferences.jsonl")
    train_prompts = {row["prompt"] for row in train}
    assert len(train) == 224
    assert not ({s.prompt for s in DEFAULT_DATASET} & train_prompts)


def test_split_sizes_and_labels():
    splits = json.loads((DATA / "splits.json").read_text())
    assert splits["seed"] == 42
    assert splits["n_train"] == 179
    assert splits["n_test"] == 45
    assert len(splits["train_index"]) == 179
    assert len(splits["test_index"]) == 45
    assert len(set(splits["train_index"]) & set(splits["test_index"])) == 0


def test_routing_log_matches_paper():
    log = load_jsonl(DATA / "routing_log.jsonl")
    assert len(log) == 30
    correct = sum(row["correct"] for row in log)
    assert correct == 24
    per_category = Counter(row["category"] for row in log if row["correct"])
    assert per_category == {
        "code": 5,
        "creative": 5,
        "factual": 5,
        "general": 5,
        "explanation": 4,
    }
