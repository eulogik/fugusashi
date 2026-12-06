"""RouterBench embedding cache.

Downloads nothing: expects routerbench_0shot.pkl from
https://huggingface.co/datasets/withmartian/routerbench and writes a cached
embedding matrix plus the filtered label/score/cost arrays.

Usage:
    python experiments/routerbench/prepare.py --pkl /path/to/routerbench_0shot.pkl
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

MODELS = [
    "WizardLM/WizardLM-13B-V1.2",
    "claude-instant-v1",
    "claude-v1",
    "claude-v2",
    "gpt-3.5-turbo-1106",
    "gpt-4-1106-preview",
    "meta/code-llama-instruct-34b-chat",
    "meta/llama-2-70b-chat",
    "mistralai/mistral-7b-chat",
    "mistralai/mixtral-8x7b-chat",
    "zero-one-ai/Yi-34B-Chat",
]
CACHE = Path(__file__).resolve().parent / "cache"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", required=True, help="Path to routerbench_0shot.pkl")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)

    with open(args.pkl, "rb") as f:
        df = pickle.load(f)
    df = df[df["oracle_model_to_route_to"].isin(MODELS)].reset_index(drop=True)

    prompts = df["prompt"].tolist()
    eval_names = df["eval_name"].tolist()
    scores = df[MODELS].to_numpy(dtype=np.float32)
    costs = df[[f"{m}|total_cost" for m in MODELS]].to_numpy(dtype=np.float32)
    labels = np.array([MODELS.index(m) for m in df["oracle_model_to_route_to"]], dtype=np.int64)

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer("all-MiniLM-L6-v2", device=args.device)
    embeddings = encoder.encode(
        prompts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    np.savez_compressed(
        CACHE / "routerbench.npz",
        embeddings=embeddings,
        scores=scores,
        costs=costs,
        labels=labels,
        eval_names=np.array(eval_names),
        prompts=np.array(prompts, dtype=object),
        models=np.array(MODELS),
    )
    print(f"wrote {CACHE / 'routerbench.npz'} | n={len(prompts)} | dim={embeddings.shape[1]}")


if __name__ == "__main__":
    main()
