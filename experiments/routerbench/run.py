"""DP-FedRouter experiments on RouterBench.

Compares:
  * non-learned baselines (random, majority, cost-only, best-single)
  * kNN on frozen embeddings
  * centralized linear router
  * local-only linear routers (mean over clients)
  * FedAvg of linear router weights
  * DP-FedAvg of linear router weights (client-level DP)
  * centroid routers: centralized, local-only, FedAvg, DP-FedAvg
    (DP on class-mean sufficient statistics)

The centroid variant is the main proposal: client-level DP on low-dimensional
sufficient statistics preserves utility far better than weight-space DP.

Usage:
    python experiments/routerbench/run.py --cache experiments/routerbench/cache/routerbench.npz
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parent / "cache" / "routerbench.npz"
OUT = Path(__file__).resolve().parent / "results"
SENSITIVITY = 1.0
DELTA = 1e-5


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(path: Path):
    d = np.load(path, allow_pickle=True)
    return {
        "X": d["embeddings"].astype(np.float32),
        "scores": d["scores"].astype(np.float32),
        "costs": d["costs"].astype(np.float32),
        "labels": d["labels"].astype(np.int64),
        "eval_names": d["eval_names"],
        "models": [str(x) for x in d["models"]],
    }


def split_by_task(eval_names: np.ndarray, seed: int = 42, test_frac: float = 0.3):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for task in np.unique(eval_names):
        idx = np.where(eval_names == task)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_frac))) if len(idx) >= 4 else 0
        test.extend(idx[:n_test].tolist())
        train.extend(idx[n_test:].tolist())
    return np.array(train), np.array(test)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def evaluate(pred: np.ndarray, data: dict, idx: np.ndarray) -> dict:
    scores = data["scores"][idx]
    costs = data["costs"][idx]
    labels = data["labels"][idx]
    n = len(idx)
    rows = np.arange(n)
    quality = float(scores[rows, pred].mean())
    cost = float(costs[rows, pred].mean())
    oracle_quality = float(scores.max(axis=1).mean())
    cheapest_cost = float(costs.min(axis=1).mean())
    return {
        "n": int(n),
        "accuracy": float((pred == labels).mean()),
        "quality": quality,
        "cost": cost,
        "quality_ratio": quality / oracle_quality if oracle_quality else 0.0,
        "cost_ratio": cost / cheapest_cost if cheapest_cost else 0.0,
        "oracle_quality": oracle_quality,
        "cheapest_cost": cheapest_cost,
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def baseline_predictions(data: dict, train: np.ndarray, test: np.ndarray) -> dict:
    n_classes = len(data["models"])
    rng = np.random.default_rng(0)
    out = {}
    out["random"] = rng.integers(0, n_classes, size=len(test))
    counts = np.bincount(data["labels"][train], minlength=n_classes)
    out["majority"] = np.full(len(test), int(counts.argmax()))
    out["cost_only"] = data["costs"][test].argmin(axis=1)
    mean_score = data["scores"][train].mean(axis=0)
    out["best_single"] = np.full(len(test), int(mean_score.argmax()))
    return out


def knn_predictions(data: dict, train: np.ndarray, test: np.ndarray, k: int = 10) -> np.ndarray:
    from sklearn.neighbors import KNeighborsClassifier

    clf = KNeighborsClassifier(n_neighbors=k, metric="cosine")
    clf.fit(data["X"][train], data["labels"][train])
    return clf.predict(data["X"][test])


# ---------------------------------------------------------------------------
# Torch linear router
# ---------------------------------------------------------------------------

def torch_linear(dim: int, n_classes: int, seed: int = 0):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    return nn.Linear(dim, n_classes)


def train_local(model, X, y, epochs: int, lr: float = 1e-2, batch_size: int = 512, seed: int = 0):
    """Train a copy of model on (X, y); return the copy."""
    import copy
    import torch
    import torch.nn as nn

    local = copy.deepcopy(model)
    local.train()
    opt = torch.optim.Adam(local.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    n = len(X)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            loss = loss_fn(local(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    return local


def get_weights(model) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters()])


def set_weights(model, flat: np.ndarray) -> None:
    import torch

    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(flat[offset:offset + n].reshape(p.shape)))
            offset += n


def predict_linear(model, X: np.ndarray) -> np.ndarray:
    import torch

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X)).numpy()
    return logits.argmax(axis=1)


def rdp_epsilon(sigma: float, rounds: int, delta: float = DELTA) -> float:
    """RDP accountant for the Gaussian mechanism, full participation."""
    if sigma <= 0:
        return float("inf")
    best = float("inf")
    for alpha in np.linspace(1.05, 128.0, 2000):
        rdp = rounds * alpha / (2.0 * sigma * sigma)
        eps = rdp + math.log(1.0 / delta) / (alpha - 1.0)
        best = min(best, eps)
    return float(best)


# ---------------------------------------------------------------------------
# Federated training
# ---------------------------------------------------------------------------

def partition_clients(eval_names: np.ndarray, n_clients: int, seed: int = 42) -> list[np.ndarray]:
    """Deterministic task-based non-IID partition."""
    rng = np.random.default_rng(seed)
    tasks = np.unique(eval_names)
    rng.shuffle(tasks)
    buckets = [[] for _ in range(n_clients)]
    for i, task in enumerate(tasks):
        buckets[i % n_clients].append(task)
    clients = []
    for bucket in buckets:
        idx = np.where(np.isin(eval_names, bucket))[0]
        clients.append(idx)
    return clients


def fedavg_linear(data, train, test, clients, rounds, local_epochs, sigma, seed=42):

    dim = data["X"].shape[1]
    n_classes = len(data["models"])
    global_model = torch_linear(dim, n_classes, seed)
    N = len(clients)
    rng = np.random.default_rng(seed)

    for _ in range(rounds):
        deltas = []
        for client_idx in clients:
            if len(client_idx) == 0:
                continue
            local = train_local(
                global_model,
                data["X"][client_idx],
                data["labels"][client_idx],
                epochs=local_epochs,
                seed=seed,
            )
            delta = get_weights(local) - get_weights(global_model)
            norm = np.linalg.norm(delta)
            if norm > SENSITIVITY:
                delta = delta * (SENSITIVITY / (norm + 1e-12))
            if sigma > 0:
                # Uniform client weights -> sensitivity S/N.
                delta = delta + rng.normal(0, sigma * SENSITIVITY / N, size=delta.shape)
            deltas.append(delta)
        if not deltas:
            break
        set_weights(global_model, get_weights(global_model) + np.mean(deltas, axis=0))

    pred = predict_linear(global_model, data["X"][test])
    return pred


def local_only_linear(data, clients, test, epochs=10, seed=42):

    dim = data["X"].shape[1]
    n_classes = len(data["models"])
    preds = []
    for client_idx in clients:
        if len(client_idx) == 0:
            continue
        model = torch_linear(dim, n_classes, seed)
        model = train_local(
            model,
            data["X"][client_idx],
            data["labels"][client_idx],
            epochs=epochs,
            seed=seed,
        )
        preds.append(predict_linear(model, data["X"][test]))
    return np.mean(np.stack(preds), axis=0).round().astype(int) if preds else np.zeros(len(test), dtype=int)


def local_only_linear_metrics(data, clients, test, epochs=10, seed=42):
    """Mean metrics of independently trained client routers on the global test set."""
    dim = data["X"].shape[1]
    n_classes = len(data["models"])
    metrics = []
    for client_idx in clients:
        if len(client_idx) == 0:
            continue
        model = torch_linear(dim, n_classes, seed)
        model = train_local(
            model,
            data["X"][client_idx],
            data["labels"][client_idx],
            epochs=epochs,
            seed=seed,
        )
        metrics.append(evaluate(predict_linear(model, data["X"][test]), data, test))
    keys = ["accuracy", "quality", "cost", "quality_ratio", "cost_ratio"]
    return {k: float(np.mean([m[k] for m in metrics])) for k in keys} | {"n": int(len(test))}


# ---------------------------------------------------------------------------
# Centroid routers
# ---------------------------------------------------------------------------

def class_means(X, y, n_classes):
    means = np.zeros((n_classes, X.shape[1]), dtype=np.float32)
    counts = np.zeros(n_classes, dtype=np.int64)
    for c in range(n_classes):
        mask = y == c
        counts[c] = mask.sum()
        if counts[c]:
            means[c] = X[mask].mean(axis=0)
            means[c] /= np.linalg.norm(means[c]) + 1e-12
    return means, counts


def centroid_predict(means, X, available_classes):
    # cosine similarity; mask missing classes
    sims = X @ means.T
    mask = np.ones(means.shape[0], dtype=bool)
    mask[list(available_classes)] = True
    for c in range(means.shape[0]):
        if c not in available_classes:
            sims[:, c] = -np.inf
    return sims.argmax(axis=1)


def federated_centroids(data, clients, test, sigma, n_classes, rng):
    """Client-level DP on class means.

    Each client contributes one unit-norm mean per class it observes. The
    server averages over contributing clients and adds N(0, (sigma/N_c)^2),
    where N_c is the number of contributing clients for that class. This is
    client-level DP with sensitivity S/N_c for uniform client weights.
    """
    sums = np.zeros((n_classes, data["X"].shape[1]), dtype=np.float64)
    counts = np.zeros(n_classes, dtype=np.int64)
    for client_idx in clients:
        if len(client_idx) == 0:
            continue
        local_means, local_counts = class_means(data["X"][client_idx], data["labels"][client_idx], n_classes)
        for c in range(n_classes):
            if local_counts[c] > 0:
                sums[c] += local_means[c]
                counts[c] += 1
    means = np.zeros_like(sums, dtype=np.float32)
    for c in range(n_classes):
        if counts[c] > 0:
            means[c] = sums[c] / counts[c]
            if sigma > 0:
                noise = rng.normal(0, sigma * SENSITIVITY / counts[c], size=means[c].shape)
                means[c] = means[c] + noise
            means[c] /= np.linalg.norm(means[c]) + 1e-12
    return centroid_predict(means, data["X"][test], set(np.where(counts > 0)[0].tolist()))


def centralized_centroids(data, train, test, n_classes):
    means, counts = class_means(data["X"][train], data["labels"][train], n_classes)
    return centroid_predict(means, data["X"][test], set(np.where(counts > 0)[0].tolist()))


def local_centroids(data, clients, test, n_classes, seed=42):
    preds = []
    for client_idx in clients:
        if len(client_idx) == 0:
            continue
        means, counts = class_means(data["X"][client_idx], data["labels"][client_idx], n_classes)
        preds.append(centroid_predict(means, data["X"][test], set(np.where(counts > 0)[0].tolist())))
    return np.mean(np.stack(preds), axis=0).round().astype(int) if preds else np.zeros(len(test), dtype=int)


def local_centroid_metrics(data, clients, test, n_classes):
    metrics = []
    for client_idx in clients:
        if len(client_idx) == 0:
            continue
        means, counts = class_means(data["X"][client_idx], data["labels"][client_idx], n_classes)
        pred = centroid_predict(means, data["X"][test], set(np.where(counts > 0)[0].tolist()))
        metrics.append(evaluate(pred, data, test))
    keys = ["accuracy", "quality", "cost", "quality_ratio", "cost_ratio"]
    return {k: float(np.mean([m[k] for m in metrics])) for k in keys} | {"n": int(len(test))}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--sigmas", default="0.5,1,2,4,8")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--skip-weight-dp", action="store_true")
    args = parser.parse_args()

    data = load_data(Path(args.cache))
    train, test = split_by_task(data["eval_names"])
    n_classes = len(data["models"])
    clients = partition_clients(data["eval_names"], args.clients)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"n={len(data['labels'])} train={len(train)} test={len(test)} clients={args.clients}")
    print("client sizes:", [len(c) for c in clients])

    results: dict[str, dict] = {}

    for name, pred in baseline_predictions(data, train, test).items():
        results[name] = evaluate(pred, data, test)
    results["knn_k10"] = evaluate(knn_predictions(data, train, test, 10), data, test)

    # Centralized linear

    model = torch_linear(data["X"].shape[1], n_classes, seed=42)
    model = train_local(model, data["X"][train], data["labels"][train], epochs=30, seed=42)
    results["centralized_linear"] = evaluate(predict_linear(model, data["X"][test]), data, test)

    # Local-only linear
    results["local_only_linear"] = evaluate(local_only_linear(data, clients, test), data, test)
    results["local_only_linear_mean"] = local_only_linear_metrics(data, clients, test)

    # Centroid routers
    results["centralized_centroid"] = evaluate(centralized_centroids(data, train, test, n_classes), data, test)
    results["local_only_centroid"] = evaluate(local_centroids(data, clients, test, n_classes), data, test)
    results["local_only_centroid_mean"] = local_centroid_metrics(data, clients, test, n_classes)

    rng = np.random.default_rng(42)
    results["federated_centroid"] = evaluate(
        federated_centroids(data, clients, test, sigma=0.0, n_classes=n_classes, rng=rng), data, test
    )
    for sigma in [float(s) for s in args.sigmas.split(",")]:
        rng = np.random.default_rng(123 + int(sigma * 100))
        pred = federated_centroids(data, clients, test, sigma=sigma, n_classes=n_classes, rng=rng)
        key = f"dp_centroid_sigma{sigma:g}"
        results[key] = evaluate(pred, data, test)
        results[key]["epsilon"] = rdp_epsilon(sigma, rounds=1)
        results[key]["mechanism"] = "centroid (one round)"

    # Federated linear (FedAvg)
    results["fedavg_linear"] = evaluate(
        fedavg_linear(data, train, test, clients, args.rounds, args.local_epochs, sigma=0.0), data, test
    )

    if not args.skip_weight_dp:
        for sigma in [float(s) for s in args.sigmas.split(",")]:
            pred = fedavg_linear(
                data, train, test, clients, args.rounds, args.local_epochs, sigma=sigma
            )
            key = f"dp_fedavg_sigma{sigma:g}"
            results[key] = evaluate(pred, data, test)
            results[key]["epsilon"] = rdp_epsilon(sigma, rounds=args.rounds)
            results[key]["mechanism"] = f"weights ({args.rounds} rounds)"

    # Persist
    (out_dir / "results.json").write_text(
        json.dumps(
            {
                "config": {
                    "clients": args.clients,
                    "rounds": args.rounds,
                    "local_epochs": args.local_epochs,
                    "sigmas": args.sigmas,
                    "n_train": int(len(train)),
                    "n_test": int(len(test)),
                    "n_total": int(len(data["labels"])),
                    "model_pool": data["models"],
                    "delta": DELTA,
                    "sensitivity": SENSITIVITY,
                },
                "results": results,
            },
            indent=2,
        )
    )

    print(f"\n{'method':28s} {'acc':>7s} {'quality':>8s} {'cost':>10s} {'q-ratio':>8s} {'eps':>6s}")
    for name, r in results.items():
        eps = r.get("epsilon")
        print(
            f"{name:28s} {r['accuracy']:7.3f} {r['quality']:8.3f} {r['cost']:10.6f} "
            f"{r['quality_ratio']:8.3f} {'' if eps is None else f'{eps:6.2f}'}"
        )
    print(f"\nwrote {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
