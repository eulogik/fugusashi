"""Plot DP-FedRouter results from results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "results.json"
OUT = HERE.parent.parent / "paper"


def main() -> None:
    payload = json.loads(RESULTS.read_text())
    r = payload["results"]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    # Horizontal references
    refs = {
        "Centralized centroid": r.get("centralized_centroid", {}).get("accuracy"),
        "Centralized linear": r.get("centralized_linear", {}).get("accuracy"),
        "FedAvg centroid (no DP)": r.get("federated_centroid", {}).get("accuracy"),
        "kNN (k=10)": r.get("knn_k10", {}).get("accuracy"),
    }
    for label, value in refs.items():
        if value is not None:
            ax.axhline(value, linestyle="--", linewidth=1.0, alpha=0.6, label=label)

    for prefix, label, color in [
        ("dp_centroid_sigma", "DP centroid statistics", "#2563eb"),
        ("dp_fedavg_sigma", "DP FedAvg (weights)", "#dc2626"),
    ]:
        pts = []
        for key, value in r.items():
            if key.startswith(prefix) and "epsilon" in value:
                pts.append((value["epsilon"], value["accuracy"]))
        pts.sort()
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o", color=color, label=label)

    ax.set_xscale("log")
    ax.set_xlabel("Privacy budget ε (δ = 1e-5)")
    ax.set_ylabel("Routing accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("DP-FedRouter on RouterBench (11 models, 10 non-IID clients)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_dp_fedrouter.pdf")
    fig.savefig(OUT / "fig_dp_fedrouter.png", dpi=200)
    print("wrote", OUT / "fig_dp_fedrouter.pdf")


if __name__ == "__main__":
    main()
