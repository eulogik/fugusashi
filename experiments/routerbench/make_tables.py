"""Generate LaTeX tables for the DP-FedRouter paper from results.json."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "results.json"
OUT = HERE.parent.parent / "paper" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = {
    "random": "Random",
    "majority": "Majority class",
    "cost_only": "Cost-only",
    "best_single": "Best single model",
    "knn_k10": "kNN ($k{=}10$)",
    "centralized_linear": "Centralized linear",
    "local_only_linear": "Local-only (vote)",
    "local_only_linear_mean": "Local-only (mean)",
    "centralized_centroid": "Centralized centroid",
    "local_only_centroid": "Local-only centroid",
    "local_only_centroid_mean": "Local-only centroid (mean)",
    "federated_centroid": "Fed. centroid (no DP)",
    "fedavg_linear": "FedAvg linear (no DP)",
}


def fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def main() -> None:
    payload = json.loads(RESULTS.read_text())
    r = payload["results"]

    rows = []
    for key, label in LABELS.items():
        if key not in r:
            continue
        v = r[key]
        rows.append(
            f"{label} & {fmt_pct(v['accuracy'])} & {v['quality']:.3f} & "
            f"{v['quality_ratio']:.3f} & {v['cost']:.6f} & {v['cost_ratio']:.2f}$\\times$ \\\\"
        )
    main_table = (
        "\\begin{tabular}{lccccc}\n\\toprule\n"
        "Method & Acc. & Quality & Q-ratio & Cost & Cost ratio \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (OUT / "dp_main_table.tex").write_text(main_table)

    dp_rows = []
    for key, v in r.items():
        if "epsilon" not in v:
            continue
        if key.startswith("dp_centroid_sigma"):
            label = "DP centroid, $\\sigma{=}" + key.split("sigma")[-1] + "$"
        else:
            label = "DP FedAvg, $\\sigma{=}" + key.split("sigma")[-1] + "$"
        mech = v.get("mechanism", "")
        dp_rows.append(
            f"{label} & {v['epsilon']:.2f} & {fmt_pct(v['accuracy'])} & "
            f"{v['quality']:.3f} & {v['cost_ratio']:.2f}$\\times$ & {mech} \\\\"
        )
    dp_table = (
        "\\begin{tabular}{lccccc}\n\\toprule\n"
        "Mechanism & $\\epsilon$ & Acc. & Quality & Cost ratio & Rounds \\\\\n\\midrule\n"
        + "\n".join(dp_rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (OUT / "dp_privacy_table.tex").write_text(dp_table)

    print("wrote", OUT / "dp_main_table.tex")
    print("wrote", OUT / "dp_privacy_table.tex")


if __name__ == "__main__":
    main()
