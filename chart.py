"""Draw the balancing comparison from the saved results.

Usage: python chart.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).parent / "results"
PANELS = {"credit": "Credit cards (real)", "online": "Online payments (simulated)"}


def main():
    plt.rcParams.update({"font.size": 11, "text.color": "#191919"})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharex=True, sharey=True)
    for ax, (name, title) in zip(axes, PANELS.items()):
        saved = json.loads((RESULTS / f"{name}_imbalance.json").read_text())
        methods = list(saved)
        scores = [saved[method]["at_0.5"]["pr_auc"] for method in methods]
        bars = ax.barh(methods, scores, height=0.55, color="#257de0")
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("PR AUC (higher is better)", color="#666666")
        ax.set_xlim(0, 1)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#cccccc")
        ax.tick_params(length=0)
        ax.set_xticks([])
    axes[0].invert_yaxis()  # shared, so both panels start with undersampling
    fig.tight_layout(w_pad=3)
    fig.savefig(RESULTS / "balancing.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
