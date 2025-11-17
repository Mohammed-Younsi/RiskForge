"""
Branching-process demo for RiskForge.

This script:
- Loads the synthetic risk register.
- Computes per-risk-type statistics.
- Builds a simple branching model from baseline probabilities.
- Runs many simulated cascades.
- Prints average total events and costs.
- Saves a histogram of total cascade cost.
"""

import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from riskforge.data_loading import load_and_summarize
from riskforge.models_branching import build_simple_branching_model
from riskforge.simulation import simulate_branching_once


def main() -> None:
    # 1) Load data and summarize
    print("Loading risk register and computing stats...")
    stats = load_and_summarize()
    risk_names = list(stats.keys())
    print(f"Found {len(risk_names)} risk types.")

    # 2) Build a simple branching model
    print("\nBuilding branching model (scale = 0.05)...")
    model = build_simple_branching_model(stats, scale=0.05)
    print("Risk types in branching model:")
    for r in model.risk_types:
        print(f"  - {r}")

    # 3) Run multiple cascade simulations
    n_sims = 200
    print(f"\nRunning {n_sims} branching-process simulations...")
    rng = np.random.default_rng()

    cost_samples = []
    total_counts_accum = defaultdict(float)

    for _ in range(n_sims):
        counts, total_cost = simulate_branching_once(
            model=model,
            stats=stats,
            initial_counts=None,   # default: one event of first type
            max_generations=10,
            rng=rng,
        )
        cost_samples.append(total_cost)
        for r, c in counts.items():
            total_counts_accum[r] += c

    cost_samples = np.array(cost_samples)

    # 4) Print summary statistics
    print("\nAverage total events per risk type across simulations:")
    for r in model.risk_types:
        avg_events = total_counts_accum[r] / n_sims
        print(f"  - {r}: {avg_events:.2f} events")

    print(f"\nAverage total cascade cost: {cost_samples.mean():.3f}")
    print(f"Std dev of cascade cost:   {cost_samples.std(ddof=1):.3f}")
    print(f"Min / Max cascade cost:    {cost_samples.min():.3f} / {cost_samples.max():.3f}")

    # 5) Plot histogram of total cascade cost
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(cost_samples, bins=20)
    ax.set_xlabel("Total cascade cost (% of budget)")
    ax.set_ylabel("Frequency")
    ax.set_title("RiskForge Branching-Process Demo")

    plt.tight_layout()
    output_path = os.path.join("examples", "branching_demo_cost_hist.png")
    plt.savefig(output_path, dpi=150)
    print(f"\nHistogram saved to: {output_path}")

    # Uncomment to show interactively (if GUI is available)
    # plt.show()


if __name__ == "__main__":
    main()
