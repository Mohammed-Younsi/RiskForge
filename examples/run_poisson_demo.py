"""
Quick Poisson-model demo for RiskForge.

This script:
- Loads the synthetic risk register.
- Computes per-risk-type statistics.
- Builds Poisson intensities from mean probabilities.
- Simulates one trajectory and prints basic info.
- Plots cumulative cost over time and event counts
  for a few selected risk types.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from riskforge.data_loading import load_and_summarize
from riskforge.models_poisson import build_poisson_params
from riskforge.simulation import simulate_poisson_trajectory


def main() -> None:
    # 1) Load data and summarize
    print("Loading risk register and computing stats...")
    stats = load_and_summarize()
    risk_names = list(stats.keys())
    print(f"Found {len(risk_names)} risk types:")
    for r in risk_names:
        s = stats[r]
        print(f"  - {r}: mean p={s.mean_probability:.3f}, mean cost={s.cost_mean:.3f}")

    # 2) Build Poisson parameters
    print("\nBuilding Poisson parameters from mean probabilities...")
    params = build_poisson_params(stats)

    # 3) Simulate one trajectory
    horizon = 20
    print(f"\nSimulating one Poisson trajectory over {horizon} periods...")
    result = simulate_poisson_trajectory(
        stats=stats,
        params=params,
        horizon=horizon,
    )

    # 4) Print a small summary
    total_cost = result.cumulative_cost[-1]
    print(f"\nTotal cumulative cost over horizon: {total_cost:.3f} (fraction of project budget)")

    print("\nFinal event counts per risk type:")
    for r in risk_names:
        print(f"  - {r}: {int(result.risk_counts[r][-1])} events")

    # 5) Plot cumulative cost and counts for a few risks
    times = result.times

    # pick up to 3 risk types to keep plot readable
    n_plot = min(3, len(risk_names))
    selected_risks = risk_names[:n_plot]

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # Cumulative cost plot
    axes[0].plot(times, result.cumulative_cost)
    axes[0].set_ylabel("Cumulative cost (% of budget)")
    axes[0].set_title("RiskForge Poisson Simulation Demo")

    # Risk counts plot
    for r in selected_risks:
        axes[1].plot(times, result.risk_counts[r], label=r)

    axes[1].set_xlabel("Time (periods)")
    axes[1].set_ylabel("Cumulative event count")
    axes[1].legend(fontsize=8)

    plt.tight_layout()

    # If running in an environment without GUI, you can save instead of show
    output_path = os.path.join("examples", "poisson_demo.png")
    plt.savefig(output_path, dpi=150)
    print(f"\nPlot saved to: {output_path}")

    # Uncomment this if you're running locally with a GUI and want to see the window:
    # plt.show()


if __name__ == "__main__":
    main()
