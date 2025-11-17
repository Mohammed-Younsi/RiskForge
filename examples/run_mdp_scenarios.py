"""
MDP scenarios demo for RiskForge.

This script compares two "stories":

1. Baseline config:
   - High mitigation is more expensive overall.
2. Aggressive-high config:
   - High mitigation is cheaper and more effective,
     so it can beat medium mitigation in total cost.

For each scenario, we:
- Evaluate "always medium" and "always high" policies.
- Print mean total cost.
- Save a bar chart summarizing the four cases.
"""

from typing import Callable, Tuple, List

import os

import matplotlib.pyplot as plt
import numpy as np

from riskforge.data_loading import load_and_summarize
from riskforge.models_mdp import MDPConfig, default_mdp_config
from riskforge.simulation import simulate_mdp_trajectory
from riskforge.utils import always_medium_policy, always_high_policy


PolicyFunc = Callable[[int, str], int]


def evaluate_policy_on_config(
    config_name: str,
    config: MDPConfig,
    policy_name: str,
    policy: PolicyFunc,
    n_sims: int = 400,
) -> np.ndarray:
    """
    Run multiple simulations of the MDP under a given policy + config.
    Returns:
      - array of total costs
    """
    stats = load_and_summarize()
    rng = np.random.default_rng()
    costs = []

    for _ in range(n_sims):
        total_cost, _ = simulate_mdp_trajectory(
            stats=stats,
            config=config,
            policy=policy,
            rng=rng,
        )
        costs.append(total_cost)

    costs = np.array(costs)
    print(f"\nScenario: {config_name} | Policy: {policy_name}")
    print(f"  Mean total cost: {costs.mean():.3f}")
    print(f"  Std  total cost: {costs.std(ddof=1):.3f}")
    print(f"  Min / Max cost : {costs.min():.3f} / {costs.max():.3f}")
    return costs


def build_aggressive_high_config(num_phases: int = 10) -> MDPConfig:
    """
    Build a modified MDPConfig where high mitigation is both:
    - slightly cheaper than in the baseline, and
    - much more effective at pushing exposure to 'Low'.
    """
    cfg = default_mdp_config(num_phases=num_phases)

    # Make high mitigation relatively cheaper (but still more than medium)
    cfg.mitigation_cost = {
        0: 0.0,   # low
        1: 0.6,   # medium
        2: 0.8,   # high (cheaper than baseline's 1.0)
    }

    # Make action 2 (high mitigation) strongly favor 'Low' exposure
    for e in cfg.exposure_levels:
        cfg.exposure_transition[(e, 2)] = [
            ("High", 0.05),
            ("Medium", 0.25),
            ("Low", 0.70),
        ]

    return cfg


def main() -> None:
    print("Comparing MDP stories for RiskForge...")

    # Scenario A: Baseline config (original story)
    base_cfg = default_mdp_config(num_phases=10)

    base_med_costs = evaluate_policy_on_config(
        "Baseline",
        base_cfg,
        "Always medium",
        always_medium_policy,
        n_sims=400,
    )
    base_high_costs = evaluate_policy_on_config(
        "Baseline",
        base_cfg,
        "Always high",
        always_high_policy,
        n_sims=400,
    )

    # Scenario B: Aggressive high-mitigation config (alternative story)
    aggr_cfg = build_aggressive_high_config(num_phases=10)

    aggr_med_costs = evaluate_policy_on_config(
        "Aggressive-high",
        aggr_cfg,
        "Always medium",
        always_medium_policy,
        n_sims=400,
    )
    aggr_high_costs = evaluate_policy_on_config(
        "Aggressive-high",
        aggr_cfg,
        "Always high",
        always_high_policy,
        n_sims=400,
    )

    # Prepare means for plotting
    labels = [
        "Baseline\nmedium",
        "Baseline\nhigh",
        "Aggressive\nmedium",
        "Aggressive\nhigh",
    ]
    means = np.array([
        base_med_costs.mean(),
        base_high_costs.mean(),
        aggr_med_costs.mean(),
        aggr_high_costs.mean(),
    ])

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x, means)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Total project cost (% of budget)")
    ax.set_title("RiskForge MDP Stories: Baseline vs Aggressive High-Mitigation")

    # Add numeric labels on top of bars
    for xi, m in zip(x, means):
        ax.text(xi, m + 0.1, f"{m:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    output_path = os.path.join("examples", "mdp_scenario_comparison.png")
    plt.savefig(output_path, dpi=150)
    print(f"\nScenario comparison plot saved to: {output_path}")

    # Uncomment if you want an interactive window
    # plt.show()


if __name__ == "__main__":
    main()
