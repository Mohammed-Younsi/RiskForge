"""
MDP demo for RiskForge.

This script:
- Loads the synthetic risk register.
- Builds a default MDP configuration.
- Compares two mitigation policies:
    * always_medium_policy
    * always_high_policy
- Runs Monte Carlo simulations for each policy.
- Prints average total cost and saves a simple comparison plot.
"""

import os
from typing import Callable, Tuple, List

import matplotlib.pyplot as plt
import numpy as np

from riskforge.data_loading import load_and_summarize
from riskforge.models_mdp import default_mdp_config
from riskforge.simulation import simulate_mdp_trajectory
from riskforge.utils import always_medium_policy, always_high_policy


PolicyFunc = Callable[[int, str], int]


def evaluate_policy(
    name: str,
    policy: PolicyFunc,
    n_sims: int = 500,
) -> Tuple[np.ndarray, List[List[str]]]:
    """
    Run multiple MDP simulations under a given policy.
    Returns:
      - array of total costs
      - list of exposure trajectories (for potential further analysis)
    """
    stats = load_and_summarize()
    config = default_mdp_config(num_phases=10)

    rng = np.random.default_rng()
    costs = []
    exposures = []

    for _ in range(n_sims):
        cost, exposure_traj = simulate_mdp_trajectory(
            stats=stats,
            config=config,
            policy=policy,
            rng=rng,
        )
        costs.append(cost)
        exposures.append(exposure_traj)

    costs = np.array(costs)
    print(f"\nPolicy: {name}")
    print(f"  Mean total cost: {costs.mean():.3f}")
    print(f"  Std  total cost: {costs.std(ddof=1):.3f}")
    print(f"  Min / Max cost : {costs.min():.3f} / {costs.max():.3f}")

    return costs, exposures


def main() -> None:
    print("Evaluating MDP policies on RiskForge project...")

    medium_costs, _ = evaluate_policy("Always medium mitigation", always_medium_policy, n_sims=500)
    high_costs, _ = evaluate_policy("Always high mitigation", always_high_policy, n_sims=500)

    # Plot comparison of cost distributions
    fig, ax = plt.subplots(figsize=(7, 4))

    data = [medium_costs, high_costs]
    labels = ["Always medium", "Always high"]

    ax.boxplot(data, labels=labels)
    ax.set_ylabel("Total project cost (% of budget)")
    ax.set_title("RiskForge MDP Policy Comparison")

    plt.tight_layout()
    output_path = os.path.join("examples", "mdp_policy_comparison.png")
    plt.savefig(output_path, dpi=150)
    print(f"\nPolicy comparison plot saved to: {output_path}")

    # Uncomment to view interactively
    # plt.show()


if __name__ == "__main__":
    main()
