"""
Poisson parameter estimation demo for RiskForge.

This script:
- Loads the synthetic risk register.
- Builds Poisson intensities from mean probabilities.
- Simulates multiple Poisson trajectories.
- Re-estimates lambda for each risk type from the simulated counts.
- Prints a table comparing true vs estimated lambdas.
"""

import numpy as np

from riskforge.data_loading import load_and_summarize
from riskforge.models_poisson import build_poisson_params
from riskforge.simulation import simulate_poisson_trajectory
from riskforge.estimation import estimate_poisson_intensity


def main() -> None:
    print("Running Poisson parameter estimation demo...")

    # 1) Load data and build parameters
    stats = load_and_summarize()
    params = build_poisson_params(stats)

    risk_names = list(stats.keys())
    horizon = 20
    n_sims = 300

    # Store lambda estimates per risk across simulations
    lambda_estimates = {r: [] for r in risk_names}

    rng = np.random.default_rng()

    # 2) Simulate many trajectories and estimate lambda from each
    for sim in range(n_sims):
        result = simulate_poisson_trajectory(
            stats=stats,
            params=params,
            horizon=horizon,
            rng=rng,
        )
        for r in risk_names:
            counts = result.risk_counts[r]
            lam_hat = estimate_poisson_intensity(counts, horizon)
            lambda_estimates[r].append(lam_hat)

    # 3) Print summary table
    print(f"\nEstimated Poisson intensities based on {n_sims} simulations:")
    print(f"{'Risk type':50s}  {'lambda_true':>12s}  {'lambda_hat_mean':>16s}  {'std_hat':>10s}  {'rel_error':>10s}")
    print("-" * 110)

    for r in risk_names:
        lam_true = params[r].intensity
        samples = np.array(lambda_estimates[r])
        lam_hat_mean = samples.mean()
        lam_hat_std = samples.std(ddof=1)
        rel_error = (lam_hat_mean - lam_true) / lam_true if lam_true > 0 else 0.0

        print(
            f"{r[:50]:50s}  "
            f"{lam_true:12.4f}  "
            f"{lam_hat_mean:16.4f}  "
            f"{lam_hat_std:10.4f}  "
            f"{rel_error:10.3f}"
        )


if __name__ == "__main__":
    main()
