"""
Branching-process parameter estimation demo for RiskForge.

This script:
- Loads the synthetic risk register.
- Builds a simple branching model with matrix B.
- For a selected parent type, generates many offspring samples
  for each child type using the Poisson(B_ij) assumption.
- Uses estimate_branching_means() to recover the mean offspring counts.
- Prints a comparison between the true B row and estimated means.
"""

import numpy as np

from riskforge.data_loading import load_and_summarize
from riskforge.models_branching import build_simple_branching_model
from riskforge.estimation import estimate_branching_means


def main() -> None:
    print("Running branching-process parameter estimation demo...")

    # 1) Load data and build a branching model
    stats = load_and_summarize()
    model = build_simple_branching_model(stats, scale=0.05)
    risk_types = model.risk_types
    B = model.branching_matrix

    print(f"Branching model has {len(risk_types)} risk types.")

    # 2) Choose a parent type index (0 = first risk type)
    parent_index = 0
    parent_name = risk_types[parent_index]
    true_row = B[parent_index, :]

    print(f"\nEstimating offspring means for parent type: {parent_name}")
    print("True B row (expected offspring counts per child type):")
    for child_name, b_ij in zip(risk_types, true_row):
        print(f"  {parent_name} -> {child_name}: {b_ij:.4f}")

    # 3) Generate samples of offspring counts
    # We'll draw many offspring counts for each child type j:
    n_samples_per_child = 5000
    rng = np.random.default_rng()

    offspring_samples = []
    for j, b_ij in enumerate(true_row):
        if b_ij <= 0:
            samples = np.zeros(n_samples_per_child)
        else:
            samples = rng.poisson(b_ij, size=n_samples_per_child)
        offspring_samples.append(samples)

    # 4) Estimate means using the estimation helper
    est_means = estimate_branching_means(offspring_samples)

    print("\nEstimated mean offspring counts per child type:")
    print(f"{'Child type':40s}  {'b_ij_true':>10s}  {'b_ij_hat':>10s}  {'rel_error':>10s}")
    print("-" * 80)

    for child_name, b_ij_true, b_ij_hat in zip(risk_types, true_row, est_means):
        if b_ij_true > 0:
            rel_err = (b_ij_hat - b_ij_true) / b_ij_true
        else:
            rel_err = 0.0
        print(
            f"{child_name[:40]:40s}  "
            f"{b_ij_true:10.4f}  "
            f"{b_ij_hat:10.4f}  "
            f"{rel_err:10.3f}"
        )


if __name__ == "__main__":
    main()
