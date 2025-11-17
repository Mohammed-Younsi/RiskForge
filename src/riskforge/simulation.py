"""
Simulation utilities for RiskForge.

This module provides:
- Poisson process trajectory simulation.
- Branching process simulation.
- MDP-based project trajectory simulation.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .data_loading import RiskTypeStats
from .models_poisson import PoissonRiskParams
from .models_branching import BranchingModel
from .models_mdp import MDPConfig, ExposureLevel


@dataclass
class TrajectoryResult:
    times: np.ndarray
    cumulative_cost: np.ndarray
    risk_counts: Dict[str, np.ndarray]


def simulate_poisson_trajectory(
    stats: Dict[str, RiskTypeStats],
    params: Dict[str, PoissonRiskParams],
    horizon: int = 20,
    rng: np.random.Generator | None = None,
) -> TrajectoryResult:
    """
    Simulate a multi-risk Poisson process over a discrete horizon.
    """
    if rng is None:
        rng = np.random.default_rng()

    risk_names = list(stats.keys())
    times = np.arange(horizon + 1)
    cumulative_cost = np.zeros(horizon + 1)
    risk_counts = {r: np.zeros(horizon + 1, dtype=int) for r in risk_names}

    for t in range(horizon):
        # cost accrued during this period only
        period_cost = 0.0

        for r in risk_names:
            lam = params[r].intensity
            n_events = rng.poisson(lam)

            # Sample cost impacts by bootstrap from the empirical cost series
            cost_series = stats[r].cost_series
            if len(cost_series) > 0 and n_events > 0:
                idx = rng.integers(0, len(cost_series), size=n_events)
                costs = cost_series.iloc[idx].to_numpy()
                period_cost += float(costs.sum())
            else:
                costs = np.zeros(0)

            # Update cumulative event counts for this risk
            risk_counts[r][t + 1] = risk_counts[r][t] + n_events

        # After processing all risks, update cumulative cost once
        cumulative_cost[t + 1] = cumulative_cost[t] + period_cost


    return TrajectoryResult(times=times, cumulative_cost=cumulative_cost, risk_counts=risk_counts)


def simulate_branching_once(
    model: BranchingModel,
    stats: Dict[str, RiskTypeStats],
    initial_counts: Dict[str, int] | None = None,
    max_generations: int = 10,
    rng: np.random.Generator | None = None,
) -> Tuple[Dict[str, int], float]:
    """
    Simulate a single multi-type branching process realization.
    Returns:
      - total events per risk type
      - total cost
    """
    if rng is None:
        rng = np.random.default_rng()

    risk_types = model.risk_types
    index = {r: i for i, r in enumerate(risk_types)}
    B = model.branching_matrix

    # Initialize with 1 root event for each type unless specified
    counts_current = np.zeros(len(risk_types), dtype=int)
    if initial_counts is None:
        counts_current[:] = 0
        counts_current[0] = 1  # start with a single event of the first type
    else:
        for r, c in initial_counts.items():
            counts_current[index[r]] = c

    total_counts = counts_current.copy()
    total_cost = 0.0

    for _ in range(max_generations):
        counts_next = np.zeros(len(risk_types), dtype=int)
        # cost for current generation
        for r, i in index.items():
            n = counts_current[i]
            if n == 0:
                continue

            # Offspring
            for j, r_child in enumerate(risk_types):
                lam_ij = B[i, j]
                if lam_ij <= 0:
                    continue
                offspring = rng.poisson(lam_ij, size=n)
                counts_next[j] += int(offspring.sum())

            # Cost from current generation for risk r
            cost_series = stats[r].cost_series
            if len(cost_series) > 0:
                idx = rng.integers(0, len(cost_series), size=n)
                costs = cost_series.iloc[idx].to_numpy()
                total_cost += float(costs.sum())

        if counts_next.sum() == 0:
            break

        total_counts += counts_next
        counts_current = counts_next

    # Build output dictionary
    total_counts_dict = {r: int(total_counts[index[r]]) for r in risk_types}
    return total_counts_dict, total_cost


def simulate_mdp_trajectory(
    stats: Dict[str, RiskTypeStats],
    config: MDPConfig,
    policy,
    rng: np.random.Generator | None = None,
) -> Tuple[float, List[ExposureLevel]]:
    """
    Simulate a project trajectory under a given policy.

    'policy' is a function: policy(phase_index, exposure_level) -> action (int).
    Returns:
      - total cost over all phases
      - list of exposure levels visited
    """
    if rng is None:
        rng = np.random.default_rng()

    exposure_levels = config.exposure_levels
    risk_names = list(stats.keys())
    exposure: ExposureLevel = "Medium"
    exposures_visited: List[ExposureLevel] = [exposure]
    total_cost = 0.0

    for phase in range(config.num_phases):
        action = policy(phase, exposure)

        # Mitigation cost
        total_cost += config.mitigation_cost[action]

        # Determine next exposure level
        transitions = config.exposure_transition[(exposure, action)]
        levels, probs = zip(*transitions)
        exposure = rng.choice(levels, p=probs)
        exposures_visited.append(exposure)

        # Risk costs in this phase
        scaling = config.exposure_scaling[exposure]
        for r in risk_names:
            base_p = stats[r].mean_probability
            effective_p = min(base_p * scaling, 0.99)
            n_events = rng.binomial(1, effective_p)  # at most one event per phase per type

            if n_events > 0:
                cost_series = stats[r].cost_series
                if len(cost_series) > 0:
                    idx = rng.integers(0, len(cost_series), size=n_events)
                    costs = cost_series.iloc[idx].to_numpy()
                    total_cost += float(costs.sum())

    return total_cost, exposures_visited
