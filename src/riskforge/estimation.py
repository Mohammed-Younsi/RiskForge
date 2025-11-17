"""
Parameter estimation utilities for RiskForge.

This module will contain functions to:
- Re-estimate Poisson intensities from simulated event sequences.
- Estimate branching matrix entries from simulated cascades.
- Tune MDP parameters to match target statistics (optional).
"""

from typing import Dict, List

import numpy as np


def estimate_poisson_intensity(counts: np.ndarray, horizon: int) -> float:
    """
    Given total event count and horizon length, estimate Poisson intensity per period.
    """
    total_events = counts[-1]  # assumes counts is cumulative
    return total_events / horizon if horizon > 0 else 0.0


def estimate_branching_means(
    offspring_samples: List[np.ndarray],
) -> np.ndarray:
    """
    Placeholder for estimating branching matrix from offspring samples.
    For now, this returns the empirical mean offspring per parent type.

    offspring_samples: list of arrays, one per parent type.
    """
    means = np.array([sample.mean() if len(sample) > 0 else 0.0 for sample in offspring_samples])
    return means
