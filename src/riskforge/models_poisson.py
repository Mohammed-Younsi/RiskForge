"""
Poisson process-based model for independent risk occurrences.

This module defines:
- Conversion from per-period probability to Poisson intensity.
- A container for per-risk-type Poisson parameters.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .data_loading import RiskTypeStats


@dataclass
class PoissonRiskParams:
    risk_name: str
    intensity: float  # lambda per period


def probability_to_intensity(p: float) -> float:
    """
    Convert per-period event probability p to Poisson intensity lambda
    such that P(N >= 1 in a period) = p.
    """
    p = min(max(p, 1e-9), 1 - 1e-9)  # avoid log(0)
    return -np.log(1.0 - p)


def build_poisson_params(stats: Dict[str, RiskTypeStats]) -> Dict[str, PoissonRiskParams]:
    """
    Build Poisson intensity parameters for each risk type using mean probabilities.
    """
    params: Dict[str, PoissonRiskParams] = {}

    for name, s in stats.items():
        lam = probability_to_intensity(s.mean_probability)
        params[name] = PoissonRiskParams(risk_name=name, intensity=lam)

    return params
