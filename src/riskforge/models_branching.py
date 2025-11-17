"""
Multi-type branching process model for cascading risks.

This module defines:
- A branching matrix structure.
- Utilities to construct a simple, plausible branching matrix
  from baseline risk probabilities.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .data_loading import RiskTypeStats


@dataclass
class BranchingModel:
    risk_types: List[str]
    branching_matrix: np.ndarray  # shape (n_types, n_types)


def build_simple_branching_model(stats: Dict[str, RiskTypeStats], scale: float = 0.1) -> BranchingModel:
    """
    Build a simple branching model where expected offspring counts are
    proportional to baseline probabilities.

    The 'scale' parameter controls overall strength of cascades.
    """
    risk_types = list(stats.keys())
    n = len(risk_types)
    base_probs = np.array([stats[r].mean_probability for r in risk_types])

    # Normalize and scale to keep spectral radius < 1 (subcritical)
    base_probs = base_probs / base_probs.max()
    B = scale * np.outer(base_probs, base_probs)

    return BranchingModel(risk_types=risk_types, branching_matrix=B)
