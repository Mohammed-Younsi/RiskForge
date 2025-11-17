"""
Markov Decision Process (MDP) model for dynamic mitigation planning.

This module defines:
- States, actions, and simple transition rules over exposure levels.
- A small configuration object storing MDP parameters.
"""

from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np


ExposureLevel = str  # "Low", "Medium", "High"
PhaseIndex = int     # e.g. 0, 1, 2, ...


@dataclass
class MDPConfig:
    exposure_levels: List[ExposureLevel]
    actions: List[int]  # 0: low mitigation, 1: medium, 2: high
    exposure_transition: Dict[Tuple[ExposureLevel, int], List[Tuple[ExposureLevel, float]]]
    exposure_scaling: Dict[ExposureLevel, float]
    mitigation_cost: Dict[int, float]
    num_phases: int


def default_mdp_config(num_phases: int = 10) -> MDPConfig:
    """
    Build a simple default MDP configuration:
    - 3 exposure levels
    - 3 actions
    - heuristic transitions and scaling factors
    """
    exposure_levels = ["Low", "Medium", "High"]
    actions = [0, 1, 2]

    # Example scaling factors for risk probabilities
    exposure_scaling = {
        "High": 1.2,
        "Medium": 1.0,
        "Low": 0.7,
    }

    # Example mitigation costs (as percentage of budget per phase)
    mitigation_cost = {
        0: 0.0,  # low
        1: 0.5,  # medium
        2: 1.0,  # high
    }

    # Simple heuristic transitions: better actions tend to lower exposure
    exposure_transition: Dict[Tuple[ExposureLevel, int], List[Tuple[ExposureLevel, float]]] = {}

    for e in exposure_levels:
        for a in actions:
            if a == 0:  # low mitigation
                probs = [("High", 0.5), ("Medium", 0.4), ("Low", 0.1)]
            elif a == 1:  # medium
                probs = [("High", 0.2), ("Medium", 0.5), ("Low", 0.3)]
            else:  # high mitigation
                probs = [("High", 0.1), ("Medium", 0.3), ("Low", 0.6)]

            # normalize just in case
            total = sum(p for _, p in probs)
            probs = [(ex, p / total) for ex, p in probs]
            exposure_transition[(e, a)] = probs

    return MDPConfig(
        exposure_levels=exposure_levels,
        actions=actions,
        exposure_transition=exposure_transition,
        exposure_scaling=exposure_scaling,
        mitigation_cost=mitigation_cost,
        num_phases=num_phases,
    )
