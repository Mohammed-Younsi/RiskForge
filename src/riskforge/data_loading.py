"""
Data loading and preprocessing utilities for RiskForge.

This module handles:
- Loading the synthetic risk register.
- Computing per-risk-type statistics (mean probability, cost distribution, etc.).
"""

from dataclasses import dataclass
from typing import Dict, Any

import pandas as pd


RISK_REGISTER_PATH = "data/synthetic_risk_register_1000.csv"


@dataclass
class RiskTypeStats:
    name: str
    mean_probability: float
    probability_std: float
    cost_mean: float
    cost_std: float
    cost_series: pd.Series


def load_risk_register(path: str = RISK_REGISTER_PATH) -> pd.DataFrame:
    """Load the synthetic risk register CSV into a DataFrame."""
    df = pd.read_csv(path)
    return df


def compute_risk_type_stats(df: pd.DataFrame) -> Dict[str, RiskTypeStats]:
    """
    Group by Risk_Description and compute summary statistics
    needed by the stochastic models.
    """
    stats: Dict[str, RiskTypeStats] = {}

    grouped = df.groupby("Risk_Description")
    for name, group in grouped:
        prob = group["Probability"]
        cost = group["Cost_Impact_Percent"]

        stats[name] = RiskTypeStats(
            name=name,
            mean_probability=prob.mean(),
            probability_std=prob.std(ddof=1),
            cost_mean=cost.mean(),
            cost_std=cost.std(ddof=1),
            cost_series=cost.reset_index(drop=True),
        )

    return stats


def load_and_summarize(path: str = RISK_REGISTER_PATH) -> Dict[str, RiskTypeStats]:
    """Convenience function: load the CSV and return risk type stats."""
    df = load_risk_register(path)
    return compute_risk_type_stats(df)
