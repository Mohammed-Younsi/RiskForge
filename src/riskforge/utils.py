"""
Miscellaneous utilities for RiskForge.
"""

from typing import Callable

def always_medium_policy(phase: int, exposure: str) -> int:
    """Simple MDP policy: always choose medium mitigation."""
    return 1


def always_high_policy(phase: int, exposure: str) -> int:
    """Simple MDP policy: always choose high mitigation."""
    return 2
