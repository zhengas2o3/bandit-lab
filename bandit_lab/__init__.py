"""bandit-lab: a multi-armed bandit simulation and policy-comparison toolkit.

Quick start::

    >>> from bandit_lab import simulate, compare_policies
    >>> result = simulate([0.1, 0.3, 0.5, 0.7], policy="ucb1",
    ...                   horizon=1000, seed=42)
    >>> result.best_arm
    3
    >>> summaries = compare_policies(horizon=500, seeds=range(10))
    >>> summaries[0].mean_regret <= summaries[-1].mean_regret
    True
"""

from .core import (
    DEFAULT_ARMS,
    POLICY_NAMES,
    BernoulliBandit,
    EpsilonGreedyPolicy,
    GaussianBandit,
    GreedyPolicy,
    Policy,
    PolicySummary,
    SimulationResult,
    SoftmaxPolicy,
    ThompsonSamplingPolicy,
    UCB1Policy,
    ascii_curve,
    compare_policies,
    compute_pseudo_regret,
    make_policy,
    normalize_policy_name,
    run_simulation,
    simulate,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_ARMS",
    "POLICY_NAMES",
    "BernoulliBandit",
    "GaussianBandit",
    "Policy",
    "GreedyPolicy",
    "EpsilonGreedyPolicy",
    "UCB1Policy",
    "ThompsonSamplingPolicy",
    "SoftmaxPolicy",
    "SimulationResult",
    "PolicySummary",
    "make_policy",
    "normalize_policy_name",
    "compute_pseudo_regret",
    "run_simulation",
    "simulate",
    "compare_policies",
    "ascii_curve",
]
