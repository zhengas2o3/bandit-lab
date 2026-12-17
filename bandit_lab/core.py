"""Core multi-armed bandit environments, policies, and simulation.

Everything here uses only the Python standard library.  Randomness always
flows through ``random.Random`` instances created from explicit seeds, so a
given (arms, policy, horizon, seed) combination is fully reproducible.

Terminology
-----------
*Pseudo-regret* of a pull of arm ``i`` is ``mu* - mu_i`` where ``mu*`` is the
mean of the best arm and ``mu_i`` is the true mean of the pulled arm.  It is
"pseudo" because it is computed from the true arm means rather than from the
realised rewards, which makes it a much less noisy measure of how much a
policy lost by exploring.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field

__all__ = [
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

#: Built-in demo arm set used when the user supplies no arms.
DEFAULT_ARMS = (0.1, 0.3, 0.5, 0.7)

#: Canonical policy names, in the order ``compare`` reports them.
POLICY_NAMES = ("greedy", "epsilon-greedy", "ucb1", "thompson", "softmax")

_POLICY_ALIASES = {
    "greedy": "greedy",
    "epsilon-greedy": "epsilon-greedy",
    "epsilon_greedy": "epsilon-greedy",
    "eps-greedy": "epsilon-greedy",
    "eps_greedy": "epsilon-greedy",
    "egreedy": "epsilon-greedy",
    "ucb1": "ucb1",
    "ucb": "ucb1",
    "thompson": "thompson",
    "thompson-sampling": "thompson",
    "thompson_sampling": "thompson",
    "ts": "thompson",
    "softmax": "softmax",
    "boltzmann": "softmax",
}


def normalize_policy_name(name):
    """Return the canonical name for *name* or raise ``ValueError``."""
    if not isinstance(name, str):
        raise ValueError(f"policy name must be a string, got {type(name).__name__}")
    key = name.strip().lower()
    try:
        return _POLICY_ALIASES[key]
    except KeyError:
        raise ValueError(
            f"unknown policy {name!r}; choose from {', '.join(POLICY_NAMES)}"
        ) from None


def _validate_means(means, *, bernoulli=False):
    values = [float(m) for m in means]
    if not values:
        raise ValueError("at least one arm is required")
    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"arm means must be finite, got {value!r}")
        if bernoulli and not 0.0 <= value <= 1.0:
            raise ValueError(
                f"Bernoulli arm probabilities must lie in [0, 1], got {value!r}"
            )
    return values


def _check_arm(arm, n_arms):
    if not isinstance(arm, int) or isinstance(arm, bool):
        raise ValueError(f"arm index must be an int, got {arm!r}")
    if not 0 <= arm < n_arms:
        raise ValueError(f"arm index {arm} out of range for {n_arms} arms")
    return arm


# ---------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------


class BernoulliBandit:
    """A bandit whose arms pay 1 with probability ``p`` and 0 otherwise."""

    def __init__(self, probs, seed=None):
        self.probs = _validate_means(probs, bernoulli=True)
        self.means = list(self.probs)
        self.rng = random.Random(seed)

    @property
    def n_arms(self):
        return len(self.probs)

    @property
    def best_arm(self):
        return max(range(self.n_arms), key=lambda i: self.means[i])

    @property
    def best_mean(self):
        return max(self.means)

    def reset(self, seed=None):
        self.rng = random.Random(seed)
        return self

    def pull(self, arm):
        _check_arm(arm, self.n_arms)
        return 1.0 if self.rng.random() < self.probs[arm] else 0.0


class GaussianBandit:
    """A bandit whose arms pay ``Normal(mean, sigma)`` rewards.

    ``sigmas`` may be a single number applied to every arm or a sequence with
    one standard deviation per arm.
    """

    def __init__(self, means, sigmas=1.0, seed=None):
        self.means = _validate_means(means)
        if isinstance(sigmas, (int, float)):
            sigma_list = [float(sigmas)] * len(self.means)
        else:
            sigma_list = [float(s) for s in sigmas]
            if len(sigma_list) != len(self.means):
                raise ValueError(
                    "sigmas must be a scalar or have one value per arm "
                    f"({len(sigma_list)} given for {len(self.means)} arms)"
                )
        for sigma in sigma_list:
            if not math.isfinite(sigma) or sigma < 0.0:
                raise ValueError(f"sigmas must be finite and >= 0, got {sigma!r}")
        self.sigmas = sigma_list
        self.rng = random.Random(seed)

    @property
    def n_arms(self):
        return len(self.means)

    @property
    def best_arm(self):
        return max(range(self.n_arms), key=lambda i: self.means[i])

    @property
    def best_mean(self):
        return max(self.means)

    def reset(self, seed=None):
        self.rng = random.Random(seed)
        return self

    def pull(self, arm):
        _check_arm(arm, self.n_arms)
        return self.rng.gauss(self.means[arm], self.sigmas[arm])


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------


class Policy:
    """Base class tracking pull counts and empirical means.

    Subclasses implement :meth:`select_arm`.  Ties are always broken in
    favour of the lowest arm index, which keeps deterministic policies
    (greedy, UCB1) exactly reproducible.
    """

    name = "policy"

    def __init__(self, n_arms, seed=None):
        if not isinstance(n_arms, int) or isinstance(n_arms, bool) or n_arms < 1:
            raise ValueError(f"n_arms must be a positive int, got {n_arms!r}")
        self.n_arms = n_arms
        self.rng = random.Random(seed)
        self.counts = [0] * n_arms
        self.values = [0.0] * n_arms  # empirical mean reward per arm
        self.total_pulls = 0

    def reset(self, seed=None):
        self.rng = random.Random(seed)
        self.counts = [0] * self.n_arms
        self.values = [0.0] * self.n_arms
        self.total_pulls = 0
        return self

    def select_arm(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def update(self, arm, reward):
        _check_arm(arm, self.n_arms)
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError(f"reward must be finite, got {reward!r}")
        self.counts[arm] += 1
        self.total_pulls += 1
        # Incremental mean: value += (reward - value) / count.
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]

    def _greedy_arm(self):
        # Initial sweep: try every arm once before exploiting.  Without it,
        # zero-initialised values tie at 0 and a greedy policy would pull
        # arm 0 forever after a single zero reward.
        for arm in range(self.n_arms):
            if self.counts[arm] == 0:
                return arm
        best = 0
        for arm in range(1, self.n_arms):
            if self.values[arm] > self.values[best]:
                best = arm
        return best


class GreedyPolicy(Policy):
    """Pull the arm with the highest empirical mean (no exploration).

    Every arm is tried once first (an initial sweep); after that the policy
    is purely greedy and can still lock onto a suboptimal arm whose early
    rewards happened to be lucky.
    """

    name = "greedy"

    def select_arm(self):
        return self._greedy_arm()


class EpsilonGreedyPolicy(Policy):
    """Explore uniformly at random with probability ``epsilon``.

    With ``decay < 1`` the exploration rate shrinks geometrically:
    ``epsilon_t = max(min_epsilon, epsilon * decay ** t)`` where ``t`` is the
    number of pulls made so far.  The default ``decay=1.0`` keeps epsilon
    fixed.  ``epsilon=0`` behaves exactly like :class:`GreedyPolicy`.
    """

    name = "epsilon-greedy"

    def __init__(self, n_arms, epsilon=0.1, decay=1.0, min_epsilon=0.0, seed=None):
        super().__init__(n_arms, seed=seed)
        epsilon = float(epsilon)
        decay = float(decay)
        min_epsilon = float(min_epsilon)
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must lie in [0, 1], got {epsilon!r}")
        if not 0.0 < decay <= 1.0:
            raise ValueError(f"decay must lie in (0, 1], got {decay!r}")
        if not 0.0 <= min_epsilon <= 1.0:
            raise ValueError(f"min_epsilon must lie in [0, 1], got {min_epsilon!r}")
        if min_epsilon > epsilon:
            raise ValueError("min_epsilon must not exceed epsilon")
        self.epsilon = epsilon
        self.decay = decay
        self.min_epsilon = min_epsilon

    @property
    def current_epsilon(self):
        return max(self.min_epsilon, self.epsilon * self.decay**self.total_pulls)

    def select_arm(self):
        if self.rng.random() < self.current_epsilon:
            return self.rng.randrange(self.n_arms)
        return self._greedy_arm()


class UCB1Policy(Policy):
    """UCB1: empirical mean plus an optimism bonus ``sqrt(2 ln t / n)``.

    ``t`` is the total number of pulls so far and ``n`` the number of times
    the arm itself has been pulled.  Unpulled arms have an infinite bonus and
    are therefore always tried before any arm is pulled twice.
    """

    name = "ucb1"

    def bonus(self, arm):
        _check_arm(arm, self.n_arms)
        if self.counts[arm] == 0:
            return math.inf
        return math.sqrt(2.0 * math.log(self.total_pulls) / self.counts[arm])

    def scores(self):
        return [self.values[arm] + self.bonus(arm) for arm in range(self.n_arms)]

    def select_arm(self):
        scores = self.scores()
        best = 0
        for arm in range(1, self.n_arms):
            if scores[arm] > scores[best]:
                best = arm
        return best


class ThompsonSamplingPolicy(Policy):
    """Thompson sampling with a Beta posterior per arm (Bernoulli rewards).

    Each arm starts from a uniform ``Beta(1, 1)`` prior.  After ``s``
    successes and ``f`` failures the posterior is ``Beta(1 + s, 1 + f)`` with
    mean ``(1 + s) / (2 + s + f)``.  At each step one sample is drawn from
    every posterior and the arm with the largest sample is pulled.

    Rewards are treated as successes when ``reward >= 0.5`` (so plain 0/1
    Bernoulli rewards work as expected); fractional rewards in ``[0, 1]``
    are also accepted and split proportionally between the two parameters.
    """

    name = "thompson"

    def __init__(self, n_arms, seed=None):
        super().__init__(n_arms, seed=seed)
        self.alpha = [1.0] * n_arms
        self.beta = [1.0] * n_arms

    def reset(self, seed=None):
        super().reset(seed)
        self.alpha = [1.0] * self.n_arms
        self.beta = [1.0] * self.n_arms
        return self

    def posterior(self, arm):
        """Return the ``(alpha, beta)`` posterior parameters for *arm*."""
        _check_arm(arm, self.n_arms)
        return (self.alpha[arm], self.beta[arm])

    def posterior_mean(self, arm):
        alpha, beta = self.posterior(arm)
        return alpha / (alpha + beta)

    def posterior_means(self):
        return [self.posterior_mean(arm) for arm in range(self.n_arms)]

    def select_arm(self):
        best = 0
        best_sample = self.rng.betavariate(self.alpha[0], self.beta[0])
        for arm in range(1, self.n_arms):
            sample = self.rng.betavariate(self.alpha[arm], self.beta[arm])
            if sample > best_sample:
                best = arm
                best_sample = sample
        return best

    def update(self, arm, reward):
        _check_arm(arm, self.n_arms)
        reward = float(reward)
        if not 0.0 <= reward <= 1.0:
            raise ValueError(
                f"Thompson sampling expects rewards in [0, 1], got {reward!r}"
            )
        super().update(arm, reward)
        self.alpha[arm] += reward
        self.beta[arm] += 1.0 - reward


class SoftmaxPolicy(Policy):
    """Softmax / Boltzmann exploration with the given ``temperature``.

    Arm ``i`` is pulled with probability proportional to
    ``exp(value_i / temperature)``.  Low temperatures approach greedy
    behaviour; high temperatures approach uniform random choice.
    """

    name = "softmax"

    def __init__(self, n_arms, temperature=0.1, seed=None):
        super().__init__(n_arms, seed=seed)
        temperature = float(temperature)
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature!r}")
        self.temperature = temperature

    def probabilities(self):
        scaled = [value / self.temperature for value in self.values]
        peak = max(scaled)  # subtract for numerical stability
        weights = [math.exp(s - peak) for s in scaled]
        total = sum(weights)
        return [w / total for w in weights]

    def select_arm(self):
        draw = self.rng.random()
        cumulative = 0.0
        for arm, prob in enumerate(self.probabilities()):
            cumulative += prob
            if draw < cumulative:
                return arm
        return self.n_arms - 1  # floating-point guard


def make_policy(name, n_arms, seed=None, *, epsilon=0.1, decay=1.0,
                min_epsilon=0.0, temperature=0.1):
    """Construct a policy by (possibly aliased) name."""
    canonical = normalize_policy_name(name)
    if canonical == "greedy":
        return GreedyPolicy(n_arms, seed=seed)
    if canonical == "epsilon-greedy":
        return EpsilonGreedyPolicy(
            n_arms, epsilon=epsilon, decay=decay,
            min_epsilon=min_epsilon, seed=seed,
        )
    if canonical == "ucb1":
        return UCB1Policy(n_arms, seed=seed)
    if canonical == "thompson":
        return ThompsonSamplingPolicy(n_arms, seed=seed)
    return SoftmaxPolicy(n_arms, temperature=temperature, seed=seed)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def compute_pseudo_regret(actions, means):
    """Cumulative pseudo-regret of a fixed sequence of arm pulls."""
    values = _validate_means(means)
    best = max(values)
    total = 0.0
    for arm in actions:
        _check_arm(arm, len(values))
        total += best - values[arm]
    return total


@dataclass
class SimulationResult:
    """Full record of one simulation run."""

    policy_name: str
    means: list
    horizon: int
    seed: object
    actions: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    cumulative_rewards: list = field(default_factory=list)
    cumulative_regrets: list = field(default_factory=list)

    @property
    def n_arms(self):
        return len(self.means)

    @property
    def best_arm(self):
        return max(range(self.n_arms), key=lambda i: self.means[i])

    @property
    def best_mean(self):
        return max(self.means)

    @property
    def total_reward(self):
        return self.cumulative_rewards[-1] if self.cumulative_rewards else 0.0

    @property
    def cumulative_regret(self):
        return self.cumulative_regrets[-1] if self.cumulative_regrets else 0.0

    @property
    def pull_counts(self):
        counts = [0] * self.n_arms
        for arm in self.actions:
            counts[arm] += 1
        return counts

    @property
    def empirical_means(self):
        totals = [0.0] * self.n_arms
        counts = self.pull_counts
        for arm, reward in zip(self.actions, self.rewards):
            totals[arm] += reward
        return [
            totals[arm] / counts[arm] if counts[arm] else 0.0
            for arm in range(self.n_arms)
        ]

    @property
    def best_arm_pull_fraction(self):
        if not self.actions:
            return 0.0
        return self.pull_counts[self.best_arm] / len(self.actions)

    def best_arm_fraction_last(self, fraction=0.1):
        """Fraction of pulls of the best arm within the last *fraction*."""
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"fraction must lie in (0, 1], got {fraction!r}")
        if not self.actions:
            return 0.0
        window = max(1, int(round(len(self.actions) * fraction)))
        tail = self.actions[-window:]
        return sum(1 for arm in tail if arm == self.best_arm) / window

    def to_dict(self, include_history=False):
        data = {
            "policy": self.policy_name,
            "arms": list(self.means),
            "best_arm": self.best_arm,
            "horizon": self.horizon,
            "seed": self.seed,
            "total_reward": round(self.total_reward, 10),
            "cumulative_regret": round(self.cumulative_regret, 10),
            "pull_counts": self.pull_counts,
            "empirical_means": self.empirical_means,
            "best_arm_pull_fraction": round(self.best_arm_pull_fraction, 10),
            "best_arm_fraction_last_10pct": round(
                self.best_arm_fraction_last(0.1), 10),
        }
        if include_history:
            data["actions"] = list(self.actions)
            data["rewards"] = list(self.rewards)
            data["cumulative_rewards"] = list(self.cumulative_rewards)
            data["cumulative_regrets"] = list(self.cumulative_regrets)
        return data


def run_simulation(bandit, policy, horizon, seed=None):
    """Run *policy* against *bandit* for *horizon* steps.

    The bandit and policy objects are used as given (their RNGs are not
    reseeded); ``seed`` is only recorded on the result.  Prefer
    :func:`simulate` for the common seeded case.
    """
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError(f"horizon must be a positive int, got {horizon!r}")
    if bandit.n_arms != policy.n_arms:
        raise ValueError(
            f"bandit has {bandit.n_arms} arms but policy expects {policy.n_arms}"
        )
    result = SimulationResult(
        policy_name=getattr(policy, "name", type(policy).__name__),
        means=list(bandit.means),
        horizon=horizon,
        seed=seed,
    )
    total_reward = 0.0
    total_regret = 0.0
    for _ in range(horizon):
        arm = policy.select_arm()
        reward = bandit.pull(arm)
        policy.update(arm, reward)
        total_reward += reward
        total_regret += bandit.best_mean - bandit.means[arm]
        result.actions.append(arm)
        result.rewards.append(reward)
        result.cumulative_rewards.append(total_reward)
        result.cumulative_regrets.append(total_regret)
    return result


def _policy_seed(seed):
    """Derive a policy RNG seed decorrelated from the environment seed."""
    if seed is None:
        return None
    return (int(seed) * 1_000_003 + 97) % (2**31)


def simulate(arms=DEFAULT_ARMS, policy="ucb1", horizon=1000, seed=42, *,
             env="bernoulli", sigma=1.0, epsilon=0.1, decay=1.0,
             min_epsilon=0.0, temperature=0.1):
    """Run one seeded simulation and return a :class:`SimulationResult`.

    ``arms`` are reward probabilities for the Bernoulli environment or means
    for the Gaussian environment.  The environment RNG is seeded with
    ``seed`` and the policy RNG with a decorrelated derivative of it, so two
    policies compared at the same seed face the same reward stream while
    their internal exploration randomness stays independent.
    """
    env_key = str(env).strip().lower()
    if env_key == "gaussian" and normalize_policy_name(policy) == "thompson":
        raise ValueError(
            "thompson sampling uses a Beta posterior and requires Bernoulli "
            "rewards in [0, 1]; choose another policy for the Gaussian env"
        )
    if env_key == "bernoulli":
        bandit = BernoulliBandit(arms, seed=seed)
    elif env_key == "gaussian":
        bandit = GaussianBandit(arms, sigmas=sigma, seed=seed)
    else:
        raise ValueError(f"unknown env {env!r}; choose 'bernoulli' or 'gaussian'")
    policy_obj = make_policy(
        policy, bandit.n_arms, seed=_policy_seed(seed),
        epsilon=epsilon, decay=decay, min_epsilon=min_epsilon,
        temperature=temperature,
    )
    return run_simulation(bandit, policy_obj, horizon, seed=seed)


@dataclass
class PolicySummary:
    """Aggregate statistics for one policy across several seeds."""

    policy_name: str
    runs: int
    horizon: int
    mean_reward: float
    stdev_reward: float
    mean_regret: float
    stdev_regret: float
    mean_pull_counts: list
    mean_best_arm_fraction: float

    @property
    def pull_distribution(self):
        total = sum(self.mean_pull_counts)
        if total == 0:
            return [0.0] * len(self.mean_pull_counts)
        return [count / total for count in self.mean_pull_counts]

    def to_dict(self):
        return {
            "policy": self.policy_name,
            "runs": self.runs,
            "horizon": self.horizon,
            "mean_reward": self.mean_reward,
            "stdev_reward": self.stdev_reward,
            "mean_regret": self.mean_regret,
            "stdev_regret": self.stdev_regret,
            "mean_pull_counts": list(self.mean_pull_counts),
            "pull_distribution": self.pull_distribution,
            "mean_best_arm_fraction": self.mean_best_arm_fraction,
        }


def _mean_stdev(values):
    if len(values) == 1:
        return values[0], 0.0
    return statistics.fmean(values), statistics.stdev(values)


def compare_policies(arms=DEFAULT_ARMS, policies=None, horizon=1000,
                     seeds=range(20), *, env="bernoulli", sigma=1.0,
                     epsilon=0.1, decay=1.0, min_epsilon=0.0,
                     temperature=0.1):
    """Run every policy over the same seed set; return ``PolicySummary`` list.

    Summaries are sorted by mean cumulative regret, best first.
    """
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("at least one seed is required")
    names = [normalize_policy_name(p) for p in (policies or POLICY_NAMES)]
    if len(set(names)) != len(names):
        raise ValueError("policies must not contain duplicates")
    summaries = []
    for name in names:
        results = [
            simulate(
                arms, policy=name, horizon=horizon, seed=seed, env=env,
                sigma=sigma, epsilon=epsilon, decay=decay,
                min_epsilon=min_epsilon, temperature=temperature,
            )
            for seed in seed_list
        ]
        mean_reward, stdev_reward = _mean_stdev(
            [r.total_reward for r in results])
        mean_regret, stdev_regret = _mean_stdev(
            [r.cumulative_regret for r in results])
        n_arms = results[0].n_arms
        mean_counts = [
            statistics.fmean(r.pull_counts[arm] for r in results)
            for arm in range(n_arms)
        ]
        summaries.append(PolicySummary(
            policy_name=name,
            runs=len(results),
            horizon=horizon,
            mean_reward=mean_reward,
            stdev_reward=stdev_reward,
            mean_regret=mean_regret,
            stdev_regret=stdev_regret,
            mean_pull_counts=mean_counts,
            mean_best_arm_fraction=statistics.fmean(
                r.best_arm_pull_fraction for r in results),
        ))
    summaries.sort(key=lambda s: s.mean_regret)
    return summaries


def ascii_curve(values, width=60, height=10, title=None):
    """Render *values* as a small ASCII line chart (downsampled to *width*).

    Returns a multi-line string.  A constant series renders as a flat line.
    """
    series = [float(v) for v in values]
    if not series:
        raise ValueError("cannot plot an empty series")
    if width < 2 or height < 2:
        raise ValueError("width and height must both be at least 2")
    if len(series) > width:
        # Sample evenly, always keeping the final point.
        step = (len(series) - 1) / (width - 1)
        points = [series[round(i * step)] for i in range(width)]
    else:
        points = series
        width = len(points)
    low, high = min(points), max(points)
    span = high - low
    grid = [[" "] * width for _ in range(height)]
    for x, value in enumerate(points):
        if span == 0:
            row = height // 2
        else:
            row = round((high - value) / span * (height - 1))
        grid[row][x] = "*"
    lines = []
    if title:
        lines.append(title)
    label_width = max(len(f"{high:.2f}"), len(f"{low:.2f}"))
    for row in range(height):
        if row == 0:
            label = f"{high:.2f}"
        elif row == height - 1:
            label = f"{low:.2f}"
        else:
            label = ""
        lines.append(f"{label:>{label_width}} |{''.join(grid[row])}")
    lines.append(f"{'':>{label_width}} +{'-' * width}")
    return "\n".join(lines)
