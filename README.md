# bandit-lab

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Version](https://img.shields.io/badge/version-0.1.0-lightgrey)

A zero-dependency multi-armed bandit simulation and policy-comparison
toolkit, written in pure Python (standard library only).

`bandit-lab` lets you run classic bandit policies — greedy, epsilon-greedy,
UCB1, Thompson sampling, and softmax — against Bernoulli or Gaussian arms,
and compare them on cumulative pseudo-regret over many random seeds. Every
run is seeded and fully reproducible, so results are easy to share, check,
and build experiments on.

## Features

- **Two environments**: Bernoulli arms (reward 1 with probability `p`) and
  Gaussian arms (`Normal(mean, sigma)`, with a shared or per-arm sigma).
- **Five policies**: greedy, epsilon-greedy (fixed epsilon or geometric
  decay with a floor), UCB1, Thompson sampling with a Beta posterior, and
  softmax/Boltzmann exploration.
- **Regret accounting**: per-step cumulative reward and cumulative
  pseudo-regret (`mu* - mu_i` per pull), pull counts, empirical means, and
  the best arm's pull share overall and in the last 10% of the run.
- **Fair comparisons**: `compare` runs every policy over the same seed set
  and reports mean ± standard deviation of regret and reward, plus the
  average pull distribution per arm.
- **Reproducibility**: environment and policy randomness use separate,
  explicitly seeded `random.Random` streams — the same seed always gives
  the same result.
- **CLI + library**: use the `bandit-lab` command (or `python3 -m
  bandit_lab`), or import `simulate` / `compare_policies` from Python.
  Both support machine-readable `--json` output.
- **No dependencies**: nothing to install beyond Python 3.9+.

## Installation

From a checkout of this repository:

```bash
pip install .
```

Or simply run it in place without installing:

```bash
python3 -m bandit_lab simulate
```

## Quickstart

Run a single policy on the built-in demo arms (`0.1 0.3 0.5 0.7`):

```bash
$ python3 -m bandit_lab simulate
Policy:            ucb1
Environment:       bernoulli
Arms:              0.1 0.3 0.5 0.7
Best arm:          3 (mean 0.7)
Steps:             1000
Seed:              42
Total reward:      620.00
Cumulative regret: 68.80
Best-arm pulls:    76.1% overall, 85.0% in last 10%

 arm     mean    pulls   share  empirical
   0    0.100       24   2.4%      0.042
   1    0.300       57   5.7%      0.316
   2    0.500      158  15.8%      0.519
   3    0.700      761  76.1%      0.682 *
```

Compare all five policies over 20 seeds:

```bash
$ python3 -m bandit_lab compare
Arms: 0.1 0.3 0.5 0.7   environment: bernoulli   steps/run: 1000   seeds: 20

policy            mean regret   +/- sd  mean reward   +/- sd  best-arm %
thompson                16.84     6.90       685.85    14.47      94.3%
epsilon-greedy          45.72    23.76       656.20    24.53      85.8%
softmax                 50.30    57.58       653.10    57.70      79.3%
ucb1                    63.56    11.36       639.65    17.68      78.6%
greedy                 111.81   218.40       589.30   218.04      74.5%

Average pull distribution:
policy             arm 0   arm 1   arm 2   arm 3
thompson           0.6%   1.4%   3.7%  94.3%
epsilon-greedy     3.0%   2.6%   8.5%  85.8%
softmax            0.9%   2.6%  17.2%  79.3%
ucb1               2.7%   5.1%  13.7%  78.6%
greedy            15.0%   0.3%  10.2%  74.5%
```

Thompson sampling explores most efficiently here, while greedy's huge
standard deviation shows its failure mode: on unlucky seeds it locks onto a
suboptimal arm and never recovers.

More examples:

```bash
# Custom arms, Thompson sampling, with an ASCII regret curve
python3 -m bandit_lab simulate --arms 0.2 0.5 0.9 --policy thompson --steps 500 --curve

# Decaying epsilon-greedy
python3 -m bandit_lab simulate --policy epsilon-greedy --epsilon 0.5 --epsilon-decay 0.999

# Gaussian arms
python3 -m bandit_lab simulate --env gaussian --arms 0 1 2 --sigma 0.5 --policy ucb1

# Machine-readable output (add --history for the full per-step record)
python3 -m bandit_lab simulate --json
python3 -m bandit_lab compare --steps 2000 --num-seeds 50 --json

# Inspect an arm set without running anything
python3 -m bandit_lab arms --arms 0.2,0.9
```

## Policies

| Policy | Idea | Key parameter |
| --- | --- | --- |
| `greedy` | Try each arm once, then always pull the best empirical mean. | — |
| `epsilon-greedy` | Explore uniformly at random with probability ε, otherwise greedy. | `--epsilon`, `--epsilon-decay`, `--min-epsilon` |
| `ucb1` | Pull the arm maximising `mean + sqrt(2 ln t / n)`; unpulled arms go first. | — |
| `thompson` | Sample from each arm's `Beta(1 + successes, 1 + failures)` posterior and pull the largest sample (Bernoulli rewards). | — |
| `softmax` | Pull arm *i* with probability ∝ `exp(mean_i / temperature)`. | `--temperature` |

Regret is reported as **pseudo-regret**: pulling arm *i* costs `mu* - mu_i`,
where `mu*` is the best arm's true mean. Because it is computed from true
means rather than realised rewards, it measures the cost of exploration
without reward noise.

## Python API

```python
from bandit_lab import simulate, compare_policies

result = simulate([0.1, 0.3, 0.5, 0.7], policy="thompson",
                  horizon=1000, seed=42)
print(f"regret={result.cumulative_regret:.2f} "
      f"reward={result.total_reward:.0f} pulls={result.pull_counts}")
# regret=19.20 reward=671 pulls=[5, 12, 57, 926]

for s in compare_policies(horizon=1000, seeds=range(20)):
    print(f"{s.policy_name:<16} mean regret {s.mean_regret:6.2f} "
          f"+/- {s.stdev_regret:5.2f}")
# thompson         mean regret  16.84 +/-  6.90
# epsilon-greedy   mean regret  45.72 +/- 23.76
# softmax          mean regret  50.30 +/- 57.58
# ucb1             mean regret  63.56 +/- 11.36
# greedy           mean regret 111.81 +/- 218.40
```

Lower-level pieces (`BernoulliBandit`, `GaussianBandit`, the policy classes,
`run_simulation`, `compute_pseudo_regret`, `ascii_curve`) are also exported
for building custom experiments.

## Project structure

```
bandit-lab/
├── bandit_lab/
│   ├── __init__.py    # public API re-exports
│   ├── __main__.py    # python3 -m bandit_lab entry point
│   ├── core.py        # environments, policies, simulation, comparison
│   └── cli.py         # argparse CLI: simulate / compare / arms
├── tests/
│   ├── test_core.py       # environments and policies
│   ├── test_simulate.py   # simulation, regret, comparison
│   └── test_cli.py        # command-line interface
├── pyproject.toml
├── LICENSE
└── README.md
```

## Development

Run the test suite (standard-library `unittest`, no test dependencies):

```bash
python3 -m unittest discover -s tests
```

## Roadmap

- Contextual bandits with simple linear features.
- Non-stationary arms (drifting probabilities) and discounted / sliding-window UCB.
- Additional policies: UCB-Tuned, KL-UCB, EXP3 for adversarial rewards.
- Export of per-step histories to CSV for plotting in external tools.
- Confidence intervals in `compare` output.

## License

MIT — see [LICENSE](LICENSE).
