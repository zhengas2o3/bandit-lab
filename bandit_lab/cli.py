"""Command-line interface for bandit-lab.

Subcommands
-----------
``simulate``  Run a single policy and print a summary table.
``compare``   Run several policies over multiple seeds and rank them.
``arms``      Show (and validate) an arm set without running anything.

Examples::

    python3 -m bandit_lab simulate
    python3 -m bandit_lab simulate --arms 0.2 0.5 0.9 --policy thompson --steps 500
    python3 -m bandit_lab compare --steps 1000 --num-seeds 20
    bandit-lab simulate --json
"""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .core import (
    DEFAULT_ARMS,
    POLICY_NAMES,
    ascii_curve,
    compare_policies,
    normalize_policy_name,
    simulate,
)

__all__ = ["build_parser", "main", "parse_arms"]


def parse_arms(tokens):
    """Parse arm tokens such as ``["0.1,0.3", "0.5"]`` into floats."""
    if tokens is None:
        return list(DEFAULT_ARMS)
    values = []
    for token in tokens:
        for piece in str(token).split(","):
            piece = piece.strip()
            if piece:
                values.append(float(piece))
    if not values:
        raise ValueError("at least one arm value is required")
    return values


def _add_common_arguments(parser):
    parser.add_argument(
        "--arms", nargs="+", metavar="P", default=None,
        help="arm reward probabilities (Bernoulli) or means (Gaussian), "
             "space- or comma-separated (default: %(default)s)"
             .replace("%(default)s", " ".join(str(a) for a in DEFAULT_ARMS)),
    )
    parser.add_argument(
        "--env", choices=("bernoulli", "gaussian"), default="bernoulli",
        help="reward environment (default: bernoulli)",
    )
    parser.add_argument(
        "--sigma", type=float, default=1.0,
        help="Gaussian arm standard deviation (default: 1.0)",
    )
    parser.add_argument(
        "--steps", "--horizon", dest="steps", type=int, default=1000,
        help="number of pulls per run (default: 1000)",
    )
    parser.add_argument(
        "--epsilon", type=float, default=0.1,
        help="epsilon-greedy exploration rate (default: 0.1)",
    )
    parser.add_argument(
        "--epsilon-decay", type=float, default=1.0,
        help="per-step epsilon decay factor in (0, 1] (default: 1.0, fixed)",
    )
    parser.add_argument(
        "--min-epsilon", type=float, default=0.0,
        help="floor for decayed epsilon (default: 0.0)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.1,
        help="softmax temperature (default: 0.1)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="emit machine-readable JSON instead of a table",
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="bandit-lab",
        description="Simulate multi-armed bandit policies and compare their "
                    "cumulative regret.",
    )
    parser.add_argument(
        "--version", action="version", version=f"bandit-lab {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    sim = subparsers.add_parser(
        "simulate", help="run a single policy")
    _add_common_arguments(sim)
    sim.add_argument(
        "--policy", default="ucb1",
        help="policy name: " + ", ".join(POLICY_NAMES) + " (default: ucb1)",
    )
    sim.add_argument(
        "--seed", type=int, default=42,
        help="random seed for reproducibility (default: 42)",
    )
    sim.add_argument(
        "--curve", action="store_true",
        help="also draw an ASCII cumulative-regret curve",
    )
    sim.add_argument(
        "--history", action="store_true",
        help="with --json, include the full per-step history",
    )

    comp = subparsers.add_parser(
        "compare", help="compare policies over multiple seeds")
    _add_common_arguments(comp)
    comp.add_argument(
        "--policies", nargs="+", metavar="NAME", default=None,
        help="policies to compare (default: all five)",
    )
    comp.add_argument(
        "--num-seeds", type=int, default=20,
        help="number of seeds, using 0..N-1 (default: 20)",
    )
    comp.add_argument(
        "--seeds", nargs="+", type=int, metavar="S", default=None,
        help="explicit seed list (overrides --num-seeds)",
    )

    arms = subparsers.add_parser(
        "arms", help="show an arm set and its best arm")
    arms.add_argument(
        "--arms", nargs="+", metavar="P", default=None,
        help="arm values, space- or comma-separated "
             "(default: the built-in demo set)",
    )
    arms.add_argument(
        "--env", choices=("bernoulli", "gaussian"), default="bernoulli",
        help="how to interpret the arm values (default: bernoulli)",
    )
    arms.add_argument("--json", action="store_true", help="emit JSON")

    return parser


def _format_arms(arms):
    return " ".join(f"{a:g}" for a in arms)


def _cmd_simulate(args):
    arms = parse_arms(args.arms)
    result = simulate(
        arms, policy=args.policy, horizon=args.steps, seed=args.seed,
        env=args.env, sigma=args.sigma, epsilon=args.epsilon,
        decay=args.epsilon_decay, min_epsilon=args.min_epsilon,
        temperature=args.temperature,
    )
    if args.json:
        payload = result.to_dict(include_history=args.history)
        payload["env"] = args.env
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Policy:            {result.policy_name}")
    print(f"Environment:       {args.env}")
    print(f"Arms:              {_format_arms(result.means)}")
    print(f"Best arm:          {result.best_arm} (mean {result.best_mean:g})")
    print(f"Steps:             {result.horizon}")
    print(f"Seed:              {result.seed}")
    print(f"Total reward:      {result.total_reward:.2f}")
    print(f"Cumulative regret: {result.cumulative_regret:.2f}")
    print(f"Best-arm pulls:    {result.best_arm_pull_fraction:.1%} overall, "
          f"{result.best_arm_fraction_last(0.1):.1%} in last 10%")
    print()
    print(f"{'arm':>4} {'mean':>8} {'pulls':>8} {'share':>7} {'empirical':>10}")
    counts = result.pull_counts
    empirical = result.empirical_means
    for arm in range(result.n_arms):
        share = counts[arm] / result.horizon if result.horizon else 0.0
        marker = " *" if arm == result.best_arm else ""
        print(f"{arm:>4} {result.means[arm]:>8.3f} {counts[arm]:>8d} "
              f"{share:>6.1%} {empirical[arm]:>10.3f}{marker}")
    if args.curve:
        print()
        print(ascii_curve([0.0] + result.cumulative_regrets,
                          title="Cumulative pseudo-regret"))
    return 0


def _cmd_compare(args):
    arms = parse_arms(args.arms)
    if args.seeds is not None:
        seeds = list(args.seeds)
    else:
        if args.num_seeds < 1:
            raise ValueError("--num-seeds must be at least 1")
        seeds = list(range(args.num_seeds))
    policies = None
    if args.policies:
        policies = [normalize_policy_name(p) for p in args.policies]
    summaries = compare_policies(
        arms, policies=policies, horizon=args.steps, seeds=seeds,
        env=args.env, sigma=args.sigma, epsilon=args.epsilon,
        decay=args.epsilon_decay, min_epsilon=args.min_epsilon,
        temperature=args.temperature,
    )
    if args.json:
        payload = {
            "env": args.env,
            "arms": arms,
            "horizon": args.steps,
            "seeds": seeds,
            "results": [s.to_dict() for s in summaries],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Arms: {_format_arms(arms)}   environment: {args.env}   "
          f"steps/run: {args.steps}   seeds: {len(seeds)}")
    print()
    print(f"{'policy':<16} {'mean regret':>12} {'+/- sd':>8} "
          f"{'mean reward':>12} {'+/- sd':>8} {'best-arm %':>11}")
    for summary in summaries:
        print(f"{summary.policy_name:<16} {summary.mean_regret:>12.2f} "
              f"{summary.stdev_regret:>8.2f} {summary.mean_reward:>12.2f} "
              f"{summary.stdev_reward:>8.2f} "
              f"{summary.mean_best_arm_fraction:>10.1%}")
    print()
    print("Average pull distribution:")
    header = " ".join(f"{'arm ' + str(i):>7}" for i in range(len(arms)))
    print(f"{'policy':<16} {header}")
    for summary in summaries:
        cells = " ".join(f"{share:>6.1%}" for share in summary.pull_distribution)
        print(f"{summary.policy_name:<16} {cells}")
    return 0


def _cmd_arms(args):
    arms = parse_arms(args.arms)
    if args.env == "bernoulli":
        for value in arms:
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"Bernoulli arm probabilities must lie in [0, 1], got {value}")
    best_arm = max(range(len(arms)), key=lambda i: arms[i])
    if args.json:
        print(json.dumps({
            "env": args.env,
            "arms": arms,
            "best_arm": best_arm,
            "best_mean": arms[best_arm],
            "gaps": [arms[best_arm] - a for a in arms],
        }, indent=2))
        return 0
    kind = "reward probability" if args.env == "bernoulli" else "mean"
    print(f"Environment: {args.env} ({kind} per arm)")
    print(f"{'arm':>4} {'value':>8} {'gap to best':>12}")
    for arm, value in enumerate(arms):
        marker = " * best" if arm == best_arm else ""
        print(f"{arm:>4} {value:>8.3f} {arms[best_arm] - value:>12.3f}{marker}")
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    handlers = {
        "simulate": _cmd_simulate,
        "compare": _cmd_compare,
        "arms": _cmd_arms,
    }
    try:
        return handlers[args.command](args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
