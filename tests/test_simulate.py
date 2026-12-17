import unittest

from bandit_lab import (
    POLICY_NAMES,
    ascii_curve,
    compare_policies,
    compute_pseudo_regret,
    simulate,
)


class TestPseudoRegret(unittest.TestCase):
    def test_hand_computed_sequence(self):
        # Best mean 0.7; gaps are 0.6, 0.4, 0.2, 0.0 for arms 0..3.
        actions = [0, 1, 2, 3, 3, 0]
        expected = 0.6 + 0.4 + 0.2 + 0.0 + 0.0 + 0.6
        self.assertAlmostEqual(
            compute_pseudo_regret(actions, [0.1, 0.3, 0.5, 0.7]), expected)

    def test_always_best_arm_has_zero_regret(self):
        self.assertEqual(compute_pseudo_regret([1] * 100, [0.2, 0.9]), 0.0)

    def test_empty_sequence_has_zero_regret(self):
        self.assertEqual(compute_pseudo_regret([], [0.2, 0.9]), 0.0)

    def test_invalid_arm_rejected(self):
        with self.assertRaises(ValueError):
            compute_pseudo_regret([5], [0.2, 0.9])


class TestSimulate(unittest.TestCase):
    def test_result_lengths_match_horizon(self):
        result = simulate([0.2, 0.8], policy="ucb1", horizon=250, seed=1)
        self.assertEqual(len(result.actions), 250)
        self.assertEqual(len(result.rewards), 250)
        self.assertEqual(len(result.cumulative_rewards), 250)
        self.assertEqual(len(result.cumulative_regrets), 250)

    def test_pull_counts_sum_to_horizon(self):
        result = simulate(policy="thompson", horizon=300, seed=2)
        self.assertEqual(sum(result.pull_counts), 300)

    def test_total_reward_is_sum_of_rewards(self):
        result = simulate(policy="softmax", horizon=200, seed=3)
        self.assertAlmostEqual(result.total_reward, sum(result.rewards))

    def test_regret_matches_actions(self):
        arms = [0.1, 0.3, 0.5, 0.7]
        result = simulate(arms, policy="epsilon-greedy", horizon=400, seed=4)
        self.assertAlmostEqual(
            result.cumulative_regret,
            compute_pseudo_regret(result.actions, arms),
        )

    def test_regret_is_non_decreasing(self):
        result = simulate(policy="ucb1", horizon=500, seed=5)
        regrets = result.cumulative_regrets
        self.assertTrue(all(b >= a for a, b in zip(regrets, regrets[1:])))

    def test_same_seed_identical_results(self):
        a = simulate(policy="thompson", horizon=500, seed=42)
        b = simulate(policy="thompson", horizon=500, seed=42)
        self.assertEqual(a.actions, b.actions)
        self.assertEqual(a.rewards, b.rewards)
        self.assertEqual(a.cumulative_regret, b.cumulative_regret)

    def test_different_seeds_usually_differ(self):
        a = simulate(policy="epsilon-greedy", horizon=500, seed=1)
        b = simulate(policy="epsilon-greedy", horizon=500, seed=2)
        self.assertNotEqual(a.actions, b.actions)

    def test_epsilon_zero_equals_greedy(self):
        greedy = simulate(policy="greedy", horizon=500, seed=42)
        eps0 = simulate(policy="epsilon-greedy", horizon=500, seed=42,
                        epsilon=0.0)
        self.assertEqual(greedy.actions, eps0.actions)
        self.assertEqual(greedy.rewards, eps0.rewards)
        self.assertEqual(greedy.cumulative_regret, eps0.cumulative_regret)

    def test_certain_best_arm_dominates(self):
        # Arms [0, 1]: regret comes only from pulls of arm 0 (gap 1 each).
        for policy in POLICY_NAMES:
            with self.subTest(policy=policy):
                result = simulate([0.0, 1.0], policy=policy,
                                  horizon=2000, seed=42)
                self.assertGreater(result.best_arm_fraction_last(0.1), 0.9)
                self.assertAlmostEqual(
                    result.cumulative_regret, result.pull_counts[0], places=9)
                # Exploration of the hopeless arm stays a small minority.
                self.assertLess(result.pull_counts[0], 400)

    def test_ucb1_finds_best_arm(self):
        result = simulate([0.1, 0.3, 0.5, 0.7], policy="ucb1",
                          horizon=2000, seed=42)
        self.assertEqual(result.best_arm, 3)
        self.assertGreater(result.best_arm_pull_fraction, 0.7)

    def test_thompson_finds_best_arm(self):
        result = simulate([0.1, 0.3, 0.5, 0.7], policy="thompson",
                          horizon=2000, seed=42)
        self.assertGreater(result.best_arm_pull_fraction, 0.8)
        self.assertGreater(result.best_arm_fraction_last(0.1), 0.9)

    def test_single_arm_has_zero_regret(self):
        result = simulate([0.6], policy="ucb1", horizon=100, seed=0)
        self.assertEqual(result.cumulative_regret, 0.0)
        self.assertEqual(result.pull_counts, [100])
        self.assertEqual(result.best_arm_pull_fraction, 1.0)

    def test_empirical_means_match_rewards(self):
        result = simulate([0.0, 1.0], policy="ucb1", horizon=100, seed=0)
        # Deterministic arms: empirical means are exact where pulled.
        if result.pull_counts[0]:
            self.assertEqual(result.empirical_means[0], 0.0)
        self.assertEqual(result.empirical_means[1], 1.0)

    def test_best_arm_fraction_last_validates_fraction(self):
        result = simulate(horizon=10, seed=0)
        with self.assertRaises(ValueError):
            result.best_arm_fraction_last(0.0)
        with self.assertRaises(ValueError):
            result.best_arm_fraction_last(1.5)

    def test_gaussian_environment(self):
        result = simulate([0.0, 5.0], policy="ucb1", horizon=500, seed=0,
                           env="gaussian", sigma=1.0)
        self.assertGreater(result.best_arm_pull_fraction, 0.8)

    def test_invalid_horizon_rejected(self):
        with self.assertRaises(ValueError):
            simulate(horizon=0)
        with self.assertRaises(ValueError):
            simulate(horizon=-10)

    def test_thompson_rejected_for_gaussian_env(self):
        with self.assertRaises(ValueError):
            simulate([0.0, 1.0], policy="thompson", env="gaussian")

    def test_invalid_env_rejected(self):
        with self.assertRaises(ValueError):
            simulate(env="cauchy")

    def test_invalid_arms_rejected(self):
        with self.assertRaises(ValueError):
            simulate([0.5, 1.5])

    def test_to_dict_round_trip_fields(self):
        result = simulate(policy="ucb1", horizon=100, seed=9)
        data = result.to_dict()
        self.assertEqual(data["policy"], "ucb1")
        self.assertEqual(data["seed"], 9)
        self.assertEqual(data["horizon"], 100)
        self.assertEqual(sum(data["pull_counts"]), 100)
        self.assertNotIn("actions", data)
        with_history = result.to_dict(include_history=True)
        self.assertEqual(len(with_history["actions"]), 100)


class TestComparePolicies(unittest.TestCase):
    def test_all_policies_by_default(self):
        summaries = compare_policies(horizon=200, seeds=range(5))
        self.assertEqual(
            {s.policy_name for s in summaries}, set(POLICY_NAMES))

    def test_sorted_by_mean_regret(self):
        summaries = compare_policies(horizon=500, seeds=range(10))
        regrets = [s.mean_regret for s in summaries]
        self.assertEqual(regrets, sorted(regrets))

    def test_summary_statistics_are_sane(self):
        summaries = compare_policies(
            [0.1, 0.9], policies=["ucb1"], horizon=500, seeds=range(10))
        (summary,) = summaries
        self.assertEqual(summary.runs, 10)
        self.assertGreaterEqual(summary.stdev_regret, 0.0)
        self.assertGreater(summary.mean_best_arm_fraction, 0.8)
        self.assertAlmostEqual(sum(summary.pull_distribution), 1.0)
        self.assertAlmostEqual(sum(summary.mean_pull_counts), 500)

    def test_single_seed_has_zero_stdev(self):
        (summary,) = compare_policies(
            policies=["greedy"], horizon=100, seeds=[7])
        self.assertEqual(summary.stdev_regret, 0.0)
        self.assertEqual(summary.stdev_reward, 0.0)

    def test_compare_is_deterministic(self):
        a = compare_policies(horizon=300, seeds=range(5))
        b = compare_policies(horizon=300, seeds=range(5))
        self.assertEqual([s.mean_regret for s in a],
                         [s.mean_regret for s in b])

    def test_adaptive_policies_beat_greedy_on_average(self):
        summaries = {
            s.policy_name: s
            for s in compare_policies(horizon=1000, seeds=range(20))
        }
        # Greedy can lock onto a suboptimal arm forever; UCB1/Thompson
        # keep exploring enough to find the best arm.
        self.assertLess(summaries["ucb1"].mean_regret,
                        summaries["greedy"].mean_regret)
        self.assertLess(summaries["thompson"].mean_regret,
                        summaries["greedy"].mean_regret)

    def test_empty_seeds_rejected(self):
        with self.assertRaises(ValueError):
            compare_policies(seeds=[])

    def test_duplicate_policies_rejected(self):
        with self.assertRaises(ValueError):
            compare_policies(policies=["ucb1", "ucb"], horizon=10,
                             seeds=range(2))

    def test_summary_to_dict(self):
        (summary,) = compare_policies(
            policies=["softmax"], horizon=100, seeds=range(3))
        data = summary.to_dict()
        self.assertEqual(data["policy"], "softmax")
        self.assertEqual(data["runs"], 3)
        self.assertAlmostEqual(sum(data["pull_distribution"]), 1.0)


class TestAsciiCurve(unittest.TestCase):
    def test_curve_has_requested_height(self):
        text = ascii_curve(list(range(100)), width=40, height=8)
        lines = text.splitlines()
        # 8 plot rows + 1 axis line.
        self.assertEqual(len(lines), 9)
        self.assertIn("*", text)

    def test_curve_with_title(self):
        text = ascii_curve([1.0, 2.0, 3.0], title="Regret")
        self.assertTrue(text.startswith("Regret"))

    def test_constant_series_is_flat(self):
        text = ascii_curve([5.0] * 20, width=20, height=5)
        self.assertIn("*", text)

    def test_empty_series_rejected(self):
        with self.assertRaises(ValueError):
            ascii_curve([])


if __name__ == "__main__":
    unittest.main()
