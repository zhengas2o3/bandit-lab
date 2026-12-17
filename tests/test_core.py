import math
import unittest

from bandit_lab import (
    BernoulliBandit,
    EpsilonGreedyPolicy,
    GaussianBandit,
    GreedyPolicy,
    SoftmaxPolicy,
    ThompsonSamplingPolicy,
    UCB1Policy,
    make_policy,
    normalize_policy_name,
)


class TestBernoulliBandit(unittest.TestCase):
    def test_certain_arm_always_rewards(self):
        bandit = BernoulliBandit([1.0], seed=123)
        self.assertEqual([bandit.pull(0) for _ in range(100)], [1.0] * 100)

    def test_impossible_arm_never_rewards(self):
        bandit = BernoulliBandit([0.0], seed=123)
        self.assertEqual([bandit.pull(0) for _ in range(100)], [0.0] * 100)

    def test_rewards_are_zero_or_one(self):
        bandit = BernoulliBandit([0.3, 0.8], seed=7)
        rewards = [bandit.pull(i % 2) for i in range(200)]
        self.assertTrue(set(rewards) <= {0.0, 1.0})

    def test_empirical_rate_near_probability(self):
        bandit = BernoulliBandit([0.5], seed=42)
        rate = sum(bandit.pull(0) for _ in range(4000)) / 4000
        self.assertAlmostEqual(rate, 0.5, delta=0.05)

    def test_same_seed_same_stream(self):
        a = BernoulliBandit([0.4, 0.6], seed=99)
        b = BernoulliBandit([0.4, 0.6], seed=99)
        self.assertEqual(
            [a.pull(i % 2) for i in range(50)],
            [b.pull(i % 2) for i in range(50)],
        )

    def test_reset_replays_stream(self):
        bandit = BernoulliBandit([0.4], seed=5)
        first = [bandit.pull(0) for _ in range(20)]
        bandit.reset(5)
        self.assertEqual(first, [bandit.pull(0) for _ in range(20)])

    def test_best_arm_and_mean(self):
        bandit = BernoulliBandit([0.1, 0.9, 0.4], seed=0)
        self.assertEqual(bandit.best_arm, 1)
        self.assertEqual(bandit.best_mean, 0.9)
        self.assertEqual(bandit.n_arms, 3)

    def test_rejects_probability_above_one(self):
        with self.assertRaises(ValueError):
            BernoulliBandit([1.5])

    def test_rejects_negative_probability(self):
        with self.assertRaises(ValueError):
            BernoulliBandit([-0.1])

    def test_rejects_empty_arms(self):
        with self.assertRaises(ValueError):
            BernoulliBandit([])

    def test_rejects_out_of_range_arm(self):
        bandit = BernoulliBandit([0.5, 0.5], seed=0)
        with self.assertRaises(ValueError):
            bandit.pull(2)
        with self.assertRaises(ValueError):
            bandit.pull(-1)


class TestGaussianBandit(unittest.TestCase):
    def test_zero_sigma_is_deterministic(self):
        bandit = GaussianBandit([2.5, -1.0], sigmas=0.0, seed=3)
        self.assertEqual(bandit.pull(0), 2.5)
        self.assertEqual(bandit.pull(1), -1.0)

    def test_per_arm_sigmas(self):
        bandit = GaussianBandit([0.0, 10.0], sigmas=[0.0, 0.0], seed=3)
        self.assertEqual([bandit.pull(0), bandit.pull(1)], [0.0, 10.0])

    def test_sample_mean_near_true_mean(self):
        bandit = GaussianBandit([3.0], sigmas=1.0, seed=11)
        mean = sum(bandit.pull(0) for _ in range(4000)) / 4000
        self.assertAlmostEqual(mean, 3.0, delta=0.1)

    def test_same_seed_same_stream(self):
        a = GaussianBandit([0.0, 1.0], seed=8)
        b = GaussianBandit([0.0, 1.0], seed=8)
        self.assertEqual([a.pull(1) for _ in range(20)],
                         [b.pull(1) for _ in range(20)])

    def test_rejects_negative_sigma(self):
        with self.assertRaises(ValueError):
            GaussianBandit([0.0], sigmas=-1.0)

    def test_rejects_sigma_length_mismatch(self):
        with self.assertRaises(ValueError):
            GaussianBandit([0.0, 1.0], sigmas=[1.0])

    def test_best_arm(self):
        self.assertEqual(GaussianBandit([-2.0, 0.5, 0.1]).best_arm, 1)


class TestGreedyPolicy(unittest.TestCase):
    def test_initial_tie_picks_first_arm(self):
        self.assertEqual(GreedyPolicy(4).select_arm(), 0)

    def test_initial_sweep_tries_every_arm_once(self):
        policy = GreedyPolicy(4)
        pulled = []
        for _ in range(4):
            arm = policy.select_arm()
            pulled.append(arm)
            policy.update(arm, 0.0)  # all-zero rewards must not trap it
        self.assertEqual(pulled, [0, 1, 2, 3])

    def test_picks_highest_empirical_mean(self):
        policy = GreedyPolicy(3)
        policy.update(0, 0.0)
        policy.update(1, 1.0)
        policy.update(2, 0.0)
        self.assertEqual(policy.select_arm(), 1)

    def test_empirical_mean_updates(self):
        policy = GreedyPolicy(2)
        for reward in (1.0, 0.0, 1.0, 1.0):
            policy.update(0, reward)
        self.assertAlmostEqual(policy.values[0], 0.75)
        self.assertEqual(policy.counts, [4, 0])
        self.assertEqual(policy.total_pulls, 4)

    def test_reset_clears_state(self):
        policy = GreedyPolicy(2)
        policy.update(1, 1.0)
        policy.reset()
        self.assertEqual(policy.counts, [0, 0])
        self.assertEqual(policy.values, [0.0, 0.0])
        self.assertEqual(policy.select_arm(), 0)

    def test_rejects_zero_arms(self):
        with self.assertRaises(ValueError):
            GreedyPolicy(0)


class TestEpsilonGreedyPolicy(unittest.TestCase):
    def test_epsilon_one_explores_uniformly(self):
        policy = EpsilonGreedyPolicy(3, epsilon=1.0, seed=42)
        counts = [0, 0, 0]
        for _ in range(3000):
            counts[policy.select_arm()] += 1
        for count in counts:
            self.assertAlmostEqual(count / 3000, 1 / 3, delta=0.05)

    def test_epsilon_zero_is_greedy(self):
        eps = EpsilonGreedyPolicy(3, epsilon=0.0, seed=1)
        greedy = GreedyPolicy(3, seed=999)
        for arm, reward in [(0, 0.0), (1, 1.0), (2, 0.0), (1, 0.0)]:
            self.assertEqual(eps.select_arm(), greedy.select_arm())
            eps.update(arm, reward)
            greedy.update(arm, reward)
        self.assertEqual(eps.select_arm(), greedy.select_arm())

    def test_fixed_epsilon_does_not_decay(self):
        policy = EpsilonGreedyPolicy(2, epsilon=0.2, seed=0)
        for _ in range(50):
            policy.update(0, 1.0)
        self.assertAlmostEqual(policy.current_epsilon, 0.2)

    def test_decay_shrinks_epsilon(self):
        policy = EpsilonGreedyPolicy(2, epsilon=0.5, decay=0.9, seed=0)
        for _ in range(10):
            policy.update(0, 1.0)
        self.assertAlmostEqual(policy.current_epsilon, 0.5 * 0.9**10)

    def test_decay_respects_floor(self):
        policy = EpsilonGreedyPolicy(
            2, epsilon=0.5, decay=0.5, min_epsilon=0.05, seed=0)
        for _ in range(100):
            policy.update(0, 1.0)
        self.assertAlmostEqual(policy.current_epsilon, 0.05)

    def test_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            EpsilonGreedyPolicy(2, epsilon=1.5)
        with self.assertRaises(ValueError):
            EpsilonGreedyPolicy(2, epsilon=-0.1)
        with self.assertRaises(ValueError):
            EpsilonGreedyPolicy(2, decay=0.0)
        with self.assertRaises(ValueError):
            EpsilonGreedyPolicy(2, decay=1.5)
        with self.assertRaises(ValueError):
            EpsilonGreedyPolicy(2, epsilon=0.1, min_epsilon=0.2)


class TestUCB1Policy(unittest.TestCase):
    def test_unpulled_arms_tried_first(self):
        policy = UCB1Policy(4)
        pulled = []
        for _ in range(4):
            arm = policy.select_arm()
            pulled.append(arm)
            policy.update(arm, 0.0)
        self.assertEqual(sorted(pulled), [0, 1, 2, 3])

    def test_unpulled_bonus_is_infinite(self):
        policy = UCB1Policy(3)
        policy.update(0, 1.0)
        self.assertEqual(policy.bonus(1), math.inf)
        self.assertEqual(policy.select_arm(), 1)

    def test_bonus_formula(self):
        policy = UCB1Policy(2)
        # 8 pulls of arm 0, 2 pulls of arm 1 -> t = 10.
        for _ in range(8):
            policy.update(0, 1.0)
        for _ in range(2):
            policy.update(1, 0.0)
        self.assertAlmostEqual(policy.bonus(0), math.sqrt(2 * math.log(10) / 8))
        self.assertAlmostEqual(policy.bonus(1), math.sqrt(2 * math.log(10) / 2))

    def test_score_is_mean_plus_bonus(self):
        policy = UCB1Policy(2)
        policy.update(0, 1.0)
        policy.update(0, 0.0)
        policy.update(1, 1.0)
        scores = policy.scores()
        self.assertAlmostEqual(
            scores[0], 0.5 + math.sqrt(2 * math.log(3) / 2))
        self.assertAlmostEqual(
            scores[1], 1.0 + math.sqrt(2 * math.log(3) / 1))

    def test_bonus_shrinks_with_more_pulls(self):
        policy = UCB1Policy(2)
        policy.update(0, 0.0)
        policy.update(1, 0.0)
        before = policy.bonus(0)
        for _ in range(20):
            policy.update(0, 0.0)
        # Bonus falls as n grows even though t also grows.
        self.assertLess(policy.bonus(0), before)


class TestThompsonSamplingPolicy(unittest.TestCase):
    def test_prior_is_beta_1_1(self):
        policy = ThompsonSamplingPolicy(3, seed=0)
        for arm in range(3):
            self.assertEqual(policy.posterior(arm), (1.0, 1.0))
            self.assertAlmostEqual(policy.posterior_mean(arm), 0.5)

    def test_posterior_after_successes_and_failures(self):
        policy = ThompsonSamplingPolicy(2, seed=0)
        for _ in range(7):
            policy.update(0, 1.0)
        for _ in range(3):
            policy.update(0, 0.0)
        self.assertEqual(policy.posterior(0), (8.0, 4.0))
        self.assertAlmostEqual(policy.posterior_mean(0), 8 / 12)

    def test_posterior_mean_formula(self):
        policy = ThompsonSamplingPolicy(1, seed=0)
        s, f = 13, 5
        for _ in range(s):
            policy.update(0, 1.0)
        for _ in range(f):
            policy.update(0, 0.0)
        self.assertAlmostEqual(
            policy.posterior_mean(0), (1 + s) / (2 + s + f))

    def test_other_arms_unaffected(self):
        policy = ThompsonSamplingPolicy(3, seed=0)
        policy.update(0, 1.0)
        self.assertEqual(policy.posterior(1), (1.0, 1.0))
        self.assertEqual(policy.posterior(2), (1.0, 1.0))

    def test_fractional_reward_splits_posterior(self):
        policy = ThompsonSamplingPolicy(1, seed=0)
        policy.update(0, 0.25)
        self.assertEqual(policy.posterior(0), (1.25, 1.75))

    def test_rejects_reward_outside_unit_interval(self):
        policy = ThompsonSamplingPolicy(1, seed=0)
        with self.assertRaises(ValueError):
            policy.update(0, 1.5)
        with self.assertRaises(ValueError):
            policy.update(0, -0.5)

    def test_reset_restores_prior(self):
        policy = ThompsonSamplingPolicy(2, seed=0)
        policy.update(0, 1.0)
        policy.reset(seed=0)
        self.assertEqual(policy.posterior(0), (1.0, 1.0))
        self.assertEqual(policy.counts, [0, 0])

    def test_same_seed_same_choices(self):
        a = ThompsonSamplingPolicy(3, seed=17)
        b = ThompsonSamplingPolicy(3, seed=17)
        for _ in range(30):
            arm_a, arm_b = a.select_arm(), b.select_arm()
            self.assertEqual(arm_a, arm_b)
            a.update(arm_a, 1.0)
            b.update(arm_b, 1.0)


class TestSoftmaxPolicy(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        policy = SoftmaxPolicy(4, temperature=0.3, seed=0)
        policy.update(0, 1.0)
        policy.update(1, 0.0)
        self.assertAlmostEqual(sum(policy.probabilities()), 1.0)

    def test_equal_values_give_uniform_probabilities(self):
        policy = SoftmaxPolicy(4, temperature=0.1, seed=0)
        self.assertEqual(policy.probabilities(), [0.25] * 4)

    def test_higher_value_gets_higher_probability(self):
        policy = SoftmaxPolicy(2, temperature=0.5, seed=0)
        policy.update(0, 1.0)
        policy.update(1, 0.0)
        probs = policy.probabilities()
        self.assertGreater(probs[0], probs[1])
        # exp(1/0.5) / (exp(2) + exp(0)) = e^2 / (e^2 + 1)
        self.assertAlmostEqual(probs[0], math.e**2 / (math.e**2 + 1))

    def test_low_temperature_is_nearly_greedy(self):
        policy = SoftmaxPolicy(2, temperature=0.01, seed=0)
        policy.update(0, 0.0)
        policy.update(1, 1.0)
        self.assertGreater(policy.probabilities()[1], 0.999)
        self.assertEqual([policy.select_arm() for _ in range(50)], [1] * 50)

    def test_high_temperature_is_nearly_uniform(self):
        policy = SoftmaxPolicy(2, temperature=1000.0, seed=0)
        policy.update(0, 0.0)
        policy.update(1, 1.0)
        for prob in policy.probabilities():
            self.assertAlmostEqual(prob, 0.5, delta=0.01)

    def test_rejects_non_positive_temperature(self):
        with self.assertRaises(ValueError):
            SoftmaxPolicy(2, temperature=0.0)
        with self.assertRaises(ValueError):
            SoftmaxPolicy(2, temperature=-1.0)


class TestPolicyFactory(unittest.TestCase):
    def test_canonical_names(self):
        self.assertIsInstance(make_policy("greedy", 2), GreedyPolicy)
        self.assertIsInstance(
            make_policy("epsilon-greedy", 2), EpsilonGreedyPolicy)
        self.assertIsInstance(make_policy("ucb1", 2), UCB1Policy)
        self.assertIsInstance(
            make_policy("thompson", 2), ThompsonSamplingPolicy)
        self.assertIsInstance(make_policy("softmax", 2), SoftmaxPolicy)

    def test_aliases(self):
        self.assertEqual(normalize_policy_name("UCB"), "ucb1")
        self.assertEqual(normalize_policy_name("eps_greedy"), "epsilon-greedy")
        self.assertEqual(normalize_policy_name("Boltzmann"), "softmax")
        self.assertEqual(normalize_policy_name("thompson_sampling"), "thompson")

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            make_policy("random-forest", 2)
        with self.assertRaises(ValueError):
            normalize_policy_name("")


if __name__ == "__main__":
    unittest.main()
