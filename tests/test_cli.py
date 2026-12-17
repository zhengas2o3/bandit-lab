import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from bandit_lab.cli import main, parse_arms


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestParseArms(unittest.TestCase):
    def test_space_separated(self):
        self.assertEqual(parse_arms(["0.1", "0.3"]), [0.1, 0.3])

    def test_comma_separated(self):
        self.assertEqual(parse_arms(["0.1,0.3,0.5"]), [0.1, 0.3, 0.5])

    def test_mixed(self):
        self.assertEqual(parse_arms(["0.1, 0.3", "0.5"]), [0.1, 0.3, 0.5])

    def test_none_gives_demo_arms(self):
        self.assertEqual(parse_arms(None), [0.1, 0.3, 0.5, 0.7])


class TestSimulateCommand(unittest.TestCase):
    def test_default_simulate(self):
        code, out, _ = run_cli(["simulate"])
        self.assertEqual(code, 0)
        self.assertIn("Policy:", out)
        self.assertIn("ucb1", out)
        self.assertIn("Cumulative regret:", out)
        self.assertIn("Best arm:", out)

    def test_simulate_custom_arms_and_policy(self):
        code, out, _ = run_cli([
            "simulate", "--arms", "0.2", "0.5", "0.9",
            "--policy", "thompson", "--steps", "500", "--seed", "7",
        ])
        self.assertEqual(code, 0)
        self.assertIn("thompson", out)
        self.assertIn("Steps:             500", out)

    def test_simulate_json(self):
        code, out, _ = run_cli(["simulate", "--steps", "200", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["policy"], "ucb1")
        self.assertEqual(payload["horizon"], 200)
        self.assertEqual(sum(payload["pull_counts"]), 200)
        self.assertNotIn("actions", payload)

    def test_simulate_json_with_history(self):
        code, out, _ = run_cli(
            ["simulate", "--steps", "50", "--json", "--history"])
        payload = json.loads(out)
        self.assertEqual(len(payload["actions"]), 50)
        self.assertEqual(len(payload["cumulative_regrets"]), 50)

    def test_simulate_curve(self):
        code, out, _ = run_cli(["simulate", "--steps", "200", "--curve"])
        self.assertEqual(code, 0)
        self.assertIn("Cumulative pseudo-regret", out)
        self.assertIn("*", out)

    def test_simulate_is_reproducible(self):
        _, first, _ = run_cli(["simulate", "--policy", "softmax", "--json"])
        _, second, _ = run_cli(["simulate", "--policy", "softmax", "--json"])
        self.assertEqual(first, second)

    def test_simulate_gaussian(self):
        code, out, _ = run_cli([
            "simulate", "--env", "gaussian", "--arms", "0", "5",
            "--steps", "200",
        ])
        self.assertEqual(code, 0)
        self.assertIn("gaussian", out)

    def test_invalid_policy_reports_error(self):
        code, _, err = run_cli(["simulate", "--policy", "nope"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_invalid_arms_report_error(self):
        code, _, err = run_cli(["simulate", "--arms", "0.5", "1.5"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


class TestCompareCommand(unittest.TestCase):
    def test_default_compare(self):
        code, out, _ = run_cli(["compare", "--steps", "300", "--num-seeds", "5"])
        self.assertEqual(code, 0)
        for name in ("greedy", "epsilon-greedy", "ucb1", "thompson", "softmax"):
            self.assertIn(name, out)
        self.assertIn("Average pull distribution:", out)

    def test_compare_json(self):
        code, out, _ = run_cli([
            "compare", "--steps", "200", "--seeds", "1", "2", "3", "--json",
        ])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["seeds"], [1, 2, 3])
        self.assertEqual(len(payload["results"]), 5)
        regrets = [r["mean_regret"] for r in payload["results"]]
        self.assertEqual(regrets, sorted(regrets))

    def test_compare_subset_of_policies(self):
        code, out, _ = run_cli([
            "compare", "--policies", "ucb1", "thompson",
            "--steps", "200", "--num-seeds", "3",
        ])
        self.assertEqual(code, 0)
        self.assertIn("ucb1", out)
        self.assertNotIn("softmax", out)

    def test_compare_rejects_zero_seeds(self):
        code, _, err = run_cli(["compare", "--num-seeds", "0"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


class TestArmsCommand(unittest.TestCase):
    def test_default_arms(self):
        code, out, _ = run_cli(["arms"])
        self.assertEqual(code, 0)
        self.assertIn("* best", out)
        self.assertIn("0.700", out)

    def test_arms_json(self):
        code, out, _ = run_cli(["arms", "--arms", "0.2,0.9", "--json"])
        payload = json.loads(out)
        self.assertEqual(payload["best_arm"], 1)
        self.assertAlmostEqual(payload["gaps"][0], 0.7)

    def test_arms_rejects_invalid_probability(self):
        code, _, err = run_cli(["arms", "--arms", "2.0"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


class TestTopLevel(unittest.TestCase):
    def test_no_command_prints_help(self):
        code, out, _ = run_cli([])
        self.assertEqual(code, 0)
        self.assertIn("simulate", out)
        self.assertIn("compare", out)


if __name__ == "__main__":
    unittest.main()
