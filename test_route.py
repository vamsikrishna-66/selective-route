import json
import subprocess
import sys
import unittest
from pathlib import Path
from route import audit, choose, lower_bound

ROOT = Path(__file__).parent


class RoutingTests(unittest.TestCase):
    def test_bound(self):
        self.assertAlmostEqual(lower_bound(100, 100), .973657, places=5)
        self.assertEqual(lower_bound(0, 10), 0)

    def test_never_splits_ties(self):
        self.assertIsNone(choose([(.9, True, "a")]*50 + [(.9, False, "b")]*50, .9))

    def test_recovers_after_bad_bucket(self):
        rows = [(.99, False, "a")] + [(.85, True, "b")]*100
        self.assertEqual(choose(rows, .9), .85)

    def test_review_all(self):
        result = audit([(1, True, "x")], None)
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["review"], 1)

    def run_cli(self, holdout, target=".9"):
        return subprocess.run([sys.executable, ROOT/"route.py", ROOT/"calibration.csv",
                               ROOT/holdout, "--target", target], capture_output=True, text=True)

    def test_end_to_end(self):
        result = self.run_cli("holdout.csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["cutoff"], .85)
        self.assertEqual(report["holdout"]["review"], 20)
        self.assertEqual(report["segments"]["chat"]["errors"], 2)

    def test_strict_target_fails(self):
        self.assertEqual(self.run_cli("holdout.csv", ".999").returncode, 1)

    def test_leakage(self):
        result = self.run_cli("calibration.csv")
        self.assertEqual(result.returncode, 2)
        self.assertIn("repeated ID", result.stderr)
