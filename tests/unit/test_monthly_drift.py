import argparse
from datetime import date
import unittest

from churn_mlops.monitoring.drift import classify_psi
from churn_mlops.monitoring.monthly import parse_month


class MonthlyDriftRulesTest(unittest.TestCase):
    def test_threshold_is_inclusive_and_uses_unrounded_psi(self):
        self.assertEqual(classify_psi({"before": 0.099999, "equal": 0.1, "after": 0.11}, 0.1),
                         ["equal", "after"])
        with self.assertRaises(ValueError):
            classify_psi({"tenure": float("nan")}, 0.1)

    def test_parse_calendar_month(self):
        self.assertEqual(parse_month("2026-12"), date(2026, 12, 1))
        for value in ("2026-00", "2026-13", "2026-1", "2026-12-01", "0000-01"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                parse_month(value)
