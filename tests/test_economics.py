import unittest

from orderbench.economics import Assumptions, estimate


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self.assumptions = Assumptions(100, 60, 5, 1, 5, 12)
        self.baseline = {
            "emails": 10, "correct_whole_drafts": 6, "reviewed_emails": 4,
            "incorrect_drafts_marked_ready": 0, "estimated_api_spend_usd": 0,
        }

    def test_comparison_counts_corrections_and_api_costs(self):
        hybrid = dict(self.baseline, correct_whole_drafts=7, reviewed_emails=2,
                      incorrect_drafts_marked_ready=1, estimated_api_spend_usd=0.25)
        report = {"results": {"baseline": self.baseline, "hybrid": hybrid}}
        costs = estimate(report, self.assumptions)["estimated_monthly_usd"]
        self.assertEqual(costs["manual"], 500)
        self.assertEqual(costs["baseline"]["total"], 260)
        self.assertEqual(costs["hybrid"], {
            "labor": 290, "api": 2.5, "total": 292.5,
            "savings_vs_manual": 207.5, "savings_vs_baseline": -32.5,
        })

    def test_reject_preview_and_inconsistent_counts(self):
        for report in ({"planned_model_calls": {}}, dict(self.baseline, emails=9)):
            with self.assertRaises(ValueError):
                estimate(report, self.assumptions)

    def test_reject_invalid_assumptions(self):
        for rate in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Assumptions(100, rate, 5, 1, 5, 12)
